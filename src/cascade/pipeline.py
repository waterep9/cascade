"""级联编排：召回 → 排序 → 重排，外加预算、降级与可解释轨迹。

一次推荐请求的失败面很大（画像查询慢、模型没激活、索引刚好空），所以整条
链路按「阶段级隔离」写：每段都能单独 fail 并把影响限制在自身（返回空集或
退化策略），最后由 ``partial`` / ``degraded`` 如实告知调用方，而不是整请求 500。

时间预算不是装饰：``budget_ms`` 会在召回与排序后各检查一次，超了就带着当前
结果提前返回并标 ``budget_exhausted``，保证尾延迟可控。
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from .config import Settings
from .db import Database
from .experiment import ExperimentService
from .feedback import FeedbackService, UserProfile
from .index import IndexSnapshot, IndexStore
from .metrics import METRICS
from .model import ModelStore
from .rank import RankService, RankResult
from .recall import RecallService
from .rerank import RerankOptions, RerankService
from .util import MS_PER_DAY, blake2b_hex, now_ms, percent

REQUEST_ID_PREFIX = "rq"


@dataclass
class RecommendRequest:
    user_id: str
    n: int = 12
    surface: str = "home"
    budget_ms: int | None = None
    exclude: list[str] = field(default_factory=list)
    debug: bool = False


@dataclass
class RecommendOutcome:
    payload: dict[str, Any]


class Recommender:
    def __init__(self, db: Database, settings: Settings, index: IndexStore,
                 feedback: FeedbackService, experiments: ExperimentService,
                 models: ModelStore) -> None:
        self.db = db
        self.settings = settings
        self.index = index
        self.feedback = feedback
        self.experiments = experiments
        self.models = models
        self.recall_service = RecallService()
        self.rank_service = RankService(models)
        self.rerank_service = RerankService()

    def recommend(self, request: RecommendRequest) -> dict[str, Any]:
        started = time.perf_counter()
        moment = now_ms()
        budget_ms = request.budget_ms or self.settings.recommend_budget_ms
        deadline = started + budget_ms / 1000.0
        timings: dict[str, float] = {}
        degraded: list[dict[str, str]] = []
        partial_reasons: list[str] = []

        @contextmanager
        def measure(name: str) -> Iterator[None]:
            begin = time.perf_counter()
            try:
                yield
            finally:
                cost = time.perf_counter() - begin
                timings[name] = timings.get(name, 0.0) + cost
                METRICS.stage_latency.observe(cost, stage=name)

        snapshot: IndexSnapshot = self.index.snapshot()
        # request_id 用稳定哈希而不是内置 hash()：后者带进程级随机盐，重启后同一
        # (用户, 时刻) 会得到不同 id，不利于日志关联与复盘。
        request_id = f"{REQUEST_ID_PREFIX}{moment:x}{int(blake2b_hex(f'{request.user_id}:{moment}', 4), 16) % 100000:05d}"
        effective_n = max(1, min(int(request.n), self.settings.max_n))

        config, assignments = self.experiments.effective_config(request.user_id)
        mode = str(config.get("rank_mode", "model"))

        if not snapshot.items:
            payload = self._empty_payload(request, request_id, moment, snapshot, assignments, config,
                                          "empty_index", started)
            METRICS.recommend_total.inc(status="empty_index")
            METRICS.recommend_latency.observe(time.perf_counter() - started)
            return payload

        # ---- 画像（可降级）
        profile = UserProfile(user_id=request.user_id)
        user_clicks = 0
        with measure("profile"):
            try:
                profile = self.feedback.user_profile(request.user_id, now=moment)
                clicked = self.feedback.recent_clicked(request.user_id, limit=30, now=moment)
                impressed = self.feedback.recent_impressed(request.user_id, now=moment)
                impressions_total, clicks_total = self.feedback.user_counts(request.user_id)
                user_clicks = clicks_total
                exclude = {item for item, _ in clicked} | impressed | set(request.exclude)
            except Exception as exc:  # noqa: BLE001 - 画像失败不该拖垮推荐
                degraded.append({"stage": "profile", "reason": type(exc).__name__})
                METRICS.degraded.inc(stage="profile", reason=type(exc).__name__)
                clicked = []
                exclude = set(request.exclude)
                impressions_total, clicks_total = 0, 0

        # ---- 召回
        stats = self.feedback.item_stats()
        weights = config.get("channel_weights") or {}
        with measure("recall"):
            recall_result = self.recall_service.recall(
                user_id=request.user_id,
                snapshot=snapshot,
                profile=profile,
                recent=clicked,
                stats=stats,
                weights={k: float(v) for k, v in weights.items()},
                limit=self.settings.recall_limit_per_channel,
                moment=moment,
                exclude=exclude,
            )
        for channel, count in recall_result.channel_counts.items():
            METRICS.recall_hits.inc(count, channel=channel)

        candidates = recall_result.ranked(self.settings.recall_pool)

        # ---- 排序
        rank_result = RankResult(items=[], mode="none")
        if candidates:
            if time.perf_counter() > deadline:
                partial_reasons.append("budget_exhausted_after_recall")
                METRICS.partial.inc(reason="budget_exhausted_after_recall")
            else:
                with measure("rank"):
                    rank_result = self.rank_service.rank(
                        candidates,
                        snapshot=snapshot,
                        stats=stats,
                        profile=profile,
                        user_clicks=user_clicks,
                        moment=moment,
                        mode=mode,
                        top_k=self.settings.rank_pool,
                    )
                if rank_result.degraded:
                    degraded.append({"stage": "rank", "reason": rank_result.degraded})
                    METRICS.degraded.inc(stage="rank", reason=rank_result.degraded)

        # ---- 重排
        options = RerankOptions.from_config(config)
        fresh = set(snapshot.new_items)
        reranked = None
        if rank_result.items:
            if time.perf_counter() > deadline:
                partial_reasons.append("budget_exhausted_before_rerank")
                METRICS.partial.inc(reason="budget_exhausted_before_rerank")
                reranked = None
            else:
                try:
                    with measure("rerank"):
                        reranked = self.rerank_service.apply(
                            rank_result.items,
                            n=effective_n,
                            snapshot=snapshot,
                            options=options,
                            fresh_items=fresh,
                        )
                except Exception as exc:  # noqa: BLE001 - 重排失败退回原始排序
                    degraded.append({"stage": "rerank", "reason": type(exc).__name__})
                    METRICS.degraded.inc(stage="rerank", reason=type(exc).__name__)
                    reranked = None

        items = self._render_items(request, request_id, snapshot, rank_result, reranked, effective_n,
                                   moment, config)

        elapsed = time.perf_counter() - started
        took_ms = round(elapsed * 1000, 2)
        # 只查一次在线模型：active() 每次都要打库，trace 里再查一遍等于白付一次 IO
        active_model = self.models.active()
        timings["total"] = elapsed
        METRICS.recommend_total.inc(status="ok" if items else "no_candidates")
        METRICS.recommend_latency.observe(elapsed)
        payload = {
            "request_id": request_id,
            "user_id": request.user_id,
            "surface": request.surface,
            "items": items,
            "count": len(items),
            "partial": bool(partial_reasons),
            "partial_reasons": partial_reasons,
            "degraded": degraded,
            "experiments": assignments,
            "trace": {
                "index_version": snapshot.version,
                "model_version": active_model.version if active_model else None,
                "rank_mode": rank_result.mode,
                "budget_ms": budget_ms,
                "recall": {
                    "candidates": len(candidates),
                    "channels": recall_result.channel_counts,
                    "excluded": recall_result.excluded,
                },
                "rank": {"in": len(candidates), "out": len(rank_result.items)},
                "rerank": None if reranked is None else {
                    "blocked": reranked.blocked,
                    "boosted": reranked.boosted,
                    "similar_suppressed": reranked.similar_suppressed,
                    "explore_injected": reranked.explore_injected,
                    "diversity_lambda": options.diversity_lambda,
                },
                "config": {key: config.get(key) for key in ("channel_weights", "diversity_lambda",
                                                            "explore_ratio", "rank_mode")},
                "timings_ms": {key: round(value * 1000, 3) for key, value in timings.items()},
                "user_context": {
                    "profile_clicks": profile.clicks,
                    "distinct_items": profile.distinct_items,
                    "lifetime_impressions": impressions_total,
                    "lifetime_clicks": clicks_total,
                },
            },
            "took_ms": took_ms,
        }
        if not request.debug:
            payload["trace"] = self._public_trace(payload["trace"])
        return payload

    # ------------------------------------------------------------------ 渲染
    def _render_items(self, request: RecommendRequest, request_id: str, snapshot: IndexSnapshot,
                      rank_result: RankResult, reranked, n: int, moment: int,
                      config: dict[str, Any]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if reranked is not None and reranked.items:
            for position, entry in enumerate(reranked.items, start=1):
                view = snapshot.items.get(entry.item_id)
                if view is None:
                    continue
                items.append({
                    "impression_id": f"{request_id}:{entry.item_id}",
                    "position": position,
                    "item_id": entry.item_id,
                    "title": view.title,
                    "category": entry.category,
                    "tags": list(view.tags),
                    "price_cents": view.price_cents,
                    "age_days": round((moment - view.created_at) / MS_PER_DAY, 1),
                    "score": round(entry.score, 6),
                    "adjusted_score": round(entry.adjusted_score, 6),
                    "recall": {"score": round(entry.features.get("recall_score", 0.0), 6),
                               "sources": list(entry.sources)},
                    "features": {key: round(value, 6) for key, value in entry.features.items()},
                    "flags": list(entry.flags),
                })
        elif rank_result.items:
            # 重排被跳过（预算耗尽）：按排序层原序返回，仍标 partial
            for position, entry in enumerate(rank_result.items[:n], start=1):
                view = snapshot.items.get(entry.item_id)
                if view is None:
                    continue
                items.append({
                    "impression_id": f"{request_id}:{entry.item_id}",
                    "position": position,
                    "item_id": entry.item_id,
                    "title": view.title,
                    "category": view.category,
                    "tags": list(view.tags),
                    "price_cents": view.price_cents,
                    "age_days": round((moment - view.created_at) / MS_PER_DAY, 1),
                    "score": round(entry.score, 6),
                    "adjusted_score": round(entry.score, 6),
                    "recall": {"score": round(entry.recall_score, 6), "sources": list(entry.sources)},
                    "features": {key: round(value, 6) for key, value in entry.features.items()},
                    "flags": ["rerank_skipped"],
                })
        return items

    @staticmethod
    def _public_trace(trace: dict[str, Any]) -> dict[str, Any]:
        keep = ("index_version", "model_version", "rank_mode", "budget_ms", "recall", "rank", "rerank",
                "timings_ms")
        return {key: trace.get(key) for key in keep if key in trace}

    def _empty_payload(self, request: RecommendRequest, request_id: str, moment: int,
                       snapshot: IndexSnapshot, assignments: dict[str, Any], config: dict[str, Any],
                       reason: str, started: float) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "user_id": request.user_id,
            "surface": request.surface,
            "items": [],
            "count": 0,
            "partial": True,
            "partial_reasons": [reason],
            "degraded": [{"stage": "index", "reason": reason}],
            "experiments": assignments,
            "trace": {
                "index_version": snapshot.version,
                "rank_mode": "none",
                "recall": {"candidates": 0, "channels": {}, "excluded": 0},
                "timings_ms": {"total": round((time.perf_counter() - started) * 1000, 3)},
            },
            "took_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    # ------------------------------------------------------------------ 诊断
    def explain(self, user_id: str, item_id: str | None = None) -> dict[str, Any]:
        """给出某个用户的分流、召回分布与（可选）单个物品的分数拆解。"""
        moment = now_ms()
        config, assignments = self.experiments.effective_config(user_id)
        snapshot = self.index.snapshot()
        profile = self.feedback.user_profile(user_id, now=moment)
        clicked = self.feedback.recent_clicked(user_id, limit=30, now=moment)
        impressed = self.feedback.recent_impressed(user_id, now=moment)
        stats = self.feedback.item_stats()
        weights = config.get("channel_weights") or {}
        recall_result = self.recall_service.recall(
            user_id=user_id,
            snapshot=snapshot,
            profile=profile,
            recent=clicked,
            stats=stats,
            weights={k: float(v) for k, v in weights.items()},
            limit=self.settings.recall_limit_per_channel,
            moment=moment,
            exclude={item for item, _ in clicked} | impressed,
        )
        pool = recall_result.ranked(self.settings.recall_pool)
        rank_result = self.rank_service.rank(
            pool, snapshot=snapshot, stats=stats, profile=profile,
            user_clicks=profile.clicks, moment=moment,
            mode=str(config.get("rank_mode", "model")), top_k=self.settings.rank_pool,
        )
        payload: dict[str, Any] = {
            "user_id": user_id,
            "experiments": assignments,
            "config": config,
            "profile": {
                "clicks": profile.clicks,
                "details": profile.details,
                "distinct_items": profile.distinct_items,
                "top_categories": _top(profile.categories, 5),
                "top_tags": _top(profile.tags, 8),
                "recent_items": list(profile.recent_items),
            },
            "recall": {
                "channels": recall_result.channel_counts,
                "channel_top_scores": recall_result.channel_top,
                "candidates": len(pool),
                "excluded": recall_result.excluded,
                "sources_mix": _source_mix(pool),
            },
            "rank": {
                "mode": rank_result.mode,
                "degraded": rank_result.degraded,
                "top": [item.to_dict() for item in rank_result.items[:10]],
                "score_mean": round(sum(i.score for i in rank_result.items) / len(rank_result.items), 4)
                if rank_result.items else 0.0,
            },
            "index": snapshot.describe(),
        }
        if item_id:
            hit = next((candidate for candidate in pool if candidate.item_id == item_id), None)
            scored = next((item for item in rank_result.items if item.item_id == item_id), None)
            payload["item"] = {
                "item_id": item_id,
                "in_recall": hit is not None,
                "in_rank_pool": scored is not None,
                "score": round(scored.score, 6) if scored else None,
                "features": {k: round(v, 6) for k, v in scored.features.items()} if scored else None,
                "recall": None if hit is None else {
                    "score": round(hit.score, 6),
                    "sources": list(hit.sources),
                    "raw": hit.detail.get("raw", {}),
                },
            }
        return payload


def _top(mapping: dict[str, float], k: int) -> list[dict[str, Any]]:
    total = sum(mapping.values()) or 1.0
    ordered = sorted(mapping.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [{"key": key, "weight": round(value, 4), "share": round(percent(value, total), 4)}
            for key, value in ordered]


def _source_mix(pool: list[Any]) -> dict[str, int]:
    mix: dict[str, int] = {}
    for hit in pool:
        for source in hit.sources:
            mix[source] = mix.get(source, 0) + 1
    return mix
