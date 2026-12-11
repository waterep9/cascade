"""多路召回：把「可能感兴趣」的候选集从全库缩到百级。

四路召回各自解决不同问题，缺一路就会在某个场景塌方：
* ``i2i``      —— 协同信号，解决「相似兴趣延伸」，依赖共现索引；
* ``profile``  —— 画像标签/类目，解决「老用户偏好」，依赖倒排；
* ``trending`` —— 时间衰减热度，解决「新用户/无信号」与全局兜底；
* ``explore``  —— 新物品强制曝光配额，解决冷启动与马太效应。

每个通道内部先做 min-max 归一化再乘通道权重，否则热度分（0~1）和共现分
（余弦 0~1）尺度不同，加权毫无意义。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .feedback import UserProfile
from .index import IndexSnapshot
from .util import MS_PER_DAY, decay

I2I_SEED_LIMIT = 10
PROFILE_TAG_LIMIT = 10
PROFILE_CATEGORY_LIMIT = 3
EXPLORE_POOL = 120
SEED_HALF_LIFE_MS = 3 * MS_PER_DAY
EXPLORE_IMPR_SATURATION = 40.0


@dataclass
class RecallHit:
    item_id: str
    score: float
    sources: tuple[str, ...]
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecallResult:
    hits: dict[str, RecallHit]
    channel_counts: dict[str, int]
    channel_top: dict[str, float]
    excluded: int

    def ranked(self, limit: int) -> list[RecallHit]:
        ordered = sorted(self.hits.values(), key=lambda hit: (-hit.score, hit.item_id))
        return ordered[:limit]


class RecallService:
    def recall(self, *, user_id: str, snapshot: IndexSnapshot, profile: UserProfile,
               recent: Iterable[tuple[str, int]], stats: dict[str, tuple[int, int]],
               weights: dict[str, float], limit: int = 300, moment: int,
               exclude: set[str] | None = None) -> RecallResult:
        exclude_set = exclude or set()
        buckets: dict[str, dict[str, float]] = {}
        channel_counts: dict[str, int] = {}
        channel_top: dict[str, float] = {}

        def add(channel: str, item_id: str, raw: float) -> None:
            if raw <= 0 or item_id not in snapshot.items:
                return
            buckets.setdefault(channel, {})
            bucket = buckets[channel]
            if raw > bucket.get(item_id, 0.0):
                bucket[item_id] = raw

        # ---- 1) 协同召回
        recent_list = list(recent)[:I2I_SEED_LIMIT]
        for item_id, ts in recent_list:
            seed_weight = decay(moment - ts, SEED_HALF_LIFE_MS)
            if seed_weight <= 0:
                continue
            for neighbor, similarity in snapshot.neighbors(item_id, k=30):
                add("i2i", neighbor, similarity * seed_weight)

        # ---- 2) 画像召回（标签 + 类目）
        tag_total = sum(profile.tags.values()) or 1.0
        for tag, tag_weight in sorted(profile.tags.items(), key=lambda kv: (-kv[1], kv[0]))[:PROFILE_TAG_LIMIT]:
            share = tag_weight / tag_total
            for item_id, posting_weight in snapshot.tag_postings.get(tag, ())[:limit]:
                add("profile", item_id, posting_weight * share * 3.0)
        for category, cat_weight in sorted(profile.categories.items(), key=lambda kv: (-kv[1], kv[0]))[
                :PROFILE_CATEGORY_LIMIT]:
            share = cat_weight / (sum(profile.categories.values()) or 1.0)
            for item_id in snapshot.cat_postings.get(category, ()):
                add("profile", item_id, share * 0.4)

        # ---- 3) 热度召回
        for item_id, score in snapshot.trending[:limit]:
            add("trending", item_id, score)

        # ---- 4) 探索召回（新物品配额）
        for item_id in snapshot.new_items[:EXPLORE_POOL]:
            view = snapshot.items.get(item_id)
            if view is None:
                continue
            impressions = stats.get(item_id, (0, 0))[0]
            novelty = 1.0 - min(1.0, impressions / EXPLORE_IMPR_SATURATION)
            freshness = decay(moment - view.created_at, 7 * MS_PER_DAY)
            add("explore", item_id, 0.35 + 0.65 * novelty * freshness)

        # ---- 归一化 + 过滤 + 合并
        merged: dict[str, RecallHit] = {}
        excluded = 0
        for channel, bucket in buckets.items():
            if not bucket:
                continue
            top = max(bucket.values())
            channel_top[channel] = round(top, 6)
            # 权重表即开关：未列出的通道视为关闭（配置里始终给出完整四项）
            weight = float(weights.get(channel, 0.0))
            ranked = sorted(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
            channel_counts[channel] = len(ranked)
            for item_id, raw in ranked:
                if item_id in exclude_set:
                    excluded += 1
                    continue
                normalized = (raw / top) * weight if top > 0 else 0.0
                if normalized <= 0:
                    continue
                existing = merged.get(item_id)
                if existing is None:
                    merged[item_id] = RecallHit(item_id=item_id, score=normalized,
                                                sources=(channel,), detail={"raw": {channel: round(raw, 6)}})
                else:
                    sources = existing.sources
                    if channel not in sources:
                        sources = sources + (channel,)
                    merged[item_id] = RecallHit(
                        item_id=item_id,
                        score=max(existing.score, normalized) + 0.05 * min(existing.score, normalized),
                        sources=sources,
                        detail={"raw": {**existing.detail.get("raw", {}), channel: round(raw, 6)}},
                    )
        return RecallResult(hits=merged, channel_counts=channel_counts,
                            channel_top=channel_top, excluded=excluded)


def recency_weight(age_ms: int, half_life_days: float = 3.0) -> float:
    return decay(age_ms, half_life_days * MS_PER_DAY)


def safe_norm(value: float, top: float) -> float:
    if top <= 0:
        return 0.0
    return min(1.0, value / top)


def log_scaled(count: int, saturation: int = 5000) -> float:
    return min(1.0, math.log1p(max(0, count)) / math.log1p(saturation))
