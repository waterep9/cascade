"""排序模型：特征定义、线性打分与离线训练（含 PIT 回放）。

**离在线一致性**是整个模块的核心约束：``extract_features`` 是唯一特征入口，
训练与在线打分都调它，特征名列表的哈希写进模型版本，一旦特征定义变更，
旧模型会被判定为「不兼容」并自动降级——避免静默的特征错位。

**无泄漏训练集**：训练不是直接扫全表算统计，而是按事件时间顺序「回放」：
算某条曝光的特征时，只使用严格早于该曝光发生的事件累计出的统计量。这样
``item_ctr`` / ``user_activity`` 这类特征不会偷看未来，指标才可信。
"""

from __future__ import annotations

import json
import math
import random
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import Settings
from .db import Database
from .errors import ModelUnavailable, NotFound, ValidationFailed
from .feedback import UserProfile
from .metrics import METRICS
from .util import MS_PER_DAY, clamp01, decay, now_ms, sha256_hex, sigmoid

FEATURE_NAMES: tuple[str, ...] = (
    "recall_score",
    "from_i2i",
    "from_profile",
    "from_trending",
    "from_explore",
    "item_ctr",
    "item_impr",
    "freshness",
    "cat_affinity",
    "tag_affinity",
    "user_activity",
)
FEATURE_SPEC_HASH = sha256_hex(",".join(FEATURE_NAMES))
PRIOR_CTR = 0.05
PRIOR_WEIGHT = 20.0
FRESHNESS_HALF_LIFE_MS = 14 * MS_PER_DAY


@dataclass
class FeatureContext:
    category: str
    tags: tuple[str, ...]
    created_at: int
    recall_score: float
    sources: tuple[str, ...]
    impressions: int
    clicks: int
    user_clicks: int
    profile: UserProfile
    moment: int
    prior_ctr: float = PRIOR_CTR


def extract_features(ctx: FeatureContext) -> dict[str, float]:
    """唯一特征入口：所有取值都归一化到 [0,1]，因此无需在线标准化。"""
    sources = set(ctx.sources)
    smoothed_ctr = (ctx.clicks + ctx.prior_ctr * PRIOR_WEIGHT) / (ctx.impressions + PRIOR_WEIGHT)
    return {
        "recall_score": clamp01(ctx.recall_score),
        "from_i2i": 1.0 if "i2i" in sources else 0.0,
        "from_profile": 1.0 if "profile" in sources else 0.0,
        "from_trending": 1.0 if "trending" in sources else 0.0,
        "from_explore": 1.0 if "explore" in sources else 0.0,
        "item_ctr": clamp01(smoothed_ctr),
        "item_impr": clamp01(math.log1p(max(0, ctx.impressions)) / math.log1p(5000)),
        "freshness": clamp01(decay(ctx.moment - ctx.created_at, FRESHNESS_HALF_LIFE_MS)),
        "cat_affinity": clamp01(ctx.profile.category_share(ctx.category)),
        "tag_affinity": clamp01(ctx.profile.tag_affinity(ctx.tags)),
        "user_activity": clamp01(math.log1p(max(0, ctx.user_clicks)) / math.log1p(50)),
    }


@dataclass
class LinearRanker:
    weights: dict[str, float]
    bias: float = -2.0
    version: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)

    def score(self, features: dict[str, float]) -> float:
        total = self.bias
        for name in FEATURE_NAMES:
            total += self.weights.get(name, 0.0) * features.get(name, 0.0)
        return sigmoid(total)

    def to_dict(self) -> dict[str, Any]:
        return {"weights": self.weights, "bias": self.bias, "version": self.version}


def heuristic_score(features: dict[str, float]) -> float:
    """模型不可用时的启发式打分（无状态、无权重，不会比随机更差）。"""
    return clamp01(
        0.45 * features["item_ctr"]
        + 0.20 * features["recall_score"]
        + 0.15 * features["freshness"]
        + 0.10 * features["tag_affinity"]
        + 0.10 * features["cat_affinity"]
    )


class ModelStore:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._cached_version = -1
        self._cached: LinearRanker | None = None
        self._lock = threading.Lock()

    def active(self) -> LinearRanker | None:
        with self._lock:
            cached = self._cached
            cached_version = self._cached_version
        row = self.db.query_one("SELECT * FROM model_versions WHERE status='active'")
        if row is None:
            return None
        if int(row["version"]) == cached_version:
            return cached
        if row["spec_hash"] != FEATURE_SPEC_HASH:
            METRICS.degraded.inc(stage="rank", reason="spec_mismatch")
            return None
        payload = json.loads(row["weights"])
        ranker = LinearRanker(
            weights={k: float(v) for k, v in payload["weights"].items()},
            bias=float(payload.get("bias", -2.0)),
            version=int(row["version"]),
            metrics=json.loads(row["metrics"] or "{}"),
        )
        with self._lock:
            self._cached = ranker
            self._cached_version = ranker.version
        METRICS.model_version.set(float(ranker.version))
        METRICS.model_auc.set(float(ranker.metrics.get("auc", 0.0)))
        return ranker

    def register(self, weights: dict[str, float], bias: float, metrics: dict[str, Any],
                 train_rows: int) -> dict[str, Any]:
        missing = [name for name in FEATURE_NAMES if name not in weights]
        if missing:
            raise ValidationFailed("权重缺少特征", detail={"missing": missing})
        with self.db.write() as conn:
            cursor = conn.execute(
                """INSERT INTO model_versions(spec_hash, weights, metrics, train_rows, status, created_at)
                   VALUES (?,?,?,?, 'candidate', ?)""",
                (FEATURE_SPEC_HASH, json.dumps({"weights": weights, "bias": bias}, sort_keys=True),
                 json.dumps(metrics, sort_keys=True), train_rows, now_ms()),
            )
            version = int(cursor.lastrowid)
        return self.versions()[-1] if version else {}

    def activate(self, version: int, *, audit=None, actor: str = "system") -> dict[str, Any]:
        with self.db.write() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE version=?", (version,)).fetchone()
            if row is None:
                raise NotFound("模型版本不存在", detail={"version": version})
            if row["spec_hash"] != FEATURE_SPEC_HASH:
                raise ValidationFailed("该模型的特征定义与当前代码不兼容，拒绝激活",
                                       detail={"model_spec": row["spec_hash"], "current": FEATURE_SPEC_HASH})
            conn.execute("UPDATE model_versions SET status='inactive' WHERE status='active'")
            conn.execute("UPDATE model_versions SET status='active', activated_at=? WHERE version=?",
                         (now_ms(), version))
            if audit is not None:
                audit.append(conn, actor, "model.activate", str(version), {"spec_hash": row["spec_hash"]})
        with self._lock:
            self._cached_version = -1
            self._cached = None
        return self.get(version)

    def get(self, version: int) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM model_versions WHERE version=?", (version,))
        if row is None:
            raise NotFound("模型版本不存在", detail={"version": version})
        return self._row(row)

    def versions(self) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM model_versions ORDER BY version DESC")
        return [self._row(row) for row in rows]

    @staticmethod
    def _row(row) -> dict[str, Any]:
        payload = json.loads(row["weights"])
        return {
            "version": int(row["version"]),
            "status": row["status"],
            "spec_hash": row["spec_hash"],
            "bias": float(payload.get("bias", 0.0)),
            "weights": payload["weights"],
            "metrics": json.loads(row["metrics"] or "{}"),
            "train_rows": int(row["train_rows"]),
            "created_at": int(row["created_at"]),
            "activated_at": int(row["activated_at"]) if row["activated_at"] else None,
        }

    def require_active(self) -> LinearRanker:
        ranker = self.active()
        if ranker is None:
            raise ModelUnavailable("当前没有可用的在线排序模型")
        return ranker


# --------------------------------------------------------------------- 训练
@dataclass
class TrainingResult:
    weights: dict[str, float]
    bias: float
    metrics: dict[str, Any]
    rows: int


def _auc(pairs: list[tuple[float, int]]) -> float:
    positives = [(score, label) for score, label in pairs if label == 1]
    negatives = [(score, label) for score, label in pairs if label == 0]
    if not positives or not negatives:
        return 0.5
    ranked = sorted(pairs, key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    total = len(ranked)
    while index < total:
        end = index
        while end + 1 < total and ranked[end + 1][0] == ranked[index][0]:
            end += 1
        average_rank = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            if ranked[position][1] == 1:
                rank_sum += average_rank
        index = end + 1
    count_pos = len(positives)
    count_neg = len(negatives)
    return (rank_sum - count_pos * (count_pos + 1) / 2.0) / (count_pos * count_neg)


def _logloss(pairs: list[tuple[float, int]]) -> float:
    if not pairs:
        return 0.0
    total = 0.0
    for score, label in pairs:
        p = min(max(score, 1e-6), 1 - 1e-6)
        total += -(label * math.log(p) + (1 - label) * math.log(1 - p))
    return total / len(pairs)


def build_training_set(db: Database, settings: Settings, items: dict[str, Any], *,
                       now: int | None = None, max_samples: int = 20_000,
                       holdout_ratio: float = 0.2) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按时间顺序回放事件，构造 (features, label, ts) 样本。"""
    moment = now if now is not None else now_ms()
    since = moment - min(settings.profile_window_ms, 60 * MS_PER_DAY)
    rows = db.query(
        """SELECT impression_id, type, user_id, item_id, ts, meta FROM events
           WHERE ts>=? AND type IN ('impression','click','detail') ORDER BY ts, id""",
        (since,),
    )
    click_labels: dict[str, int] = {}
    for row in rows:
        if row["type"] == "click":
            click_labels[row["impression_id"]] = 1

    item_impr: dict[str, int] = {}
    item_clicks: dict[str, int] = {}
    user_clicks: dict[str, int] = {}
    user_cats: dict[str, dict[str, float]] = {}
    user_tags: dict[str, dict[str, float]] = {}

    samples: list[dict[str, Any]] = []
    defaulted = 0
    skipped = 0
    for row in rows:
        event_type = row["type"]
        item_id = row["item_id"]
        user_id = row["user_id"]
        view = items.get(item_id)
        if event_type == "impression":
            if view is None:
                skipped += 1
                continue
            if len(samples) >= max_samples:
                continue
            try:
                meta = json.loads(row["meta"] or "{}")
            except ValueError:
                meta = {}
            recall_score = meta.get("recall_score")
            if recall_score is None:
                defaulted += 1
                recall_score = 0.5
            sources = tuple(meta.get("sources") or ())
            profile = UserProfile(
                user_id=user_id,
                categories=dict(user_cats.get(user_id, {})),
                tags=dict(user_tags.get(user_id, {})),
            )
            ctx = FeatureContext(
                category=view.category,
                tags=view.tags,
                created_at=view.created_at,
                recall_score=float(recall_score),
                sources=sources,
                impressions=item_impr.get(item_id, 0),
                clicks=item_clicks.get(item_id, 0),
                user_clicks=user_clicks.get(user_id, 0),
                profile=profile,
                moment=int(row["ts"]),
            )
            samples.append({
                "features": extract_features(ctx),
                "label": click_labels.get(row["impression_id"], 0),
                "ts": int(row["ts"]),
                "user_id": user_id,
                "item_id": item_id,
            })
            item_impr[item_id] = item_impr.get(item_id, 0) + 1
        else:
            weight = 3.0 if event_type == "click" else 1.5
            item_clicks[item_id] = item_clicks.get(item_id, 0) + (1 if event_type == "click" else 0)
            user_clicks[user_id] = user_clicks.get(user_id, 0) + 1
            if view is not None:
                cats = user_cats.setdefault(user_id, {})
                cats[view.category] = cats.get(view.category, 0.0) + weight
                tags = user_tags.setdefault(user_id, {})
                for tag in view.tags:
                    tags[tag] = tags.get(tag, 0.0) + weight

    samples.sort(key=lambda s: s["ts"])
    split = int(len(samples) * (1 - holdout_ratio))
    diagnostics = {
        "samples": len(samples),
        "positives": sum(1 for s in samples if s["label"] == 1),
        "holdout": len(samples) - split,
        "skipped_missing_item": skipped,
        "defaulted_recall_score": defaulted,
        "labels_from_clicks": len(click_labels),
    }
    return samples, diagnostics


def train_linear(samples: list[dict[str, Any]], *, epochs: int = 12, lr: float = 0.25,
                 l2: float = 1e-3, seed: int = 7, holdout_ratio: float = 0.2) -> TrainingResult:
    if len(samples) < 20:
        raise ValidationFailed("样本不足，无法训练（至少需要 20 条曝光样本）",
                               detail={"samples": len(samples)})
    ordered = sorted(samples, key=lambda s: s["ts"])
    split = int(len(ordered) * (1 - holdout_ratio))
    train_rows = ordered[:split]
    holdout = ordered[split:]
    if not train_rows:
        raise ValidationFailed("训练集为空")

    weights = {name: 0.0 for name in FEATURE_NAMES}
    bias = -2.0
    rng = random.Random(seed)
    best: tuple[float, dict[str, float], float] | None = None
    for epoch in range(epochs):
        rng.shuffle(train_rows)
        for sample in train_rows:
            features = sample["features"]
            linear = bias + sum(weights[name] * features.get(name, 0.0) for name in FEATURE_NAMES)
            pred = sigmoid(linear)
            error = sample["label"] - pred
            for name in FEATURE_NAMES:
                weights[name] += lr * (error * features.get(name, 0.0) - l2 * weights[name])
            bias += lr * error
        if holdout:
            scored = [(sigmoid(bias + sum(weights[n] * s["features"].get(n, 0.0) for n in FEATURE_NAMES)), s["label"])
                      for s in holdout]
            loss = _logloss(scored)
            if best is None or loss < best[0]:
                best = (loss, dict(weights), bias)
    if best is not None:
        loss, best_weights, best_bias = best
        weights, bias = best_weights, best_bias
    else:
        loss = 0.0

    holdout_scored = [
        (sigmoid(bias + sum(weights[n] * s["features"].get(n, 0.0) for n in FEATURE_NAMES)), s["label"])
        for s in holdout
    ] or [
        (sigmoid(bias + sum(weights[n] * s["features"].get(n, 0.0) for n in FEATURE_NAMES)), s["label"])
        for s in train_rows
    ]
    metrics = {
        "auc": round(_auc(holdout_scored), 4),
        "logloss": round(_logloss(holdout_scored), 4),
        "train_rows": len(train_rows),
        "holdout_rows": len(holdout),
        "epochs": epochs,
        "lr": lr,
        "l2": l2,
        "positives": sum(1 for s in ordered if s["label"] == 1),
        "holdout_auc": round(_auc(holdout_scored), 4),
    }
    return TrainingResult(
        weights={k: round(v, 6) for k, v in weights.items()},
        bias=round(bias, 6),
        metrics=metrics,
        rows=len(ordered),
    )


def train_and_register(db: Database, settings: Settings, store: ModelStore, items: dict[str, Any], *,
                       now: int | None = None, activate: bool = True,
                       audit=None) -> dict[str, Any]:
    samples, diagnostics = build_training_set(db, settings, items, now=now)
    result = train_linear(samples)
    metrics = dict(result.metrics)
    metrics["diagnostics"] = diagnostics
    metrics["spec_hash"] = FEATURE_SPEC_HASH
    record = store.register(result.weights, result.bias, metrics, result.rows)
    if activate:
        record = store.activate(record["version"], audit=audit, actor="trainer")
    return record


def iter_feature_names() -> Iterable[str]:
    return FEATURE_NAMES
