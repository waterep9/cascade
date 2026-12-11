"""排序层：把召回候选打成「点击概率」。

打分只有两条路径：模型（线性 LR）与启发式。选型理由：特征全部归一化到
[0,1]，线性模型无需标准化即可直接上线，权重可解释、可手改、可灰度，
在这个数据规模下比树模型更划算。模型缺失或特征定义不兼容时自动退回启发式，
并把降级原因透出到响应里，而不是静默给一个随机顺序。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .feedback import UserProfile
from .index import IndexSnapshot
from .model import (FEATURE_NAMES, FeatureContext, LinearRanker, ModelStore,
                    extract_features, heuristic_score)
from .recall import RecallHit
from .util import clamp01


@dataclass
class ScoredItem:
    item_id: str
    score: float
    recall_score: float
    sources: tuple[str, ...]
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "score": round(self.score, 6),
            "recall_score": round(self.recall_score, 6),
            "sources": list(self.sources),
            "features": {key: round(self.features.get(key, 0.0), 6) for key in FEATURE_NAMES},
        }


@dataclass
class RankResult:
    items: list[ScoredItem]
    mode: str
    degraded: str | None = None


class RankService:
    def __init__(self, models: ModelStore) -> None:
        self.models = models

    def rank(self, hits: list[RecallHit], *, snapshot: IndexSnapshot,
             stats: dict[str, tuple[int, int]], profile: UserProfile, user_clicks: int,
             moment: int, mode: str = "auto", top_k: int = 200) -> RankResult:
        ranker: LinearRanker | None = None
        degraded: str | None = None
        resolved = mode
        if mode in ("auto", "model"):
            ranker = self.models.active()
            if ranker is None:
                degraded = "model_unavailable"
                resolved = "heuristic"
            else:
                resolved = "model"
        else:
            resolved = "heuristic"

        scored: list[ScoredItem] = []
        for hit in hits:
            view = snapshot.items.get(hit.item_id)
            if view is None:
                continue
            impressions, clicks = stats.get(hit.item_id, (0, 0))
            ctx = FeatureContext(
                category=view.category,
                tags=view.tags,
                created_at=view.created_at,
                recall_score=clamp01(hit.score),
                sources=hit.sources,
                impressions=impressions,
                clicks=clicks,
                user_clicks=user_clicks,
                profile=profile,
                moment=moment,
            )
            features = extract_features(ctx)
            if ranker is not None:
                score = ranker.score(features)
            else:
                score = heuristic_score(features)
            scored.append(ScoredItem(
                item_id=hit.item_id,
                score=score,
                recall_score=clamp01(hit.score),
                sources=hit.sources,
                features=features,
            ))
        scored.sort(key=lambda item: (-item.score, -item.recall_score, item.item_id))
        return RankResult(items=scored[:top_k], mode=resolved, degraded=degraded)
