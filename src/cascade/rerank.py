"""重排层：多样性、相似去重、业务规则与探索配额。

排序层只看单点收益（pCTR），直接取 topN 会得到「同一类目刷屏」。重排用
带惩罚的贪心：每次选 adjusted 最大的候选，选完后同 category 的候选再乘
``(1 - lambda)``，形成类目打散；同时用 i2i 相似度做「近重复」抑制。

业务规则（boost / block）走配置而不是硬编码，并且 block 优先于 boost ——
风控下架的要求永远压过运营加权。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .index import IndexSnapshot
from .rank import ScoredItem
from .util import clamp01


@dataclass
class RerankOptions:
    diversity_lambda: float = 0.35
    explore_ratio: float = 0.1
    similar_block: float = 0.8
    business: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RerankOptions":
        business = config.get("business") or {}
        if not isinstance(business, dict):
            business = {}
        return cls(
            diversity_lambda=clamp01(float(config.get("diversity_lambda", 0.35))),
            explore_ratio=max(0.0, min(0.5, float(config.get("explore_ratio", 0.1)))),
            similar_block=max(0.0, min(1.0, float(config.get("similar_block", 0.8)))),
            business=business,
        )


@dataclass
class RerankedItem:
    item_id: str
    category: str
    score: float
    adjusted_score: float
    sources: tuple[str, ...]
    features: dict[str, float]
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "category": self.category,
            "score": round(self.score, 6),
            "adjusted_score": round(self.adjusted_score, 6),
            "sources": list(self.sources),
            "flags": list(self.flags),
        }


@dataclass
class RerankResult:
    items: list[RerankedItem]
    blocked: int
    boosted: int
    similar_suppressed: int
    explore_injected: int


def _match_rules(item_id: str, category: str, tags: Iterable[str], rules: dict[str, Any]) -> float:
    """规则键：item:<id> / category:<name> / tag:<name>。命中取最大系数。"""
    factor = 1.0
    for key, value in rules.items():
        if not isinstance(value, (int, float)):
            continue
        kind, _, target = key.partition(":")
        hit = (
            (kind == "item" and target == item_id)
            or (kind == "category" and target == category)
            or (kind == "tag" and target in set(tags))
            or (kind == "*" and True)
        )
        if hit:
            factor = max(factor, float(value))
    return factor


def _blocked(item_id: str, category: str, tags: Iterable[str], blocked: list[str]) -> bool:
    tag_set = set(tags)
    for entry in blocked:
        kind, _, target = entry.partition(":")
        if kind == "item" and target == item_id:
            return True
        if kind == "category" and target == category:
            return True
        if kind == "tag" and target in tag_set:
            return True
        if kind == "*" and not target:
            return True
    return False


class RerankService:
    def apply(self, scored: list[ScoredItem], *, n: int, snapshot: IndexSnapshot,
              options: RerankOptions, fresh_items: set[str]) -> RerankResult:
        boost_rules = options.business.get("boost") or {}
        block_rules = options.business.get("block") or []
        if not isinstance(boost_rules, dict):
            boost_rules = {}
        if not isinstance(block_rules, list):
            block_rules = []

        blocked = 0
        boosted = 0
        candidates: list[tuple[float, ScoredItem, str, float]] = []
        for item in scored:
            view = snapshot.items.get(item.item_id)
            if view is None:
                continue
            if _blocked(view.id, view.category, view.tags, block_rules):
                blocked += 1
                continue
            factor = _match_rules(view.id, view.category, view.tags, boost_rules)
            if factor != 1.0:
                boosted += 1
            candidates.append((item.score * factor, item, view.category, factor))

        selected: list[RerankedItem] = []
        category_load: dict[str, int] = {}
        penalized: set[str] = set()
        pool = sorted(candidates, key=lambda row: (-row[0], row[1].item_id))
        while pool and len(selected) < n:
            best_index = 0
            best_value = -1.0
            best_flags: list[str] = []
            for index, (base, item, category, factor) in enumerate(pool):
                flags: list[str] = []
                penalty = (1.0 - options.diversity_lambda) ** category_load.get(category, 0)
                value = base * penalty
                if penalty < 1.0:
                    flags.append("diversity")
                if factor != 1.0:
                    flags.append("boosted" if factor > 1.0 else "demoted")
                near_duplicate = False
                if options.similar_block < 1.0 and selected:
                    edges = snapshot.i2i.get(item.item_id) or {}
                    for chosen in selected[-8:]:
                        if edges.get(chosen.item_id, 0.0) >= options.similar_block:
                            near_duplicate = True
                            break
                if near_duplicate:
                    value *= 0.25
                    flags.append("near_duplicate")
                    penalized.add(item.item_id)
                if value > best_value:
                    best_value = value
                    best_index = index
                    best_flags = flags
            base, item, category, factor = pool.pop(best_index)
            selected.append(RerankedItem(
                item_id=item.item_id,
                category=category,
                score=item.score,
                adjusted_score=max(0.0, best_value),
                sources=item.sources,
                features=item.features,
                flags=tuple(best_flags),
            ))
            category_load[category] = category_load.get(category, 0) + 1

        explore_injected = self._enforce_exploration(
            selected, pool, n=n, options=options, fresh_items=fresh_items
        )
        return RerankResult(
            items=selected[:n],
            blocked=blocked,
            boosted=boosted,
            similar_suppressed=len(penalized),
            explore_injected=explore_injected,
        )

    @staticmethod
    def _enforce_exploration(selected: list[RerankedItem], pool: list[tuple[float, ScoredItem, str, float]],
                             *, n: int, options: RerankOptions, fresh_items: set[str]) -> int:
        """保证新物品的最低曝光配额，替换掉尾部最弱的成熟物品。"""
        quota = int(math.ceil(n * options.explore_ratio)) if options.explore_ratio > 0 else 0
        if quota <= 0 or not fresh_items:
            return 0
        current = sum(1 for item in selected if item.item_id in fresh_items)
        injected = 0
        for index in range(len(selected) - 1, -1, -1):
            if current >= quota:
                break
            if selected[index].item_id in fresh_items:
                continue
            replacement = next(
                (candidate for candidate in pool if candidate[1].item_id in fresh_items), None
            )
            if replacement is None:
                break
            pool.remove(replacement)
            base, item, category, factor = replacement
            selected[index] = RerankedItem(
                item_id=item.item_id,
                category=category,
                score=item.score,
                adjusted_score=base,
                sources=item.sources,
                features=item.features,
                flags=("explore_quota",),
            )
            current += 1
            injected += 1
        return injected
