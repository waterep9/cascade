"""静态索引：不可变快照 + 后台构建 + 原子换血。

为什么快照而不是原地维护：推荐请求一次要读「好几路」倒排，如果索引在请求
中途被改写，同一响应里会出现互相矛盾的候选（比如 item 已被下架却仍被召回）。
快照让一次请求看到的是一个一致的版本，旧快照在引用计数归零后自然被 GC。

三个子索引：
* ``tag_postings`` —— 标签 → 物品（profile / 内容召回用，权重按 idf 衰减）；
* ``cat_postings`` —— 类目 → 物品（画像兜底与冷启动用）；
* ``i2i`` —— 物品共现（协同召回用，时间衰减 + 位置惩罚后做余弦归一化）。
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import Settings
from .db import Database
from .util import decay, now_ms

FRESH_WINDOW_MS = 7 * 86_400_000
CLICK_TYPE = "click"


@dataclass(frozen=True)
class ItemView:
    id: str
    title: str
    category: str
    tags: tuple[str, ...]
    created_at: int
    price_cents: int


@dataclass(frozen=True)
class IndexSnapshot:
    version: int
    built_at: int
    items: dict[str, ItemView] = field(default_factory=dict)
    tag_postings: dict[str, tuple[tuple[str, float], ...]] = field(default_factory=dict)
    cat_postings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    i2i: dict[str, dict[str, float]] = field(default_factory=dict)
    trending: tuple[tuple[str, float], ...] = ()
    new_items: tuple[str, ...] = ()
    stats: dict[str, Any] = field(default_factory=dict)

    def category_of(self, item_id: str) -> str:
        view = self.items.get(item_id)
        return view.category if view else ""

    def tags_of(self, item_id: str) -> tuple[str, ...]:
        view = self.items.get(item_id)
        return view.tags if view else ()

    def neighbors(self, item_id: str, k: int = 10) -> list[tuple[str, float]]:
        edges = self.i2i.get(item_id) or {}
        if not edges:
            return []
        ranked = sorted(edges.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]

    def describe(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "built_at": self.built_at,
            "items": len(self.items),
            "tags": len(self.tag_postings),
            "categories": len(self.cat_postings),
            "i2i_edges": int(sum(len(v) for v in self.i2i.values())),
            "trending": len(self.trending),
            "new_items": len(self.new_items),
            "build": self.stats,
        }


class IndexBuilder:
    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def build(self, version: int, now: int | None = None) -> IndexSnapshot:
        moment = now if now is not None else now_ms()
        items = self._load_items()
        tag_postings = self._build_tag_postings(items)
        cat_postings = self._build_cat_postings(items)
        interactions = self._load_interactions(moment)
        i2i = self._build_i2i(interactions, moment)
        trending = self._build_trending(moment)
        new_items = tuple(
            sorted(
                (item for item in items.values() if moment - item.created_at <= FRESH_WINDOW_MS),
                key=lambda it: (-it.created_at, it.id),
            )[:2000]
        )
        # 只保留仍有邻居的物品，避免空字典占内存
        snapshot = IndexSnapshot(
            version=version,
            built_at=moment,
            items=items,
            tag_postings=tag_postings,
            cat_postings=cat_postings,
            i2i={k: v for k, v in i2i.items() if v},
            trending=trending,
            new_items=tuple(item.id for item in new_items),
            stats={
                "users_scanned": len(interactions),
                "interaction_rows": sum(len(seq) for seq in interactions.values()),
            },
        )
        return snapshot

    # ------------------------------------------------------------------ 组装
    def _load_items(self) -> dict[str, ItemView]:
        rows = self.db.query(
            "SELECT id, title, category, tags, created_at, price_cents FROM items WHERE status='active'"
        )
        out: dict[str, ItemView] = {}
        for row in rows:
            out[row["id"]] = ItemView(
                id=row["id"],
                title=row["title"],
                category=row["category"],
                tags=tuple(json.loads(row["tags"])),
                created_at=int(row["created_at"]),
                price_cents=int(row["price_cents"]),
            )
        return out

    def _build_tag_postings(self, items: dict[str, ItemView]) -> dict[str, tuple[tuple[str, float], ...]]:
        raw: dict[str, list[str]] = {}
        for view in items.values():
            for tag in view.tags:
                raw.setdefault(tag, []).append(view.id)
        postings: dict[str, tuple[tuple[str, float], ...]] = {}
        for tag, ids in raw.items():
            weight = 1.0 / (1.0 + math.log(1.0 + len(ids)))
            postings[tag] = tuple((item_id, round(weight, 6)) for item_id in sorted(ids))
        return postings

    def _build_cat_postings(self, items: dict[str, ItemView]) -> dict[str, tuple[str, ...]]:
        raw: dict[str, list[str]] = {}
        for view in items.values():
            raw.setdefault(view.category, []).append(view.id)
        return {cat: tuple(sorted(ids)) for cat, ids in raw.items()}

    def _load_interactions(self, moment: int) -> dict[str, list[tuple[str, int]]]:
        """按用户聚合近期点击序列；带窗口与条数上限，保证构建时间可预测。"""
        since = moment - self.settings.index_interactions_window_ms
        rows = self.db.query(
            "SELECT user_id, item_id, ts FROM events WHERE type=? AND ts>=? ORDER BY user_id, ts",
            (CLICK_TYPE, since),
        )
        out: dict[str, list[tuple[str, int]]] = {}
        for row in rows:
            seq = out.setdefault(row["user_id"], [])
            if len(seq) < self.settings.index_max_user_history:
                seq.append((row["item_id"], int(row["ts"])))
        return out

    def _build_i2i(self, interactions: dict[str, list[tuple[str, int]]], moment: int,
                   max_gap: int = 10, per_item: int = 60) -> dict[str, dict[str, float]]:
        """同用户点击序列内的共现作为协同信号。

        权重 = 时间衰减 × 位置惩罚（相距越远越弱）。最后按两端度数做余弦归一化，
        否则「什么都会被点」的热门物品会连到所有物品上。
        """
        half_life = self.settings.i2i_half_life_ms
        weights: dict[str, dict[str, float]] = {}
        degree: dict[str, float] = {}
        for seq in interactions.values():
            if len(seq) < 2:
                continue
            for i, (left, left_ts) in enumerate(seq):
                for j in range(i + 1, min(i + 1 + max_gap, len(seq))):
                    right, right_ts = seq[j]
                    if right == left:
                        continue
                    gap = abs(right_ts - left_ts)
                    if gap > 7 * 86_400_000:
                        continue
                    weight = decay(gap, half_life) / (j - i)
                    if weight <= 0.0:
                        continue
                    for a, b in ((left, right), (right, left)):
                        bucket = weights.setdefault(a, {})
                        bucket[b] = bucket.get(b, 0.0) + weight
                        degree[a] = degree.get(a, 0.0) + weight
        out: dict[str, dict[str, float]] = {}
        for item_id, edges in weights.items():
            own = math.sqrt(max(degree.get(item_id, 0.0), 1e-9))
            scored: dict[str, float] = {}
            for other, weight in edges.items():
                denom = own * math.sqrt(max(degree.get(other, 0.0), 1e-9))
                if denom <= 0:
                    continue
                scored[other] = round(weight / denom, 6)
            if not scored:
                continue
            top = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:per_item]
            out[item_id] = dict(top)
        return out

    def _build_trending(self, moment: int, limit: int = 2000) -> tuple[tuple[str, float], ...]:
        since = moment - 7 * 86_400_000
        rows = self.db.query(
            "SELECT item_id, type, ts FROM events WHERE ts>=? AND type IN ('impression','click','detail')",
            (since,),
        )
        weight_by_type = {"impression": 0.2, "detail": 1.0, "click": 2.5}
        scores: dict[str, float] = {}
        for row in rows:
            w = weight_by_type.get(row["type"], 0.0) * decay(moment - int(row["ts"]), self.settings.trending_half_life_ms)
            if w <= 0:
                continue
            scores[row["item_id"]] = scores.get(row["item_id"], 0.0) + w
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        top = ranked[0][1] if ranked else 1.0
        return tuple((item_id, round(score / top, 6)) for item_id, score in ranked)


class IndexStore:
    """持有当前快照；重建时整份替换，读侧无锁。"""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.builder = IndexBuilder(db, settings)
        self._snapshot: IndexSnapshot | None = None
        self._lock = threading.Lock()
        self._version = 0

    def snapshot(self) -> IndexSnapshot:
        current = self._snapshot
        if current is not None:
            return current
        with self._lock:
            if self._snapshot is None:
                self._version += 1
                self._snapshot = self.builder.build(self._version)
            return self._snapshot

    def rebuild(self, now: int | None = None) -> IndexSnapshot:
        with self._lock:
            self._version += 1
            snapshot = self.builder.build(self._version, now=now)
            self._snapshot = snapshot
        from .metrics import METRICS

        METRICS.index_version.set(float(snapshot.version))
        METRICS.index_items.set(float(len(snapshot.items)))
        return snapshot

    def status(self) -> dict[str, Any]:
        current = self._snapshot
        if current is None:
            return {"loaded": False, "version": 0}
        return {"loaded": True, **current.describe(), "age_ms": now_ms() - current.built_at}

    def similar(self, item_id: str, k: int = 10) -> list[dict[str, Any]]:
        snapshot = self.snapshot()
        return [
            {
                "item_id": neighbor,
                "score": score,
                "title": snapshot.items[neighbor].title if neighbor in snapshot.items else "",
                "category": snapshot.items[neighbor].category if neighbor in snapshot.items else "",
            }
            for neighbor, score in snapshot.neighbors(item_id, k)
        ]


def item_views(items: Iterable[ItemView]) -> dict[str, ItemView]:
    return {view.id: view for view in items}
