"""测试辅助：构造物品、事件与查询。"""

from __future__ import annotations

from typing import Any, Iterable

from cascade.api import Services
from cascade.util import MS_PER_DAY, now_ms

DEFAULT_CATEGORIES = ("数码", "家居", "服饰", "图书", "运动", "美妆")


def make_item(index: int, *, category: str = "数码", tags: Iterable[str] = ("无线",),
              age_days: int = 10, status: str = "active", title: str | None = None) -> dict[str, Any]:
    moment = now_ms()
    return {
        "item_id": f"i{index:04d}",
        "title": title or f"{category}物品 {index:03d}",
        "category": category,
        "tags": list(tags),
        "price_cents": 1000 + index,
        "status": status,
        "created_at": moment - age_days * MS_PER_DAY,
    }


def publish(services: Services, items: Iterable[dict[str, Any]]) -> None:
    services.catalog.bulk_upsert(items)


def build_catalog(services: Services, count: int = 12, *, age_days: int = 10) -> list[dict[str, Any]]:
    items = [
        make_item(index, category=DEFAULT_CATEGORIES[index % len(DEFAULT_CATEGORIES)],
                  tags=(f"tag{index % 4}", f"tag{index % 3}"), age_days=age_days)
        for index in range(count)
    ]
    publish(services, items)
    return items


def log_events(services: Services, user_id: str, item_ids: Iterable[str], *,
               ts: int | None = None, click: Iterable[str] = (), surface: str = "home",
               variant: str = "", meta: dict[str, Any] | None = None) -> dict[str, Any]:
    moment = ts if ts is not None else now_ms()
    events: list[dict[str, Any]] = []
    clicked = set(click)
    for position, item_id in enumerate(item_ids, start=1):
        impression_id = f"imp-{user_id}-{item_id}-{moment}"
        payload = {"recall_score": 0.5, "sources": ["trending"]}
        if meta:
            payload.update(meta)
        events.append({
            "impression_id": impression_id,
            "type": "impression",
            "user_id": user_id,
            "item_id": item_id,
            "ts": moment,
            "surface": surface,
            "position": position,
            "variant": variant,
            "meta": payload,
        })
        if item_id in clicked:
            events.append({
                "impression_id": impression_id,
                "type": "click",
                "user_id": user_id,
                "item_id": item_id,
                "ts": moment + 1000,
                "surface": surface,
                "position": position,
            })
    return services.feedback.ingest(events)


def train(services: Services, **kwargs: Any) -> dict[str, Any]:
    from cascade.model import train_and_register

    return train_and_register(services.db, services.settings, services.models,
                              services.index.snapshot().items, audit=services.audit, **kwargs)
