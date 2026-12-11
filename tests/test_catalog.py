from __future__ import annotations

import pytest

from cascade.errors import Conflict, NotFound, ValidationFailed
from helpers import make_item, publish


def test_upsert_creates_then_updates(services):
    item, created = services.catalog.upsert_item(make_item(1))
    assert created is True
    assert item.tags == ("无线",)
    again, created_again = services.catalog.upsert_item({**make_item(1), "title": "改名"})
    assert created_again is False
    assert again.title == "改名"
    assert services.catalog.counts()["total"] == 1


def test_upsert_preserves_created_at(services):
    item, _ = services.catalog.upsert_item(make_item(1))
    updated, _ = services.catalog.upsert_item({**make_item(1), "title": "新标题"})
    assert updated.created_at == item.created_at


@pytest.mark.parametrize("payload,reason", [
    ({"item_id": "", "title": "t", "category": "数码"}, "item_id"),
    ({"item_id": "i1", "title": "", "category": "数码"}, "title"),
    ({"item_id": "i1", "title": "t", "category": ""}, "category"),
    ({"item_id": "i1", "title": "t", "category": "数码", "tags": "无线"}, "tags"),
    ({"item_id": "i1", "title": "t", "category": "数码", "price_cents": -1}, "price"),
    ({"item_id": "i1", "title": "t", "category": "数码", "status": "broken"}, "status"),
])
def test_upsert_validation(services, payload, reason):
    with pytest.raises(ValidationFailed) as exc:
        services.catalog.upsert_item(payload)
    assert reason in str(exc.value).lower() or reason in str(exc.value)


def test_tags_are_deduped_and_trimmed(services):
    item, _ = services.catalog.upsert_item({**make_item(1), "tags": [" 无线 ", "无线", "降噪", ""]})
    assert item.tags == ("无线", "降噪")


def test_tags_limit(services):
    with pytest.raises(ValidationFailed):
        services.catalog.upsert_item({**make_item(1), "tags": [f"t{i}" for i in range(21)]})


def test_status_transition_and_visibility(services):
    publish(services, [make_item(1), make_item(2)])
    services.catalog.set_status("i0001", "hidden")
    assert services.catalog.get("i0001").status == "hidden"
    listing = services.catalog.list(status="active")
    assert [item["item_id"] for item in listing["items"]] == ["i0002"]
    with pytest.raises(ValidationFailed):
        services.catalog.set_status("i0001", "purged")


def test_set_status_missing_item(services):
    with pytest.raises(NotFound):
        services.catalog.set_status("nope", "hidden")


def test_list_filters_and_paginates(services):
    publish(services, [make_item(i, category="数码" if i % 2 else "图书") for i in range(10)])
    page = services.catalog.list(category="图书", limit=3)
    assert page["total"] == 5
    assert len(page["items"]) == 3
    second = services.catalog.list(category="图书", limit=3, offset=3)
    assert {item["item_id"] for item in page["items"]} & {item["item_id"] for item in second["items"]} == set()


def test_categories_sorted_by_count(services):
    publish(services, [make_item(1, category="数码"), make_item(2, category="数码"), make_item(3, category="图书")])
    categories = services.catalog.categories()
    assert categories[0] == {"category": "数码", "items": 2}


def test_items_by_ids_batches(services):
    publish(services, [make_item(i) for i in range(5)])
    found = services.catalog.items_by_ids(["i0000", "i0002", "missing"])
    assert set(found) == {"i0000", "i0002"}


def test_ensure_user_is_idempotent(services):
    first = services.catalog.ensure_user("u1", segment="new")
    second = services.catalog.ensure_user("u1", segment="active")
    assert first["created"] is True
    assert second["created"] is False
    assert second["segment"] == "new"


def test_ensure_user_rejects_empty(services):
    with pytest.raises(ValidationFailed):
        services.catalog.ensure_user("")


def test_require_unique_id(services):
    publish(services, [make_item(1)])
    with pytest.raises(Conflict):
        services.catalog.require_unique_id("i0001")


def test_ensure_user_cache_keeps_original_segment(services):
    """存在性缓存命中时也要返回库里的 segment，不能回退成入参默认值。"""
    services.catalog.ensure_user("u-cache", segment="dormant")
    again = services.catalog.ensure_user("u-cache", segment="organic")
    assert again == {"user_id": "u-cache", "segment": "dormant", "created": False}
    rows = services.db.query("SELECT COUNT(*) AS n FROM users WHERE id='u-cache'")
    assert int(rows[0]["n"]) == 1
