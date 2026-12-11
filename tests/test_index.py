from __future__ import annotations

import pytest

from cascade.index import IndexBuilder, IndexStore
from cascade.util import MS_PER_DAY, now_ms
from helpers import log_events, make_item, publish


def test_tag_postings_use_idf(services):
    publish(services, [
        make_item(1, tags=("常见",)),
        make_item(2, tags=("常见",)),
        make_item(3, tags=("常见",)),
        make_item(4, tags=("稀有",)),
    ])
    snapshot = services.index.rebuild()
    rare = snapshot.tag_postings["稀有"][0][1]
    common = snapshot.tag_postings["常见"][0][1]
    assert rare > common


def test_cat_postings_group_items(services):
    publish(services, [make_item(1, category="数码"), make_item(2, category="图书")])
    snapshot = services.index.rebuild()
    assert snapshot.cat_postings["数码"] == ("i0001",)
    assert snapshot.cat_postings["图书"] == ("i0002",)


def test_hidden_items_are_not_indexed(services):
    publish(services, [make_item(1), make_item(2, status="hidden")])
    snapshot = services.index.rebuild()
    assert "i0001" in snapshot.items
    assert "i0002" not in snapshot.items


def test_i2i_learns_cooccurrence(services):
    publish(services, [make_item(i) for i in range(6)])
    services.index.rebuild()
    # 两个用户都在 0 之后点了 1，0 与 1 应互为邻居
    log_events(services, "u1", ["i0000", "i0001", "i0002"], click=["i0000", "i0001"])
    log_events(services, "u2", ["i0000", "i0001", "i0003"], click=["i0000", "i0001"])
    snapshot = services.index.rebuild()
    neighbors = dict(snapshot.neighbors("i0000", k=5))
    assert "i0001" in neighbors
    assert neighbors["i0001"] > neighbors.get("i0002", 0.0)


def test_i2i_is_symmetric_in_shape(services):
    publish(services, [make_item(i) for i in range(4)])
    services.index.rebuild()
    log_events(services, "u1", ["i0000", "i0001"], click=["i0000", "i0001"])
    snapshot = services.index.rebuild()
    assert "i0000" in snapshot.i2i.get("i0001", {})
    assert "i0001" in snapshot.i2i.get("i0000", {})


def test_i2i_scores_are_normalized(services):
    publish(services, [make_item(i) for i in range(5)])
    services.index.rebuild()
    for user in range(4):
        log_events(services, f"u{user}", ["i0000", "i0001", "i0002"], click=["i0000", "i0001", "i0002"])
    snapshot = services.index.rebuild()
    for edges in snapshot.i2i.values():
        for score in edges.values():
            assert 0 < score <= 1.0


def test_trending_ranks_recent_clicks_higher(services):
    publish(services, [make_item(1), make_item(2)])
    moment = now_ms()
    log_events(services, "u1", ["i0001"], click=["i0001"], ts=moment - 2 * MS_PER_DAY)
    log_events(services, "u2", ["i0002"], click=["i0002"], ts=moment - 60_000)
    snapshot = services.index.rebuild(now=moment)
    ranked = [item_id for item_id, _ in snapshot.trending]
    assert ranked.index("i0002") < ranked.index("i0001")
    assert snapshot.trending[0][1] == pytest.approx(1.0)


def test_new_items_within_window(services):
    publish(services, [make_item(1, age_days=1), make_item(2, age_days=40)])
    snapshot = services.index.rebuild()
    assert "i0001" in snapshot.new_items
    assert "i0002" not in snapshot.new_items


def test_rebuild_bumps_version_and_swaps_atomically(services):
    publish(services, [make_item(1)])
    first = services.index.rebuild()
    publish(services, [make_item(2)])
    second = services.index.rebuild()
    assert second.version == first.version + 1
    assert "i0001" in first.items and "i0002" not in first.items  # 旧快照不可变
    assert "i0002" in second.items
    assert services.index.snapshot().version == second.version


def test_snapshot_lazily_built_once(services):
    publish(services, [make_item(1)])
    first = services.index.snapshot()
    second = services.index.snapshot()
    assert first is second


def test_status_reports_counts(services):
    publish(services, [make_item(i) for i in range(3)])
    services.index.rebuild()
    status = services.index.status()
    assert status["loaded"] is True
    assert status["items"] == 3
    assert status["version"] >= 1


def test_similar_returns_neighbors(services):
    publish(services, [make_item(i) for i in range(3)])
    services.index.rebuild()
    log_events(services, "u1", ["i0000", "i0001"], click=["i0000", "i0001"])
    services.index.rebuild()
    neighbors = services.index.similar("i0000", k=2)
    assert neighbors[0]["item_id"] == "i0001"
    assert neighbors[0]["category"] == "数码"


def test_neighbors_of_unknown_item_is_empty(services):
    publish(services, [make_item(1)])
    services.index.rebuild()
    assert services.index.similar("nope") == []


def test_builder_respects_history_cap(settings, services):
    publish(services, [make_item(i) for i in range(12)])
    services.index.rebuild()
    for index in range(12):
        log_events(services, "u1", [f"i{index:04d}"], click=[f"i{index:04d}"])
    settings.index_max_user_history = 3
    snapshot = IndexBuilder(services.db, settings).build(version=99)
    assert snapshot.stats["interaction_rows"] <= 3


def test_empty_catalog_snapshot(services):
    snapshot = IndexStore(services.db, services.settings).rebuild()
    assert snapshot.items == {}
    assert snapshot.trending == ()
