from __future__ import annotations

import pytest

from cascade.recall import RecallService
from cascade.util import now_ms
from helpers import log_events, make_item, publish


@pytest.fixture
def recall(services):
    return RecallService()


def _prepare(services, items):
    publish(services, items)
    services.index.rebuild()


def test_profile_channel_finds_same_tag_items(services, recall):
    _prepare(services, [
        make_item(1, category="数码", tags=("降噪",)),
        make_item(2, category="数码", tags=("降噪",)),
        make_item(3, category="图书", tags=("架构",)),
    ])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    snapshot = services.index.rebuild()
    profile = services.feedback.user_profile("u1")
    result = recall.recall(user_id="u1", snapshot=snapshot, profile=profile,
                           recent=services.feedback.recent_clicked("u1"),
                           stats=services.feedback.item_stats(),
                           weights={"profile": 1.0}, limit=50, moment=now_ms())
    assert "i0002" in result.hits
    assert "profile" in result.hits["i0002"].sources
    assert result.channel_counts["profile"] >= 2


def test_trending_channel_returns_hot_items(services, recall):
    _prepare(services, [make_item(1), make_item(2)])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u2", snapshot=snapshot,
                           profile=services.feedback.user_profile("u2"), recent=[],
                           stats=services.feedback.item_stats(), weights={"trending": 1.0},
                           limit=50, moment=now_ms())
    assert "i0001" in result.hits
    assert result.hits["i0001"].score == pytest.approx(1.0)


def test_channel_weight_scales_scores(services, recall):
    _prepare(services, [make_item(1)])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    snapshot = services.index.rebuild()
    profile = services.feedback.user_profile("u2")
    low = recall.recall(user_id="u2", snapshot=snapshot, profile=profile, recent=[],
                        stats=services.feedback.item_stats(), weights={"trending": 0.25},
                        limit=50, moment=now_ms())
    high = recall.recall(user_id="u2", snapshot=snapshot, profile=profile, recent=[],
                         stats=services.feedback.item_stats(), weights={"trending": 1.0},
                         limit=50, moment=now_ms())
    assert low.hits["i0001"].score == pytest.approx(high.hits["i0001"].score * 0.25)


def test_zero_weight_channel_yields_nothing(services, recall):
    _prepare(services, [make_item(1)])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u2", snapshot=snapshot,
                           profile=services.feedback.user_profile("u2"), recent=[],
                           stats=services.feedback.item_stats(), weights={"trending": 0.0},
                           limit=50, moment=now_ms())
    assert result.hits == {}


def test_exclude_filters_items(services, recall):
    _prepare(services, [make_item(1), make_item(2)])
    log_events(services, "u1", ["i0001", "i0002"], click=["i0001", "i0002"])
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u2", snapshot=snapshot,
                           profile=services.feedback.user_profile("u2"), recent=[],
                           stats=services.feedback.item_stats(), weights={"trending": 1.0},
                           limit=50, moment=now_ms(), exclude={"i0001"})
    assert "i0001" not in result.hits
    assert "i0002" in result.hits
    assert result.excluded >= 1


def test_i2i_channel_from_clicked_history(services, recall):
    _prepare(services, [make_item(i) for i in range(5)])
    log_events(services, "u1", ["i0000", "i0001"], click=["i0000", "i0001"])
    log_events(services, "u2", ["i0000", "i0001"], click=["i0000", "i0001"])
    log_events(services, "u3", ["i0000"], click=["i0000"])
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u3", snapshot=snapshot,
                           profile=services.feedback.user_profile("u3"),
                           recent=services.feedback.recent_clicked("u3"),
                           stats=services.feedback.item_stats(), weights={"i2i": 1.0},
                           limit=50, moment=now_ms())
    assert "i0001" in result.hits
    assert result.hits["i0001"].sources == ("i2i",)


def test_explore_channel_prefers_fresh_low_exposure(services, recall):
    _prepare(services, [make_item(1, age_days=1), make_item(2, age_days=40)])
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u1", snapshot=snapshot,
                           profile=services.feedback.user_profile("u1"), recent=[],
                           stats={}, weights={"explore": 1.0}, limit=50, moment=now_ms())
    assert "i0001" in result.hits
    assert "i0002" not in result.hits


def test_multi_channel_merges_sources(services, recall):
    _prepare(services, [make_item(1, tags=("降噪",)), make_item(2, tags=("降噪",))])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    log_events(services, "u2", ["i0001"], click=["i0001"])
    snapshot = services.index.rebuild()
    profile = services.feedback.user_profile("u1")
    result = recall.recall(user_id="u1", snapshot=snapshot, profile=profile,
                           recent=services.feedback.recent_clicked("u1"),
                           stats=services.feedback.item_stats(),
                           weights={"profile": 1.0, "trending": 1.0}, limit=50, moment=now_ms())
    multi = [hit for hit in result.hits.values() if len(hit.sources) > 1]
    assert multi, "同一物品被多路召回时 sources 应包含多条"
    assert result.hits[multi[0].item_id].score >= max(
        hit.score for hit in result.hits.values() if hit.item_id != multi[0].item_id
    ) - 1.0


def test_channel_limit_is_respected(services, recall):
    publish(services, [make_item(index, category="数码") for index in range(30)])
    for index in range(30):
        log_events(services, f"visitor{index}", [f"i{index:04d}"], click=[f"i{index:04d}"])
    snapshot = services.index.rebuild()
    assert len(snapshot.trending) == 30
    result = recall.recall(user_id="u2", snapshot=snapshot,
                           profile=services.feedback.user_profile("u2"), recent=[],
                           stats=services.feedback.item_stats(), weights={"trending": 1.0},
                           limit=5, moment=now_ms())
    assert result.channel_counts["trending"] == 5


def test_empty_index_returns_empty(services, recall):
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u1", snapshot=snapshot,
                           profile=services.feedback.user_profile("u1"), recent=[],
                           stats={}, weights={"trending": 1.0}, limit=10, moment=now_ms())
    assert result.hits == {}


def test_ranked_orders_by_score(services, recall):
    _prepare(services, [make_item(1), make_item(2)])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    log_events(services, "u2", ["i0002"], ts=now_ms() - 86_400_000 * 2)
    snapshot = services.index.rebuild()
    result = recall.recall(user_id="u3", snapshot=snapshot,
                           profile=services.feedback.user_profile("u3"), recent=[],
                           stats=services.feedback.item_stats(), weights={"trending": 1.0},
                           limit=10, moment=now_ms())
    ranked = result.ranked(2)
    assert ranked[0].item_id == "i0001"
    assert ranked[0].score >= ranked[-1].score
