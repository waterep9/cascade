from __future__ import annotations

from cascade.rank import ScoredItem
from cascade.rerank import RerankOptions, RerankService
from helpers import log_events, make_item, publish


def _scored(item_id: str, score: float, recall: float = 0.5) -> ScoredItem:
    return ScoredItem(item_id=item_id, score=score, recall_score=recall,
                      sources=("trending",), features={"recall_score": recall})


def _catalog(services):
    items = [
        make_item(0, category="数码"), make_item(1, category="数码"),
        make_item(2, category="数码"), make_item(3, category="数码"),
        make_item(4, category="数码"), make_item(5, category="家居"),
        make_item(6, category="图书"), make_item(7, category="美妆"),
    ]
    publish(services, items)
    return services.index.rebuild()


def test_diversity_spreads_categories(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(5)]
    scored += [_scored("i0005", 0.40), _scored("i0006", 0.30), _scored("i0007", 0.20)]
    result = RerankService().apply(sorted(scored, key=lambda s: -s.score), n=4, snapshot=snapshot,
                                   options=RerankOptions(diversity_lambda=0.6), fresh_items=set())
    categories = [item.category for item in result.items]
    assert len(set(categories)) >= 3
    assert any("diversity" in item.flags for item in result.items)


def test_zero_lambda_keeps_pure_score_order(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(5)]
    result = RerankService().apply(scored, n=3, snapshot=snapshot,
                                   options=RerankOptions(diversity_lambda=0.0), fresh_items=set())
    assert [item.item_id for item in result.items] == ["i0000", "i0001", "i0002"]


def test_block_rules_drop_categories(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(8)]
    result = RerankService().apply(
        scored, n=8, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0,
                              business={"block": ["category:数码"]}), fresh_items=set())
    assert result.blocked == 5
    assert all(item.category != "数码" for item in result.items)


def test_block_item_and_tag(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(8)]
    result = RerankService().apply(
        scored, n=8, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0,
                              business={"block": ["item:i0000", "tag:tag0"]}), fresh_items=set())
    assert "i0000" not in [item.item_id for item in result.items]
    assert result.blocked >= 1


def test_boost_lifts_item_to_top(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.5 - i * 0.01) for i in range(8)]
    result = RerankService().apply(
        scored, n=3, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0, business={"boost": {"item:i0007": 5.0}}),
        fresh_items=set())
    assert result.items[0].item_id == "i0007"
    assert "boosted" in result.items[0].flags
    assert result.boosted == 1


def test_block_beats_boost(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.5) for i in range(8)]
    result = RerankService().apply(
        scored, n=8, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0,
                              business={"boost": {"item:i0001": 9.0}, "block": ["item:i0001"]}),
        fresh_items=set())
    assert "i0001" not in [item.item_id for item in result.items]


def test_explore_quota_injects_fresh_items(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(5)]
    scored += [_scored("i0005", 0.01), _scored("i0006", 0.005)]
    result = RerankService().apply(
        scored, n=4, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0, explore_ratio=0.5),
        fresh_items={"i0005", "i0006"})
    assert result.explore_injected >= 1
    assert any("explore_quota" in item.flags for item in result.items)


def test_no_explore_when_ratio_zero(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(5)]
    result = RerankService().apply(
        scored, n=3, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0, explore_ratio=0.0),
        fresh_items={"i0004"})
    assert result.explore_injected == 0


def test_near_duplicate_is_suppressed(services):
    publish(services, [make_item(i) for i in range(6)])
    services.index.rebuild()
    for user in range(3):
        log_events(services, f"u{user}", ["i0000", "i0001"], click=["i0000", "i0001"])
    snapshot = services.index.rebuild()
    scored = [_scored("i0000", 0.9), _scored("i0001", 0.88), _scored("i0002", 0.5),
              _scored("i0003", 0.4), _scored("i0004", 0.3)]
    result = RerankService().apply(
        scored, n=2, snapshot=snapshot,
        options=RerankOptions(diversity_lambda=0.0, similar_block=0.1), fresh_items=set())
    assert [item.item_id for item in result.items] == ["i0000", "i0002"]
    assert result.similar_suppressed >= 1


def test_result_length_capped(services):
    snapshot = _catalog(services)
    scored = [_scored(f"i0{i:03d}", 0.9 - i * 0.05) for i in range(8)]
    result = RerankService().apply(scored, n=3, snapshot=snapshot,
                                   options=RerankOptions(), fresh_items=set())
    assert len(result.items) == 3
    assert [item.item_id for item in result.items][0] == "i0000"


def test_unknown_items_are_skipped(services):
    snapshot = _catalog(services)
    scored = [_scored("ghost", 0.99), _scored("i0000", 0.5)]
    result = RerankService().apply(scored, n=5, snapshot=snapshot,
                                   options=RerankOptions(), fresh_items=set())
    assert [item.item_id for item in result.items] == ["i0000"]


def test_options_from_config_are_clamped():
    options = RerankOptions.from_config({"diversity_lambda": 5.0, "explore_ratio": 9.0,
                                         "similar_block": -1})
    assert options.diversity_lambda == 1.0
    assert options.explore_ratio == 0.5
    assert options.similar_block == 0.0
