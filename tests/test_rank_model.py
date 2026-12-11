from __future__ import annotations

import pytest

from cascade.errors import ModelUnavailable, NotFound, ValidationFailed
from cascade.feedback import UserProfile
from cascade.model import (FEATURE_NAMES, FEATURE_SPEC_HASH, FeatureContext,
                           build_training_set, extract_features, heuristic_score, train_linear)
from cascade.rank import RankService
from cascade.recall import RecallHit
from cascade.util import MS_PER_DAY, clamp01, now_ms
from helpers import log_events, make_item, publish, train


def _ctx(**overrides) -> FeatureContext:
    base = dict(
        category="数码",
        tags=("无线",),
        created_at=now_ms() - 5 * MS_PER_DAY,
        recall_score=0.6,
        sources=("i2i", "trending"),
        impressions=100,
        clicks=8,
        user_clicks=12,
        profile=UserProfile(user_id="u1", categories={"数码": 3.0, "图书": 1.0},
                            tags={"无线": 2.0}),
        moment=now_ms(),
    )
    base.update(overrides)
    return FeatureContext(**base)


def test_features_are_bounded():
    features = extract_features(_ctx())
    assert set(features) == set(FEATURE_NAMES)
    for name, value in features.items():
        assert 0.0 <= value <= 1.0, name


def test_feature_source_flags():
    features = extract_features(_ctx())
    assert features["from_i2i"] == 1.0
    assert features["from_trending"] == 1.0
    assert features["from_profile"] == 0.0


def test_smoothed_ctr_shrinks_small_samples():
    tiny = extract_features(_ctx(impressions=1, clicks=1))["item_ctr"]
    large = extract_features(_ctx(impressions=10_000, clicks=1_000))["item_ctr"]
    assert large > tiny  # 单次点击不应直接给出 1.0 的 CTR


def test_freshness_decays():
    fresh = extract_features(_ctx(created_at=now_ms()))["freshness"]
    old = extract_features(_ctx(created_at=now_ms() - 60 * MS_PER_DAY))["freshness"]
    assert fresh > 0.9
    assert old < 0.1


def test_heuristic_score_bounded():
    features = extract_features(_ctx())
    assert 0.0 <= heuristic_score(features) <= 1.0
    assert heuristic_score({name: 0.0 for name in FEATURE_NAMES}) == 0.0


def test_register_and_activate_single_active(services):
    store = services.models
    first = store.register({name: 0.1 for name in FEATURE_NAMES}, -1.0, {"auc": 0.6}, 100)
    second = store.register({name: 0.2 for name in FEATURE_NAMES}, -1.0, {"auc": 0.7}, 200)
    store.activate(first["version"])
    store.activate(second["version"])
    actives = [row for row in store.versions() if row["status"] == "active"]
    assert [row["version"] for row in actives] == [second["version"]]
    assert store.active().version == second["version"]


def test_activate_unknown_version(services):
    with pytest.raises(NotFound):
        services.models.activate(999)


def test_register_rejects_missing_feature(services):
    with pytest.raises(ValidationFailed):
        services.models.register({"item_ctr": 1.0}, 0.0, {}, 1)


def test_spec_mismatch_falls_back_to_none(services):
    store = services.models
    with services.db.write() as conn:
        conn.execute(
            """INSERT INTO model_versions(spec_hash, weights, metrics, train_rows, status, created_at)
               VALUES ('deadbeef', ?, '{}', 1, 'candidate', ?)""",
            ('{"weights": {}, "bias": 0}', now_ms()),
        )
        version = conn.execute("SELECT MAX(version) AS v FROM model_versions").fetchone()["v"]
    with pytest.raises(ValidationFailed):
        store.activate(version)
    assert store.active() is None


def test_require_active_raises_when_missing(services):
    with pytest.raises(ModelUnavailable):
        services.models.require_active()


def test_train_linear_learns_signal():
    import random

    rng = random.Random(3)
    samples = []
    for index in range(600):
        ctr = rng.random()
        freshness = rng.random()
        features = {name: 0.0 for name in FEATURE_NAMES}
        features["item_ctr"] = ctr
        features["freshness"] = freshness
        features["recall_score"] = 0.5
        label = 1 if (ctr * 0.8 + freshness * 0.2) > 0.55 else 0
        samples.append({"features": features, "label": label, "ts": index})
    result = train_linear(samples, epochs=15, lr=0.3)
    assert result.metrics["auc"] > 0.85
    assert result.weights["item_ctr"] > 0.5
    assert result.rows == 600


def test_train_linear_requires_enough_samples():
    with pytest.raises(ValidationFailed):
        train_linear([])


def test_train_linear_is_deterministic():
    import random

    rng = random.Random(11)
    samples = []
    for index in range(120):
        features = {name: rng.random() for name in FEATURE_NAMES}
        samples.append({"features": features, "label": int(features["item_ctr"] > 0.5), "ts": index})
    first = train_linear(samples, seed=5)
    second = train_linear(samples, seed=5)
    assert first.weights == second.weights
    assert first.bias == second.bias


def test_training_set_has_no_leakage_from_future_clicks(services):
    publish(services, [make_item(1), make_item(2)])
    base = now_ms() - 3_600_000
    # i0001：点击早于曝光（历史行为），特征应当看见这次点击
    services.feedback.ingest([
        {"impression_id": "a1", "type": "impression", "user_id": "u1", "item_id": "i0001", "ts": base},
        {"impression_id": "a1", "type": "click", "user_id": "u1", "item_id": "i0001", "ts": base + 1000},
        {"impression_id": "a2", "type": "impression", "user_id": "u1", "item_id": "i0001", "ts": base + 2000},
    ])
    # i0002：曝光早于点击，曝光时刻的特征不应看到这次点击
    services.feedback.ingest([
        {"impression_id": "b1", "type": "impression", "user_id": "u2", "item_id": "i0002", "ts": base},
        {"impression_id": "b1", "type": "click", "user_id": "u2", "item_id": "i0002", "ts": base + 1000},
    ])
    snapshot = services.index.rebuild(now=base + 10_000)
    samples, diagnostics = build_training_set(services.db, services.settings, snapshot.items,
                                              now=base + 10_000, holdout_ratio=0.0)
    by_impression = {(sample["item_id"], sample["ts"]): sample for sample in samples}
    after_click = by_impression[("i0001", base + 2000)]
    before_click = by_impression[("i0002", base)]
    assert after_click["features"]["item_ctr"] == pytest.approx((1 + 0.05 * 20) / (1 + 20), rel=1e-3)
    assert before_click["features"]["item_ctr"] == pytest.approx(0.05, rel=1e-3)
    assert diagnostics["samples"] == 3  # a1 / a2 / b1 三条曝光


def test_labels_come_from_clicks(services):
    publish(services, [make_item(1)])
    base = now_ms() - 100_000
    log_events(services, "u1", ["i0001"], ts=base, click=["i0001"])
    snapshot = services.index.rebuild(now=base + 5000)
    samples, diagnostics = build_training_set(services.db, services.settings, snapshot.items,
                                              now=base + 5000, holdout_ratio=0.0)
    assert samples[0]["label"] == 1
    assert diagnostics["positives"] == 1
    assert diagnostics["defaulted_recall_score"] == 0


def test_training_skips_items_missing_from_index(services):
    publish(services, [make_item(1)])
    base = now_ms() - 100_000
    log_events(services, "u1", ["i0001", "ghost"], ts=base)
    snapshot = services.index.rebuild(now=base + 5000)
    samples, diagnostics = build_training_set(services.db, services.settings, snapshot.items,
                                              now=base + 5000, holdout_ratio=0.0)
    assert diagnostics["skipped_missing_item"] == 1
    assert len(samples) == 1


def test_train_and_register_end_to_end(services):
    publish(services, [make_item(index, category=("数码", "图书")[index % 2]) for index in range(8)])
    base = now_ms() - 7 * 24 * 3_600_000
    for round_index in range(20):
        for user in range(6):
            items = [f"i{(round_index + user + offset) % 8:04d}" for offset in range(4)]
            log_events(services, f"u{user}", items, ts=base + round_index * 60_000,
                       click=items[:2])
    services.index.rebuild()
    record = train(services)
    assert record["status"] == "active"
    assert record["metrics"]["diagnostics"]["samples"] > 20
    assert services.models.active().version == record["version"]


def test_rank_service_falls_back_to_heuristic(services):
    publish(services, [make_item(1)])
    snapshot = services.index.rebuild()
    hits = [RecallHit(item_id="i0001", score=0.8, sources=("trending",))]
    result = RankService(services.models).rank(
        hits, snapshot=snapshot, stats={"i0001": (10, 2)},
        profile=UserProfile(user_id="u1"), user_clicks=3, moment=now_ms(), mode="auto")
    assert result.mode == "heuristic"
    assert result.degraded == "model_unavailable"
    assert 0 <= result.items[0].score <= 1


def test_rank_service_uses_model(services):
    publish(services, [make_item(1)])
    snapshot = services.index.rebuild()
    services.models.register({name: 0.0 for name in FEATURE_NAMES}, 3.0, {"auc": 0.7}, 10)
    version = services.models.versions()[0]["version"]
    services.models.activate(version)
    hits = [RecallHit(item_id="i0001", score=0.8, sources=("trending",))]
    result = RankService(services.models).rank(
        hits, snapshot=snapshot, stats={}, profile=UserProfile(user_id="u1"),
        user_clicks=0, moment=now_ms(), mode="model")
    assert result.mode == "model"
    assert result.items[0].score > 0.9  # bias=3 → sigmoid(3) ≈ 0.95


def test_rank_service_sorts_and_clamps_features(services):
    publish(services, [make_item(1), make_item(2)])
    snapshot = services.index.rebuild()
    hits = [RecallHit(item_id="i0002", score=0.2, sources=("trending",)),
            RecallHit(item_id="i0001", score=0.9, sources=("i2i",))]
    result = RankService(services.models).rank(
        hits, snapshot=snapshot, stats={"i0001": (100, 30)}, profile=UserProfile(user_id="u1"),
        user_clicks=5, moment=now_ms(), mode="heuristic")
    assert [item.item_id for item in result.items] == ["i0001", "i0002"]
    assert all(0 <= value <= 1 for value in result.items[0].features.values())


def test_feature_spec_hash_depends_on_feature_names():
    from cascade.util import sha256_hex

    assert FEATURE_SPEC_HASH == sha256_hex(",".join(FEATURE_NAMES))
    assert len(FEATURE_SPEC_HASH) == 64
    assert clamp01(0.5) == 0.5
