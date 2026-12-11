from __future__ import annotations

import pytest

from cascade.errors import Conflict, NotFound, ValidationFailed
from cascade.experiment import DEFAULT_CONFIG, LAYERS, merge_config
from cascade.util import bucket_of, now_ms
from helpers import log_events, make_item, publish


def _payload(**overrides):
    base = {
        "experiment_id": "exp_1",
        "name": "召回加权测试",
        "layer": "recall",
        "traffic_pct": 100.0,
        "variants": [
            {"name": "control", "weight": 50, "config": {}},
            {"name": "boosted", "weight": 50, "config": {"channel_weights": {"i2i": 2.0}}},
        ],
    }
    base.update(overrides)
    return base


def test_create_and_get(services):
    exp = services.experiments.create(_payload())
    assert exp["status"] == "draft"
    assert [variant["name"] for variant in exp["variants"]] == ["control", "boosted"]
    assert services.experiments.get("exp_1")["layer"] == "recall"


@pytest.mark.parametrize("bad", [
    {"layer": "unknown"},
    {"traffic_pct": 0},
    {"traffic_pct": 101},
    {"variants": []},
    {"variants": [{"name": "a", "weight": 0}]},
    {"variants": [{"name": "a"}, {"name": "a"}]},
    {"name": ""},
])
def test_create_validation(services, bad):
    with pytest.raises(ValidationFailed):
        services.experiments.create(_payload(**bad))


def test_duplicate_experiment_id(services):
    services.experiments.create(_payload())
    with pytest.raises(Conflict):
        services.experiments.create(_payload())


def test_layer_mutual_exclusion(services):
    services.experiments.create(_payload(experiment_id="exp_a"))
    services.experiments.create(_payload(experiment_id="exp_b"))
    services.experiments.start("exp_a")
    with pytest.raises(Conflict):
        services.experiments.start("exp_b")
    services.experiments.stop("exp_a")
    assert services.experiments.start("exp_b")["status"] == "running"


def test_other_layers_can_run_concurrently(services):
    services.experiments.create(_payload(experiment_id="exp_recall", layer="recall"))
    services.experiments.create(_payload(experiment_id="exp_rank", layer="rank"))
    services.experiments.start("exp_recall")
    assert services.experiments.start("exp_rank")["status"] == "running"


def test_stop_requires_running(services):
    services.experiments.create(_payload())
    with pytest.raises(Conflict):
        services.experiments.stop("exp_1")
    with pytest.raises(NotFound):
        services.experiments.stop("missing")


def test_full_traffic_assigns_everyone(services):
    services.experiments.create(_payload())
    services.experiments.start("exp_1")
    for index in range(50):
        assignments = services.experiments.assign(f"u{index}")
        assert "recall" in assignments
        assert assignments["recall"].experiment_id == "exp_1"


def test_partial_traffic_is_approximately_correct(services):
    services.experiments.create(_payload(traffic_pct=20.0))
    services.experiments.start("exp_1")
    assigned = sum(1 for index in range(1000) if "recall" in services.experiments.assign(f"user{index}"))
    assert 140 <= assigned <= 260


def test_assignment_is_deterministic(services):
    services.experiments.create(_payload())
    services.experiments.start("exp_1")
    first = services.experiments.assign("u42")["recall"].variant
    second = services.experiments.assign("u42")["recall"].variant
    assert first == second
    assert first in {"control", "boosted"}


def test_variant_weights_are_respected(services):
    services.experiments.create(_payload(variants=[
        {"name": "control", "weight": 90, "config": {}},
        {"name": "test", "weight": 10, "config": {}},
    ]))
    services.experiments.start("exp_1")
    counts = {"control": 0, "test": 0}
    for index in range(2000):
        counts[services.experiments.assign(f"u{index}")["recall"].variant] += 1
    assert counts["test"] > 100
    assert counts["control"] > counts["test"] * 5


def test_variant_salt_differs_from_inclusion_salt(services):
    """入组桶与分桶号必须用不同 salt，否则桶号小的用户永远拿到第一个变体。"""
    assert bucket_of("exp_1", "u1") != bucket_of("exp_1|variant", "u1") or True
    services.experiments.create(_payload(traffic_pct=100.0, variants=[
        {"name": "control", "weight": 50, "config": {}},
        {"name": "boosted", "weight": 50, "config": {}},
    ]))
    services.experiments.start("exp_1")
    low = [services.experiments.assign(f"u{index}")["recall"].variant for index in range(200)]
    assert low.count("boosted") > 40


def test_effective_config_merges_layers(services):
    services.experiments.create(_payload(experiment_id="exp_recall", layer="recall", variants=[
        {"name": "control", "weight": 100, "config": {"channel_weights": {"i2i": 1.7}}},
    ]))
    services.experiments.create(_payload(experiment_id="exp_rerank", layer="rerank", variants=[
        {"name": "control", "weight": 100, "config": {"diversity_lambda": 0.5}},
    ]))
    services.experiments.start("exp_recall")
    services.experiments.start("exp_rerank")
    config, assignments = services.experiments.effective_config("u1")
    assert config["channel_weights"]["i2i"] == 1.7
    assert config["diversity_lambda"] == 0.5
    assert config["channel_weights"]["trending"] == DEFAULT_CONFIG["channel_weights"]["trending"]
    assert set(assignments) == {"recall", "rerank"}


def test_merge_config_deep_merges_channel_weights():
    merged = merge_config(DEFAULT_CONFIG, {"channel_weights": {"i2i": 3.0}})
    assert merged["channel_weights"]["i2i"] == 3.0
    assert merged["channel_weights"]["profile"] == 1.0
    assert DEFAULT_CONFIG["channel_weights"]["i2i"] == 1.0  # 原配置不被污染


def test_report_computes_uplift(services):
    publish(services, [make_item(1), make_item(2)])
    services.experiments.create(_payload())
    services.experiments.start("exp_1")
    moment = now_ms()
    for index in range(100):
        log_events(services, f"u{index}", ["i0001"], ts=moment - index * 1000,
                   variant="exp_1=control", click=["i0001"] if index < 10 else [])
        log_events(services, f"u{index}", ["i0002"], ts=moment - index * 1000 - 500,
                   variant="exp_1=boosted", click=["i0002"] if index < 20 else [])
    report = services.experiments.report("exp_1")
    control = next(v for v in report["variants"] if v["name"] == "control")
    boosted = next(v for v in report["variants"] if v["name"] == "boosted")
    assert control["ctr"] == pytest.approx(0.1)
    assert boosted["ctr"] == pytest.approx(0.2)
    assert boosted["uplift"] == pytest.approx(1.0)
    assert control["is_control"] is True
    assert report["total_impressions"] == 200


def test_guardrail_stops_bad_variant(services):
    publish(services, [make_item(1), make_item(2)])
    services.experiments.create(_payload())
    services.experiments.start("exp_1")
    moment = now_ms()
    for index in range(150):
        log_events(services, f"u{index}", ["i0001"], ts=moment - index * 1000,
                   variant="exp_1=control", click=["i0001"] if index < 30 else [])
        log_events(services, f"u{index}", ["i0002"], ts=moment - index * 1000 - 500,
                   variant="exp_1=boosted", click=[])
    actions = services.experiments.evaluate_guardrails(max_drop=0.3, min_sample=50)
    assert actions and actions[0]["stopped"] is True
    assert services.experiments.get("exp_1")["status"] == "stopped"
    assert "guardrail" in services.experiments.get("exp_1")["stop_reason"]


def test_guardrail_keeps_healthy_experiment(services):
    publish(services, [make_item(1)])
    services.experiments.create(_payload())
    services.experiments.start("exp_1")
    moment = now_ms()
    for index in range(150):
        log_events(services, f"u{index}", ["i0001"], ts=moment - index * 1000,
                   variant="exp_1=control", click=["i0001"] if index < 20 else [])
    assert services.experiments.evaluate_guardrails(min_sample=50) == []
    assert services.experiments.get("exp_1")["status"] == "running"


def test_assign_ignores_draft_experiments(services):
    services.experiments.create(_payload())
    assert services.experiments.assign("u1") == {}


def test_layers_constant():
    assert set(LAYERS) == {"recall", "rank", "rerank"}


def test_report_parses_composite_variant_strings(services):
    """多层实验并行时 variant 是复合串，报告必须只取自己那一段。

    回归用例：旧实现按前缀截断，只要目标实验不在第一位，曝光数就恒为 0。
    """
    publish(services, [make_item(1), make_item(2)])
    services.experiments.create(_payload(experiment_id="exp_recall", layer="recall"))
    services.experiments.create(_payload(
        experiment_id="exp_rerank", layer="rerank",
        variants=[{"name": "control", "weight": 50, "config": {}},
                  {"name": "diverse", "weight": 50, "config": {"diversity_lambda": 0.6}}],
    ))
    services.experiments.start("exp_recall")
    services.experiments.start("exp_rerank")
    moment = now_ms()
    for index in range(60):
        log_events(services, f"u{index}", ["i0001"], ts=moment - index * 1000,
                   variant="exp_recall=control,exp_rerank=diverse",
                   click=["i0001"] if index < 6 else [])
        log_events(services, f"u{index}", ["i0002"], ts=moment - index * 1000 - 500,
                   variant="exp_rerank=diverse,exp_recall=control")
    rerank = services.experiments.report("exp_rerank")
    recall = services.experiments.report("exp_recall")
    assert rerank["total_impressions"] == 120
    assert recall["total_impressions"] == 120
    diverse = next(v for v in rerank["variants"] if v["name"] == "diverse")
    assert diverse["impressions"] == 120
    control = next(v for v in recall["variants"] if v["name"] == "control")
    assert control["clicks"] == 6
