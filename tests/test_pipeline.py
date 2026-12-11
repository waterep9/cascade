from __future__ import annotations

import pytest

from cascade.pipeline import RecommendRequest
from cascade.util import now_ms
from helpers import log_events, make_item, publish, train


def _catalog(services, count: int = 24):
    categories = ["数码", "家居", "图书", "运动"]
    items = [make_item(index, category=categories[index % 4],
                       tags=(f"tag{index % 5}", f"tag{index % 3}"),
                       age_days=1 if index % 7 == 0 else 20)
             for index in range(count)]
    publish(services, items)
    return items


def _simulate(services, users: int = 8, rounds: int = 6):
    base = now_ms() - 4 * 86_400_000
    for round_index in range(rounds):
        for user in range(users):
            picks = [f"i{(round_index * 3 + user * 2 + offset) % 24:04d}" for offset in range(6)]
            log_events(services, f"u{user}", picks, ts=base + round_index * 3_600_000,
                       click=picks[:3])
    services.index.rebuild()


def test_recommend_returns_items_with_trace(services):
    _catalog(services)
    _simulate(services)
    train(services)
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=6, debug=True))
    assert outcome["count"] > 0
    assert len(outcome["items"]) <= 6
    assert [item["position"] for item in outcome["items"]] == list(range(1, outcome["count"] + 1))
    assert all(item["impression_id"].startswith(outcome["request_id"] + ":") for item in outcome["items"])
    assert all(0.0 <= item["score"] <= 1.0 for item in outcome["items"])
    assert outcome["trace"]["index_version"] >= 1
    assert outcome["trace"]["recall"]["channels"]
    assert outcome["partial"] is False


def test_recommend_degrades_without_model(services):
    _catalog(services)
    _simulate(services)
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=5, debug=True))
    assert outcome["trace"]["rank_mode"] == "heuristic"
    assert {"stage": "rank", "reason": "model_unavailable"} in outcome["degraded"]


def test_recommend_on_empty_index_is_partial(services):
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=5))
    assert outcome["count"] == 0
    assert outcome["partial"] is True
    assert outcome["partial_reasons"] == ["empty_index"]


def test_recommend_excludes_recently_clicked(services):
    _catalog(services)
    _simulate(services)
    clicked = [item for item, _ in services.feedback.recent_clicked("u1")]
    log_events(services, "u1", clicked[:3], click=clicked[:3])
    services.index.rebuild()
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=10, debug=True))
    shown = {item["item_id"] for item in outcome["items"]}
    assert shown.isdisjoint(set(clicked[:3]))


def test_recommend_respects_exclude_list(services):
    _catalog(services)
    _simulate(services)
    first = services.recommender.recommend(RecommendRequest(user_id="u9", n=5, debug=True))
    banned = first["items"][0]["item_id"]
    second = services.recommender.recommend(
        RecommendRequest(user_id="u9", n=5, exclude=[banned], debug=True))
    assert banned not in {item["item_id"] for item in second["items"]}


def test_recommend_n_is_clamped(services):
    _catalog(services)
    _simulate(services)
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=50))
    assert outcome["count"] <= services.settings.max_n


def test_budget_exhaustion_marks_partial(services, monkeypatch):
    _catalog(services)
    _simulate(services)
    original = services.recommender.recall_service.recall

    def slow_recall(**kwargs):
        import time

        time.sleep(0.05)
        return original(**kwargs)

    monkeypatch.setattr(services.recommender.recall_service, "recall", slow_recall)
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=5, budget_ms=10))
    assert outcome["partial"] is True
    assert "budget_exhausted_after_recall" in outcome["partial_reasons"]
    assert outcome["items"] == []


def test_experiment_assignment_is_visible_in_response(services):
    _catalog(services)
    _simulate(services)
    services.experiments.create({
        "experiment_id": "exp_e2e", "name": "e2e", "layer": "recall", "traffic_pct": 100.0,
        "variants": [{"name": "control", "weight": 100, "config": {}}],
    })
    services.experiments.start("exp_e2e")
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=3))
    assert outcome["experiments"]["recall"]["experiment_id"] == "exp_e2e"


def test_non_debug_trace_hides_user_context(services):
    _catalog(services)
    _simulate(services)
    public = services.recommender.recommend(RecommendRequest(user_id="u1", n=3))
    assert "user_context" not in public["trace"]
    assert "config" not in public["trace"]


def test_explain_returns_recall_and_rank(services):
    _catalog(services)
    _simulate(services)
    explain = services.recommender.explain("u1")
    assert explain["recall"]["candidates"] >= 0
    assert "channel_top_scores" in explain["recall"]
    assert explain["profile"]["clicks"] >= 0
    assert explain["index"]["items"] > 0


def test_explain_single_item(services):
    _catalog(services)
    _simulate(services)
    explain = services.recommender.explain("u1", item_id="i0000")
    assert explain["item"]["item_id"] == "i0000"
    assert "in_recall" in explain["item"]


def test_rerank_flags_surface_diversity(services):
    _catalog(services)
    _simulate(services)
    outcome = services.recommender.recommend(RecommendRequest(user_id="u2", n=12, debug=True))
    assert outcome["trace"]["rerank"] is not None
    categories = [item["category"] for item in outcome["items"]]
    assert len(set(categories)) >= 2


def test_repeated_requests_do_not_crash_with_empty_profile(services):
    _catalog(services)
    _simulate(services)
    for index in range(5):
        outcome = services.recommender.recommend(RecommendRequest(user_id=f"fresh{index}", n=4))
        assert outcome["count"] >= 0
        assert outcome["trace"]["rank_mode"] in {"model", "heuristic"}


def test_stage_timings_are_not_double_counted(services):
    """各阶段耗时之和不能超过端到端耗时（旧实现每段都被记了两遍）。"""
    _catalog(services)
    _simulate(services)
    outcome = services.recommender.recommend(RecommendRequest(user_id="u1", n=8, debug=True))
    timings = outcome["trace"]["timings_ms"]
    assert set(timings) >= {"profile", "recall", "total"}
    assert timings["total"] == pytest.approx(outcome["took_ms"], abs=0.5)
    stage_sum = sum(value for key, value in timings.items() if key != "total")
    assert stage_sum <= timings["total"] + 0.5
