from __future__ import annotations

import pytest

from cascade.api import create_app
from cascade.config import Settings
from cascade.security import ALL_SCOPES, issue_key
from fastapi.testclient import TestClient
from helpers import log_events, make_item, publish


@pytest.fixture
def limited_client(tmp_path):
    cfg = Settings()
    cfg.data_dir = tmp_path / "limited"
    cfg.db_path = cfg.data_dir / "cascade.db"
    cfg.worker_enabled = False
    cfg.read_burst = 2
    cfg.read_rps = 0.001
    cfg.ensure_dirs()
    app = create_app(cfg)
    with TestClient(app) as client:
        token = issue_key(app.state.services.db, "limited", ALL_SCOPES)["token"]
        yield client, {"X-API-Key": token}


def test_health_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_recommend_requires_key(client):
    response = client.post("/api/v1/recommend", json={"user_id": "u1"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_malformed_key_rejected(client):
    response = client.get("/api/v1/overview", headers={"X-API-Key": "nope"})
    assert response.status_code == 401


def test_scope_enforced(client, services):
    token = issue_key(services.db, "reader", ["catalog:read"])["token"]
    response = client.get("/api/v1/overview", headers={"X-API-Key": token})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"
    assert response.json()["error"]["detail"]["required_any"] == ["metrics:read"]


def test_recommend_end_to_end(client, services, auth):
    publish(services, [make_item(i, category=("数码", "图书")[i % 2]) for i in range(10)])
    log_events(services, "u1", ["i0000", "i0001"], click=["i0000"])
    services.index.rebuild()
    response = client.post("/api/v1/recommend", json={"user_id": "u1", "n": 4}, headers=auth)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] <= 4
    assert body["request_id"]
    assert "items" in body


def test_recommend_validation_error(client, auth):
    response = client.post("/api/v1/recommend", json={"user_id": "", "n": 4}, headers=auth)
    assert response.status_code == 422
    response = client.post("/api/v1/recommend", json={"user_id": "u1", "n": 999}, headers=auth)
    assert response.status_code == 422


def test_feedback_and_series(client, services, auth):
    publish(services, [make_item(1)])
    events = [{
        "impression_id": "imp-x", "type": "impression", "user_id": "u1",
        "item_id": "i0001", "ts": None,
    }]
    events[0].pop("ts")
    response = client.post("/api/v1/feedback", json={"events": events}, headers=auth)
    assert response.status_code == 200
    assert response.json()["accepted"] == 1
    series = client.get("/api/v1/feedback/series", params={"item_id": "i0001"}, headers=auth)
    assert series.status_code == 200
    assert series.json()["series"]


def test_feedback_invalid_events_reported(client, auth):
    response = client.post("/api/v1/feedback", json={"events": [{"type": "click"}]}, headers=auth)
    assert response.status_code == 200
    assert response.json()["invalid"] == 1


def test_items_crud(client, auth):
    created = client.post("/api/v1/items", json={
        "item_id": "i9000", "title": "测试物品", "category": "数码", "tags": ["无线"],
        "price_cents": 100,
    }, headers=auth)
    assert created.status_code == 200
    assert created.json()["created"] is True
    fetched = client.get("/api/v1/items/i9000", headers=auth)
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "测试物品"
    listing = client.get("/api/v1/items", params={"limit": 5}, headers=auth)
    assert listing.json()["total"] == 1
    patched = client.patch("/api/v1/items/i9000/status", json={"status": "hidden"}, headers=auth)
    assert patched.status_code == 200
    assert patched.json()["status"] == "hidden"


def test_item_not_found_payload(client, auth):
    response = client.get("/api/v1/items/missing", headers=auth)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_duplicate_item_id_is_conflict(client, auth):
    body = {"item_id": "i9100", "title": "t", "category": "数码"}
    assert client.post("/api/v1/items", json=body, headers=auth).status_code == 200
    again = client.post("/api/v1/items", json={**body, "title": "t2"}, headers=auth)
    assert again.status_code == 200
    assert again.json()["created"] is False


def test_similar_endpoint(client, services, auth):
    publish(services, [make_item(i) for i in range(4)])
    services.index.rebuild()
    log_events(services, "u1", ["i0000", "i0001"], click=["i0000", "i0001"])
    services.index.rebuild()
    response = client.get("/api/v1/items/i0000/similar", headers=auth)
    assert response.status_code == 200
    assert response.json()["neighbors"][0]["item_id"] == "i0001"


def test_experiment_lifecycle_via_api(client, auth):
    created = client.post("/api/v1/experiments", json={
        "experiment_id": "exp_api", "name": "api 实验", "layer": "rerank",
        "traffic_pct": 50,
        "variants": [{"name": "control", "weight": 50}, {"name": "div", "weight": 50,
                                                          "config": {"diversity_lambda": 0.6}}],
    }, headers=auth)
    assert created.status_code == 200
    assert client.post("/api/v1/experiments/exp_api/start", headers=auth).status_code == 200
    listing = client.get("/api/v1/experiments", headers=auth)
    assert listing.json()["layers"] == ["recall", "rank", "rerank"]
    report = client.get("/api/v1/experiments/exp_api/report", headers=auth)
    assert report.status_code == 200
    assert report.json()["status"] == "running"
    stopped = client.post("/api/v1/experiments/exp_api/stop", params={"reason": "done"}, headers=auth)
    assert stopped.json()["status"] == "stopped"


def test_experiment_invalid_layer(client, auth):
    response = client.post("/api/v1/experiments", json={
        "name": "x", "layer": "nope", "traffic_pct": 10,
        "variants": [{"name": "control", "weight": 1}],
    }, headers=auth)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


def test_experiment_layer_conflict(client, auth):
    body = {"name": "x", "layer": "recall", "traffic_pct": 10,
            "variants": [{"name": "control", "weight": 1}]}
    first = client.post("/api/v1/experiments", json={**body, "experiment_id": "exp_a"}, headers=auth)
    second = client.post("/api/v1/experiments", json={**body, "experiment_id": "exp_b"}, headers=auth)
    assert first.status_code == 200 and second.status_code == 200
    client.post("/api/v1/experiments/exp_a/start", headers=auth)
    conflict = client.post("/api/v1/experiments/exp_b/start", headers=auth)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["detail"]["running"] == "exp_a"


def test_models_endpoint_lists_spec(client, auth):
    response = client.get("/api/v1/models", headers=auth)
    assert response.status_code == 200
    assert response.json()["feature_spec"]["hash"]
    assert response.json()["versions"] == []


def test_train_without_samples_fails(client, auth):
    response = client.post("/api/v1/models/train", json={"activate": True}, headers=auth)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


def test_audit_and_verify(client, auth):
    client.post("/api/v1/items", json={"item_id": "i9500", "title": "t", "category": "数码"}, headers=auth)
    audit = client.get("/api/v1/audit", headers=auth)
    assert audit.status_code == 200
    actions = [entry["action"] for entry in audit.json()["entries"]]
    assert "item.create" in actions
    verify = client.get("/api/v1/audit/verify", headers=auth)
    assert verify.json()["ok"] is True


def test_key_issuing_and_revocation(client, auth):
    created = client.post("/api/v1/keys", json={"name": "svc", "scopes": ["catalog:read"]}, headers=auth)
    assert created.status_code == 200
    token = created.json()["token"]
    key_id = created.json()["key_id"]
    assert client.get("/api/v1/items", headers={"X-API-Key": token}).status_code == 200
    assert client.delete(f"/api/v1/keys/{key_id}", headers=auth).status_code == 200
    assert client.get("/api/v1/items", headers={"X-API-Key": token}).status_code == 401


def test_unknown_scope_rejected(client, auth):
    response = client.post("/api/v1/keys", json={"name": "svc", "scopes": ["god:mode"]}, headers=auth)
    assert response.status_code == 422


def test_metrics_text_format(client, auth):
    response = client.get("/metrics", headers=auth)
    assert response.status_code == 200
    assert "cascade_recommend_total" in response.text
    assert "# TYPE cascade_recommend_seconds histogram" in response.text


def test_overview_contains_sections(client, services, auth):
    publish(services, [make_item(1)])
    response = client.get("/api/v1/overview", headers=auth)
    body = response.json()
    assert body["catalog"]["total"] == 1
    assert "feedback" in body and "index" in body
    assert body["feature_spec"]["names"]


def test_rate_limit_returns_429(limited_client):
    client, headers = limited_client
    assert client.get("/api/v1/items", headers=headers).status_code == 200
    assert client.get("/api/v1/items", headers=headers).status_code == 200
    third = client.get("/api/v1/items", headers=headers)
    assert third.status_code == 429
    assert third.json()["error"]["code"] == "rate_limited"


def test_jobs_and_index_status(client, auth):
    assert client.get("/api/v1/index/status", headers=auth).status_code == 200
    assert client.post("/api/v1/index/refresh", headers=auth).status_code == 200
    jobs = client.get("/api/v1/jobs", headers=auth)
    assert jobs.status_code == 200
    assert "depth" in jobs.json()


def test_console_served(client):
    response = client.get("/")
    assert response.status_code in (200, 404)
