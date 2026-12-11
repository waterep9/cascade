from __future__ import annotations

import pytest

from cascade.util import MS_PER_DAY, now_ms
from helpers import log_events, make_item, publish


def _event(item_id="i0001", **overrides):
    base = {
        "impression_id": f"imp-{item_id}",
        "type": "impression",
        "user_id": "u1",
        "item_id": item_id,
        "ts": now_ms(),
    }
    base.update(overrides)
    return base


def test_ingest_is_idempotent(services):
    publish(services, [make_item(1)])
    first = services.feedback.ingest([_event()])
    second = services.feedback.ingest([_event()])
    assert first["accepted"] == 1
    assert second["accepted"] == 0
    assert second["duplicates"] == 1
    stats = services.feedback.item_stats()
    assert stats["i0001"] == (1, 0)


def test_duplicate_click_does_not_double_count(services):
    publish(services, [make_item(1)])
    moment = now_ms()
    services.feedback.ingest([
        _event(ts=moment),
        _event(type="click", ts=moment + 1000),
        _event(type="click", ts=moment + 2000),
    ])
    stats = services.feedback.item_stats()
    assert stats["i0001"] == (1, 1)


def test_invalid_events_are_rejected_with_reason(services):
    result = services.feedback.ingest([
        {"type": "impression", "user_id": "u1", "item_id": "i1"},          # 缺 impression_id
        _event(type="like"),                                                # 非法类型
        _event(ts=now_ms() + 3_600_000),                                    # 未来时间
        _event(ts=now_ms() - 100 * MS_PER_DAY),                             # 过期
        _event(meta=[1, 2]),                                                # meta 非对象
        "not-an-object",
    ])
    assert result["accepted"] == 0
    assert result["invalid"] == 6
    assert {entry["reason"] for entry in result["rejected"]} >= {"type 非法", "ts 过期", "meta 必须是对象"}


def test_click_attribution_requires_earlier_impression(services):
    publish(services, [make_item(1)])
    moment = now_ms()
    attributed = services.feedback.ingest([
        _event(ts=moment),
        _event(type="click", ts=moment + 500),
    ])
    assert attributed["attributed_clicks"] == 1
    orphan = services.feedback.ingest([
        _event(impression_id="imp-orphan", ts=moment),
        _event(impression_id="imp-orphan", type="click", ts=moment - 500),
    ])
    # 点击早于曝光（时钟漂移）不计入归因，但事件仍然落库
    assert orphan["attributed_clicks"] == 0
    assert orphan["accepted"] == 2


def test_bucket_and_totals_stay_consistent(services):
    publish(services, [make_item(1)])
    moment = now_ms()
    log_events(services, "u1", ["i0001"], ts=moment - 2 * 3_600_000, click=["i0001"])
    log_events(services, "u2", ["i0001"], ts=moment, click=["i0001"])
    totals = services.feedback.item_stats()["i0001"]
    series = services.feedback.bucket_series("i0001", hours=48)
    assert sum(bucket["impressions"] for bucket in series) == totals[0]
    assert sum(bucket["clicks"] for bucket in series) == totals[1]
    assert len(series) == 2


def test_stats_cache_invalidated_after_write(services):
    publish(services, [make_item(1)])
    assert services.feedback.item_stats() == {}
    log_events(services, "u1", ["i0001"])
    assert services.feedback.item_stats()["i0001"][0] == 1


def test_user_profile_weights_clicks_higher_than_details(services):
    publish(services, [make_item(1, category="数码", tags=("无线",)),
                       make_item(2, category="图书", tags=("架构",))])
    moment = now_ms()
    log_events(services, "u1", ["i0001"], click=["i0001"], ts=moment - 1000)
    services.feedback.ingest([{
        "impression_id": "imp-detail", "type": "detail", "user_id": "u1",
        "item_id": "i0002", "ts": moment,
    }])
    profile = services.feedback.user_profile("u1")
    assert profile.clicks == 1
    assert profile.details == 1
    assert profile.categories["数码"] == pytest.approx(3.0)
    assert profile.categories["图书"] == pytest.approx(1.5)
    assert profile.category_share("数码") == pytest.approx(3.0 / 4.5, rel=1e-3)


def test_user_profile_excludes_old_events(services):
    publish(services, [make_item(1)])
    log_events(services, "u1", ["i0001"], click=["i0001"], ts=now_ms() - 90 * MS_PER_DAY)
    profile = services.feedback.user_profile("u1")
    assert profile.clicks == 0


def test_recent_clicked_dedupes_items(services):
    publish(services, [make_item(1), make_item(2)])
    moment = now_ms()
    log_events(services, "u1", ["i0001"], click=["i0001"], ts=moment - 5000)
    log_events(services, "u1", ["i0002"], click=["i0002"], ts=moment - 4000)
    log_events(services, "u2", ["i0001"], click=["i0001"], ts=moment - 3000)
    recent = services.feedback.recent_clicked("u1")
    assert [item for item, _ in recent] == ["i0002", "i0001"]


def test_recent_impressed_window(services):
    publish(services, [make_item(1), make_item(2)])
    moment = now_ms()
    log_events(services, "u1", ["i0001"], ts=moment - 3 * MS_PER_DAY)
    log_events(services, "u1", ["i0002"], ts=moment - 1000)
    impressed = services.feedback.recent_impressed("u1")
    assert impressed == {"i0002"}


def test_user_counts(services):
    publish(services, [make_item(1)])
    log_events(services, "u1", ["i0001"], click=["i0001"])
    assert services.feedback.user_counts("u1") == (1, 1)
    assert services.feedback.user_counts("nobody") == (0, 0)


def test_overview_aggregates(services):
    publish(services, [make_item(1), make_item(2)])
    log_events(services, "u1", ["i0001", "i0002"], click=["i0001"])
    overview = services.feedback.overview()
    assert overview["impressions"] == 2
    assert overview["clicks"] == 1
    assert overview["ctr"] == pytest.approx(0.5)
    assert overview["events_by_type"]["impression"] == 2
    assert overview["top_items"][0]["item_id"] == "i0001"


def test_ingest_writes_audit_entry(services):
    publish(services, [make_item(1)])
    services.feedback.ingest([_event()], actor="k1", audit=services.audit)
    entries = services.db.query("SELECT action FROM audit_log")
    assert [row["action"] for row in entries] == ["feedback.ingest"]


def test_large_batch_accepts_all(services):
    publish(services, [make_item(i) for i in range(5)])
    events = []
    for index in range(400):
        events.append(_event(impression_id=f"bulk-{index}", item_id=f"i{index % 5:04d}"))
    result = services.feedback.ingest(events)
    assert result["accepted"] == 400
    assert services.feedback.item_stats()["i0000"][0] == 80
