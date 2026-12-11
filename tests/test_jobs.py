from __future__ import annotations

import time

import pytest

from cascade.errors import NotFound
from cascade.jobs import JobQueue, Worker


def test_enqueue_and_claim(services):
    queue = services.jobs
    job_id = queue.enqueue("index.refresh", {"x": 1})
    assert job_id is not None
    job = queue.claim("w1")
    assert job is not None
    assert job.kind == "index.refresh"
    assert job.payload == {"x": 1}
    assert job.attempts == 1


def test_dedup_key_prevents_duplicate_pending(services):
    queue = services.jobs
    assert queue.enqueue("index.refresh", {}, dedup_key="refresh:1") is not None
    assert queue.enqueue("index.refresh", {}, dedup_key="refresh:1") is None


def test_dedup_key_allows_after_completion(services):
    queue = services.jobs
    first = queue.enqueue("index.refresh", {}, dedup_key="refresh:1")
    job = queue.claim("w1")
    queue.complete(job.id)
    assert queue.enqueue("index.refresh", {}, dedup_key="refresh:1") != first


def test_claim_returns_none_when_empty(services):
    assert services.jobs.claim("w1") is None


def test_complete_marks_done(services):
    queue = services.jobs
    queue.enqueue("index.refresh")
    job = queue.claim("w1")
    queue.complete(job.id, {"ok": True})
    rows = queue.list(status="done")
    assert rows[0]["status"] == "done"
    assert rows[0]["result"] == {"ok": True}


def test_failure_retries_with_backoff(services):
    queue = services.jobs
    queue.enqueue("index.refresh")
    job = queue.claim("w1")
    queue.fail(job.id, "boom")
    rows = queue.list()
    assert rows[0]["status"] == "pending"
    assert rows[0]["last_error"] == "boom"
    assert rows[0]["visible_at"] > 0
    assert queue.claim("w1") is None  # 退避期内不可见


def test_retry_becomes_visible_after_backoff(services):
    queue = services.jobs
    queue.enqueue("index.refresh")
    job = queue.claim("w1")
    queue.fail(job.id, "boom")
    with services.db.write() as conn:
        conn.execute("UPDATE jobs SET visible_at=0 WHERE id=?", (job.id,))
    again = queue.claim("w1")
    assert again is not None and again.attempts == 2


def test_dead_letter_after_max_attempts(services):
    queue = services.jobs
    services.settings.job_max_attempts = 2
    queue.enqueue("index.refresh")
    for _ in range(2):
        job = queue.claim("w1")
        queue.fail(job.id, "always")
        with services.db.write() as conn:
            conn.execute("UPDATE jobs SET visible_at=0 WHERE id=?", (job.id,))
    assert queue.dead_letters()[0]["status"] == "dead"


def test_replay_resets_dead_letter(services):
    queue = services.jobs
    services.settings.job_max_attempts = 1
    queue.enqueue("index.refresh")
    job = queue.claim("w1")
    queue.fail(job.id, "always")
    assert queue.dead_letters()[0]["job_id"] == job.id
    queue.replay(job.id)
    again = queue.claim("w1")
    assert again is not None and again.attempts == 1


def test_replay_unknown_job(services):
    with pytest.raises(NotFound):
        services.jobs.replay(9999)


def test_expired_lease_is_reclaimed(services):
    queue = services.jobs
    queue.enqueue("index.refresh")
    job = queue.claim("w1")
    assert queue.claim("w2") is None
    with services.db.write() as conn:
        conn.execute("UPDATE jobs SET lease_until=0 WHERE id=?", (job.id,))
    reclaimed = queue.claim("w2")
    assert reclaimed is not None and reclaimed.id == job.id


def test_depth_counts_pending(services):
    queue = services.jobs
    queue.enqueue("index.refresh")
    queue.enqueue("model.retrain")
    assert queue.depth()["index.refresh"] == 1


def test_worker_processes_jobs(settings, services):
    processed: list[dict] = []

    def handler(payload):
        processed.append(payload)
        return {"handled": True}

    queue = JobQueue(services.db, settings)
    worker = Worker(queue, {"noop": handler}, settings)
    worker.start()
    try:
        queue.enqueue("noop", {"n": 1})
        deadline = time.time() + 5
        while time.time() < deadline and not processed:
            time.sleep(0.02)
    finally:
        worker.stop()
        worker.join(timeout=3)
    assert processed == [{"n": 1}]
    assert queue.list(status="done")


def test_worker_marks_unknown_kind_dead(settings, services):
    settings.job_max_attempts = 1
    queue = JobQueue(services.db, settings)
    worker = Worker(queue, {}, settings)
    worker.start()
    try:
        queue.enqueue("mystery")
        deadline = time.time() + 5
        while time.time() < deadline and not queue.dead_letters():
            time.sleep(0.02)
    finally:
        worker.stop()
        worker.join(timeout=3)
    assert queue.dead_letters()[0]["last_error"].startswith("未知任务类型")


def test_worker_retries_then_dead(settings, services):
    def handler(_payload):
        raise RuntimeError("nope")

    queue = JobQueue(services.db, settings)
    settings.job_max_attempts = 2
    settings.job_backoff_base_ms = 1
    worker = Worker(queue, {"boom": handler}, settings)
    worker.start()
    try:
        queue.enqueue("boom")
        deadline = time.time() + 6
        while time.time() < deadline and not queue.dead_letters():
            time.sleep(0.02)
    finally:
        worker.stop()
        worker.join(timeout=3)
    assert queue.dead_letters()[0]["attempts"] == 2
    assert "nope" in queue.dead_letters()[0]["last_error"]
