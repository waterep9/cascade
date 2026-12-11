"""异步任务队列：索引重建、模型重训、护栏巡检。

单机 SQLite 上做队列的关键是「空轮询不能进写事务」——否则 worker 每秒上千次
空 BEGIN IMMEDIATE 会把在线读请求的写锁全抢走（历史项目实测吞吐掉到 1/25）。
因此轮询先做一次读、确认有到期任务才升级为写事务认领。

可靠性三件套：租约（lease）+ 心跳续租 + 指数退避 + 死信；重放死信会重置尝试
次数并立即变为可见。
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable

from .config import Settings
from .db import Database
from .metrics import METRICS
from .util import canonical, now_ms

JOB_STATUS = ("pending", "running", "done", "dead")


@dataclass
class Job:
    id: int
    kind: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int


class JobQueue:
    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def enqueue(self, kind: str, payload: dict[str, Any] | None = None, *,
                dedup_key: str | None = None, delay_ms: int = 0) -> int | None:
        moment = now_ms()
        with self.db.write() as conn:
            if dedup_key:
                existing = conn.execute(
                    "SELECT id FROM jobs WHERE dedup_key=? AND status IN ('pending','running')", (dedup_key,)
                ).fetchone()
                if existing is not None:
                    return None
            cursor = conn.execute(
                """INSERT INTO jobs(kind, payload, dedup_key, status, attempts, max_attempts,
                                    visible_at, created_at, updated_at)
                   VALUES (?,?,?, 'pending', 0, ?, ?, ?, ?)""",
                (kind, canonical(payload or {}), dedup_key, self.settings.job_max_attempts,
                 moment + delay_ms, moment, moment),
            )
            return int(cursor.lastrowid)

    def _has_due(self, moment: int) -> bool:
        row = self.db.query_one(
            """SELECT 1 FROM jobs
               WHERE (status='pending' AND visible_at<=?)
                  OR (status='running' AND lease_until<?) LIMIT 1""",
            (moment, moment),
        )
        return row is not None

    def claim(self, worker: str) -> Job | None:
        moment = now_ms()
        if not self._has_due(moment):
            return None
        with self.db.write() as conn:
            row = conn.execute(
                """SELECT * FROM jobs
                   WHERE (status='pending' AND visible_at<=?)
                      OR (status='running' AND lease_until<?)
                   ORDER BY id LIMIT 1""",
                (moment, moment),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """UPDATE jobs SET status='running', attempts=attempts+1, lease_until=?,
                                   worker=?, updated_at=? WHERE id=?""",
                (moment + self.settings.job_lease_ms, worker, moment, row["id"]),
            )
        return Job(id=int(row["id"]), kind=row["kind"], payload=json.loads(row["payload"]),
                   attempts=int(row["attempts"]) + 1, max_attempts=int(row["max_attempts"]))

    def heartbeat(self, job_id: int) -> None:
        with self.db.write() as conn:
            conn.execute("UPDATE jobs SET lease_until=? WHERE id=? AND status='running'",
                         (now_ms() + self.settings.job_lease_ms, job_id))

    def complete(self, job_id: int, result: dict[str, Any] | None = None) -> None:
        with self.db.write() as conn:
            conn.execute(
                "UPDATE jobs SET status='done', lease_until=0, result=?, updated_at=? WHERE id=?",
                (canonical(result or {}), now_ms(), job_id),
            )

    def fail(self, job_id: int, error: str) -> None:
        moment = now_ms()
        with self.db.write() as conn:
            row = conn.execute("SELECT kind, attempts, max_attempts FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return
            attempts = int(row["attempts"])
            if attempts >= int(row["max_attempts"]):
                conn.execute(
                    "UPDATE jobs SET status='dead', lease_until=0, last_error=?, updated_at=? WHERE id=?",
                    (error[:2000], moment, job_id),
                )
                METRICS.jobs.inc(kind=row["kind"], status="dead")
                return
            backoff = self.settings.job_backoff_base_ms * (2 ** max(0, attempts - 1))
            conn.execute(
                """UPDATE jobs SET status='pending', visible_at=?, lease_until=0,
                                   last_error=?, updated_at=? WHERE id=?""",
                (moment + backoff, error[:2000], moment, job_id),
            )

    def replay(self, job_id: int) -> Job:
        with self.db.write() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                from .errors import NotFound

                raise NotFound("任务不存在", detail={"job_id": job_id})
            conn.execute(
                """UPDATE jobs SET status='pending', attempts=0, visible_at=?, lease_until=0,
                                   last_error='', updated_at=? WHERE id=?""",
                (now_ms(), now_ms(), job_id),
            )
        return Job(id=job_id, kind=row["kind"], payload=json.loads(row["payload"]), attempts=0,
                   max_attempts=int(row["max_attempts"]))

    def list(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if status:
            rows = self.db.query("SELECT * FROM jobs WHERE status=? ORDER BY id DESC LIMIT ?", (status, limit))
        else:
            rows = self.db.query("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
        return [
            {
                "job_id": int(row["id"]),
                "kind": row["kind"],
                "status": row["status"],
                "attempts": int(row["attempts"]),
                "max_attempts": int(row["max_attempts"]),
                "payload": json.loads(row["payload"]),
                "result": json.loads(row["result"] or "{}"),
                "last_error": row["last_error"],
                "visible_at": int(row["visible_at"]),
                "updated_at": int(row["updated_at"]),
            }
            for row in rows
        ]

    def depth(self) -> dict[str, int]:
        rows = self.db.query("SELECT kind, COUNT(*) AS n FROM jobs WHERE status IN ('pending','running') GROUP BY kind")
        out = {row["kind"]: int(row["n"]) for row in rows}
        for kind, count in out.items():
            METRICS.queue_depth.set(float(count), kind=kind)
        return out

    def dead_letters(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.list(status="dead", limit=limit)


class Worker(threading.Thread):
    """单线程 worker：任务串行执行，避免与在线写路径抢 SQLite 锁。"""

    def __init__(self, queue: JobQueue, handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
                 settings: Settings, maintenance: Callable[[], None] | None = None) -> None:
        super().__init__(name="cascade-worker", daemon=True)
        self.queue = queue
        self.handlers = handlers
        self.settings = settings
        self.maintenance = maintenance
        self._stop_event = threading.Event()
        self._last_maintenance = 0.0
        self.last_error: str | None = None
        self.processed = 0

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self.queue.claim(self.name)
            except Exception:  # noqa: BLE001
                self.last_error = traceback.format_exc(limit=3)
                job = None
            if job is None:
                self._maybe_maintenance()
                self._stop_event.wait(self.settings.worker_poll_ms / 1000.0)
                continue
            handler = self.handlers.get(job.kind)
            if handler is None:
                self.queue.fail(job.id, f"未知任务类型: {job.kind}")
                continue
            try:
                result = handler(job.payload)
                self.queue.complete(job.id, result)
                METRICS.jobs.inc(kind=job.kind, status="done")
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.queue.fail(job.id, f"{type(exc).__name__}: {exc}")
                METRICS.jobs.inc(kind=job.kind, status="retry")
            self.processed += 1
            time.sleep(0)

    def _maybe_maintenance(self) -> None:
        if self.maintenance is None:
            return
        now = time.monotonic()
        if now - self._last_maintenance < 5.0:
            return
        self._last_maintenance = now
        try:
            self.maintenance()
        except Exception:  # noqa: BLE001
            self.last_error = traceback.format_exc(limit=3)
