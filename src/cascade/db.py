"""SQLite 访问层。

三条硬规则（都有历史事故背书）：
1. ``journal_mode=WAL`` 只在初始化时设一次，避免每次连接触发元数据写；
2. ``synchronous=NORMAL`` 必须**逐连接**设置，否则每个 commit 都 fsync；
3. 写操作走进程级重入锁 + ``BEGIN IMMEDIATE``，把 SQLite 的 busy 退避
   （实测能把 p99 拉到 900ms 以上）换成排队，延迟可预测。
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id            TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    category      TEXT NOT NULL,
    tags          TEXT NOT NULL DEFAULT '[]',
    price_cents   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'active',
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_items_cat ON items(category, status);
CREATE INDEX IF NOT EXISTS ix_items_created ON items(status, created_at DESC);

CREATE TABLE IF NOT EXISTS users (
    id          TEXT PRIMARY KEY,
    segment     TEXT NOT NULL DEFAULT 'organic',
    created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id      TEXT PRIMARY KEY,
    digest      TEXT NOT NULL,
    name        TEXT NOT NULL,
    scopes      TEXT NOT NULL,
    created_at  INTEGER NOT NULL,
    revoked     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS audit_log (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         INTEGER NOT NULL,
    actor      TEXT NOT NULL,
    action     TEXT NOT NULL,
    target     TEXT NOT NULL DEFAULT '',
    detail     TEXT NOT NULL DEFAULT '',
    prev_hash  TEXT NOT NULL,
    hash       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    impression_id  TEXT NOT NULL,
    type           TEXT NOT NULL,
    user_id        TEXT NOT NULL,
    item_id        TEXT NOT NULL,
    ts             INTEGER NOT NULL,
    request_id     TEXT NOT NULL DEFAULT '',
    surface        TEXT NOT NULL DEFAULT '',
    position       INTEGER NOT NULL DEFAULT 0,
    variant        TEXT NOT NULL DEFAULT '',
    source         TEXT NOT NULL DEFAULT '',
    meta           TEXT NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_events_imp_type ON events(impression_id, type);
CREATE INDEX IF NOT EXISTS ix_events_user_ts ON events(user_id, ts DESC);
CREATE INDEX IF NOT EXISTS ix_events_item_ts ON events(item_id, ts DESC);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS item_buckets (
    item_id      TEXT NOT NULL,
    bucket_ts    INTEGER NOT NULL,
    impressions  INTEGER NOT NULL DEFAULT 0,
    clicks       INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (item_id, bucket_ts)
);

CREATE TABLE IF NOT EXISTS item_totals (
    item_id      TEXT PRIMARY KEY,
    impressions  INTEGER NOT NULL DEFAULT 0,
    clicks       INTEGER NOT NULL DEFAULT 0,
    updated_at   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    layer        TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'draft',
    traffic_pct  REAL NOT NULL DEFAULT 10.0,
    salt         TEXT NOT NULL,
    variants     TEXT NOT NULL,
    config       TEXT NOT NULL DEFAULT '{}',
    created_at   INTEGER NOT NULL,
    started_at   INTEGER,
    stopped_at   INTEGER,
    stop_reason  TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_exp_layer_status ON experiments(layer, status);

CREATE TABLE IF NOT EXISTS model_versions (
    version       INTEGER PRIMARY KEY AUTOINCREMENT,
    spec_hash     TEXT NOT NULL,
    weights       TEXT NOT NULL,
    metrics       TEXT NOT NULL DEFAULT '{}',
    train_rows    INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'candidate',
    created_at    INTEGER NOT NULL,
    activated_at  INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_model_active ON model_versions(status) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    kind         TEXT NOT NULL,
    payload      TEXT NOT NULL DEFAULT '{}',
    dedup_key    TEXT,
    status       TEXT NOT NULL DEFAULT 'pending',
    attempts     INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    visible_at   INTEGER NOT NULL DEFAULT 0,
    lease_until  INTEGER NOT NULL DEFAULT 0,
    worker       TEXT NOT NULL DEFAULT '',
    result       TEXT NOT NULL DEFAULT '',
    last_error   TEXT NOT NULL DEFAULT '',
    created_at   INTEGER NOT NULL,
    updated_at   INTEGER NOT NULL
);
-- 去重键只在「未完成」时唯一：任务进入 done 后同键可以再次入队
CREATE UNIQUE INDEX IF NOT EXISTS ux_jobs_dedup
    ON jobs(dedup_key) WHERE dedup_key IS NOT NULL AND status IN ('pending','running');
CREATE INDEX IF NOT EXISTS ix_jobs_due ON jobs(status, visible_at);
"""


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = self.connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
        finally:
            conn.close()

    # ------------------------------------------------------------------ 连接
    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path,
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def conn(self) -> sqlite3.Connection:
        existing = getattr(self._local, "conn", None)
        if existing is None:
            existing = self.connect()
            self._local.conn = existing
        return existing

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------ 事务
    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        yield self.conn()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self.conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            else:
                conn.execute("COMMIT")

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        return list(self.conn().execute(sql, params).fetchall())

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        return self.conn().execute(sql, params).fetchone()


def rowdict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}
