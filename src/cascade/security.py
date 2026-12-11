"""鉴权、限流与防篡改审计。

设计取舍：
* API Key 只存 ``sha256(secret)``，库被读走也无法还原明文；key_id 与 secret 用
  ``.`` 分隔（历史项目用 ``_`` 分隔时 key_id 自带下划线导致全部 401）。
* 权限采用「或」语义：多权限路由只要命中其一即放行。
* 限流读 / 写两个独立令牌桶，避免大批量反馈（写）挤占在线推荐（读）的配额。
* 审计链不做重建后比对，直接对落库字符串求哈希，浮点/键序漂移不会误报。
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable

from .db import Database
from .errors import Forbidden, TooManyRequests, Unauthorized
from .metrics import METRICS
from .util import canonical, now_ms, sha256_hex

SCOPE_DESCRIPTIONS = {
    "recommend:read": "调用推荐接口",
    "feedback:write": "写入曝光/点击反馈",
    "catalog:read": "读取物品与用户目录",
    "catalog:write": "写入/更新物品",
    "experiment:admin": "创建、启停实验并读取报告",
    "model:admin": "训练、激活排序模型",
    "metrics:read": "读取指标与自检报告",
    "keys:admin": "签发与吊销 API Key",
}
ALL_SCOPES = tuple(SCOPE_DESCRIPTIONS)
READ_SCOPES = frozenset({"recommend:read", "catalog:read", "metrics:read"})
WRITE_SCOPES = frozenset({"feedback:write", "catalog:write", "experiment:admin", "model:admin", "keys:admin"})


@dataclass(frozen=True)
class Principal:
    key_id: str
    name: str
    scopes: frozenset[str] = field(default_factory=frozenset)

    def has(self, *required: str) -> bool:
        return any(scope in self.scopes for scope in required)


def require(principal: Principal, *scopes: str) -> None:
    if not principal.has(*scopes):
        METRICS.auth_failures.inc(reason="scope")
        raise Forbidden(
            "当前 API Key 缺少所需权限",
            detail={"required_any": list(scopes), "granted": sorted(principal.scopes)},
        )


def new_key_id() -> str:
    return "k" + secrets.token_hex(6)


def issue_key(db: Database, name: str, scopes: Iterable[str], *, actor: str = "system") -> dict[str, str]:
    scope_list = sorted({s for s in scopes})
    unknown = [s for s in scope_list if s not in ALL_SCOPES]
    if unknown:
        raise Forbidden("未知权限", detail={"unknown": unknown})
    key_id = new_key_id()
    secret = secrets.token_urlsafe(24)
    token = f"ck_{key_id}.{secret}"
    with db.write() as conn:
        conn.execute(
            "INSERT INTO api_keys(key_id, digest, name, scopes, created_at) VALUES (?,?,?,?,?)",
            (key_id, sha256_hex(secret), name, canonical(scope_list), now_ms()),
        )
        AuditLog(db).append(conn, actor, "key.issue", key_id, {"name": name, "scopes": scope_list})
    return {"key_id": key_id, "token": token, "scopes": scope_list}


def revoke_key(db: Database, key_id: str, *, actor: str = "system") -> bool:
    with db.write() as conn:
        cursor = conn.execute("UPDATE api_keys SET revoked=1 WHERE key_id=? AND revoked=0", (key_id,))
        if cursor.rowcount == 0:
            return False
        AuditLog(db).append(conn, actor, "key.revoke", key_id, {})
    return True


def authenticate(db: Database, raw_token: str | None) -> Principal:
    if not raw_token:
        METRICS.auth_failures.inc(reason="missing")
        raise Unauthorized("缺少 X-API-Key 请求头")
    token = raw_token.strip()
    if not token.startswith("ck_") or "." not in token:
        METRICS.auth_failures.inc(reason="format")
        raise Unauthorized("API Key 格式非法")
    key_id, secret = token[3:].split(".", 1)
    row = db.query_one("SELECT key_id, digest, name, scopes, revoked FROM api_keys WHERE key_id=?", (key_id,))
    if row is None or row["revoked"]:
        METRICS.auth_failures.inc(reason="unknown")
        raise Unauthorized("API Key 无效")
    if not secrets.compare_digest(row["digest"], sha256_hex(secret)):
        METRICS.auth_failures.inc(reason="digest")
        raise Unauthorized("API Key 无效")
    return Principal(key_id=key_id, name=row["name"], scopes=frozenset(json.loads(row["scopes"])))


# --------------------------------------------------------------------- 限流
class TokenBucket:
    """经典令牌桶：容量 burst，速率 rps，按需惰性补充。"""

    __slots__ = ("capacity", "rate", "tokens", "updated", "lock")

    def __init__(self, capacity: float, rate: float) -> None:
        self.capacity = max(1.0, float(capacity))
        self.rate = max(0.001, float(rate))
        self.tokens = self.capacity
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def take(self, cost: float = 1.0, now: float | None = None) -> tuple[bool, float]:
        moment = time.monotonic() if now is None else now
        with self.lock:
            elapsed = max(0.0, moment - self.updated)
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.updated = moment
            if self.tokens >= cost:
                self.tokens -= cost
                return True, 0.0
            missing = cost - self.tokens
            return False, missing / self.rate


class RateLimiter:
    def __init__(self, read_rps: float, read_burst: int, write_rps: float, write_burst: int) -> None:
        self.read_rps = read_rps
        self.read_burst = read_burst
        self.write_rps = write_rps
        self.write_burst = write_burst
        self._buckets: dict[tuple[str, str], TokenBucket] = {}
        self._lock = threading.Lock()

    def _bucket(self, name: str, key: str) -> TokenBucket:
        with self._lock:
            bucket = self._buckets.get((name, key))
            if bucket is None:
                if name == "read":
                    bucket = TokenBucket(self.read_burst, self.read_rps)
                else:
                    bucket = TokenBucket(self.write_burst, self.write_rps)
                self._buckets[(name, key)] = bucket
            return bucket

    def take(self, name: str, key: str, cost: float = 1.0) -> None:
        ok, retry_after = self._bucket(name, key).take(cost)
        if not ok:
            METRICS.ratelimited.inc(bucket=name)
            raise TooManyRequests(
                "请求过于频繁",
                detail={"bucket": name, "retry_after_seconds": round(retry_after, 3)},
            )


def limiter_for(scopes: Iterable[str], settings) -> str:
    """按 Key 的权限集合决定走读桶还是写桶。"""
    scope_set = set(scopes)
    if scope_set & WRITE_SCOPES and not scope_set & {"recommend:read"}:
        return "write"
    return "read"


# --------------------------------------------------------------------- 审计
GENESIS = "0" * 64


class AuditLog:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _digest(prev_hash: str, ts: int, actor: str, action: str, target: str, detail: str) -> str:
        return sha256_hex(f"{prev_hash}|{ts}|{actor}|{action}|{target}|{detail}")

    def append(self, conn, actor: str, action: str, target: str, detail: dict) -> str:
        row = conn.execute("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = row["hash"] if row else GENESIS
        ts = now_ms()
        detail_text = canonical(detail)
        digest = self._digest(prev_hash, ts, actor, action, target, detail_text)
        cursor = conn.execute(
            "INSERT INTO audit_log(ts, actor, action, target, detail, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
            (ts, actor, action, target, detail_text, prev_hash, digest),
        )
        # seq 是 AUTOINCREMENT，直接拿 lastrowid 当条目数，避免每次追加都 COUNT(*) 全表扫
        if cursor.lastrowid is not None:
            METRICS.audit_entries.set(float(cursor.lastrowid))
        return digest

    def verify(self, limit: int | None = None) -> dict:
        sql = "SELECT seq, ts, actor, action, target, detail, prev_hash, hash FROM audit_log ORDER BY seq"
        rows = self.db.query(sql)
        if limit:
            rows = rows[-limit:]
        prev = GENESIS if not rows or rows[0]["seq"] == 1 else None
        if prev is None:
            first = self.db.query_one("SELECT hash FROM audit_log WHERE seq < ? ORDER BY seq DESC LIMIT 1",
                                      (rows[0]["seq"],))
            prev = first["hash"] if first else GENESIS
        checked = 0
        for row in rows:
            if row["prev_hash"] != prev:
                return {"ok": False, "checked": checked, "broken_at": row["seq"], "reason": "prev_hash_mismatch"}
            expected = self._digest(row["prev_hash"], row["ts"], row["actor"], row["action"],
                                    row["target"], row["detail"])
            if expected != row["hash"]:
                return {"ok": False, "checked": checked, "broken_at": row["seq"], "reason": "hash_mismatch"}
            prev = row["hash"]
            checked += 1
        return {"ok": True, "checked": checked, "head": prev if checked else GENESIS}
