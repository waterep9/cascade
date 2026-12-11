"""反馈闭环：曝光/点击摄入、幂等与在线统计。

幂等键是 ``(impression_id, type)``：重传、客户端重试、回执重复都不会把 CTR 翻倍。
统计落两级——小时桶（可回溯趋势）与累计表（在线打分只读这一张），两者在同一
写事务里更新，因此不会出现「桶里有点击、累计里没有」的漂移。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import Settings
from .db import Database
from .metrics import METRICS
from .util import MS_PER_DAY, clamp01, now_ms

EVENT_TYPES = ("impression", "click", "detail", "dislike")
CLICK_LIKE = ("click", "detail")
MAX_EVENT_AGE_MS = 90 * MS_PER_DAY
FUTURE_TOLERANCE_MS = 5 * 60_000
BUCKET_MS = 3_600_000


@dataclass
class UserProfile:
    user_id: str
    clicks: int = 0
    details: int = 0
    impressions: int = 0
    distinct_items: int = 0
    last_ts: int = 0
    categories: dict[str, float] = field(default_factory=dict)
    tags: dict[str, float] = field(default_factory=dict)
    recent_items: tuple[str, ...] = ()

    def category_share(self, category: str) -> float:
        if not self.categories:
            return 0.0
        return clamp01(self.categories.get(category, 0.0) / sum(self.categories.values()))

    def tag_affinity(self, tags: Iterable[str]) -> float:
        if not self.tags:
            return 0.0
        total = sum(self.tags.values()) or 1.0
        hit = sum(self.tags.get(tag, 0.0) for tag in tags)
        return clamp01(hit / total * 2.0)


class FeedbackService:
    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self._stats: dict[str, tuple[int, int]] = {}
        self._stats_at = 0
        self._dirty = True
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 写入
    def ingest(self, events: Iterable[dict[str, Any]], *, actor: str = "system", audit=None) -> dict[str, Any]:
        moment = now_ms()
        accepted = 0
        duplicates = 0
        invalid = 0
        rejected: list[dict[str, Any]] = []
        attributed = 0
        touched_items: set[str] = set()
        with self.db.write() as conn:
            for index, raw in enumerate(events):
                if not isinstance(raw, dict):
                    invalid += 1
                    rejected.append({"index": index, "reason": "not_object"})
                    continue
                parsed, reason = self._validate(raw, moment)
                if parsed is None:
                    invalid += 1
                    rejected.append({"index": index, "reason": reason or "invalid"})
                    continue
                cursor = conn.execute(
                    """INSERT OR IGNORE INTO events
                       (impression_id, type, user_id, item_id, ts, request_id, surface, position, variant, source, meta)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (parsed["impression_id"], parsed["type"], parsed["user_id"], parsed["item_id"],
                     parsed["ts"], parsed["request_id"], parsed["surface"], parsed["position"],
                     parsed["variant"], parsed["source"], parsed["meta"]),
                )
                if cursor.rowcount == 0:
                    duplicates += 1
                    METRICS.feedback_total.inc(type=parsed["type"], result="duplicate")
                    continue
                accepted += 1
                METRICS.feedback_total.inc(type=parsed["type"], result="accepted")
                if parsed["type"] == "impression":
                    self._bump(conn, parsed["item_id"], parsed["ts"], impressions=1, clicks=0)
                    touched_items.add(parsed["item_id"])
                elif parsed["type"] == "click":
                    self._bump(conn, parsed["item_id"], parsed["ts"], impressions=0, clicks=1)
                    touched_items.add(parsed["item_id"])
                    exists = conn.execute(
                        "SELECT 1 FROM events WHERE impression_id=? AND type='impression' AND ts<=? LIMIT 1",
                        (parsed["impression_id"], parsed["ts"]),
                    ).fetchone()
                    if exists:
                        attributed += 1
            if audit is not None and (accepted or invalid):
                audit.append(conn, actor, "feedback.ingest", "batch",
                             {"accepted": accepted, "duplicates": duplicates, "invalid": invalid})
        if accepted:
            self.invalidate()
        return {
            "accepted": accepted,
            "duplicates": duplicates,
            "invalid": invalid,
            "attributed_clicks": attributed,
            "rejected": rejected[:20],
            "items_touched": len(touched_items),
        }

    @staticmethod
    def _validate(raw: dict[str, Any], moment: int) -> tuple[dict[str, Any] | None, str | None]:
        impression_id = str(raw.get("impression_id") or "").strip()
        if not impression_id or len(impression_id) > 128:
            return None, "impression_id 缺失或过长"
        event_type = str(raw.get("type") or "").strip()
        if event_type not in EVENT_TYPES:
            return None, "type 非法"
        user_id = str(raw.get("user_id") or "").strip()
        item_id = str(raw.get("item_id") or "").strip()
        if not user_id or not item_id:
            return None, "user_id/item_id 必填"
        ts = raw.get("ts")
        if ts is None:
            ts = moment
        try:
            ts = int(ts)
        except (TypeError, ValueError):
            return None, "ts 非整数"
        if ts > moment + FUTURE_TOLERANCE_MS:
            return None, "ts 超过容忍的未来时间"
        if ts < moment - MAX_EVENT_AGE_MS:
            return None, "ts 过期"
        position = raw.get("position") or 0
        try:
            position = max(0, int(position))
        except (TypeError, ValueError):
            return None, "position 非整数"
        meta = raw.get("meta") or {}
        if not isinstance(meta, dict):
            return None, "meta 必须是对象"
        return {
            "impression_id": impression_id,
            "type": event_type,
            "user_id": user_id,
            "item_id": item_id,
            "ts": ts,
            "request_id": str(raw.get("request_id") or "")[:64],
            "surface": str(raw.get("surface") or "")[:32],
            "position": position,
            # 多层实验并行时这里是 ``exp_a=x,exp_b=y`` 复合串，32 字符会把它截断，
            # 导致第二个实验的变体名对不上（报告恒为 0），因此留足 256。
            "variant": str(raw.get("variant") or "")[:256],
            "source": str(raw.get("source") or "")[:32],
            "meta": json.dumps(meta, ensure_ascii=False, sort_keys=True),
        }, None

    @staticmethod
    def _bump(conn, item_id: str, ts: int, *, impressions: int, clicks: int) -> None:
        bucket = (ts // BUCKET_MS) * BUCKET_MS
        conn.execute(
            """INSERT INTO item_buckets(item_id, bucket_ts, impressions, clicks) VALUES (?,?,?,?)
               ON CONFLICT(item_id, bucket_ts) DO UPDATE SET
                 impressions = impressions + excluded.impressions,
                 clicks = clicks + excluded.clicks""",
            (item_id, bucket, impressions, clicks),
        )
        conn.execute(
            """INSERT INTO item_totals(item_id, impressions, clicks, updated_at) VALUES (?,?,?,?)
               ON CONFLICT(item_id) DO UPDATE SET
                 impressions = impressions + excluded.impressions,
                 clicks = clicks + excluded.clicks,
                 updated_at = excluded.updated_at""",
            (item_id, impressions, clicks, now_ms()),
        )

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True

    # ---------------------------------------------------------------- 读取
    def item_stats(self) -> dict[str, tuple[int, int]]:
        """(impressions, clicks)，短 TTL 缓存：反馈写入后最多 3s 生效。"""
        with self._lock:
            stale = self._dirty or (now_ms() - self._stats_at) > self.settings.stats_cache_ttl_ms
            if not stale:
                return self._stats
        rows = self.db.query("SELECT item_id, impressions, clicks FROM item_totals")
        stats = {row["item_id"]: (int(row["impressions"]), int(row["clicks"])) for row in rows}
        with self._lock:
            self._stats = stats
            self._stats_at = now_ms()
            self._dirty = False
        return stats

    def item_stats_for(self, item_ids: Iterable[str]) -> dict[str, tuple[int, int]]:
        all_stats = self.item_stats()
        return {item_id: all_stats.get(item_id, (0, 0)) for item_id in item_ids}

    def user_profile(self, user_id: str, now: int | None = None) -> UserProfile:
        moment = now if now is not None else now_ms()
        since = moment - self.settings.profile_window_ms
        rows = self.db.query(
            """SELECT e.item_id, e.type, e.ts, i.category, i.tags
               FROM events e JOIN items i ON i.id = e.item_id
               WHERE e.user_id=? AND e.type IN ('click','detail','impression') AND e.ts>=?
               ORDER BY e.ts DESC LIMIT 400""",
            (user_id, since),
        )
        profile = UserProfile(user_id=user_id)
        recent: list[str] = []
        seen: set[str] = set()
        for row in rows:
            event_type = row["type"]
            if event_type == "impression":
                profile.impressions += 1
                continue
            weight = 3.0 if event_type == "click" else 1.5
            if event_type == "click":
                profile.clicks += 1
            else:
                profile.details += 1
            profile.categories[row["category"]] = profile.categories.get(row["category"], 0.0) + weight
            for tag in json.loads(row["tags"]):
                profile.tags[tag] = profile.tags.get(tag, 0.0) + weight
            profile.last_ts = max(profile.last_ts, int(row["ts"]))
            if event_type == "click" and row["item_id"] not in seen:
                seen.add(row["item_id"])
                recent.append(row["item_id"])
            profile.distinct_items = len(seen)
        profile.recent_items = tuple(recent[:30])
        return profile

    def recent_clicked(self, user_id: str, limit: int = 30, now: int | None = None) -> list[tuple[str, int]]:
        moment = now if now is not None else now_ms()
        since = moment - self.settings.click_history_ms
        rows = self.db.query(
            """SELECT item_id, MAX(ts) AS ts FROM events
               WHERE user_id=? AND type='click' AND ts>=? GROUP BY item_id ORDER BY ts DESC LIMIT ?""",
            (user_id, since, limit),
        )
        return [(row["item_id"], int(row["ts"])) for row in rows]

    def recent_impressed(self, user_id: str, limit: int = 500, now: int | None = None) -> set[str]:
        moment = now if now is not None else now_ms()
        since = moment - self.settings.impression_dedup_ms
        rows = self.db.query(
            """SELECT item_id FROM events WHERE user_id=? AND type='impression' AND ts>=?
               GROUP BY item_id LIMIT ?""",
            (user_id, since, limit),
        )
        return {row["item_id"] for row in rows}

    def user_counts(self, user_id: str) -> tuple[int, int]:
        row = self.db.query_one(
            """SELECT
                 SUM(CASE WHEN type='impression' THEN 1 ELSE 0 END) AS impressions,
                 SUM(CASE WHEN type='click' THEN 1 ELSE 0 END) AS clicks
               FROM events WHERE user_id=?""",
            (user_id,),
        )
        if row is None:
            return 0, 0
        return int(row["impressions"] or 0), int(row["clicks"] or 0)

    def overview(self, now: int | None = None) -> dict[str, Any]:
        moment = now if now is not None else now_ms()
        by_type = {
            row["type"]: int(row["n"])
            for row in self.db.query("SELECT type, COUNT(*) AS n FROM events GROUP BY type")
        }
        totals = self.db.query_one(
            "SELECT COALESCE(SUM(impressions),0) AS i, COALESCE(SUM(clicks),0) AS c FROM item_totals"
        )
        impressions = int(totals["i"]) if totals else 0
        clicks = int(totals["c"]) if totals else 0
        active_users = self.db.query_one(
            "SELECT COUNT(DISTINCT user_id) AS n FROM events WHERE ts>=?", (moment - MS_PER_DAY,)
        )
        recent = self.db.query_one("SELECT COUNT(*) AS n FROM events WHERE ts>=?", (moment - MS_PER_DAY,))
        top = self.db.query(
            "SELECT item_id, impressions, clicks FROM item_totals ORDER BY clicks DESC, impressions DESC LIMIT 8"
        )
        return {
            "events_by_type": by_type,
            "events_total": sum(by_type.values()),
            "events_24h": int(recent["n"]) if recent else 0,
            "active_users_24h": int(active_users["n"]) if active_users else 0,
            "impressions": impressions,
            "clicks": clicks,
            "ctr": round(clicks / impressions, 4) if impressions else 0.0,
            "top_items": [
                {
                    "item_id": row["item_id"],
                    "impressions": int(row["impressions"]),
                    "clicks": int(row["clicks"]),
                    "ctr": round(int(row["clicks"]) / int(row["impressions"]), 4) if int(row["impressions"]) else 0.0,
                }
                for row in top
            ],
        }

    def bucket_series(self, item_id: str, hours: int = 24, now: int | None = None) -> list[dict[str, Any]]:
        moment = now if now is not None else now_ms()
        since = (moment // BUCKET_MS) * BUCKET_MS - hours * BUCKET_MS
        rows = self.db.query(
            "SELECT bucket_ts, impressions, clicks FROM item_buckets WHERE item_id=? AND bucket_ts>=? ORDER BY bucket_ts",
            (item_id, since),
        )
        return [
            {"bucket_ts": int(row["bucket_ts"]), "impressions": int(row["impressions"]), "clicks": int(row["clicks"])}
            for row in rows
        ]
