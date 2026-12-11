"""物品与用户目录（领域边界：只负责「有什么」，不做任何排序/召回逻辑）。

目录是推荐的静态侧输入：物品的类目与标签构成内容召回的基础，创建时间构成
新鲜度特征，状态决定是否可被推荐。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, Iterable

from .db import Database, rowdict
from .errors import Conflict, NotFound, ValidationFailed
from .util import now_ms

ITEM_STATUS = ("active", "hidden", "archived")


@dataclass(frozen=True)
class Item:
    id: str
    title: str
    category: str
    tags: tuple[str, ...]
    price_cents: int
    status: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.id,
            "title": self.title,
            "category": self.category,
            "tags": list(self.tags),
            "price_cents": self.price_cents,
            "status": self.status,
            "created_at": self.created_at,
        }


def _clean_tags(tags: Iterable[str] | None) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str):
        raise ValidationFailed("tags 必须是字符串数组")
    out: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str):
            raise ValidationFailed("tags 必须是字符串数组")
        text = tag.strip()
        if not text:
            continue
        if len(text) > 40:
            raise ValidationFailed("单个标签长度不能超过 40")
        if text not in seen:
            seen.add(text)
            out.append(text)
    if len(out) > 20:
        raise ValidationFailed("标签数量不能超过 20")
    return tuple(out)


def _row_to_item(row) -> Item:
    return Item(
        id=row["id"],
        title=row["title"],
        category=row["category"],
        tags=tuple(json.loads(row["tags"])),
        price_cents=int(row["price_cents"]),
        status=row["status"],
        created_at=int(row["created_at"]),
    )


class CatalogService:
    def __init__(self, db: Database) -> None:
        self.db = db
        # 用户存在性缓存：推荐接口每次都会 ensure_user，若每次都开写事务，在线
        # 读请求会排队抢进程级写锁（实测 16 并发下 p99 翻倍）。用户一旦创建就
        # 不会消失，因此这份缓存只需单调增长，无需失效。
        self._users: dict[str, str] = {}
        self._users_lock = threading.Lock()
        self._users_limit = 200_000

    # ---------------------------------------------------------------- 物品
    def upsert_item(self, payload: dict[str, Any], *, actor: str = "system",
                    audit=None) -> tuple[Item, bool]:
        item_id = str(payload.get("item_id") or payload.get("id") or "").strip()
        if not item_id:
            raise ValidationFailed("item_id 必填")
        if len(item_id) > 64:
            raise ValidationFailed("item_id 长度不能超过 64")
        title = str(payload.get("title") or "").strip()
        if not title:
            raise ValidationFailed("title 必填")
        category = str(payload.get("category") or "").strip()
        if not category:
            raise ValidationFailed("category 必填")
        tags = _clean_tags(payload.get("tags"))
        price = payload.get("price_cents", 0)
        if not isinstance(price, int) or price < 0:
            raise ValidationFailed("price_cents 必须是非负整数")
        status = str(payload.get("status") or "active")
        if status not in ITEM_STATUS:
            raise ValidationFailed("status 取值非法", detail={"allowed": list(ITEM_STATUS)})
        ts = now_ms()
        # 允许导入历史物品（created_at 由调用方指定），过期时间只用于新鲜度特征
        declared_created = payload.get("created_at")
        if declared_created is not None:
            if not isinstance(declared_created, int) or declared_created <= 0:
                raise ValidationFailed("created_at 必须是正整数毫秒时间戳")
            if declared_created > ts + 300_000:
                raise ValidationFailed("created_at 不能在未来")
        with self.db.write() as conn:
            existing = conn.execute("SELECT created_at FROM items WHERE id=?", (item_id,)).fetchone()
            if existing:
                created = int(existing["created_at"])
            elif declared_created is not None:
                created = int(declared_created)
            else:
                created = ts
            conn.execute(
                """INSERT INTO items(id, title, category, tags, price_cents, status, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                     title=excluded.title, category=excluded.category, tags=excluded.tags,
                     price_cents=excluded.price_cents, status=excluded.status, updated_at=excluded.updated_at""",
                (item_id, title, category, json.dumps(list(tags), ensure_ascii=False), price, status, created, ts),
            )
            if audit is not None:
                audit.append(conn, actor, "item.upsert" if existing else "item.create", item_id,
                             {"category": category, "status": status})
        row = self.db.query_one("SELECT * FROM items WHERE id=?", (item_id,))
        assert row is not None
        return _row_to_item(row), existing is None

    def bulk_upsert(self, items: Iterable[dict[str, Any]]) -> dict[str, int]:
        created = 0
        updated = 0
        for payload in items:
            _, is_new = self.upsert_item(payload)
            if is_new:
                created += 1
            else:
                updated += 1
        return {"created": created, "updated": updated}

    def get(self, item_id: str) -> Item:
        row = self.db.query_one("SELECT * FROM items WHERE id=?", (item_id,))
        if row is None:
            raise NotFound("物品不存在", detail={"item_id": item_id})
        return _row_to_item(row)

    def find(self, item_id: str) -> Item | None:
        row = self.db.query_one("SELECT * FROM items WHERE id=?", (item_id,))
        return _row_to_item(row) if row else None

    def list(self, *, category: str | None = None, status: str | None = "active",
             limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if category:
            clauses.append("category = ?")
            params.append(category)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        total_row = self.db.query_one(f"SELECT COUNT(*) AS c FROM items {where}", tuple(params))
        rows = self.db.query(
            f"SELECT * FROM items {where} ORDER BY created_at DESC, id LIMIT ? OFFSET ?",
            tuple(params) + (limit, offset),
        )
        return {
            "total": int(total_row["c"]) if total_row else 0,
            "limit": limit,
            "offset": offset,
            "items": [item.to_dict() for item in (_row_to_item(row) for row in rows)],
        }

    def set_status(self, item_id: str, status: str, *, actor: str = "system", audit=None) -> Item:
        if status not in ITEM_STATUS:
            raise ValidationFailed("status 取值非法", detail={"allowed": list(ITEM_STATUS)})
        with self.db.write() as conn:
            cursor = conn.execute("UPDATE items SET status=?, updated_at=? WHERE id=?", (status, now_ms(), item_id))
            if cursor.rowcount == 0:
                raise NotFound("物品不存在", detail={"item_id": item_id})
            if audit is not None:
                audit.append(conn, actor, "item.status", item_id, {"status": status})
        return self.get(item_id)

    def categories(self) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT category, COUNT(*) AS n FROM items WHERE status='active' GROUP BY category ORDER BY n DESC"
        )
        return [{"category": row["category"], "items": int(row["n"])} for row in rows]

    def counts(self) -> dict[str, int]:
        rows = self.db.query("SELECT status, COUNT(*) AS n FROM items GROUP BY status")
        out = {row["status"]: int(row["n"]) for row in rows}
        out["total"] = sum(out.values())
        return out

    # ---------------------------------------------------------------- 用户
    def ensure_user(self, user_id: str, segment: str = "organic") -> dict[str, Any]:
        user_id = str(user_id or "").strip()
        if not user_id or len(user_id) > 64:
            raise ValidationFailed("user_id 非法")
        with self._users_lock:
            cached_segment = self._users.get(user_id)
        if cached_segment is not None:
            return {"user_id": user_id, "segment": cached_segment, "created": False}
        with self.db.write() as conn:
            existing = conn.execute("SELECT id, segment, created_at FROM users WHERE id=?", (user_id,)).fetchone()
            if existing is None:
                conn.execute("INSERT INTO users(id, segment, created_at) VALUES (?,?,?)",
                             (user_id, segment, now_ms()))
                payload = {"user_id": user_id, "segment": segment, "created": True}
            else:
                payload = {"user_id": user_id, "segment": existing["segment"], "created": False}
        self._remember_user(user_id, payload["segment"])
        return payload

    def _remember_user(self, user_id: str, segment: str) -> None:
        with self._users_lock:
            if len(self._users) >= self._users_limit:
                # 粗粒度回收：超过上限直接清空，避免无界增长（重建成本只是几次查库）
                self._users.clear()
            self._users[user_id] = segment

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        row = rowdict(self.db.query_one("SELECT * FROM users WHERE id=?", (user_id,)))
        return row

    def items_by_ids(self, ids: Iterable[str]) -> dict[str, Item]:
        wanted = list(dict.fromkeys(ids))
        if not wanted:
            return {}
        out: dict[str, Item] = {}
        for chunk_start in range(0, len(wanted), 400):
            chunk = wanted[chunk_start : chunk_start + 400]
            placeholders = ",".join("?" * len(chunk))
            rows = self.db.query(f"SELECT * FROM items WHERE id IN ({placeholders})", tuple(chunk))
            for row in rows:
                item = _row_to_item(row)
                out[item.id] = item
        return out

    def require_unique_id(self, item_id: str) -> None:
        if self.find(item_id) is not None:
            raise Conflict("item_id 已存在", detail={"item_id": item_id})
