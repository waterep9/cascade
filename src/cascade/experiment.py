"""在线分流实验（分层正交 + 层内互斥 + 护栏止损）。

架构取舍：
* **层内互斥、层间正交**。同一层只允许一个实验在跑（否则一个用户同时进两个
  策略组，无法归因）；不同层用不同 salt，用户在各层的桶相互独立，因此
  「召回层 A/B」与「重排层 A/B」可以同时进行而不会互相污染。
* **无状态分流**。桶号由 `(salt, user_id)` 哈希得出，不落表，所以任何一次
  曝光都能事后回放：只要知道当时的实验配置，就能算出同一个人会进哪个组。
* **配置注入而非开关桩**。变体的 config 会真正进入 pipeline（通道权重、
  多样性系数、探索比例），实验不是摆设。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from .db import Database
from .errors import Conflict, NotFound, ValidationFailed
from .metrics import METRICS
from .util import bucket_of, canonical, now_ms, percent

LAYERS = ("recall", "rank", "rerank")
STATUSES = ("draft", "running", "stopped")
MAX_VARIANTS = 4

DEFAULT_CONFIG: dict[str, Any] = {
    "channel_weights": {"i2i": 1.0, "profile": 1.0, "trending": 0.8, "explore": 0.5},
    "diversity_lambda": 0.35,
    "explore_ratio": 0.1,
    "similar_block": 0.8,
    "rank_mode": "model",  # model | heuristic
}


def merge_config(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    if not override:
        return out
    for key, value in override.items():
        if key in ("channel_weights", "business") and isinstance(value, dict):
            merged = dict(out.get(key) or {})
            merged.update(value)
            out[key] = merged
        else:
            out[key] = value
    return out


@dataclass(frozen=True)
class Assignment:
    layer: str
    experiment_id: str
    variant: str
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"layer": self.layer, "experiment_id": self.experiment_id, "variant": self.variant}


class ExperimentService:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._cache: list[dict[str, Any]] | None = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 管理
    def create(self, payload: dict[str, Any], *, actor: str = "system", audit=None) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        if not name or len(name) > 80:
            raise ValidationFailed("name 必填且不超过 80 字符")
        layer = str(payload.get("layer") or "").strip()
        if layer not in LAYERS:
            raise ValidationFailed("layer 非法", detail={"allowed": list(LAYERS)})
        traffic = float(payload.get("traffic_pct", 10.0))
        if not 0 < traffic <= 100:
            raise ValidationFailed("traffic_pct 必须在 (0, 100] 之间")
        variants = self._clean_variants(payload.get("variants"))
        base_config = payload.get("config") or {}
        if not isinstance(base_config, dict):
            raise ValidationFailed("config 必须是对象")
        exp_id = str(payload.get("experiment_id") or "").strip()
        if not exp_id:
            exp_id = f"exp_{now_ms():x}{bucket_of('id', name, 10_000):04d}"
        if len(exp_id) > 64:
            raise ValidationFailed("experiment_id 过长")
        salt = str(payload.get("salt") or exp_id)
        with self.db.write() as conn:
            if conn.execute("SELECT 1 FROM experiments WHERE id=?", (exp_id,)).fetchone():
                raise Conflict("experiment_id 已存在", detail={"experiment_id": exp_id})
            conn.execute(
                """INSERT INTO experiments(id, name, layer, status, traffic_pct, salt, variants, config, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (exp_id, name, layer, "draft", traffic, salt,
                 json.dumps(variants, ensure_ascii=False), canonical(base_config), now_ms()),
            )
            if audit is not None:
                audit.append(conn, actor, "experiment.create", exp_id,
                             {"layer": layer, "traffic_pct": traffic, "variants": [v["name"] for v in variants]})
        self._invalidate()
        return self.get(exp_id)

    @staticmethod
    def _clean_variants(raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_VARIANTS:
            raise ValidationFailed(f"variants 必须是 1..{MAX_VARIANTS} 个元素的数组")
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        total_weight = 0.0
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValidationFailed("variant 必须是对象")
            name = str(entry.get("name") or "").strip()
            if not name or len(name) > 40:
                raise ValidationFailed("variant.name 必填且不超过 40 字符")
            if name in seen:
                raise ValidationFailed("variant.name 重复")
            seen.add(name)
            weight = float(entry.get("weight", 1.0))
            if weight <= 0:
                raise ValidationFailed("variant.weight 必须为正")
            total_weight += weight
            config = entry.get("config") or {}
            if not isinstance(config, dict):
                raise ValidationFailed("variant.config 必须是对象")
            out.append({"name": name, "weight": weight, "config": config})
        if total_weight <= 0:
            raise ValidationFailed("variants 权重之和必须为正")
        return out

    def get(self, exp_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM experiments WHERE id=?", (exp_id,))
        if row is None:
            raise NotFound("实验不存在", detail={"experiment_id": exp_id})
        return self._row(row)

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            rows = self.db.query("SELECT * FROM experiments WHERE status=? ORDER BY created_at DESC", (status,))
        else:
            rows = self.db.query("SELECT * FROM experiments ORDER BY created_at DESC")
        return [self._row(row) for row in rows]

    @staticmethod
    def _row(row) -> dict[str, Any]:
        return {
            "experiment_id": row["id"],
            "name": row["name"],
            "layer": row["layer"],
            "status": row["status"],
            "traffic_pct": float(row["traffic_pct"]),
            "salt": row["salt"],
            "variants": json.loads(row["variants"]),
            "config": json.loads(row["config"]),
            "created_at": int(row["created_at"]),
            "started_at": int(row["started_at"]) if row["started_at"] else None,
            "stopped_at": int(row["stopped_at"]) if row["stopped_at"] else None,
            "stop_reason": row["stop_reason"],
        }

    def start(self, exp_id: str, *, actor: str = "system", audit=None) -> dict[str, Any]:
        with self.db.write() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone()
            if row is None:
                raise NotFound("实验不存在", detail={"experiment_id": exp_id})
            if row["status"] == "running":
                return self._row(row)
            other = conn.execute(
                "SELECT id FROM experiments WHERE layer=? AND status='running' AND id<>? LIMIT 1",
                (row["layer"], exp_id),
            ).fetchone()
            if other is not None:
                raise Conflict(
                    "同层已有实验在运行（层内互斥）",
                    detail={"layer": row["layer"], "running": other["id"]},
                )
            conn.execute("UPDATE experiments SET status='running', started_at=?, stopped_at=NULL, stop_reason='' "
                         "WHERE id=?", (now_ms(), exp_id))
            if audit is not None:
                audit.append(conn, actor, "experiment.start", exp_id, {"layer": row["layer"]})
        self._invalidate()
        return self.get(exp_id)

    def stop(self, exp_id: str, reason: str = "manual", *, actor: str = "system", audit=None) -> dict[str, Any]:
        with self.db.write() as conn:
            cursor = conn.execute(
                "UPDATE experiments SET status='stopped', stopped_at=?, stop_reason=? WHERE id=? AND status='running'",
                (now_ms(), reason[:200], exp_id),
            )
            if cursor.rowcount == 0:
                row = conn.execute("SELECT status FROM experiments WHERE id=?", (exp_id,)).fetchone()
                if row is None:
                    raise NotFound("实验不存在", detail={"experiment_id": exp_id})
                raise Conflict("只有运行中的实验可以停止", detail={"status": row["status"]})
            if audit is not None:
                audit.append(conn, actor, "experiment.stop", exp_id, {"reason": reason})
        self._invalidate()
        return self.get(exp_id)

    # ---------------------------------------------------------------- 分流
    def _running(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._cache is not None:
                return self._cache
        rows = self.db.query("SELECT * FROM experiments WHERE status='running' ORDER BY created_at")
        running = [self._row(row) for row in rows]
        with self._lock:
            self._cache = running
        return running

    def _invalidate(self) -> None:
        with self._lock:
            self._cache = None

    def assign(self, user_id: str) -> dict[str, Assignment]:
        out: dict[str, Assignment] = {}
        for exp in self._running():
            bucket = bucket_of(exp["salt"], user_id)
            if bucket >= int(exp["traffic_pct"] * 100):
                continue
            picked = self._pick_variant(exp, user_id)
            # 只携带「增量」配置：层与层之间是叠加关系，谁都不能覆盖别人的键
            delta = merge_config(merge_config({}, exp["config"]), picked["config"])
            out[exp["layer"]] = Assignment(
                layer=exp["layer"],
                experiment_id=exp["experiment_id"],
                variant=picked["name"],
                config=delta,
            )
        return out

    @staticmethod
    def _pick_variant(exp: dict[str, Any], user_id: str) -> dict[str, Any]:
        variants = exp["variants"]
        total = sum(float(v["weight"]) for v in variants)
        # 用与入组不同的 salt，避免「桶号小的用户总被分到第一个组」
        point = bucket_of(exp["salt"] + "|variant", user_id) / 10_000.0 * total
        cursor = 0.0
        for variant in variants:
            cursor += float(variant["weight"])
            if point < cursor:
                return variant
        return variants[-1]

    def effective_config(self, user_id: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        assignments = self.assign(user_id)
        config = dict(DEFAULT_CONFIG)
        for layer in LAYERS:
            if layer in assignments:
                config = merge_config(config, assignments[layer].config)
        return config, {layer: item.to_dict() for layer, item in assignments.items()}

    # ---------------------------------------------------------------- 报告
    @staticmethod
    def variant_of(composite: str, exp_id: str) -> str | None:
        """从 ``exp_a=x,exp_b=y`` 这样的复合串里取出指定实验的变体名。

        用户同时进入多个层的实验时，曝光记录里的 variant 是**复合串**；早期实现
        直接按前缀截断，一旦目标实验不在第一位（例如 recall 排在 rerank 之前），
        报告会把整段复合串当成变体名，导致该实验的曝光数恒为 0。
        """
        for pair in composite.split(","):
            key, _, value = pair.partition("=")
            if key == exp_id:
                return value
        return None

    def report(self, exp_id: str, min_sample: int = 50) -> dict[str, Any]:
        exp = self.get(exp_id)
        # 归因以**服务端写入的曝光记录**为准：点击按 impression_id 回连曝光，
        # 因此客户端即使不回传 variant，实验报告依然准确（也避免客户端伪造变体）。
        rows = self.db.query(
            """SELECT i.variant AS variant,
                      COUNT(i.impression_id) AS impressions,
                      COUNT(DISTINCT c.impression_id) AS clicks
               FROM events i
               LEFT JOIN events c ON c.impression_id = i.impression_id AND c.type = 'click'
               WHERE i.type = 'impression' AND i.variant LIKE ?
               GROUP BY i.variant""",
            (f"%{exp_id}=%",),
        )
        measured: dict[str, tuple[int, int]] = {}
        for row in rows:
            name = self.variant_of(row["variant"], exp_id)
            if name is None:
                continue
            impressions, clicks = measured.get(name, (0, 0))
            measured[name] = (impressions + int(row["impressions"] or 0),
                              clicks + int(row["clicks"] or 0))
        control_name = exp["variants"][0]["name"]
        control_impr, control_clicks = measured.get(control_name, (0, 0))
        control_ctr = percent(control_clicks, control_impr)
        variants: list[dict[str, Any]] = []
        for variant in exp["variants"]:
            impressions, clicks = measured.get(variant["name"], (0, 0))
            ctr = percent(clicks, impressions)
            uplift = (ctr - control_ctr) / control_ctr if control_ctr else 0.0
            variants.append({
                "name": variant["name"],
                "weight": variant["weight"],
                "impressions": impressions,
                "clicks": clicks,
                "ctr": round(ctr, 4),
                "uplift": round(uplift, 4),
                "is_control": variant["name"] == control_name,
                "enough_sample": impressions >= min_sample,
                "config": variant["config"],
            })
        return {
            "experiment_id": exp_id,
            "name": exp["name"],
            "layer": exp["layer"],
            "status": exp["status"],
            "traffic_pct": exp["traffic_pct"],
            "control_ctr": round(control_ctr, 4),
            "min_sample": min_sample,
            "variants": variants,
            "total_impressions": sum(v[0] for v in measured.values()),
            "total_clicks": sum(v[1] for v in measured.values()),
        }

    def evaluate_guardrails(self, *, max_drop: float = 0.3, min_sample: int = 100,
                            actor: str = "guardrail", audit=None) -> list[dict[str, Any]]:
        """护栏止损：变体 CTR 相对对照下滑超过阈值且样本足够 → 自动停止实验。"""
        actions: list[dict[str, Any]] = []
        for exp in self._running():
            report = self.report(exp["experiment_id"], min_sample=min_sample)
            control = report["control_ctr"]
            if control <= 0:
                continue
            for variant in report["variants"]:
                if variant["is_control"] or not variant["enough_sample"]:
                    continue
                if variant["ctr"] < control * (1.0 - max_drop):
                    stopped = self.stop(
                        exp["experiment_id"],
                        reason=f"guardrail: {variant['name']} ctr {variant['ctr']:.4f} < {control:.4f}",
                        actor=actor,
                        audit=audit,
                    )
                    METRICS.degraded.inc(stage="experiment", reason="guardrail_stop")
                    actions.append({"experiment_id": exp["experiment_id"], "stopped": True,
                                    "variant": variant["name"], "status": stopped["status"]})
                    break
        return actions
