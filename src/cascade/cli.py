"""命令行入口：``python -m cascade.cli <command>``。

注意 argparse 的全局参数（``--data-dir`` / ``--db``）必须写在子命令**前面**。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .api import Services
from .config import Settings
from .model import FEATURE_SPEC_HASH
from .security import ALL_SCOPES, AuditLog, issue_key
from .seed import seed_all, write_token
from .util import now_ms


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    if args.data_dir:
        settings.data_dir = Path(args.data_dir)
        settings.db_path = settings.data_dir / "cascade.db"
    if args.db:
        settings.db_path = Path(args.db)
        settings.data_dir = settings.db_path.parent
    settings.ensure_dirs()
    return settings


def cmd_seed(args: argparse.Namespace) -> int:
    settings = _settings(args)
    summary = seed_all(settings, items=args.items, users=args.users, rounds=args.rounds)
    services = Services.build(settings)
    key = issue_key(services.db, "控制台（seed 自动签发）", ALL_SCOPES, actor="seed")
    path = write_token(settings, key["token"])
    summary["api_key"] = {"key_id": key["key_id"], "token_file": str(path)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n控制台令牌已写入 {path}，也可直接使用：\n{key['token']}\n")
    return 0


def cmd_refresh(args: argparse.Namespace) -> int:
    settings = _settings(args)
    services = Services.build(settings)
    snapshot = services.index.rebuild()
    print(json.dumps(snapshot.describe(), ensure_ascii=False, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    settings = _settings(args)
    services = Services.build(settings)
    from .model import train_and_register

    record = train_and_register(services.db, settings, services.models,
                                services.index.snapshot().items, activate=not args.no_activate,
                                audit=services.audit)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


def cmd_token(args: argparse.Namespace) -> int:
    settings = _settings(args)
    services = Services.build(settings)
    scopes = args.scopes.split(",") if args.scopes else list(ALL_SCOPES)
    unknown = [scope for scope in scopes if scope not in ALL_SCOPES]
    if unknown:
        print(f"未知权限：{unknown}\n可用：{list(ALL_SCOPES)}", file=sys.stderr)
        return 2
    key = issue_key(services.db, args.name, scopes, actor="cli")
    path = write_token(settings, key["token"])
    print(json.dumps({**key, "token_file": str(path)}, ensure_ascii=False, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    settings = _settings(args)
    services = Services.build(settings)
    checks: list[dict[str, Any]] = []

    chain = AuditLog(services.db).verify()
    checks.append({"check": "audit_chain", "ok": bool(chain.get("ok")), "detail": chain})

    active = services.models.active()
    spec_ok = True
    detail: dict[str, Any] = {"active": None if active is None else active.version}
    if active is not None:
        row = services.db.query_one("SELECT spec_hash FROM model_versions WHERE version=?", (active.version,))
        spec_ok = bool(row and row["spec_hash"] == FEATURE_SPEC_HASH)
        detail["spec_hash_match"] = spec_ok
        detail["metrics"] = active.metrics
    checks.append({"check": "model_spec", "ok": spec_ok, "detail": detail})

    rows = services.db.query(
        """SELECT t.item_id, t.impressions, t.clicks,
                  COALESCE(b.i, 0) AS bucket_impressions, COALESCE(b.c, 0) AS bucket_clicks
           FROM item_totals t
           LEFT JOIN (SELECT item_id, SUM(impressions) AS i, SUM(clicks) AS c
                      FROM item_buckets GROUP BY item_id) b ON b.item_id = t.item_id"""
    )
    mismatched = [
        {"item_id": row["item_id"], "totals": [row["impressions"], row["clicks"]],
         "buckets": [row["bucket_impressions"], row["bucket_clicks"]]}
        for row in rows
        if row["impressions"] != row["bucket_impressions"] or row["clicks"] != row["bucket_clicks"]
    ]
    checks.append({"check": "stats_consistency", "ok": not mismatched,
                   "detail": {"items_checked": len(rows), "mismatched": mismatched[:5]}})

    duplicates = services.db.query_one(
        """SELECT COUNT(*) AS n FROM (SELECT impression_id, type, COUNT(*) AS c FROM events
           GROUP BY impression_id, type HAVING c > 1)"""
    )
    checks.append({"check": "event_idempotency", "ok": int(duplicates["n"]) == 0,
                   "detail": {"duplicate_keys": int(duplicates["n"])}})

    running = services.db.query(
        "SELECT layer, COUNT(*) AS n FROM experiments WHERE status='running' GROUP BY layer"
    )
    layer_violation = [row["layer"] for row in running if int(row["n"]) > 1]
    checks.append({"check": "experiment_layer_exclusive", "ok": not layer_violation,
                   "detail": {"violations": layer_violation,
                              "running": {row["layer"]: int(row["n"]) for row in running}}})

    services.index.snapshot()
    snapshot = services.index.status()
    checks.append({"check": "index_loaded", "ok": bool(snapshot.get("loaded")),
                   "detail": snapshot})

    ok = all(check["ok"] for check in checks)
    payload = {"ok": ok, "checked_at": now_ms(), "checks": checks}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    settings = _settings(args)
    import uvicorn

    from .api import create_app

    app = create_app(settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cascade", description="Cascade 实时级联推荐服务")
    parser.add_argument("--data-dir", default=None, help="数据目录（默认 data/）")
    parser.add_argument("--db", default=None, help="SQLite 文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("seed", help="生成演示数据（跑真实链路制造流量）")
    p_seed.add_argument("--items", type=int, default=None)
    p_seed.add_argument("--users", type=int, default=None)
    p_seed.add_argument("--rounds", type=int, default=6)
    p_seed.set_defaults(func=cmd_seed)

    p_refresh = sub.add_parser("refresh", help="重建静态索引")
    p_refresh.set_defaults(func=cmd_refresh)

    p_train = sub.add_parser("train", help="用历史曝光训练排序模型")
    p_train.add_argument("--no-activate", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_token = sub.add_parser("token", help="签发 API Key")
    p_token.add_argument("--scopes", default=None, help="逗号分隔，默认全部权限")
    p_token.add_argument("--name", default="cli")
    p_token.set_defaults(func=cmd_token)

    p_verify = sub.add_parser("verify", help="自检：审计链/模型/统计/幂等/实验/索引")
    p_verify.set_defaults(func=cmd_verify)

    p_serve = sub.add_parser("serve", help="启动 HTTP 服务")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--log-level", default="info")
    p_serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
