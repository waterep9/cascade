"""运行期配置。

原则：所有可调参数都有明确默认值，且都能用 ``CASCADE_`` 前缀的环境变量覆盖，
这样同一份镜像可以在本地 / compose / 压测三种场景下用不同预算跑。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MS_PER_HOUR = 3_600_000


def _env(name: str) -> str | None:
    raw = os.environ.get("CASCADE_" + name)
    if raw is None or raw == "":
        return None
    return raw


def _int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    return int(raw)


def _float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    return float(raw)


def _bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = Path("data")
    db_path: Path = Path("data/cascade.db")
    static_dir: Path | None = None

    # 级联各阶段候选规模与时间预算
    recommend_budget_ms: int = 400
    recall_limit_per_channel: int = 300
    recall_pool: int = 800
    rank_pool: int = 200
    default_n: int = 12
    max_n: int = 50

    # 去重 / 画像窗口
    impression_dedup_ms: int = 24 * MS_PER_HOUR
    click_history_ms: int = 30 * 24 * MS_PER_HOUR
    profile_window_ms: int = 30 * 24 * MS_PER_HOUR
    stats_cache_ttl_ms: int = 3_000
    trending_half_life_ms: float = 24.0 * MS_PER_HOUR
    i2i_half_life_ms: float = 72.0 * MS_PER_HOUR

    # 索引
    index_refresh_seconds: int = 0            # >0 时后台定时重建
    index_interactions_window_ms: int = 30 * 24 * MS_PER_HOUR
    index_max_user_history: int = 50

    # 限流（读 / 写双桶）
    read_rps: float = 200.0
    read_burst: int = 400
    write_rps: float = 100.0
    write_burst: int = 200

    # 任务队列
    worker_enabled: bool = True
    worker_poll_ms: int = 200
    job_lease_ms: int = 30_000
    job_max_attempts: int = 5
    job_backoff_base_ms: int = 1_000

    # 演示数据
    seed_items: int = 600
    seed_users: int = 200

    @property
    def index_refresh_ms(self) -> int:
        return self.index_refresh_seconds * 1000

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(_env("DATA_DIR") or "data")
        db_path = Path(_env("DB_PATH") or (data_dir / "cascade.db"))
        static_dir = _env("STATIC_DIR")
        settings = cls(
            data_dir=data_dir,
            db_path=db_path,
            static_dir=Path(static_dir) if static_dir else None,
            recommend_budget_ms=_int("RECOMMEND_BUDGET_MS", 400),
            recall_limit_per_channel=_int("RECALL_LIMIT_PER_CHANNEL", 300),
            recall_pool=_int("RECALL_POOL", 800),
            rank_pool=_int("RANK_POOL", 200),
            default_n=_int("DEFAULT_N", 12),
            max_n=_int("MAX_N", 50),
            impression_dedup_ms=_int("IMPRESSION_DEDUP_MS", 24 * MS_PER_HOUR),
            click_history_ms=_int("CLICK_HISTORY_MS", 30 * 24 * MS_PER_HOUR),
            profile_window_ms=_int("PROFILE_WINDOW_MS", 30 * 24 * MS_PER_HOUR),
            stats_cache_ttl_ms=_int("STATS_CACHE_TTL_MS", 3_000),
            index_refresh_seconds=_int("INDEX_REFRESH_SECONDS", 0),
            read_rps=_float("READ_RPS", 200.0),
            read_burst=_int("READ_BURST", 400),
            write_rps=_float("WRITE_RPS", 100.0),
            write_burst=_int("WRITE_BURST", 200),
            worker_enabled=_bool("WORKER_ENABLED", True),
            worker_poll_ms=_int("WORKER_POLL_MS", 200),
            job_lease_ms=_int("JOB_LEASE_MS", 30_000),
            job_max_attempts=_int("JOB_MAX_ATTEMPTS", 5),
            job_backoff_base_ms=_int("JOB_BACKOFF_BASE_MS", 1_000),
            seed_items=_int("SEED_ITEMS", 600),
            seed_users=_int("SEED_USERS", 200),
        )
        return settings

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
