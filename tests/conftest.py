"""测试夹具：全部用 tmp_path 文件库（内存库在多线程下每个连接一个实例）。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cascade.api import Services, create_app
from cascade.config import Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    cfg = Settings()
    cfg.data_dir = tmp_path / "data"
    cfg.db_path = cfg.data_dir / "cascade.db"
    cfg.worker_enabled = False
    cfg.stats_cache_ttl_ms = 0
    cfg.impression_dedup_ms = 60_000
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def services(settings: Settings) -> Services:
    return Services.build(settings)


@pytest.fixture
def client(settings: Settings, services: Services):
    app = create_app(settings, services=services)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def admin_token(services: Services) -> str:
    from cascade.security import ALL_SCOPES, issue_key

    return issue_key(services.db, "test-admin", ALL_SCOPES)["token"]


@pytest.fixture
def auth(admin_token: str) -> dict[str, str]:
    return {"X-API-Key": admin_token}
