"""HTTP 接口层。

分层原则：路由只做「鉴权 → 参数校验 → 调领域服务 → 序列化」，不含业务判断；
所有领域异常统一由 :func:`create_app` 里的处理器翻译成错误码，因此业务代码
从不 import fastapi。
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Body, Depends, FastAPI, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .catalog import CatalogService
from .config import Settings
from .db import Database
from .errors import CascadeError, NotFound, ValidationFailed
from .experiment import LAYERS, ExperimentService
from .feedback import FeedbackService
from .index import IndexStore
from .jobs import JobQueue, Worker
from .metrics import METRICS
from .model import FEATURE_NAMES, FEATURE_SPEC_HASH, ModelStore, train_and_register
from .pipeline import RecommendRequest, Recommender
from .security import (ALL_SCOPES, AuditLog, Principal, RateLimiter, authenticate,
                       issue_key, limiter_for, require, revoke_key)
from .util import now_ms

API_PREFIX = "/api/v1"


# --------------------------------------------------------------------- 请求模型
class RecommendIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    n: int = Field(default=12, ge=1, le=50)
    surface: str = Field(default="home", max_length=32)
    budget_ms: int | None = Field(default=None, ge=10, le=5000)
    exclude: list[str] = Field(default_factory=list)
    debug: bool = False


class FeedbackIn(BaseModel):
    events: list[dict[str, Any]] = Field(default_factory=list, max_length=1000)


class ItemIn(BaseModel):
    item_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=64)
    tags: list[str] = Field(default_factory=list)
    price_cents: int = Field(default=0, ge=0)
    status: str = "active"


class VariantIn(BaseModel):
    name: str
    weight: float = 1.0
    config: dict[str, Any] = Field(default_factory=dict)


class ExperimentIn(BaseModel):
    name: str
    layer: str
    traffic_pct: float = 10.0
    variants: list[VariantIn]
    config: dict[str, Any] = Field(default_factory=dict)
    salt: str | None = None
    experiment_id: str | None = None


class TrainIn(BaseModel):
    activate: bool = True
    holdout_ratio: float = Field(default=0.2, ge=0.0, le=0.5)


# --------------------------------------------------------------------- 装配
@dataclass
class Services:
    settings: Settings
    db: Database
    catalog: CatalogService
    index: IndexStore
    feedback: FeedbackService
    experiments: ExperimentService
    models: ModelStore
    jobs: JobQueue
    audit: AuditLog
    limiter: RateLimiter
    recommender: Recommender
    worker: Worker | None = None

    @classmethod
    def build(cls, settings: Settings) -> "Services":
        settings.ensure_dirs()
        db = Database(settings.db_path)
        catalog = CatalogService(db)
        index = IndexStore(db, settings)
        feedback = FeedbackService(db, settings)
        experiments = ExperimentService(db)
        models = ModelStore(db)
        jobs = JobQueue(db, settings)
        audit = AuditLog(db)
        limiter = RateLimiter(settings.read_rps, settings.read_burst, settings.write_rps, settings.write_burst)
        recommender = Recommender(db, settings, index, feedback, experiments, models)
        services = cls(settings=settings, db=db, catalog=catalog, index=index, feedback=feedback,
                       experiments=experiments, models=models, jobs=jobs, audit=audit,
                       limiter=limiter, recommender=recommender)

        def refresh_index(_payload: dict[str, Any]) -> dict[str, Any]:
            snapshot = index.rebuild()
            return snapshot.describe()

        def retrain(payload: dict[str, Any]) -> dict[str, Any]:
            snapshot = index.snapshot()
            record = train_and_register(db, settings, models, snapshot.items,
                                        activate=bool(payload.get("activate", True)), audit=audit)
            return {"version": record["version"], "metrics": record["metrics"]}

        def guardrail(_payload: dict[str, Any]) -> dict[str, Any]:
            actions = experiments.evaluate_guardrails(audit=audit)
            return {"actions": actions}

        services.worker = Worker(
            jobs,
            {"index.refresh": refresh_index, "model.retrain": retrain, "experiment.guardrail": guardrail},
            settings,
            maintenance=services.maintenance,
        )
        return services

    def maintenance(self) -> None:
        """worker 空闲时的轻量巡检：护栏止损 + 定时索引刷新。"""
        moment = time.monotonic()
        if getattr(self, "_last_guardrail", 0.0) and moment - self._last_guardrail < 30:
            return
        self._last_guardrail = moment
        try:
            self.experiments.evaluate_guardrails(audit=self.audit)
        except Exception:  # noqa: BLE001 - 巡检失败不影响主链路
            pass
        if self.settings.index_refresh_seconds > 0:
            last = getattr(self, "_last_refresh", 0.0)
            if moment - last >= self.settings.index_refresh_seconds:
                self._last_refresh = moment
                try:
                    self.index.rebuild()
                except Exception:  # noqa: BLE001
                    pass

    def start(self) -> None:
        # 预热索引：首个请求不必承担构建成本
        self.index.snapshot()
        if self.settings.worker_enabled and self.worker is not None and not self.worker.is_alive():
            self.worker.start()

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()


def _static_root(settings: Settings) -> Path | None:
    candidates = [settings.static_dir, Path(__file__).parent / "static", Path.cwd() / "static"]
    for candidate in candidates:
        if candidate and Path(candidate).joinpath("index.html").exists():
            return Path(candidate)
    return None


# --------------------------------------------------------------------- 路由
def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """``services`` 可注入，便于测试复用同一套索引/数据库实例。"""
    cfg = settings or Settings.from_env()
    services = services or Services.build(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.start()
        try:
            yield
        finally:
            services.stop()

    app = FastAPI(title="Cascade 实时级联推荐服务", version="1.0.0", lifespan=lifespan,
                  description="多路召回 → 模型排序 → 多样性重排，带实验分流、反馈闭环与可解释轨迹")
    app.state.services = services

    @app.exception_handler(CascadeError)
    async def handle_domain_error(_request: Request, exc: CascadeError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content=exc.to_payload())

    def get_principal(request: Request,
                      x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Principal:
        principal = authenticate(services.db, x_api_key)
        request.state.principal = principal
        services.limiter.take(limiter_for(principal.scopes, services.settings), principal.key_id)
        return principal

    def guarded(*scopes: str):
        def dependency(principal: Principal = Depends(get_principal)) -> Principal:
            require(principal, *scopes)
            return principal

        return dependency

    # ---------------------------------------------------------------- 基础
    @app.get("/health", tags=["ops"])
    def health() -> dict[str, Any]:
        snapshot = services.index.snapshot()
        return {
            "status": "ok",
            "items": len(snapshot.items),
            "index_version": snapshot.version,
            "model_version": (services.models.active().version if services.models.active() else None),
            "worker": bool(services.worker and services.worker.is_alive()),
            "time": now_ms(),
        }

    @app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
    def metrics(_principal: Principal = Depends(guarded("metrics:read"))) -> str:
        return METRICS.render()

    @app.get(f"{API_PREFIX}/overview", tags=["ops"])
    def overview(_principal: Principal = Depends(guarded("metrics:read"))) -> dict[str, Any]:
        counts = services.catalog.counts()
        running = services.experiments.list(status="running")
        model = services.models.active()
        return {
            "catalog": counts,
            "categories": services.catalog.categories()[:12],
            "index": services.index.status(),
            "feedback": services.feedback.overview(),
            "experiments": {"running": len(running), "items": running},
            "model": None if model is None else {"version": model.version, "metrics": model.metrics},
            "jobs": {"depth": services.jobs.depth(), "dead": len(services.jobs.dead_letters(5))},
            "worker": {"alive": bool(services.worker and services.worker.is_alive()),
                       "processed": getattr(services.worker, "processed", 0),
                       "last_error": getattr(services.worker, "last_error", None)},
            "feature_spec": {"names": list(FEATURE_NAMES), "hash": FEATURE_SPEC_HASH},
        }

    # ---------------------------------------------------------------- 推荐
    @app.post(f"{API_PREFIX}/recommend", tags=["serving"])
    def recommend(payload: RecommendIn,
                  _principal: Principal = Depends(guarded("recommend:read"))) -> dict[str, Any]:
        services.catalog.ensure_user(payload.user_id)
        request = RecommendRequest(
            user_id=payload.user_id,
            n=payload.n,
            surface=payload.surface,
            budget_ms=payload.budget_ms,
            exclude=payload.exclude,
            debug=payload.debug,
        )
        return services.recommender.recommend(request)

    @app.get(f"{API_PREFIX}/explain", tags=["serving"])
    def explain(user_id: str = Query(min_length=1, max_length=64),
                item_id: str | None = Query(default=None, max_length=64),
                _principal: Principal = Depends(guarded("recommend:read"))) -> dict[str, Any]:
        return services.recommender.explain(user_id, item_id)

    # ---------------------------------------------------------------- 反馈
    @app.post(f"{API_PREFIX}/feedback", tags=["feedback"])
    def feedback(payload: FeedbackIn, principal: Principal = Depends(guarded("feedback:write"))) -> dict[str, Any]:
        result = services.feedback.ingest(payload.events, actor=principal.key_id, audit=services.audit)
        return result

    @app.get(f"{API_PREFIX}/feedback/series", tags=["feedback"])
    def feedback_series(item_id: str, hours: int = Query(default=24, ge=1, le=720),
                        _principal: Principal = Depends(guarded("metrics:read"))) -> dict[str, Any]:
        return {"item_id": item_id, "hours": hours,
                "series": services.feedback.bucket_series(item_id, hours=hours)}

    # ---------------------------------------------------------------- 目录
    @app.get(f"{API_PREFIX}/items", tags=["catalog"])
    def list_items(category: str | None = None, status: str | None = "active",
                   limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0),
                   _principal: Principal = Depends(guarded("catalog:read"))) -> dict[str, Any]:
        return services.catalog.list(category=category, status=status, limit=limit, offset=offset)

    @app.post(f"{API_PREFIX}/items", tags=["catalog"])
    def upsert_item(payload: ItemIn, principal: Principal = Depends(guarded("catalog:write"))) -> dict[str, Any]:
        item, created = services.catalog.upsert_item(payload.model_dump(), actor=principal.key_id,
                                                     audit=services.audit)
        if created:
            services.jobs.enqueue("index.refresh", {}, dedup_key=f"index.refresh:{int(time.time() // 5)}")
        return {"created": created, "item": item.to_dict()}

    @app.get(f"{API_PREFIX}/items/{{item_id}}", tags=["catalog"])
    def get_item(item_id: str, _principal: Principal = Depends(guarded("catalog:read"))) -> dict[str, Any]:
        item = services.catalog.get(item_id)
        stats = services.feedback.item_stats_for([item_id])
        impressions, clicks = stats.get(item_id, (0, 0))
        return {**item.to_dict(), "stats": {"impressions": impressions, "clicks": clicks}}

    @app.get(f"{API_PREFIX}/items/{{item_id}}/similar", tags=["catalog"])
    def similar(item_id: str, k: int = Query(default=10, ge=1, le=50),
                _principal: Principal = Depends(guarded("catalog:read"))) -> dict[str, Any]:
        return {"item_id": item_id, "neighbors": services.index.similar(item_id, k)}

    @app.patch(f"{API_PREFIX}/items/{{item_id}}/status", tags=["catalog"])
    def set_item_status(item_id: str, body: dict[str, str] = Body(...),
                        principal: Principal = Depends(guarded("catalog:write"))) -> dict[str, Any]:
        status = str(body.get("status") or "")
        item = services.catalog.set_status(item_id, status, actor=principal.key_id, audit=services.audit)
        services.jobs.enqueue("index.refresh", {}, dedup_key=f"index.refresh:{int(time.time() // 5)}")
        return item.to_dict()

    # ---------------------------------------------------------------- 实验
    @app.get(f"{API_PREFIX}/experiments", tags=["experiment"])
    def list_experiments(status: str | None = None,
                         _principal: Principal = Depends(guarded("metrics:read", "experiment:admin"))
                         ) -> dict[str, Any]:
        return {"layers": list(LAYERS), "experiments": services.experiments.list(status=status)}

    @app.post(f"{API_PREFIX}/experiments", tags=["experiment"])
    def create_experiment(payload: ExperimentIn,
                          principal: Principal = Depends(guarded("experiment:admin"))) -> dict[str, Any]:
        body = payload.model_dump()
        body["variants"] = [variant.model_dump() for variant in payload.variants]
        return services.experiments.create(body, actor=principal.key_id, audit=services.audit)

    @app.post(f"{API_PREFIX}/experiments/{{exp_id}}/start", tags=["experiment"])
    def start_experiment(exp_id: str, principal: Principal = Depends(guarded("experiment:admin"))) -> dict[str, Any]:
        return services.experiments.start(exp_id, actor=principal.key_id, audit=services.audit)

    @app.post(f"{API_PREFIX}/experiments/{{exp_id}}/stop", tags=["experiment"])
    def stop_experiment(exp_id: str, reason: str = "manual",
                        principal: Principal = Depends(guarded("experiment:admin"))) -> dict[str, Any]:
        return services.experiments.stop(exp_id, reason=reason, actor=principal.key_id, audit=services.audit)

    @app.get(f"{API_PREFIX}/experiments/{{exp_id}}/report", tags=["experiment"])
    def experiment_report(exp_id: str, min_sample: int = Query(default=50, ge=1),
                          _principal: Principal = Depends(guarded("metrics:read", "experiment:admin"))
                          ) -> dict[str, Any]:
        return services.experiments.report(exp_id, min_sample=min_sample)

    @app.post(f"{API_PREFIX}/experiments/guardrails", tags=["experiment"])
    def run_guardrails(max_drop: float = Query(default=0.3, ge=0.0, le=1.0),
                       min_sample: int = Query(default=100, ge=1),
                       principal: Principal = Depends(guarded("experiment:admin"))) -> dict[str, Any]:
        actions = services.experiments.evaluate_guardrails(max_drop=max_drop, min_sample=min_sample,
                                                           actor=principal.key_id, audit=services.audit)
        return {"actions": actions}

    # ---------------------------------------------------------------- 模型
    @app.get(f"{API_PREFIX}/models", tags=["model"])
    def list_models(_principal: Principal = Depends(guarded("metrics:read", "model:admin"))) -> dict[str, Any]:
        return {"feature_spec": {"names": list(FEATURE_NAMES), "hash": FEATURE_SPEC_HASH},
                "versions": services.models.versions()}

    @app.post(f"{API_PREFIX}/models/train", tags=["model"])
    def train_model(payload: TrainIn, principal: Principal = Depends(guarded("model:admin"))) -> dict[str, Any]:
        snapshot = services.index.snapshot()
        record = train_and_register(services.db, services.settings, services.models, snapshot.items,
                                    activate=payload.activate, audit=services.audit)
        return record

    @app.post(f"{API_PREFIX}/models/{{version}}/activate", tags=["model"])
    def activate_model(version: int, principal: Principal = Depends(guarded("model:admin"))) -> dict[str, Any]:
        return services.models.activate(version, audit=services.audit, actor=principal.key_id)

    # ---------------------------------------------------------------- 索引 / 任务
    @app.get(f"{API_PREFIX}/index/status", tags=["ops"])
    def index_status(_principal: Principal = Depends(guarded("metrics:read"))) -> dict[str, Any]:
        return services.index.status()

    @app.post(f"{API_PREFIX}/index/refresh", tags=["ops"])
    def index_refresh(_principal: Principal = Depends(guarded("catalog:write", "model:admin"))) -> dict[str, Any]:
        job_id = services.jobs.enqueue("index.refresh", {}, dedup_key=f"index.refresh:{int(time.time() // 5)}")
        return {"queued": job_id is not None, "job_id": job_id}

    @app.get(f"{API_PREFIX}/jobs", tags=["ops"])
    def list_jobs(status: str | None = None, limit: int = Query(default=50, ge=1, le=200),
                  _principal: Principal = Depends(guarded("metrics:read"))) -> dict[str, Any]:
        return {"jobs": services.jobs.list(status=status, limit=limit), "depth": services.jobs.depth()}

    @app.post(f"{API_PREFIX}/jobs/{{job_id}}/replay", tags=["ops"])
    def replay_job(job_id: int, _principal: Principal = Depends(guarded("model:admin"))) -> dict[str, Any]:
        job = services.jobs.replay(job_id)
        return {"job_id": job.id, "kind": job.kind, "status": "pending"}

    # ---------------------------------------------------------------- 审计 / 密钥
    @app.get(f"{API_PREFIX}/audit", tags=["ops"])
    def list_audit(limit: int = Query(default=50, ge=1, le=500),
                   _principal: Principal = Depends(guarded("keys:admin", "metrics:read"))) -> dict[str, Any]:
        rows = services.db.query(
            "SELECT seq, ts, actor, action, target, detail, hash FROM audit_log ORDER BY seq DESC LIMIT ?", (limit,)
        )
        return {"entries": [
            {"seq": row["seq"], "ts": row["ts"], "actor": row["actor"], "action": row["action"],
             "target": row["target"], "detail": json.loads(row["detail"] or "{}"), "hash": row["hash"]}
            for row in rows
        ]}

    @app.get(f"{API_PREFIX}/audit/verify", tags=["ops"])
    def audit_verify(_principal: Principal = Depends(guarded("metrics:read", "keys:admin"))) -> dict[str, Any]:
        return services.audit.verify()

    @app.get(f"{API_PREFIX}/scopes", tags=["ops"])
    def list_scopes(_principal: Principal = Depends(guarded("keys:admin"))) -> dict[str, Any]:
        from .security import SCOPE_DESCRIPTIONS

        return {"scopes": SCOPE_DESCRIPTIONS}

    @app.post(f"{API_PREFIX}/keys", tags=["ops"])
    def create_key(body: dict[str, Any] = Body(...), _principal: Principal = Depends(guarded("keys:admin"))
                   ) -> dict[str, Any]:
        name = str(body.get("name") or "unnamed")
        scopes = body.get("scopes") or []
        if not isinstance(scopes, list) or not all(isinstance(scope, str) for scope in scopes):
            raise ValidationFailed("scopes 必须是字符串数组")
        unknown = [scope for scope in scopes if scope not in ALL_SCOPES]
        if unknown:
            raise ValidationFailed("存在未知权限", detail={"unknown": unknown, "allowed": list(ALL_SCOPES)})
        return issue_key(services.db, name, scopes, actor=_principal.key_id)

    @app.delete(f"{API_PREFIX}/keys/{{key_id}}", tags=["ops"])
    def delete_key(key_id: str, _principal: Principal = Depends(guarded("keys:admin"))) -> dict[str, Any]:
        if not revoke_key(services.db, key_id, actor=_principal.key_id):
            raise NotFound("API Key 不存在或已吊销", detail={"key_id": key_id})
        return {"key_id": key_id, "revoked": True}

    # ---------------------------------------------------------------- 控制台
    @app.get("/", include_in_schema=False)
    def console() -> Any:
        root = _static_root(cfg)
        if root is None:
            return JSONResponse(status_code=404, content={"detail": "控制台静态文件未安装"})
        return FileResponse(root / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Any:
        from fastapi.responses import Response

        return Response(status_code=204)

    return app


app = create_app  # uvicorn cascade.api:app --factory
