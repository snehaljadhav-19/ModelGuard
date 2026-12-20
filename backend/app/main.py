"""ModelGuard FastAPI entry point for all eight connected MLOps modules."""

from __future__ import annotations

import platform
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import metadata
from typing import Any

from fastapi import Depends, FastAPI, Header
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.security import extract_bearer_or_header_token, require_admin_access
from app.db.session import Base, get_engine
from app.routers import (
    datasets,
    diagnosis,
    drift,
    models,
    monitoring,
    reliability,
    reports,
    retraining,
)

MONITORED_PACKAGES = (
    "fastapi",
    "sqlalchemy",
    "alembic",
    "scikit-learn",
    "mlflow",
    "evidently",
    "shap",
    "fairlearn",
    "scipy",
    "pandas",
    "numpy",
    "google-genai",
)


def _installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in MONITORED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Ensure database schema exists (Alembic migrations are canonical; create_all is a safe no-op
    # when migrations have already been applied).
    from app.db import models as _orm_models  # noqa: F401
    from app.db.session import get_session_factory
    from app.services.retraining import recover_interrupted_jobs_on_startup

    Base.metadata.create_all(bind=get_engine())
    with get_session_factory()() as db:
        recover_interrupted_jobs_on_startup(db)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="ModelGuard API",
        version=__version__,
        description=(
            "AI-Powered Model Monitoring and Reliability Platform supporting "
            "classification and regression workflows."
        ),
        lifespan=lifespan,
    )

    register_exception_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Authorization", "X-ModelGuard-Token", "Last-Event-ID"],
    )

    @app.get("/api/v1/health", tags=["system"])
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "modelguard-api",
            "version": __version__,
            "release": __version__,
            "modules_count": 8,
        }

    @app.get("/api/v1/system/status", tags=["system"])
    def system_status(
        cfg: Settings = Depends(get_settings),  # noqa: B008
        x_modelguard_token: str | None = Header(default=None, alias="X-ModelGuard-Token"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> dict[str, Any]:
        import secrets

        is_authorized = not cfg.auth_required
        if cfg.auth_required and cfg.modelguard_admin_token.strip():
            provided = extract_bearer_or_header_token(x_modelguard_token, authorization)
            is_authorized = bool(
                provided and secrets.compare_digest(provided, cfg.modelguard_admin_token.strip())
            )
        return {
            "environment": cfg.modelguard_env if is_authorized else "protected",
            "localhost_dev_mode": cfg.is_localhost_dev,
            "auth_required": cfg.auth_required,
            "gemini_configured": cfg.gemini_configured,
            "ai_diagnosis_mode": (
                "gemini_assisted" if cfg.gemini_configured else "deterministic_only"
            ),
            "supported_tasks": [
                "binary_classification",
                "multiclass_classification",
                "regression",
            ],
            "python_version": platform.python_version() if is_authorized else "restricted",
            "architecture": platform.machine() if is_authorized else "restricted",
            "min_drift_sample_size": cfg.modelguard_min_drift_sample_size,
            "min_fairness_group_size": cfg.modelguard_min_fairness_group_size,
            "package_versions": _installed_versions() if is_authorized else {},
        }

    protected = [Depends(require_admin_access)]
    app.include_router(datasets.router, prefix="/api/v1", dependencies=protected)
    app.include_router(models.router, prefix="/api/v1", dependencies=protected)
    app.include_router(monitoring.router, prefix="/api/v1", dependencies=protected)
    app.include_router(drift.router, prefix="/api/v1", dependencies=protected)
    app.include_router(reliability.router, prefix="/api/v1", dependencies=protected)
    app.include_router(diagnosis.router, prefix="/api/v1", dependencies=protected)
    app.include_router(retraining.router, prefix="/api/v1", dependencies=protected)
    app.include_router(reports.router, prefix="/api/v1", dependencies=protected)

    return app


app = create_app()
