"""Model Registry, immutable version history, rollback, verification & audit REST router."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import (
    AuditLogRecord,
    DatasetRecord,
    DeploymentEventRecord,
    ModelRecord,
    ModelVersionRecord,
)
from app.db.session import get_db
from app.schemas.registry import (
    ArtifactVerifyOut,
    AuditLogOut,
    DeploymentEventOut,
    ModelDetailOut,
    ModelSummaryOut,
    ModelVersionOut,
    PromoteRequest,
    RollbackRequest,
    TrainModelRequest,
)
from app.services.ml_pipeline import (
    ALGORITHM_CATALOG,
    promote_or_rollback_version,
    train_and_register_model,
)
from app.services.registry import MLflowRegistryService

router = APIRouter(tags=["registry"])


def serialize_version(v: ModelVersionRecord) -> ModelVersionOut:
    return ModelVersionOut(
        id=v.id,
        model_id=v.model_id,
        version_number=v.version_number,
        mlflow_model_name=v.mlflow_model_name,
        mlflow_version=v.mlflow_version,
        mlflow_run_id=v.mlflow_run_id,
        lifecycle_status=v.lifecycle_status,
        is_active_champion=v.is_active_champion,
        algorithm=v.algorithm,
        hyperparams=json.loads(v.hyperparams_json),
        serialization_format=v.serialization_format,
        skops_trusted_types=json.loads(v.skops_trusted_types_json),
        artifact_sha256=v.artifact_sha256,
        schema_hash=v.schema_hash,
        decision_threshold=v.decision_threshold,
        split_strategy=v.split_strategy,
        split_summary=json.loads(v.split_summary_json),
        val_metrics=json.loads(v.val_metrics_json),
        locked_test_metrics=json.loads(v.locked_test_metrics_json),
        training_duration_ms=v.training_duration_ms,
        random_seed=v.random_seed,
        notes=v.notes,
        created_at=v.created_at,
    )


def _serialize_model_summary(db: Session, m: ModelRecord) -> ModelSummaryOut:
    ds = db.query(DatasetRecord).filter(DatasetRecord.id == m.dataset_id).first()
    versions = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.model_id == m.id)
        .order_by(ModelVersionRecord.version_number.desc())
        .all()
    )
    active_v = next((v for v in versions if v.id == m.active_version_id), None)
    return ModelSummaryOut(
        id=m.id,
        name=m.name,
        mlflow_model_name=m.mlflow_model_name,
        dataset_id=m.dataset_id,
        dataset_name=ds.name if ds else "Unknown",
        description=m.description,
        task_type=m.task_type,
        target_column=m.target_column,
        positive_label=m.positive_label,
        sensitive_columns=json.loads(m.sensitive_columns_json),
        active_version_id=m.active_version_id,
        version_count=len(versions),
        active_version=serialize_version(active_v) if active_v else None,
        created_at=m.created_at,
        updated_at=m.updated_at,
    )


@router.get("/algorithms")
def list_algorithms() -> dict[str, list[dict[str, object]]]:
    items = [
        {
            "key": key,
            "label": spec["label"],
            "task_family": spec["task_family"],
            "default_params": spec["default_params"],
            "serialization_format": "skops",
        }
        for key, spec in ALGORITHM_CATALOG.items()
    ]
    return {"algorithms": items}


@router.get("/models", response_model=list[ModelSummaryOut])
def list_models(db: Annotated[Session, Depends(get_db)]) -> list[ModelSummaryOut]:
    models = db.query(ModelRecord).order_by(ModelRecord.updated_at.desc()).all()
    return [_serialize_model_summary(db, m) for m in models]


@router.get("/models/{model_id}", response_model=ModelDetailOut)
def get_model_detail(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelDetailOut:
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    summary = _serialize_model_summary(db, model)
    versions = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.model_id == model.id)
        .order_by(ModelVersionRecord.version_number.desc())
        .all()
    )
    registry = MLflowRegistryService(settings)
    alias_ver = registry.get_champion_alias_version(model.mlflow_model_name)
    return ModelDetailOut(
        **summary.model_dump(),
        feature_schema=json.loads(model.feature_schema_json),
        versions=[serialize_version(v) for v in versions],
        mlflow_champion_alias_version=alias_ver,
    )


@router.get("/models/{model_id}/versions", response_model=list[ModelVersionOut])
def list_model_versions(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> list[ModelVersionOut]:
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    versions = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.model_id == model.id)
        .order_by(ModelVersionRecord.version_number.desc())
        .all()
    )
    return [serialize_version(v) for v in versions]


@router.post("/models/train", response_model=ModelVersionOut, status_code=201)
def train_model_endpoint(
    payload: TrainModelRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> ModelVersionOut:
    _model, version = train_and_register_model(
        db,
        dataset_id=payload.dataset_id,
        model_name=payload.model_name,
        algorithm=payload.algorithm,
        description=payload.description,
        hyperparams=payload.hyperparams,
        random_seed=payload.random_seed,
        auto_promote_first=payload.auto_promote_first,
        actor=actor,
        notes=payload.notes,
        settings=settings,
    )
    return serialize_version(version)


@router.post("/models/{model_id}/versions/{version_id}/promote")
def promote_version_endpoint(
    model_id: str,
    version_id: str,
    payload: PromoteRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    _model, version, event = promote_or_rollback_version(
        db,
        model_id=model_id,
        target_version_id=version_id,
        event_type="promote",
        reason=payload.reason,
        actor=actor,
        settings=settings,
    )
    return {
        "version": serialize_version(version).model_dump(),
        "deployment_event_id": event.id,
        "event_type": event.event_type,
    }


@router.post("/models/{model_id}/rollback")
def rollback_model_endpoint(
    model_id: str,
    payload: RollbackRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    _model, version, event = promote_or_rollback_version(
        db,
        model_id=model_id,
        target_version_id=payload.target_version_id,
        event_type="rollback",
        reason=payload.reason,
        actor=actor,
        settings=settings,
    )
    return {
        "version": serialize_version(version).model_dump(),
        "deployment_event_id": event.id,
        "event_type": event.event_type,
    }


@router.post(
    "/models/{model_id}/versions/{version_id}/verify",
    response_model=ArtifactVerifyOut,
)
def verify_version_artifact(
    model_id: str,
    version_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ArtifactVerifyOut:
    version = (
        db.query(ModelVersionRecord)
        .filter(
            ModelVersionRecord.id == version_id,
            ModelVersionRecord.model_id == model_id,
        )
        .first()
    )
    if version is None:
        raise AppError("VERSION_NOT_FOUND", f"Version '{version_id}' not found.", 404)

    registry = MLflowRegistryService(settings)
    result = registry.verify_and_load_model(
        artifact_path=version.artifact_path,
        expected_sha256=version.artifact_sha256,
        trusted_types=json.loads(version.skops_trusted_types_json),
    )
    return ArtifactVerifyOut(**result)


@router.get("/deployments", response_model=list[DeploymentEventOut])
def list_deployment_events(
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    model_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[DeploymentEventOut]:
    query = db.query(DeploymentEventRecord)
    if model_id:
        query = query.filter(DeploymentEventRecord.model_id == model_id)
    rows = query.order_by(DeploymentEventRecord.created_at.desc()).limit(limit).all()
    return [
        DeploymentEventOut(
            id=r.id,
            model_id=r.model_id,
            from_version_id=r.from_version_id,
            to_version_id=r.to_version_id,
            to_mlflow_version=r.to_mlflow_version,
            to_artifact_sha256=r.to_artifact_sha256,
            event_type=r.event_type,
            actor=r.actor,
            reason=r.reason,
            metrics_snapshot=json.loads(r.metrics_snapshot_json),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    model_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[AuditLogOut]:
    query = db.query(AuditLogRecord)
    if model_id:
        query = query.filter(AuditLogRecord.model_id == model_id)
    rows = query.order_by(AuditLogRecord.created_at.desc()).limit(limit).all()
    return [
        AuditLogOut(
            id=r.id,
            actor=r.actor,
            action=r.action,
            resource_type=r.resource_type,
            resource_id=r.resource_id,
            model_id=r.model_id,
            payload=json.loads(r.payload_json),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/overview/summary")
def overview_summary(db: Annotated[Session, Depends(get_db)]) -> dict[str, object]:
    """Real fleet-level overview across all 8 connected modules."""
    from app.services.reports import build_fleet_overview

    return build_fleet_overview(db)
