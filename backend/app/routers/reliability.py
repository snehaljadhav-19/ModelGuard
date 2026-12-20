"""Phase 4 REST router: Model Reliability, Fairlearn Fairness & SHAP Explainability."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import (
    FairnessGroupMetricRecord,
    ReliabilityRunRecord,
    ShapRunRecord,
)
from app.db.session import get_db
from app.schemas.reliability import (
    ExploratoryThresholdRequest,
    FairnessGroupOut,
    ReliabilityRunOut,
    RunReliabilityRequest,
    RunShapRequest,
    ShapRunOut,
)
from app.services.explain import explain_single_prediction, run_global_shap
from app.services.reliability import evaluate_exploratory_threshold, run_reliability_and_fairness

router = APIRouter(tags=["reliability"])


def _serialize_rel(db: Session, r: ReliabilityRunRecord) -> ReliabilityRunOut:
    groups = (
        db.query(FairnessGroupMetricRecord)
        .filter(FairnessGroupMetricRecord.reliability_run_id == r.id)
        .order_by(
            FairnessGroupMetricRecord.sensitive_attribute, FairnessGroupMetricRecord.group_value
        )
        .all()
    )
    return ReliabilityRunOut(
        id=r.id,
        model_id=r.model_id,
        model_version_id=r.model_version_id,
        version_number=r.version_number,
        source_type=r.source_type,
        window_label=r.window_label,
        task_type=r.task_type,
        status=r.status,
        eligible_count=r.eligible_count,
        evaluated_count=r.evaluated_count,
        label_coverage_pct=r.label_coverage_pct,
        metrics=json.loads(r.metrics_json),
        baseline_metrics=json.loads(r.baseline_metrics_json),
        confidence_intervals=json.loads(r.confidence_intervals_json),
        diagnostics=json.loads(r.diagnostics_json),
        fairness_status=r.fairness_status,
        fairness_summary=json.loads(r.fairness_summary_json),
        fairness_groups=[
            FairnessGroupOut(
                id=g.id,
                sensitive_attribute=g.sensitive_attribute,
                group_value=g.group_value,
                group_size=g.group_size,
                low_sample_warning=g.low_sample_warning,
                metrics=json.loads(g.metrics_json),
                confidence_intervals=json.loads(g.confidence_intervals_json),
            )
            for g in groups
        ],
        actor=r.actor,
        created_at=r.created_at,
    )


def _serialize_shap(r: ShapRunRecord) -> ShapRunOut:
    return ShapRunOut(
        id=r.id,
        model_id=r.model_id,
        model_version_id=r.model_version_id,
        version_number=r.version_number,
        source_type=r.source_type,
        explainer_type=r.explainer_type,
        output_scale=r.output_scale,
        background_sample_size=r.background_sample_size,
        evaluated_sample_size=r.evaluated_sample_size,
        additivity_max_error=r.additivity_max_error,
        additivity_passed=r.additivity_passed,
        spearman_rank_corr=r.spearman_rank_corr,
        global_importance=json.loads(r.global_importance_json),
        notes=r.notes,
        actor=r.actor,
        created_at=r.created_at,
    )


@router.post(
    "/models/{model_id}/reliability/run", response_model=ReliabilityRunOut, status_code=201
)
def run_reliability_endpoint(
    model_id: str,
    payload: RunReliabilityRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> ReliabilityRunOut:
    run = run_reliability_and_fairness(
        db,
        model_id=model_id,
        model_version_id=payload.model_version_id,
        source_type=payload.source_type,
        window_label=payload.window_label,
        actor=actor,
        settings=settings,
    )
    return _serialize_rel(db, run)


@router.get("/models/{model_id}/reliability/runs", response_model=list[ReliabilityRunOut])
def list_reliability_runs(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    model_version_id: str | None = Query(default=None),
    limit: int = Query(default=15, ge=1, le=50),
) -> list[ReliabilityRunOut]:
    q = db.query(ReliabilityRunRecord).filter(ReliabilityRunRecord.model_id == model_id)
    if model_version_id:
        q = q.filter(ReliabilityRunRecord.model_version_id == model_version_id)
    rows = q.order_by(ReliabilityRunRecord.created_at.desc()).limit(limit).all()
    return [_serialize_rel(db, r) for r in rows]


@router.get("/reliability/runs/{run_id}", response_model=ReliabilityRunOut)
def get_reliability_run(
    run_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> ReliabilityRunOut:
    run = db.query(ReliabilityRunRecord).filter(ReliabilityRunRecord.id == run_id).first()
    if run is None:
        raise AppError("RELIABILITY_RUN_NOT_FOUND", f"Reliability run '{run_id}' not found.", 404)
    return _serialize_rel(db, run)


@router.post("/models/{model_id}/reliability/threshold-eval")
def threshold_eval_endpoint(
    model_id: str,
    payload: ExploratoryThresholdRequest,
    db: Annotated[Session, Depends(get_db)],
) -> dict[str, object]:
    return evaluate_exploratory_threshold(
        db,
        model_id=model_id,
        threshold=payload.threshold,
        model_version_id=payload.model_version_id,
        source_type=payload.source_type,
        window_label=payload.window_label,
    )


@router.post("/models/{model_id}/shap/run", response_model=ShapRunOut, status_code=201)
def run_shap_endpoint(
    model_id: str,
    payload: RunShapRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> ShapRunOut:
    rec = run_global_shap(
        db,
        model_id=model_id,
        model_version_id=payload.model_version_id,
        source_type=payload.source_type,
        max_eval_rows=payload.max_eval_rows,
        actor=actor,
        settings=settings,
    )
    return _serialize_shap(rec)


@router.get("/models/{model_id}/shap/runs", response_model=list[ShapRunOut])
def list_shap_runs(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    model_version_id: str | None = Query(default=None),
    limit: int = Query(default=15, ge=1, le=50),
) -> list[ShapRunOut]:
    q = db.query(ShapRunRecord).filter(ShapRunRecord.model_id == model_id)
    if model_version_id:
        q = q.filter(ShapRunRecord.model_version_id == model_version_id)
    rows = q.order_by(ShapRunRecord.created_at.desc()).limit(limit).all()
    return [_serialize_shap(r) for r in rows]


@router.post("/models/{model_id}/predictions/{prediction_id}/shap")
def explain_prediction_endpoint(
    model_id: str,
    prediction_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    return explain_single_prediction(
        db, model_id=model_id, prediction_id=prediction_id, settings=settings
    )
