"""Drift Detection REST router (Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import resolve_safe_path
from app.core.security import require_admin_access
from app.db.models import DriftRunRecord, FeatureDriftResultRecord
from app.db.session import get_db
from app.schemas.drift import (
    DriftRunDetailOut,
    DriftRunSummaryOut,
    FeatureDriftOut,
    RunDriftRequest,
)
from app.services.drift import DEFAULT_THRESHOLDS, run_drift_check

router = APIRouter(tags=["drift"])

SEVERITY_ORDER = {"severe": 0, "moderate": 1, "mild": 2, "none": 3}
STATUS_ORDER = {
    "drift_detected": 0,
    "no_significant_drift": 1,
    "insufficient_evidence": 2,
    "not_applicable": 3,
}


def _serialize_run(r: DriftRunRecord) -> DriftRunSummaryOut:
    return DriftRunSummaryOut(
        id=r.id,
        model_id=r.model_id,
        model_version_id=r.model_version_id,
        version_number=r.version_number,
        source_type=r.source_type,
        window_label=r.window_label,
        overall_status=r.overall_status,
        raw_sample_size=r.raw_sample_size,
        unique_sample_size=r.unique_sample_size,
        reference_sample_size=r.reference_sample_size,
        dedup_removed_count=r.dedup_removed_count,
        low_sample_warning=r.low_sample_warning,
        features_evaluated=r.features_evaluated,
        features_drifted=r.features_drifted,
        features_insufficient=r.features_insufficient,
        features_not_applicable=r.features_not_applicable,
        share_drifted_features=r.share_drifted_features,
        prediction_drift=json.loads(r.prediction_drift_json),
        performance_delta=json.loads(r.performance_delta_json),
        concept_drift_assessment=json.loads(r.concept_drift_assessment_json),
        thresholds=json.loads(r.thresholds_json),
        evidently_summary=json.loads(r.evidently_summary_json),
        reconciliation_note=r.reconciliation_note,
        has_evidently_report=bool(
            r.evidently_report_path and Path(r.evidently_report_path).is_file()
        ),
        actor=r.actor,
        created_at=r.created_at,
    )


def _serialize_feature(f: FeatureDriftResultRecord) -> FeatureDriftOut:
    return FeatureDriftOut(
        id=f.id,
        feature_name=f.feature_name,
        feature_type=f.feature_type,
        status=f.status,
        severity=f.severity,
        test_name=f.test_name,
        test_statistic=f.test_statistic,
        p_value=f.p_value,
        fdr_q_value=f.fdr_q_value,
        psi=f.psi,
        wasserstein_norm=f.wasserstein_norm,
        js_distance=f.js_distance,
        missing_rate_ref=f.missing_rate_ref,
        missing_rate_cur=f.missing_rate_cur,
        missing_rate_delta=f.missing_rate_delta,
        unseen_category_rate=f.unseen_category_rate,
        practical_trigger=f.practical_trigger,
        statistical_trigger=f.statistical_trigger,
        explanation=f.explanation,
        distribution=json.loads(f.distribution_json),
    )


@router.get("/drift/defaults")
def get_drift_defaults() -> dict[str, object]:
    return {
        "authoritative_engine": "scipy_bh_fdr_effect_size",
        "thresholds": DEFAULT_THRESHOLDS,
        "status_taxonomy": [
            "no_significant_drift",
            "drift_detected",
            "insufficient_evidence",
            "not_applicable",
        ],
    }


@router.post("/models/{model_id}/drift/run", response_model=DriftRunDetailOut, status_code=201)
def run_model_drift_check(
    model_id: str,
    payload: RunDriftRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> DriftRunDetailOut:
    overrides = (
        {k: v for k, v in payload.thresholds.model_dump().items() if v is not None}
        if payload.thresholds
        else None
    )
    run = run_drift_check(
        db,
        model_id=model_id,
        model_version_id=payload.model_version_id,
        source_type=payload.source_type,
        window_label=payload.window_label,
        threshold_overrides=overrides,
        generate_evidently=payload.generate_evidently,
        actor=actor,
        settings=settings,
    )
    features = (
        db.query(FeatureDriftResultRecord)
        .filter(FeatureDriftResultRecord.drift_run_id == run.id)
        .all()
    )
    features.sort(
        key=lambda f: (
            STATUS_ORDER.get(f.status, 9),
            SEVERITY_ORDER.get(f.severity, 9),
            -(f.psi or 0.0),
            -(f.js_distance or 0.0),
        )
    )
    return DriftRunDetailOut(
        **_serialize_run(run).model_dump(),
        features=[_serialize_feature(f) for f in features],
    )


@router.get("/models/{model_id}/drift/runs", response_model=list[DriftRunSummaryOut])
def list_drift_runs(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    model_version_id: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
) -> list[DriftRunSummaryOut]:
    q = db.query(DriftRunRecord).filter(DriftRunRecord.model_id == model_id)
    if model_version_id:
        q = q.filter(DriftRunRecord.model_version_id == model_version_id)
    if source_type and source_type != "all":
        q = q.filter(DriftRunRecord.source_type == source_type)
    rows = q.order_by(DriftRunRecord.created_at.desc()).limit(limit).all()
    return [_serialize_run(r) for r in rows]


@router.get("/drift/runs/{run_id}", response_model=DriftRunDetailOut)
def get_drift_run_detail(
    run_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> DriftRunDetailOut:
    run = db.query(DriftRunRecord).filter(DriftRunRecord.id == run_id).first()
    if run is None:
        raise AppError("DRIFT_RUN_NOT_FOUND", f"Drift run '{run_id}' not found.", 404)
    features = (
        db.query(FeatureDriftResultRecord)
        .filter(FeatureDriftResultRecord.drift_run_id == run.id)
        .all()
    )
    features.sort(
        key=lambda f: (
            STATUS_ORDER.get(f.status, 9),
            SEVERITY_ORDER.get(f.severity, 9),
            -(f.psi or 0.0),
            -(f.js_distance or 0.0),
        )
    )
    return DriftRunDetailOut(
        **_serialize_run(run).model_dump(),
        features=[_serialize_feature(f) for f in features],
    )


@router.get("/drift/runs/{run_id}/evidently-html")
def get_evidently_html(
    run_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    _actor: Annotated[str, Depends(require_admin_access)],
) -> HTMLResponse:
    run = db.query(DriftRunRecord).filter(DriftRunRecord.id == run_id).first()
    if run is None:
        raise AppError("DRIFT_RUN_NOT_FOUND", f"Drift run '{run_id}' not found.", 404)
    if not run.evidently_report_path:
        raise AppError("REPORT_NOT_AVAILABLE", "No Evidently HTML report for this run.", 404)

    artifacts_root = Path(settings.modelguard_artifacts_dir)
    if not artifacts_root.is_absolute():
        artifacts_root = BACKEND_DIR / artifacts_root
    safe_path = resolve_safe_path(artifacts_root, "drift", run.id, "evidently_report.html")
    if not safe_path.is_file():
        raise AppError("REPORT_NOT_AVAILABLE", "Evidently HTML file missing on disk.", 404)

    return HTMLResponse(
        content=safe_path.read_text(encoding="utf-8"),
        headers={
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        },
    )
