"""Phase 5 REST router: AI Diagnosis, Recommendations Lifecycle & Grounded Q&A."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import DiagnosisRecord, RecommendationRecord
from app.db.session import get_db
from app.schemas.diagnosis import (
    AskDiagnosisRequest,
    DiagnosisOut,
    RecommendationOut,
    RunDiagnosisRequest,
    UpdateRecommendationRequest,
)
from app.services.diagnosis import (
    answer_diagnosis_question,
    run_diagnosis,
    update_recommendation_status,
)

router = APIRouter(tags=["diagnosis"])


def _serialize_rec(r: RecommendationRecord) -> RecommendationOut:
    return RecommendationOut(
        id=r.id,
        diagnosis_id=r.diagnosis_id,
        model_id=r.model_id,
        priority=r.priority,
        category=r.category,
        action_title=r.action_title,
        purpose=r.purpose,
        evidence_strength=r.evidence_strength,
        evidence_ids=json.loads(r.evidence_ids_json),
        target_route=r.target_route,
        status=r.status,
        resolution_type=r.resolution_type or "",
        verification_evidence=json.loads(r.verification_evidence_json or "{}"),
        verification_note=r.verification_note,
        updated_by=r.updated_by,
        updated_at=r.updated_at,
        created_at=r.created_at,
    )


def _serialize_diag(db: Session, d: DiagnosisRecord) -> DiagnosisOut:
    recs = (
        db.query(RecommendationRecord)
        .filter(RecommendationRecord.diagnosis_id == d.id)
        .order_by(RecommendationRecord.priority.asc())
        .all()
    )
    return DiagnosisOut(
        id=d.id,
        model_id=d.model_id,
        model_version_id=d.model_version_id,
        version_number=d.version_number,
        source_type=d.source_type,
        window_label=d.window_label,
        drift_run_id=d.drift_run_id,
        reliability_run_id=d.reliability_run_id,
        shap_run_id=d.shap_run_id,
        source_mode=d.source_mode,
        llm_model=d.llm_model,
        fallback_reason=d.fallback_reason,
        overall_status=d.overall_status,
        summary=d.summary,
        findings=json.loads(d.findings_json),
        contradictions=json.loads(d.contradictions_json),
        stale_warnings=json.loads(d.stale_warnings_json),
        evidence_packet=json.loads(d.evidence_packet_json),
        recovery_handoff=json.loads(d.recovery_handoff_json),
        recommendations=[_serialize_rec(r) for r in recs],
        actor=d.actor,
        created_at=d.created_at,
    )


@router.post("/models/{model_id}/diagnose", response_model=DiagnosisOut, status_code=201)
def run_model_diagnosis(
    model_id: str,
    payload: RunDiagnosisRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> DiagnosisOut:
    diag = run_diagnosis(
        db,
        model_id=model_id,
        model_version_id=payload.model_version_id,
        source_type=payload.source_type,
        window_label=payload.window_label,
        drift_run_id=payload.drift_run_id,
        reliability_run_id=payload.reliability_run_id,
        shap_run_id=payload.shap_run_id,
        use_gemini=payload.use_gemini,
        actor=actor,
        settings=settings,
    )
    return _serialize_diag(db, diag)


@router.get("/models/{model_id}/diagnoses", response_model=list[DiagnosisOut])
def list_model_diagnoses(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=20, ge=1, le=50),
) -> list[DiagnosisOut]:
    rows = (
        db.query(DiagnosisRecord)
        .filter(DiagnosisRecord.model_id == model_id)
        .order_by(DiagnosisRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return [_serialize_diag(db, r) for r in rows]


@router.get("/diagnoses/{diagnosis_id}", response_model=DiagnosisOut)
def get_diagnosis(diagnosis_id: str, db: Annotated[Session, Depends(get_db)]) -> DiagnosisOut:
    diag = db.query(DiagnosisRecord).filter(DiagnosisRecord.id == diagnosis_id).first()
    if diag is None:
        raise AppError("DIAGNOSIS_NOT_FOUND", "Diagnosis not found.", 404)
    return _serialize_diag(db, diag)


@router.patch("/recommendations/{recommendation_id}", response_model=RecommendationOut)
def patch_recommendation(
    recommendation_id: str,
    payload: UpdateRecommendationRequest,
    db: Annotated[Session, Depends(get_db)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> RecommendationOut:
    rec = update_recommendation_status(
        db,
        recommendation_id=recommendation_id,
        new_status=payload.status,
        verification_note=payload.verification_note,
        actor=actor,
    )
    return _serialize_rec(rec)


@router.post("/diagnoses/{diagnosis_id}/ask")
def ask_diagnosis(
    diagnosis_id: str,
    payload: AskDiagnosisRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    _actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    return answer_diagnosis_question(
        db,
        diagnosis_id=diagnosis_id,
        question=payload.question,
        settings=settings,
    )
