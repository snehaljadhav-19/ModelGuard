"""Phase 6 REST & SSE router: Recovery Eligibility, Retraining Jobs, Gate & Safe Promotion."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import RetrainingJobRecord
from app.db.session import get_db
from app.schemas.retraining import (
    CreateRetrainingJobRequest,
    JobDecisionRequest,
    RetrainingJobOut,
)
from app.services.events import event_broker
from app.services.retraining import (
    approve_and_promote_job,
    assess_recovery_eligibility,
    cancel_retraining_job,
    create_retraining_job,
    execute_retraining_job,
    reject_candidate_job,
    start_retraining_background,
)

router = APIRouter(tags=["retraining"])


def _serialize_job(j: RetrainingJobRecord) -> RetrainingJobOut:
    return RetrainingJobOut(
        id=j.id,
        model_id=j.model_id,
        source_diagnosis_id=j.source_diagnosis_id,
        champion_version_id=j.champion_version_id,
        candidate_version_id=j.candidate_version_id,
        run_source=j.run_source,
        status=j.status,
        eligibility_outcome=j.eligibility_outcome,
        blocked_reason=j.blocked_reason,
        error_message=j.error_message,
        cancel_requested=j.cancel_requested,
        current_stage=j.current_stage,
        progress_pct=j.progress_pct,
        stage_log=json.loads(j.stage_log_json or "[]"),
        config=json.loads(j.config_json or "{}"),
        verified_labels_used_count=j.verified_labels_used_count,
        evaluation_split_name=j.evaluation_split_name,
        holdout_eval_count=j.holdout_eval_count,
        comparison=json.loads(j.comparison_json or "{}"),
        gate_decision=j.gate_decision,
        gate_checks=json.loads(j.gate_checks_json or "[]"),
        approval_status=j.approval_status,
        approval_note=j.approval_note,
        approved_by=j.approved_by,
        approved_at=j.approved_at,
        created_by=j.created_by,
        started_at=j.started_at,
        completed_at=j.completed_at,
        created_at=j.created_at,
        updated_at=j.updated_at,
    )


@router.get("/models/{model_id}/recovery/eligibility")
def get_recovery_eligibility(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    diagnosis_id: str | None = Query(default=None),
    run_source: str = Query(default="benchmark_recovery"),
) -> dict[str, object]:
    return assess_recovery_eligibility(
        db,
        model_id=model_id,
        diagnosis_id=diagnosis_id,
        run_source=run_source,
    )


@router.post("/models/{model_id}/retraining/jobs", response_model=RetrainingJobOut, status_code=201)
def start_retraining_job(
    model_id: str,
    payload: CreateRetrainingJobRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> RetrainingJobOut:
    cfg_dict = payload.model_dump(exclude={"source_diagnosis_id", "run_source", "run_async"})
    job = create_retraining_job(
        db,
        model_id=model_id,
        config=cfg_dict,
        source_diagnosis_id=payload.source_diagnosis_id,
        run_source=payload.run_source,
        actor=actor,
        settings=settings,
    )
    if job.status == "queued":
        if payload.run_async:
            start_retraining_background(job.id, settings=settings)
        else:
            job = execute_retraining_job(db, job.id, settings=settings)
    return _serialize_job(job)


@router.get("/models/{model_id}/retraining/jobs", response_model=list[RetrainingJobOut])
def list_retraining_jobs(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    run_source: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=50),
) -> list[RetrainingJobOut]:
    q = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.model_id == model_id)
    if run_source and run_source != "all":
        q = q.filter(RetrainingJobRecord.run_source == run_source)
    rows = q.order_by(RetrainingJobRecord.created_at.desc()).limit(limit).all()
    return [_serialize_job(r) for r in rows]


@router.get("/retraining/jobs/{job_id}", response_model=RetrainingJobOut)
def get_retraining_job(job_id: str, db: Annotated[Session, Depends(get_db)]) -> RetrainingJobOut:
    job = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
    if job is None:
        raise AppError("JOB_NOT_FOUND", "Retraining job not found.", 404)
    return _serialize_job(job)


@router.post("/retraining/jobs/{job_id}/cancel", response_model=RetrainingJobOut)
def cancel_job(
    job_id: str,
    db: Annotated[Session, Depends(get_db)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> RetrainingJobOut:
    job = cancel_retraining_job(db, job_id=job_id, actor=actor)
    return _serialize_job(job)


@router.post("/retraining/jobs/{job_id}/approve")
def approve_job(
    job_id: str,
    payload: JobDecisionRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    job, event = approve_and_promote_job(
        db, job_id=job_id, note=payload.note, actor=actor, settings=settings
    )
    return {
        "job": _serialize_job(job).model_dump(),
        "deployment_event": {
            "id": event.id,
            "model_id": event.model_id,
            "from_version_id": event.from_version_id,
            "to_version_id": event.to_version_id,
            "to_mlflow_version": event.to_mlflow_version,
            "event_type": event.event_type,
            "reason": event.reason,
            "actor": event.actor,
            "created_at": event.created_at,
        },
    }


@router.post("/retraining/jobs/{job_id}/reject", response_model=RetrainingJobOut)
def reject_job(
    job_id: str,
    payload: JobDecisionRequest,
    db: Annotated[Session, Depends(get_db)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> RetrainingJobOut:
    job = reject_candidate_job(db, job_id=job_id, note=payload.note, actor=actor)
    return _serialize_job(job)


@router.get("/models/{model_id}/retraining/stream")
async def stream_retraining_progress(
    model_id: str,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> EventSourceResponse:
    parsed_id = 0
    if last_event_id and last_event_id.isdigit():
        parsed_id = int(last_event_id)
    return EventSourceResponse(event_broker.subscribe(model_id=model_id, last_event_id=parsed_id))
