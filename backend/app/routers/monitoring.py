"""Live Monitoring REST & SSE router (Phase 2)."""

from __future__ import annotations

import csv
import io
import json
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Header, Query, UploadFile
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import (
    GroundTruthLabelRecord,
    LabelRevisionLogRecord,
    ModelRecord,
    MonitoringBatchRecord,
    PredictionLogRecord,
)
from app.db.session import get_db
from app.schemas.monitoring import (
    AttachLabelsRequest,
    ControlledReplayRequest,
    LabelRevisionOut,
    MonitoringBatchOut,
    PredictionLogOut,
    SinglePredictRequest,
)
from app.services.events import event_broker
from app.services.monitoring import (
    attach_ground_truth_labels,
    compute_monitoring_summary,
    run_controlled_replay,
    run_csv_batch_prediction,
    run_predictions,
)

router = APIRouter(tags=["monitoring"])


def _serialize_prediction(
    log: PredictionLogRecord, label: GroundTruthLabelRecord | None = None
) -> PredictionLogOut:
    return PredictionLogOut(
        id=log.id,
        request_id=log.request_id,
        batch_id=log.batch_id,
        model_id=log.model_id,
        model_version_id=log.model_version_id,
        version_number=log.version_number,
        mlflow_version=log.mlflow_version,
        source_type=log.source_type,
        status=log.status,
        error_message=log.error_message,
        external_row_id=log.external_row_id,
        predicted_label=log.predicted_label,
        predicted_proba=log.predicted_proba,
        predicted_value=log.predicted_value,
        inference_latency_ms=log.inference_latency_ms,
        missing_fields=json.loads(log.missing_fields_json),
        unseen_categories=json.loads(log.unseen_categories_json),
        schema_warnings=json.loads(log.schema_warnings_json),
        true_label=label.true_label if label else None,
        label_revision_count=label.revision_count if label else 0,
        created_at=log.created_at,
    )


def _serialize_batch(b: MonitoringBatchRecord) -> MonitoringBatchOut:
    return MonitoringBatchOut(
        id=b.id,
        model_id=b.model_id,
        model_version_id=b.model_version_id,
        source_type=b.source_type,
        ingestion_mode=b.ingestion_mode,
        scenario_config=json.loads(b.scenario_config_json),
        total_rows_received=b.total_rows_received,
        succeeded_count=b.succeeded_count,
        failed_count=b.failed_count,
        missing_value_rows=b.missing_value_rows,
        unseen_category_rows=b.unseen_category_rows,
        schema_warning_rows=b.schema_warning_rows,
        avg_inference_latency_ms=b.avg_inference_latency_ms,
        p95_inference_latency_ms=b.p95_inference_latency_ms,
        batch_processing_ms=b.batch_processing_ms,
        target_column_ignored=b.target_column_ignored,
        synthetic_labels_blocked=b.synthetic_labels_blocked,
        actor=b.actor,
        ingested_at=b.ingested_at,
    )


@router.post("/models/{model_id}/predict")
def predict_single(
    model_id: str,
    payload: SinglePredictRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    record = dict(payload.features)
    if payload.external_row_id:
        record["external_row_id"] = payload.external_row_id
    batch, logs = run_predictions(
        db,
        model_id=model_id,
        records=[record],
        source_type=payload.source_type,
        ingestion_mode="single",
        model_version_id=payload.model_version_id,
        actor=actor,
        settings=settings,
    )
    return {
        "batch": _serialize_batch(batch).model_dump(),
        "prediction": _serialize_prediction(logs[0]).model_dump(),
    }


@router.post("/models/{model_id}/batches/upload")
async def upload_prediction_batch(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
    file: UploadFile = File(...),  # noqa: B008
    source_type: str = Form(default="production"),
    model_version_id: str = Form(default=""),
) -> dict[str, object]:
    raw_bytes = await file.read()
    batch, _logs = run_csv_batch_prediction(
        db,
        model_id=model_id,
        filename=file.filename or "batch.csv",
        raw_bytes=raw_bytes,
        source_type=source_type,
        model_version_id=model_version_id.strip() or None,
        actor=actor,
        settings=settings,
    )
    return {"batch": _serialize_batch(batch).model_dump()}


@router.post("/models/{model_id}/batches/replay")
def controlled_drift_replay(
    model_id: str,
    payload: ControlledReplayRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    return run_controlled_replay(
        db,
        model_id=model_id,
        sample_size=payload.sample_size,
        severity=payload.severity,
        shift_types=payload.shift_types,
        attach_benchmark_labels=payload.attach_benchmark_labels,
        random_seed=payload.random_seed,
        model_version_id=payload.model_version_id,
        actor=actor,
        settings=settings,
    )


@router.post("/models/{model_id}/labels")
def attach_labels_json(
    model_id: str,
    payload: AttachLabelsRequest,
    db: Annotated[Session, Depends(get_db)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    return attach_ground_truth_labels(
        db,
        model_id=model_id,
        items=[item.model_dump() for item in payload.labels],
        allow_correction=payload.allow_correction,
        reason=payload.reason,
        actor=actor,
    )


@router.post("/models/{model_id}/labels/upload")
async def attach_labels_csv(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
    file: UploadFile = File(...),  # noqa: B008
    allow_correction: bool = Form(default=False),
    reason: str = Form(default=""),
) -> dict[str, object]:
    if not (file.filename or "").lower().endswith(".csv"):
        raise AppError("INVALID_FILE_TYPE", "Only .csv label files are allowed.", 400)
    raw_bytes = await file.read()
    if len(raw_bytes) > settings.modelguard_max_upload_mb * 1024 * 1024:
        raise AppError("FILE_TOO_LARGE", "Label CSV exceeds upload limit.", 413)
    try:
        reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")))
        items = [
            {
                "prediction_id": (row.get("prediction_id") or "").strip(),
                "true_label": (row.get("true_label") or "").strip(),
                "label_source": (row.get("label_source") or "csv_verified").strip(),
            }
            for row in reader
        ]
    except Exception as exc:
        raise AppError("MALFORMED_CSV", f"Failed to parse label CSV: {exc}", 400) from exc
    if not items:
        raise AppError("EMPTY_FILE", "Uploaded label CSV has no rows.", 400)
    return attach_ground_truth_labels(
        db,
        model_id=model_id,
        items=items,
        allow_correction=allow_correction,
        reason=reason,
        actor=actor,
    )


@router.get("/models/{model_id}/monitoring/summary")
def monitoring_summary(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    model_version_id: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
) -> dict[str, object]:
    return compute_monitoring_summary(
        db,
        model_id=model_id,
        model_version_id=model_version_id,
        source_type=source_type,
    )


@router.get("/models/{model_id}/monitoring/batches", response_model=list[MonitoringBatchOut])
def list_monitoring_batches(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    model_version_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[MonitoringBatchOut]:
    q = db.query(MonitoringBatchRecord).filter(MonitoringBatchRecord.model_id == model_id)
    if model_version_id:
        q = q.filter(MonitoringBatchRecord.model_version_id == model_version_id)
    return [
        _serialize_batch(b)
        for b in q.order_by(MonitoringBatchRecord.ingested_at.desc()).limit(limit).all()
    ]


@router.get("/models/{model_id}/monitoring/predictions", response_model=list[PredictionLogOut])
def list_prediction_logs(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    model_version_id: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[PredictionLogOut]:
    q = db.query(PredictionLogRecord).filter(PredictionLogRecord.model_id == model_id)
    if model_version_id:
        q = q.filter(PredictionLogRecord.model_version_id == model_version_id)
    if source_type and source_type != "all":
        q = q.filter(PredictionLogRecord.source_type == source_type)
    if status and status != "all":
        q = q.filter(PredictionLogRecord.status == status)
    logs = q.order_by(PredictionLogRecord.created_at.desc()).offset(offset).limit(limit).all()
    pids = [p.id for p in logs]
    lbl_map: dict[str, GroundTruthLabelRecord] = {}
    if pids:
        for lbl in (
            db.query(GroundTruthLabelRecord)
            .filter(GroundTruthLabelRecord.prediction_id.in_(pids))
            .all()
        ):
            lbl_map[lbl.prediction_id] = lbl
    return [_serialize_prediction(p, lbl_map.get(p.id)) for p in logs]


@router.get("/models/{model_id}/monitoring/label-revisions", response_model=list[LabelRevisionOut])
def list_label_revisions(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    limit: int = Query(default=50, ge=1, le=200),
) -> list[LabelRevisionOut]:
    rows = (
        db.query(LabelRevisionLogRecord)
        .filter(LabelRevisionLogRecord.model_id == model_id)
        .order_by(LabelRevisionLogRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        LabelRevisionOut(
            id=r.id,
            prediction_id=r.prediction_id,
            previous_label=r.previous_label,
            new_label=r.new_label,
            action=r.action,
            reason=r.reason,
            actor=r.actor,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/models/{model_id}/monitoring/sample-input")
def sample_feature_template(
    model_id: str,
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    """Return one held-out monitoring_pool row (target stripped) for live UI testing."""
    import pandas as pd

    from app.db.models import DatasetRecord
    from app.services.datasets import load_split_dataframe

    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()
    if dataset is None:
        raise AppError("DATASET_NOT_FOUND", "Dataset not found.", 404)

    pool_df = load_split_dataframe(dataset, "monitoring_pool")
    row = pool_df.drop(columns=[dataset.target_column], errors="ignore").iloc[0]
    features = {
        k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()
    }
    return {
        "features": features,
        "source_note": "Held-out monitoring_pool sample with target column stripped.",
    }


@router.get("/models/{model_id}/monitoring/stream")
async def monitoring_stream(
    model_id: str,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    last_event_id: int = Query(default=0, ge=0),
) -> EventSourceResponse:
    """Reconnection-safe SSE stream deduplicating via monotonic event IDs."""
    effective_last_id = last_event_id
    if last_event_id_header and last_event_id_header.isdigit():
        effective_last_id = max(effective_last_id, int(last_event_id_header))
    return EventSourceResponse(
        event_broker.subscribe(model_id=model_id, last_event_id=effective_last_id)
    )
