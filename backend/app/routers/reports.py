"""Phase 7 REST router: Reports generation, checksum-verified downloads & timeline."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import ReportRecord
from app.db.session import get_db
from app.schemas.reports import GenerateReportRequest, ReportOut
from app.services.reports import (
    build_deployment_timeline,
    generate_and_persist_report,
    read_report_file,
)

router = APIRouter(tags=["reports"])

MEDIA_TYPES = {
    "json": "application/json",
    "csv": "text/csv; charset=utf-8",
    "html": "text/html; charset=utf-8",
}


def _serialize_report(r: ReportRecord) -> ReportOut:
    return ReportOut(
        id=r.id,
        model_id=r.model_id,
        model_version_id=r.model_version_id,
        version_number=r.version_number,
        template_type=r.template_type,
        detail_level=r.detail_level,
        report_format=r.report_format,
        source_type=r.source_type,
        window_label=r.window_label,
        title=r.title,
        artifact_sha256=r.artifact_sha256,
        file_size_bytes=r.file_size_bytes,
        lineage=json.loads(r.lineage_json or "{}"),
        evidence_coverage=json.loads(r.evidence_coverage_json or "{}"),
        generated_by=r.generated_by,
        created_at=r.created_at,
    )


@router.post("/models/{model_id}/reports", response_model=ReportOut, status_code=201)
def create_report(
    model_id: str,
    payload: GenerateReportRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> ReportOut:
    rec = generate_and_persist_report(
        db,
        model_id=model_id,
        model_version_id=payload.model_version_id,
        template_type=payload.template_type,
        detail_level=payload.detail_level,
        report_format=payload.report_format,
        source_type=payload.source_type,
        window_label=payload.window_label,
        actor=actor,
        settings=settings,
    )
    return _serialize_report(rec)


@router.get("/reports", response_model=list[ReportOut])
def list_reports(
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    model_id: str | None = Query(default=None),
    limit: int = Query(default=40, ge=1, le=100),
) -> list[ReportOut]:
    q = db.query(ReportRecord)
    if model_id:
        q = q.filter(ReportRecord.model_id == model_id)
    rows = q.order_by(ReportRecord.created_at.desc()).limit(limit).all()
    return [_serialize_report(r) for r in rows]


@router.get("/reports/{report_id}/download")
def download_report(
    report_id: str,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    _actor: Annotated[str, Depends(require_admin_access)],
) -> Response:
    rec = db.query(ReportRecord).filter(ReportRecord.id == report_id).first()
    if rec is None:
        raise AppError("REPORT_NOT_FOUND", "Report not found.", 404)
    raw = read_report_file(rec, settings=settings)
    filename = (
        f"modelguard-{rec.template_type}-v{rec.version_number}-{rec.id[:8]}.{rec.report_format}"
    )
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-Content-Type-Options": "nosniff",
        "X-Report-SHA256": rec.artifact_sha256,
    }
    if rec.report_format == "html":
        headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline';"
    return Response(
        content=raw,
        media_type=MEDIA_TYPES.get(rec.report_format, "application/octet-stream"),
        headers=headers,
    )


@router.get("/deployments/timeline")
def get_deployment_timeline(
    db: Annotated[Session, Depends(get_db)],
    _actor: Annotated[str, Depends(require_admin_access)],
    model_id: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=200),
) -> list[dict[str, object]]:
    return build_deployment_timeline(db, model_id=model_id, limit=limit)
