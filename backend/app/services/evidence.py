"""Common evidence scope and freshness checks for diagnosis, reports and recovery."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from app.core.hashing import sha256_json
from app.db.models import DriftRunRecord, GroundTruthLabelRecord, PredictionLogRecord

WINDOW_DELTAS = {
    "all": None,
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
}


def window_cutoff(window: str, as_of: datetime) -> str | None:
    delta = WINDOW_DELTAS[window]
    return (as_of - delta).isoformat() if delta else None


def scope_state(
    db: Session,
    model_id: str,
    version_id: str,
    source: str,
    window: str,
    *,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Fingerprint exact prediction membership and label revisions, without exporting rows."""
    now = as_of or datetime.now(UTC)
    query = (
        db.query(PredictionLogRecord, GroundTruthLabelRecord)
        .outerjoin(
            GroundTruthLabelRecord,
            GroundTruthLabelRecord.prediction_id == PredictionLogRecord.id,
        )
        .filter(
            PredictionLogRecord.model_id == model_id,
            PredictionLogRecord.model_version_id == version_id,
            PredictionLogRecord.created_at <= now.isoformat(),
        )
    )
    if source != "all":
        query = query.filter(PredictionLogRecord.source_type == source)
    cutoff = window_cutoff(window, now)
    if cutoff:
        query = query.filter(PredictionLogRecord.created_at >= cutoff)
    rows = query.order_by(PredictionLogRecord.id).all()
    entries = [
        (
            p.id,
            p.source_type,
            p.status,
            p.input_hash,
            p.created_at,
            (lbl.revision_count, lbl.verified, lbl.updated_at) if lbl else None,
        )
        for p, lbl in rows
    ]
    latest = max(
        [p.created_at for p, _ in rows] + [lbl.updated_at for _, lbl in rows if lbl],
        default="",
    )
    return {
        "fingerprint": sha256_json(entries),
        "latest_change": latest,
        "sources": sorted({p.source_type for p, _ in rows}),
        "count": len(rows),
    }


def stored_fingerprint(run: Any) -> str | None:
    for field in ("evidently_summary_json", "diagnostics_json", "evidence_packet_json"):
        if hasattr(run, field):
            return json.loads(getattr(run, field) or "{}").get("_scope_fingerprint")
    return None


def run_is_current(run: Any, state: dict[str, Any], window: str) -> bool:
    """Legacy all-time runs are allowed only if no newer observations/labels exist.

    Legacy rolling-window runs cannot prove their membership and must be rerun.
    """
    fingerprint = stored_fingerprint(run)
    if fingerprint:
        return fingerprint == state["fingerprint"]
    return window == "all" and state["latest_change"] <= run.created_at


def select_current_run(
    db: Session,
    record: Any,
    *,
    model_id: str,
    version_id: str,
    source: str,
    window: str,
    state: dict[str, Any],
    explicit_id: str | None = None,
    allow_equivalent_single_source: bool = False,
) -> tuple[Any | None, str | None]:
    """Return only the latest compatible, fresh run; do not fall back to older runs."""
    has_window = hasattr(record, "window_label")
    q = db.query(record).filter(record.model_id == model_id, record.model_version_id == version_id)
    if explicit_id:
        q = q.filter(record.id == explicit_id)
    sources = [source]
    if allow_equivalent_single_source and source == "all" and len(state["sources"]) == 1:
        sources += state["sources"]
    q = q.filter(record.source_type.in_(sources))
    if has_window:
        q = q.filter(record.window_label == window)
    elif window != "all":
        return None, "SHAP is all-time only; excluded from a bounded window."
    run = q.order_by(record.created_at.desc(), record.id.desc()).first()
    if run is None:
        if explicit_id:
            old = (
                db.query(record)
                .filter(record.id == explicit_id, record.model_id == model_id)
                .first()
            )
            if old:
                old_window = getattr(old, "window_label", "all")
                mismatches: list[str] = []
                if old.model_version_id != version_id:
                    mismatches.append(f"superseded v{old.version_number}")
                if old.source_type != source and not (
                    allow_equivalent_single_source and source == "all"
                ):
                    mismatches.append(f"source ({old.source_type}) vs requested ({source})")
                if old_window != window:
                    mismatches.append(f"window '{old_window}' vs requested '{window}'")
                detail = "; ".join(mismatches) if mismatches else "scope mismatch"
                return None, f"Excluded incompatible run {explicit_id[:8]}: {detail}."
            return None, "Requested evidence run not found for this model."
        return None, None
    # SHAP does not depend on labels, but excluding it after any scoped change is conservative.
    if not run_is_current(run, state, window):
        return None, f"Run {run.id[:8]} is stale; rerun after monitoring or label changes."
    return run, None


_UNSET = object()


def diagnosis_matches(diagnosis: Any, drift: Any, reliability: Any, shap_run: Any = _UNSET) -> bool:
    return bool(
        diagnosis
        and diagnosis.drift_run_id == (drift.id if drift else None)
        and diagnosis.reliability_run_id == (reliability.id if reliability else None)
        and (shap_run is _UNSET or diagnosis.shap_run_id == (shap_run.id if shap_run else None))
    )


def drift_needs_review(run: Any) -> bool:
    if not run:
        return False
    return (
        run.overall_status == "drift_detected"
        or json.loads(run.prediction_drift_json or "{}").get("status") == "drift_detected"
        or bool(json.loads(run.performance_delta_json or "{}").get("degraded"))
    )


def scoped_drift_alerts(
    db: Session,
    model_id: str,
    version_id: str,
    source: str,
    window: str,
    *,
    as_of: datetime | None = None,
) -> list[dict[str, str]]:
    """Current separate-source/window alerts relevant to an aggregate assessment."""
    q = db.query(DriftRunRecord).filter(
        DriftRunRecord.model_id == model_id,
        DriftRunRecord.model_version_id == version_id,
    )
    if source != "all":
        q = q.filter(DriftRunRecord.source_type == source)
    if window != "all":
        q = q.filter(DriftRunRecord.window_label == window)
    seen = set()
    alerts = []
    now = as_of or datetime.now(UTC)
    for run in q.order_by(DriftRunRecord.created_at.desc(), DriftRunRecord.id.desc()).all():
        key = (run.source_type, run.window_label)
        if key in seen:
            continue
        seen.add(key)
        if not drift_needs_review(run):
            continue
        state = scope_state(db, model_id, version_id, *key, as_of=now)
        if run_is_current(run, state, run.window_label):
            alerts.append(
                {"id": run.id, "source_type": run.source_type, "window_label": run.window_label}
            )
    return alerts
