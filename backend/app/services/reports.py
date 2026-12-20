"""Phase 7 Reports, Chronological Deployment History & Fleet Overview Engine.

Security & reproducibility guarantees:
- Reproducible snapshots tied to exact model_version_id and analysis run IDs.
- SHA-256 checksum recorded for every generated artifact.
- Strict CSV formula-injection neutralization (=, +, -, @, tab, CR).
- Strict HTML escaping (html.escape) on all dynamic strings — zero raw script injection.
- Path.resolve() containment via resolve_safe_path on every read/download.
- Aggregated metrics only — never exposes raw customer rows or PII.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import resolve_safe_path
from app.db.models import (
    AuditLogRecord,
    DatasetRecord,
    DeploymentEventRecord,
    DiagnosisRecord,
    DriftRunRecord,
    FeatureDriftResultRecord,
    ModelRecord,
    ModelVersionRecord,
    RecommendationRecord,
    ReliabilityRunRecord,
    ReportRecord,
    RetrainingJobRecord,
    ShapRunRecord,
    _utc_now_iso,
)
from app.services.evidence import (
    diagnosis_matches,
    drift_needs_review,
    scope_state,
    scoped_drift_alerts,
    select_current_run,
)
from app.services.monitoring import compute_monitoring_summary

TEMPLATE_TITLES = {
    "model_health": "Model Health Report",
    "drift_analysis": "Drift Detection Analysis",
    "fairness_reliability": "Reliability & Fairness Audit",
    "executive_governance": "Executive Governance Report",
}

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection while preserving numbers."""
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    text = str(value)
    if text and (text[0] in _FORMULA_PREFIXES or text.lstrip()[:1] in _FORMULA_PREFIXES):
        return "'" + text
    return text


def _reports_root(settings: Settings) -> Path:
    base = Path(settings.modelguard_artifacts_dir)
    if not base.is_absolute():
        base = BACKEND_DIR / base
    root = (base / "reports").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_fairness_summary(rel: ReliabilityRunRecord | None) -> dict[str, Any]:
    if rel is None:
        return {"status": "unavailable", "attributes": {}}
    raw = json.loads(rel.fairness_summary_json or "{}")
    safe_attrs: dict[str, Any] = {}
    for attr, info in (raw.get("attributes") or {}).items():
        if info.get("status") in {"evaluated", "partially_evaluated"}:
            safe_attrs[attr] = {
                k: v
                for k, v in info.items()
                if k
                in {
                    "status",
                    "demographic_parity_difference",
                    "equal_opportunity_difference",
                    "equalized_odds_difference",
                    "mae_gap",
                }
            }
        else:
            safe_attrs[attr] = {"status": info.get("status", "insufficient_evidence")}
    return {"status": rel.fairness_status, "attributes": safe_attrs}


def recovery_deployment_state(model: ModelRecord, job: RetrainingJobRecord | None) -> str:
    """Historical gate eligibility never implies current deployment."""
    if job is None:
        return "none"
    if job.candidate_version_id and job.candidate_version_id == model.active_version_id:
        return "candidate_active"
    if job.approval_status == "approved":
        return "previously_approved_inactive"
    if job.approval_status == "rejected":
        return "rejected"
    if job.gate_decision == "candidate_eligible" and job.approval_status == "pending":
        return (
            "approval_pending"
            if job.champion_version_id == model.active_version_id
            else "historical_pending"
        )
    return job.gate_decision or job.status


def build_report_snapshot(
    db: Session,
    *,
    model_id: str,
    model_version_id: str | None = None,
    template_type: str = "executive_governance",
    detail_level: str = "executive",
    source_type: str = "all",
    window_label: str = "all",
) -> dict[str, Any]:
    """Assemble reproducible, PII-free evidence snapshot for a model & exact version."""
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    target_vid = model_version_id or model.active_version_id
    if not target_vid:
        raise AppError("NO_ACTIVE_CHAMPION", "Model has no active version.", 409)
    ver = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.id == target_vid, ModelVersionRecord.model_id == model_id)
        .first()
    )
    if ver is None:
        raise AppError("VERSION_NOT_FOUND", f"Version '{target_vid}' not found.", 404)
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()

    # Every metric and run uses the same requested model, source and time scope.
    as_of = datetime.now(UTC)
    state = scope_state(db, model.id, ver.id, source_type, window_label, as_of=as_of)
    scope = dict(
        model_id=model.id,
        version_id=ver.id,
        source=source_type,
        window=window_label,
        state=state,
        allow_equivalent_single_source=True,
    )
    mon = compute_monitoring_summary(
        db,
        model_id=model.id,
        model_version_id=ver.id,
        source_type=source_type,
        window_label=window_label,
        as_of=as_of,
    )
    drift, _ = select_current_run(db, DriftRunRecord, **scope)

    drift_features: list[dict[str, Any]] = []
    if drift:
        f_rows = (
            db.query(FeatureDriftResultRecord)
            .filter(FeatureDriftResultRecord.drift_run_id == drift.id)
            .order_by(FeatureDriftResultRecord.psi.desc())
            .all()
        )
        drift_features = [
            {
                "feature_name": f.feature_name,
                "status": f.status,
                "severity": f.severity,
                "test_name": f.test_name,
                "p_value": f.p_value,
                "fdr_q_value": f.fdr_q_value,
                "psi": f.psi,
                "wasserstein_norm": f.wasserstein_norm,
            }
            for f in f_rows
        ]

    rel, _ = select_current_run(db, ReliabilityRunRecord, **scope)
    if source_type == "simulated_drift":
        rel = None
    shap_run, _ = select_current_run(db, ShapRunRecord, **scope)
    diag, _ = select_current_run(db, DiagnosisRecord, **scope)
    if not diagnosis_matches(diag, drift, rel, shap_run):
        diag = None
    recs: list[dict[str, Any]] = []
    if diag:
        rec_rows = (
            db.query(RecommendationRecord)
            .filter(RecommendationRecord.diagnosis_id == diag.id)
            .order_by(RecommendationRecord.priority.asc())
            .all()
        )
        recs = [
            {
                "priority": r.priority,
                "action_title": r.action_title,
                "category": r.category,
                "status": r.status,
                "resolution_type": r.resolution_type or "unresolved",
                "verification_note": r.verification_note,
            }
            for r in rec_rows
        ]

    # Recovery jobs involving this version as champion OR candidate
    job = (
        db.query(RetrainingJobRecord)
        .filter(
            RetrainingJobRecord.model_id == model.id,
            (RetrainingJobRecord.champion_version_id == ver.id)
            | (RetrainingJobRecord.candidate_version_id == ver.id),
        )
        .order_by(RetrainingJobRecord.created_at.desc())
        .first()
    )

    deployments = (
        db.query(DeploymentEventRecord)
        .filter(DeploymentEventRecord.model_id == model.id)
        .order_by(DeploymentEventRecord.created_at.desc())
        .limit(10)
        .all()
    )

    coverage = {
        "monitoring": mon["total_predictions"] > 0,
        "drift": drift is not None
        and drift.overall_status in {"no_significant_drift", "drift_detected"},
        "reliability": rel is not None and rel.status == "evaluated",
        "fairness": (rel is not None and rel.fairness_status in {"evaluated", "not_applicable"}),
        "shap": shap_run is not None,
        "diagnosis": diag is not None and diag.overall_status != "insufficient_evidence",
        "recovery": job is not None and job.status == "completed",
    }
    evaluated_count = sum(1 for v in coverage.values() if v)
    total_count = len(coverage)
    unavailable_modules = [k for k, v in coverage.items() if not v]

    # Explicit health determination — never present unverified health as confirmed!
    core_missing = (
        mon["total_predictions"] == 0
        or not coverage["drift"]
        or mon["live_performance"]["evaluated_count"] == 0
        or not coverage["reliability"]
        or not coverage["fairness"]
        or not coverage["diagnosis"]
    )
    drift_alerts = scoped_drift_alerts(db, model.id, ver.id, source_type, window_label, as_of=as_of)
    if diag and diag.overall_status == "action_required":
        health_determination = "action_required"
    elif diag and diag.overall_status == "investigation_required":
        health_determination = "investigation_required"
    elif drift_needs_review(drift) or drift_alerts:
        health_determination = "investigation_required"
    elif core_missing or (diag and diag.overall_status == "insufficient_evidence"):
        health_determination = "unverified_insufficient_evidence"
    elif diag:
        health_determination = diag.overall_status
    else:
        health_determination = "unverified_insufficient_evidence"

    limitations: list[str] = []
    if mon["total_predictions"] == 0:
        limitations.append("No monitoring predictions recorded — model health is unverified.")
    if mon["live_performance"]["evaluated_count"] == 0:
        limitations.append("No verified ground-truth labels matched in selected monitoring scope.")
    if drift is None:
        limitations.append("No drift detection run recorded for this model version and source.")
    if rel is None:
        limitations.append("No reliability/fairness audit recorded for this model version.")
    elif rel.fairness_status in {"insufficient_evidence", "partially_evaluated"}:
        fair_sum = json.loads(rel.fairness_summary_json or "{}")
        attrs = fair_sum.get("attributes") or {}
        reasons: list[str] = []
        missing_attr_names: list[str] = []
        small_group_attrs: list[str] = []
        outcome_gap_attrs: list[str] = []
        for attr_name, info in attrs.items():
            reason_txt = str(info.get("reason") or "")
            if info.get("status") == "insufficient_evidence":
                if "missing" in reason_txt.lower() or "unavailable" in reason_txt.lower():
                    missing_attr_names.append(attr_name)
                else:
                    small_group_attrs.append(attr_name)
            elif info.get("status") == "partially_evaluated":
                outcome_gap_attrs.append(attr_name)
        top_reason = str(fair_sum.get("reason") or "")
        if missing_attr_names:
            reasons.append(
                f"unavailable protected attribute(s): {', '.join(sorted(missing_attr_names))}"
            )
        if small_group_attrs:
            reasons.append(
                f"insufficient subgroup sample sizes (< n=30) for: "
                f"{', '.join(sorted(small_group_attrs))}"
            )
        if outcome_gap_attrs:
            reasons.append(
                f"insufficient positive/negative outcome denominators for: "
                f"{', '.join(sorted(outcome_gap_attrs))}"
            )
        if not reasons:
            reasons.append(top_reason or "subgroup sample or outcome thresholds were not met")
        prefix = (
            "Fairness audit is partially evaluated"
            if rel.fairness_status == "partially_evaluated"
            else "Fairness audit has insufficient evidence"
        )
        limitations.append(f"{prefix} — {'; '.join(reasons)}.")
    if diag is None:
        limitations.append("No current compatible diagnosis; rerun after new evidence.")
    elif diag.overall_status == "insufficient_evidence":
        limitations.append("AI diagnosis flagged insufficient evidence — monitoring required.")
    if diag and diag.source_mode == "deterministic_only":
        limitations.append("AI diagnosis ran in deterministic mode (GEMINI_API_KEY unset).")
    if job and job.evaluation_split_name == "locked_test_set" and job.holdout_eval_count >= 2:
        limitations.append(
            f"Recovery evaluation reused locked_test_set ({job.holdout_eval_count}×)."
        )

    lp = mon["live_performance"]
    limitations.append(
        f"Verified outcomes: {lp['evaluated_count']}/{lp['eligible_count']} eligible successful "
        f"predictions; {lp['evaluated_count']}/{mon['total_predictions']} total requests. "
        "Synthetic drift and failed predictions are excluded from supervised evaluation."
    )
    if mon["source_breakdown"]["simulated_drift"]:
        limitations.append(
            "Synthetic perturbations are controlled experiments, not evidence of production drift "
            "or supervised degradation. Mixed-source drift requires separate-source review."
        )
    now = _utc_now_iso()
    title = (
        f"{TEMPLATE_TITLES.get(template_type, 'ModelGuard Report')} — "
        f"{model.name} v{ver.version_number}"
    )
    return {
        "title": title,
        "template_type": template_type,
        "detail_level": detail_level,
        "generated_at": now,
        "source_type": source_type,
        "window_label": window_label,
        "model": {
            "id": model.id,
            "name": model.name,
            "task_type": model.task_type,
            "dataset_name": dataset.name if dataset else "Unknown",
            "dataset_license": dataset.license if dataset else "Unknown",
            "version_id": ver.id,
            "version_number": ver.version_number,
            "mlflow_version": ver.mlflow_version,
            "algorithm": ver.algorithm,
            "lifecycle_status": ver.lifecycle_status,
            "is_active_champion": model.active_version_id == ver.id,
            "artifact_sha256": ver.artifact_sha256,
            "schema_hash": ver.schema_hash,
            "val_metrics": json.loads(ver.val_metrics_json),
            "locked_test_metrics": json.loads(ver.locked_test_metrics_json),
        },
        "health_determination": health_determination,
        "scoped_drift_alerts": drift_alerts,
        "evidence_coverage": {
            "modules": coverage,
            "covered_count": evaluated_count,
            "total_count": total_count,
            "unavailable_modules": unavailable_modules,
        },
        "monitoring": {
            "total_predictions": mon["total_predictions"],
            "prediction_failure_count": mon["prediction_failure_count"],
            "missing_value_rows": mon["missing_value_rows"],
            "unseen_category_rows": mon["unseen_category_rows"],
            "latency_p95_ms": mon["inference_latency_ms"]["p95"],
            "label_coverage_pct": mon["live_performance"]["label_coverage_pct"],
            "live_performance_status": mon["live_performance"]["status"],
            "source_breakdown": mon["source_breakdown"],
            "eligible_count": lp["eligible_count"],
            "evaluated_count": lp["evaluated_count"],
            "succeeded_count": mon["succeeded_count"],
        },
        "drift": (
            {
                "run_id": drift.id,
                "source_type": drift.source_type,
                "window_label": drift.window_label,
                "overall_status": drift.overall_status,
                "features_drifted": drift.features_drifted,
                "features_evaluated": drift.features_evaluated,
                "unique_sample_size": drift.unique_sample_size,
                "prediction_drift": json.loads(drift.prediction_drift_json),
                "performance_delta": json.loads(drift.performance_delta_json),
                "reconciliation_note": drift.reconciliation_note,
                "features": drift_features,
            }
            if drift
            else {"status": "unavailable"}
        ),
        "reliability": (
            {
                "run_id": rel.id,
                "status": rel.status,
                "evaluated_count": rel.evaluated_count,
                "source_type": rel.source_type,
                "window_label": rel.window_label,
                "metrics": json.loads(rel.metrics_json),
                "baseline_metrics": json.loads(rel.baseline_metrics_json),
                "fairness": _safe_fairness_summary(rel),
            }
            if rel
            else {"status": "unavailable", "fairness": {"status": "unavailable"}}
        ),
        "shap": (
            {
                "run_id": shap_run.id,
                "explainer_type": shap_run.explainer_type,
                "output_scale": shap_run.output_scale,
                "additivity_passed": shap_run.additivity_passed,
                "spearman_rank_corr": shap_run.spearman_rank_corr,
                "top_features": json.loads(shap_run.global_importance_json)[:5],
            }
            if shap_run
            else {"status": "unavailable"}
        ),
        "diagnosis": (
            {
                "diagnosis_id": diag.id,
                "overall_status": diag.overall_status,
                "source_mode": diag.source_mode,
                "summary": diag.summary,
                "findings": json.loads(diag.findings_json),
                "recommendations": recs,
            }
            if diag
            else {"status": "unavailable"}
        ),
        "recovery": (
            {
                "job_id": job.id,
                "run_source": job.run_source,
                "status": job.status,
                "gate_decision": job.gate_decision,
                "approval_status": job.approval_status,
                "deployment_state": recovery_deployment_state(model, job),
                "evaluation_split_name": job.evaluation_split_name,
                "comparison": json.loads(job.comparison_json or "{}"),
                "gate_checks": json.loads(job.gate_checks_json or "[]"),
            }
            if job
            else {"status": "unavailable"}
        ),
        "deployments": [
            {
                "id": d.id,
                "event_type": d.event_type,
                "to_mlflow_version": d.to_mlflow_version,
                "actor": d.actor,
                "reason": d.reason,
                "created_at": d.created_at,
            }
            for d in deployments
        ],
        "lineage": {
            "model_version_id": ver.id,
            "drift_run_id": drift.id if drift else None,
            "reliability_run_id": rel.id if rel else None,
            "shap_run_id": shap_run.id if shap_run else None,
            "diagnosis_id": diag.id if diag else None,
            "retraining_job_id": job.id if job else None,
        },
        "limitations": limitations,
    }


def render_report_csv(snapshot: dict[str, Any]) -> str:
    """Render formula-injection-safe CSV summary table."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "metric", "value", "notes"])

    m = snapshot["model"]
    writer.writerow(
        [
            "summary",
            "health_determination",
            sanitize_csv_cell(snapshot.get("health_determination", "unverified")),
            sanitize_csv_cell(
                "Incomplete evidence — do not treat as confirmed healthy"
                if snapshot.get("health_determination") == "unverified_insufficient_evidence"
                else ""
            ),
        ]
    )
    unavail = (snapshot.get("evidence_coverage") or {}).get("unavailable_modules") or []
    writer.writerow(
        [
            "summary",
            "unavailable_modules",
            sanitize_csv_cell(", ".join(unavail) if unavail else "none"),
            (
                f"{(snapshot.get('evidence_coverage') or {}).get('covered_count', 0)}/"
                f"{(snapshot.get('evidence_coverage') or {}).get('total_count', 7)}"
            ),
        ]
    )
    writer.writerow(["model", "name", sanitize_csv_cell(m["name"]), ""])
    writer.writerow(
        ["model", "version", f"v{m['version_number']}", f"MLflow #{m['mlflow_version']}"]
    )
    writer.writerow(["model", "task_type", sanitize_csv_cell(m["task_type"]), ""])
    writer.writerow(["model", "algorithm", sanitize_csv_cell(m["algorithm"]), ""])
    writer.writerow(["model", "artifact_sha256", sanitize_csv_cell(m["artifact_sha256"]), ""])
    for k, v in (m.get("locked_test_metrics") or {}).items():
        if isinstance(v, (int, float)):
            writer.writerow(["locked_test_metrics", sanitize_csv_cell(k), v, ""])

    mon = snapshot["monitoring"]
    writer.writerow(["monitoring", "total_predictions", mon["total_predictions"], ""])
    writer.writerow(["monitoring", "prediction_failures", mon["prediction_failure_count"], ""])
    writer.writerow(["monitoring", "label_coverage_pct", mon["label_coverage_pct"], ""])
    writer.writerow(["monitoring", "latency_p95_ms", mon["latency_p95_ms"], ""])

    dr = snapshot["drift"]
    writer.writerow(
        [
            "drift",
            "overall_status",
            sanitize_csv_cell(dr.get("overall_status") or dr.get("status")),
            f"source={dr.get('source_type', snapshot['source_type'])}",
        ]
    )
    if "features_drifted" in dr:
        writer.writerow(
            [
                "drift",
                "features_drifted",
                f"{dr['features_drifted']}/{dr['features_evaluated']}",
                "",
            ]
        )

    rel = snapshot["reliability"]
    writer.writerow(["reliability", "status", sanitize_csv_cell(rel.get("status")), ""])
    for k, v in (rel.get("metrics") or {}).items():
        if isinstance(v, (int, float)):
            writer.writerow(["reliability_metrics", sanitize_csv_cell(k), v, ""])
    writer.writerow(
        [
            "fairness",
            "status",
            sanitize_csv_cell((rel.get("fairness") or {}).get("status")),
            "Aggregated disparities only",
        ]
    )

    diag = snapshot["diagnosis"]
    writer.writerow(
        [
            "diagnosis",
            "overall_status",
            sanitize_csv_cell(diag.get("overall_status") or diag.get("status")),
            sanitize_csv_cell(diag.get("summary", "")),
        ]
    )
    for rec in diag.get("recommendations") or []:
        writer.writerow(
            [
                "recommendation",
                sanitize_csv_cell(rec["category"]),
                sanitize_csv_cell(rec["status"]),
                sanitize_csv_cell(rec["action_title"]),
            ]
        )

    recov = snapshot["recovery"]
    writer.writerow(
        [
            "recovery",
            "gate_decision",
            sanitize_csv_cell(recov.get("gate_decision") or recov.get("status")),
            sanitize_csv_cell(recov.get("approval_status", "")),
        ]
    )
    for d in snapshot["deployments"]:
        writer.writerow(
            [
                "deployment",
                sanitize_csv_cell(d["event_type"]),
                sanitize_csv_cell(d["to_mlflow_version"]),
                sanitize_csv_cell(d["reason"]),
            ]
        )
    for section, data in (
        ("traffic", mon.get("source_breakdown", {})),
        (
            "label_evidence",
            {k: mon.get(k) for k in ("evaluated_count", "eligible_count", "succeeded_count")},
        ),
        ("drift_detail", dr),
        ("scoped_drift_alerts", snapshot.get("scoped_drift_alerts", [])),
        ("reliability_detail", rel),
        ("shap", snapshot["shap"]),
        ("recovery_detail", recov),
        ("limitations", snapshot["limitations"]),
    ):
        for key, value in _evidence_rows(data):
            writer.writerow([section, sanitize_csv_cell(key), sanitize_csv_cell(value), ""])
    return buf.getvalue()


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _format_window(value: Any) -> str:
    labels = {
        "all": "All time",
        "1h": "Last 1 hour",
        "24h": "Last 24 hours",
        "7d": "Last 7 days",
        "30d": "Last 30 days",
    }
    raw = str(value or "all")
    return labels.get(raw, raw)


def _format_value(value: Any) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) < 0.0001:
            return f"{value:.2e}"
        return f"{value:.4f}"
    return _human(value) if isinstance(value, str) else str(value)


def _human(value: Any) -> str:
    if value is None:
        return "Unavailable"
    labels = {
        "all": "All sources / mixed when applicable",
        "simulated_drift": "Simulated drift",
        "benchmark_replay": "Benchmark replay",
        "production": "Production",
        "not_applicable": "Not applicable",
        "ks_2samp": "KS 2-sample",
        "random_forest_clf": "Random Forest (CLF)",
        "random_forest_reg": "Random Forest (REG)",
        "hist_gradient_boosting_clf": "HistGradientBoosting (CLF)",
        "hist_gradient_boosting_reg": "HistGradientBoosting (REG)",
        "extra_trees_clf": "Extra Trees (CLF)",
        "extra_trees_reg": "Extra Trees (REG)",
        "logistic_regression": "Logistic Regression",
        "ridge_reg": "Ridge Regression",
        "mae": "MAE",
        "rmse": "RMSE",
        "r2": "R²",
        "smape_pct": "sMAPE (%)",
        "roc_auc": "ROC AUC",
        "pr_auc": "PR AUC",
        "mcc": "MCC",
        "ece": "ECE",
        "f1": "F1",
        "psi": "PSI",
        "ci_95_low": "95% CI low",
        "ci_95_high": "95% CI high",
    }
    raw = str(value)
    if raw in labels:
        return labels[raw]
    # Preserve arbitrary identifiers, feature names and explanatory prose.
    return (
        raw.replace("_", " ").capitalize()
        if raw.islower() and "_" in raw and " " not in raw
        else raw
    )


def _evidence_rows(data: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten aggregate evidence, preserving actual metric values and nested labels."""
    if isinstance(data, dict):
        return [
            row
            for k, v in data.items()
            for row in _evidence_rows(v, f"{prefix} / {_human(k)}" if prefix else _human(k))
        ]
    if isinstance(data, list):
        return [row for i, v in enumerate(data, 1) for row in _evidence_rows(v, f"{prefix} / {i}")]
    return [(prefix, data)]


def _evidence_table(data: Any) -> str:
    rows = "".join(
        f"<tr><th>{_esc(k)}</th><td>{_esc(_format_value(v))}</td></tr>"
        for k, v in _evidence_rows(data)
        if v is not None
    )
    return f"<table><tbody>{rows}</tbody></table>" if rows else "<p>No evidence available.</p>"


def _compact_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "<p>No records available.</p>"
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_esc(_format_value(c))}</td>" for c in r) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_report_html(snapshot: dict[str, Any]) -> str:
    """Render print-ready HTML report (strictly HTML-escaped, PDF-printable)."""
    m = snapshot["model"]
    cov = snapshot["evidence_coverage"]
    mon = snapshot["monitoring"]
    dr = snapshot["drift"]
    rel = snapshot["reliability"]
    diag = snapshot["diagnosis"]
    recov = snapshot["recovery"]
    unavail = list(cov.get("unavailable_modules") or [])
    non_recovery_unavail = [u for u in unavail if u != "recovery"]

    rec_rows_html = (
        "".join(
            f"<tr><td>{_esc(r['priority'])}</td><td>{_esc(r['action_title'])}</td>"
            f"<td>{_esc(_human(r['status']))}</td><td>{_esc(_human(r['resolution_type']))}</td></tr>"
            for r in (diag.get("recommendations") or [])
        )
        or "<tr><td colspan='4'>No recommendations recorded.</td></tr>"
    )

    dep_rows_html = (
        "".join(
            f"<tr><td>{_esc(d['created_at'][:19])}</td><td>{_esc(_human(d['event_type']))}</td>"
            f"<td>#{_esc(d['to_mlflow_version'])}</td><td>{_esc(d['reason'])}</td></tr>"
            for d in snapshot["deployments"]
        )
        or "<tr><td colspan='4'>No deployment events recorded.</td></tr>"
    )

    lim_html = "".join(f"<li>{_esc(x)}</li>" for x in snapshot["limitations"]) or (
        "<li>All primary monitoring modules evaluated for this version.</li>"
    )

    locked_items = "".join(
        f"<tr><td>{_esc(_human(k))}</td><td><code>{_esc(round(v, 4))}</code></td></tr>"
        for k, v in (m.get("locked_test_metrics") or {}).items()
        if isinstance(v, (int, float))
    )

    pred_drift = dr.get("prediction_drift") or {}
    pred_summary = {
        k: (_format_window(v) if k == "window_label" else v)
        for k, v in (
            ("source_type", dr.get("source_type")),
            ("window_label", dr.get("window_label")),
            ("unique_sample_size", dr.get("unique_sample_size")),
            ("features_drifted", dr.get("features_drifted")),
            ("features_evaluated", dr.get("features_evaluated")),
            ("prediction_status", pred_drift.get("status")),
            ("prediction_severity", pred_drift.get("severity")),
            ("prediction_test", pred_drift.get("test_name")),
            ("prediction_p_value", pred_drift.get("p_value")),
            ("prediction_psi", pred_drift.get("psi")),
            ("prediction_wasserstein", pred_drift.get("wasserstein_norm")),
            ("prediction_explanation", pred_drift.get("explanation")),
        )
        if v is not None
    }
    bins_html = ""
    if pred_drift.get("bins"):
        bins_html = "<h3>Prediction Distribution Bins</h3>" + _compact_table(
            ["Bin Range", "Reference (%)", "Current (%)"],
            [
                [b.get("bin"), b.get("reference_pct"), b.get("current_pct")]
                for b in pred_drift["bins"]
            ],
        )

    perf_delta_html = ""
    if dr.get("performance_delta"):
        perf_delta_html = "<h3>Observed Performance Delta</h3>" + _evidence_table(
            dr["performance_delta"]
        )

    scoped_alerts = [
        a for a in (snapshot.get("scoped_drift_alerts") or []) if isinstance(a, dict)
    ]
    alerts_html = (
        _compact_table(
            ["Run ID", "Source", "Window"],
            [
                [
                    str(a.get("id", ""))[:12],
                    _human(a.get("source_type")),
                    _format_window(a.get("window_label")),
                ]
                for a in scoped_alerts
            ],
        )
        if scoped_alerts
        else "<p>No current separate-source drift alerts.</p>"
    )

    tech_section = ""
    if dr.get("features"):
        filtered_features = [
            f
            for f in dr["features"]
            if snapshot["detail_level"] == "technical" or f["status"] == "drift_detected"
        ]
        if filtered_features:
            f_rows = "".join(
                f"<tr><td>{_esc(f['feature_name'])}</td><td>{_esc(_human(f['status']))}</td>"
                f"<td>{_esc(_human(f['severity']))}</td><td>{_esc(_format_value(f['psi']))}</td>"
                f"<td>{_esc(_format_value(f['fdr_q_value']))}</td></tr>"
                for f in filtered_features
            )
            tech_section = (
                "<h2>Drift Feature Detail</h2>"
                "<table><thead><tr><th>Feature</th><th>Status</th><th>Severity</th>"
                "<th>PSI</th><th>FDR q</th></tr></thead>"
                f"<tbody>{f_rows}</tbody></table>"
            )
        else:
            tech_section = (
                "<h2>Drift Feature Detail</h2>"
                "<p>No features exceeded statistical and practical drift thresholds.</p>"
            )

    shap_data = snapshot["shap"] or {}
    shap_meta = {
        k: v
        for k, v in shap_data.items()
        if k != "top_features" and v is not None
    }
    shap_top_html = ""
    if shap_data.get("top_features"):
        shap_top_html = "<h3>Top SHAP Features</h3>" + _compact_table(
            ["Feature", "Baseline Mean |SHAP|", "Current Mean |SHAP|", "Delta"],
            [
                [
                    f.get("feature"),
                    f.get("baseline_mean_abs_shap"),
                    f.get("current_mean_abs_shap"),
                    f.get("delta"),
                ]
                for f in shap_data["top_features"]
            ],
        )

    rel_display = {
        "source_type": rel.get("source_type"),
        "window_label": (
            _format_window(rel.get("window_label")) if rel.get("window_label") else None
        ),
        "evaluated_count": rel.get("evaluated_count"),
        "baseline_metrics": rel.get("baseline_metrics"),
        "metrics": rel.get("metrics"),
        "fairness": rel.get("fairness"),
    }

    incomplete_banner = ""
    if (
        snapshot.get("health_determination") == "unverified_insufficient_evidence"
        or non_recovery_unavail
    ):
        incomplete_banner = (
            "<div class='note note-muted'>"
            "<strong>Incomplete Report — Evidence Unavailable:</strong> "
            "Unavailable modules: <code>"
            + _esc(", ".join(unavail or ["none"]))
            + "</code>. Unverified model health is <strong>not</strong> confirmed as healthy."
            "</div>"
        )
    elif unavail:
        incomplete_banner = (
            "<div class='note note-muted'>"
            "<strong>Coverage Note:</strong> "
            "No recovery evaluation recorded yet (<code>"
            + _esc(", ".join(unavail))
            + "</code>) — not required while monitoring remains healthy."
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'none'; style-src 'unsafe-inline';" />
  <title>{_esc(snapshot["title"])}</title>
  <style>
    @page {{ size: auto; margin: 10mm; }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      color: #0f172a; margin: 18px auto; max-width: 900px;
      line-height: 1.35; font-size: 11px;
    }}
    p {{ margin: 5px 0; font-size: 11px; }}
    .hdr {{
      background: #0f172a; color: #fff; padding: 14px 18px;
      border-radius: 10px; border-left: 6px solid #7c3aed;
      break-inside: avoid; page-break-inside: avoid;
    }}
    .hdr h1 {{ margin: 0 0 4px 0; font-size: 18px; line-height: 1.25; }}
    .hdr p {{ margin: 0; font-size: 11px; color: #cbd5e1; }}
    h2 {{
      margin: 12px 0 4px 0; font-size: 11.5px; text-transform: uppercase;
      letter-spacing: 0.04em; color: #4c1d95;
      border-bottom: 1px solid #e2e8f0; padding-bottom: 2px;
      break-after: avoid; page-break-after: avoid;
    }}
    h3 {{
      margin: 8px 0 3px 0; font-size: 11px; color: #1e293b;
      break-after: avoid; page-break-after: avoid;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px;
      break-inside: avoid; page-break-inside: avoid;
    }}
    .kpi {{
      background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px;
      break-inside: avoid; page-break-inside: avoid;
    }}
    .kpi .lbl {{
      font-size: 10px; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em;
    }}
    .kpi .val {{
      font-size: 12.5px; font-weight: 700; margin-top: 2px; line-height: 1.25;
      font-family: ui-monospace, monospace; overflow-wrap: anywhere;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 10.5px; margin-top: 4px; }}
    thead {{ display: table-header-group; }}
    tr {{ break-inside: avoid; page-break-inside: avoid; }}
    th, td {{
      border-bottom: 1px solid #e2e8f0; padding: 2.5px 6px;
      text-align: left; vertical-align: top; overflow-wrap: anywhere;
    }}
    th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
    code {{ font-family: ui-monospace, monospace; font-size: 10.5px; overflow-wrap: anywhere; }}
    .note {{
      background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px;
      padding: 8px 12px; font-size: 11px; margin-top: 12px;
      break-inside: avoid; page-break-inside: avoid;
    }}
    .note-muted {{ background: #f1f5f9; border-color: #cbd5e1; color: #0f172a; }}
    .keep {{ break-inside: avoid; page-break-inside: avoid; }}
    @media print {{
      body {{ margin: 0; max-width: none; }}
      .hdr {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    }}
  </style>
</head>
<body>
  <div class="hdr">
    <h1>{_esc(snapshot["title"])}</h1>
    <p>
      Generated {_esc(snapshot["generated_at"])} · Scope: {
        _esc(_human(snapshot["source_type"]))
    } · Window: {_esc(_format_window(snapshot["window_label"]))} ·
      Level: {_esc(_human(snapshot["detail_level"]))} ·
      Coverage: {cov["covered_count"]}/{cov["total_count"]} modules
    </p>
  </div>

  <div class="grid">
    <div class="kpi"><div class="lbl">Version / Algorithm</div>
      <div class="val">v{_esc(m["version_number"])} · {_esc(_human(m["algorithm"]))}</div></div>
    <div class="kpi"><div class="lbl">Predictions</div>
      <div class="val">{_esc(mon["total_predictions"])}</div></div>
    <div class="kpi"><div class="lbl">Drift Status</div>
      <div class="val">{_esc(_human(dr.get("overall_status") or dr.get("status")))}</div></div>
    <div class="kpi"><div class="lbl">Health Status</div>
      <div class="val">{
        _esc(_human(snapshot.get("health_determination") or "unverified"))
    }</div></div>
  </div>
  {incomplete_banner}

  <div class="keep">
    <h2>Model Identity &amp; Integrity</h2>
    <table>
      <tbody>
        <tr><th>Dataset / License</th>
          <td>{_esc(m["dataset_name"])} ({_esc(m["dataset_license"])})</td></tr>
        <tr><th>Task Type</th><td>{_esc(_human(m["task_type"]))}</td></tr>
        <tr><th>Artifact SHA-256</th><td><code>{_esc(m["artifact_sha256"])}</code></td></tr>
        <tr><th>Schema Hash</th><td><code>{_esc(m["schema_hash"])}</code></td></tr>
        <tr><th>Label Coverage</th>
          <td>{_esc(mon["label_coverage_pct"])}% ({
          _esc(_human(mon["live_performance_status"]))
      })</td></tr>
      </tbody>
    </table>
  </div>

  <div class="keep">
    <h2>Locked Test Baseline Metrics</h2>
    <table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{locked_items}</tbody></table>
  </div>

  <div class="keep">
    <h2>AI Diagnosis &amp; Recommendations</h2>
    <p>
      <strong>Status:</strong> {_esc(_human(diag.get("overall_status") or diag.get("status")))} —
      {_esc(diag.get("summary", "No diagnosis available for this version."))}
    </p>
    <table>
      <thead><tr><th>#</th><th>Action</th><th>Status</th><th>Resolution</th></tr></thead>
      <tbody>{rec_rows_html}</tbody>
    </table>
  </div>

  <div class="keep">
    <h2>Reliability, Fairness &amp; Recovery Summary</h2>
    <p>
      Reliability: <strong>{_esc(_human(rel.get("status")))}</strong> ·
      Fairness: <strong>{_esc(_human((rel.get("fairness") or {}).get("status")))}</strong> ·
      SHAP: <strong>
        {_esc(shap_data.get("explainer_type") or _human(shap_data.get("status")))}
      </strong> ·
      Recovery Gate: <strong>
        {_esc(_human(recov.get("gate_decision") or recov.get("status")))}
      </strong>
    </p>
  </div>

  <div class="keep">
    <h2>Traffic &amp; Verified Outcome Coverage</h2>
    {_evidence_table(mon.get("source_breakdown", {}))}
    <p>Verified outcomes: {_esc(mon.get("evaluated_count"))}/{_esc(mon.get("eligible_count"))}
    eligible successful predictions; {_esc(mon.get("evaluated_count"))}/{
        _esc(mon["total_predictions"])
    }
    total requests. Failed and synthetic requests are excluded from supervised metrics.</p>
  </div>

  <div>
    <h2>Drift Evidence &amp; Output Distribution</h2>
    {_evidence_table(pred_summary)}
    <div class="keep">{bins_html}</div>
    <div class="keep">{perf_delta_html}</div>
  </div>

  <div class="keep">
    <h2>Current Scoped Drift Alerts</h2>
    {alerts_html}
  </div>

  <div class="keep">{tech_section}</div>

  <div>
    <h2>Reliability — Validation Baseline vs Current Eligible Evidence</h2>
    {_evidence_table(rel_display)}
  </div>

  <div class="keep">
    <h2>SHAP Explanation Evidence</h2>
    {_evidence_table(shap_meta)}
    {shap_top_html}
  </div>

  <div class="keep">
    <h2>Historical Recovery Evaluation &amp; Current Deployment</h2>
    {_evidence_table(recov)}
    <p>Current active champion for this report version:
    <strong>{_esc(_format_value(bool(m.get("is_active_champion"))))}</strong>.
    Historical gate eligibility and approval do not imply current deployment.</p>
  </div>

  <div class="keep">
    <h2>Deployment History</h2>
    <table>
      <thead><tr><th>Timestamp</th><th>Event</th><th>MLflow</th><th>Reason</th></tr></thead>
      <tbody>{dep_rows_html}</tbody>
    </table>
  </div>

  <div class="note">
    <strong>Evidence Coverage &amp; Limitations
      ({cov["covered_count"]}/{cov["total_count"]} modules):</strong>
    <ul style="margin:4px 0 0 18px;padding:0;">{lim_html}</ul>
  </div>
</body>
</html>"""


def generate_and_persist_report(
    db: Session,
    *,
    model_id: str,
    model_version_id: str | None = None,
    template_type: str = "executive_governance",
    detail_level: str = "executive",
    report_format: str = "html",
    source_type: str = "all",
    window_label: str = "all",
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> ReportRecord:
    cfg = settings or get_settings()
    if template_type not in TEMPLATE_TITLES:
        raise AppError("INVALID_TEMPLATE", f"Unsupported template: {template_type}", 400)
    if report_format not in {"json", "csv", "html"}:
        raise AppError("INVALID_FORMAT", f"Unsupported format: {report_format}", 400)

    snapshot = build_report_snapshot(
        db,
        model_id=model_id,
        model_version_id=model_version_id,
        template_type=template_type,
        detail_level=detail_level,
        source_type=source_type,
        window_label=window_label,
    )
    if report_format == "json":
        content = json.dumps(snapshot, indent=2, default=str)
    elif report_format == "csv":
        content = render_report_csv(snapshot)
    else:
        content = render_report_html(snapshot)

    data = content.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()

    rec = ReportRecord(
        model_id=model_id,
        model_version_id=snapshot["model"]["version_id"],
        version_number=snapshot["model"]["version_number"],
        template_type=template_type,
        detail_level=detail_level,
        report_format=report_format,
        source_type=source_type,
        window_label=window_label,
        title=snapshot["title"],
        artifact_rel_path="pending",
        artifact_sha256=digest,
        file_size_bytes=len(data),
        lineage_json=json.dumps(snapshot["lineage"]),
        evidence_coverage_json=json.dumps(snapshot["evidence_coverage"]),
        generated_by=actor,
        created_at=snapshot["generated_at"],
    )
    db.add(rec)
    db.flush()

    filename = f"{rec.id}_{template_type}.{report_format}"
    root = _reports_root(cfg)
    dest = resolve_safe_path(root, filename)
    dest.write_bytes(data)
    rec.artifact_rel_path = filename

    db.add(
        AuditLogRecord(
            actor=actor,
            action="report.generated",
            resource_type="report",
            resource_id=rec.id,
            model_id=model_id,
            payload_json=json.dumps(
                {
                    "template_type": template_type,
                    "report_format": report_format,
                    "sha256": digest,
                }
            ),
            created_at=rec.created_at,
        )
    )
    db.commit()
    db.refresh(rec)
    return rec


def read_report_file(rec: ReportRecord, settings: Settings | None = None) -> bytes:
    """Safely read persisted report artifact with strict path containment & SHA-256 verify."""
    cfg = settings or get_settings()
    root = _reports_root(cfg)
    try:
        target = resolve_safe_path(root, rec.artifact_rel_path)
    except ValueError as exc:
        raise AppError("INVALID_REPORT_PATH", str(exc), status_code=400) from exc
    if not target.is_file():
        raise AppError("REPORT_FILE_MISSING", "Report artifact file not found on disk.", 404)
    raw = target.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != rec.artifact_sha256:
        raise AppError(
            "REPORT_INTEGRITY_FAILED",
            "Report artifact SHA-256 checksum mismatch.",
            status_code=409,
        )
    return raw


def build_deployment_timeline(
    db: Session,
    *,
    model_id: str | None = None,
    limit: int = 80,
) -> list[dict[str, Any]]:
    """Chronological unified timeline merging deployments, retraining decisions, and audits."""
    events: list[dict[str, Any]] = []
    model_names = {m.id: m.name for m in db.query(ModelRecord).all()}

    dep_q = db.query(DeploymentEventRecord)
    if model_id:
        dep_q = dep_q.filter(DeploymentEventRecord.model_id == model_id)
    for d in dep_q.order_by(DeploymentEventRecord.created_at.desc()).limit(limit).all():
        events.append(
            {
                "id": f"dep:{d.id}",
                "kind": d.event_type,
                "model_id": d.model_id,
                "model_name": model_names.get(d.model_id, d.model_id),
                "summary": (
                    f"{d.event_type.replace('_', ' ').title()} → MLflow #{d.to_mlflow_version}"
                ),
                "reason": d.reason,
                "actor": d.actor,
                "created_at": d.created_at,
                "sha256": d.to_artifact_sha256[:12],
            }
        )

    job_q = db.query(RetrainingJobRecord)
    if model_id:
        job_q = job_q.filter(RetrainingJobRecord.model_id == model_id)
    for j in job_q.order_by(RetrainingJobRecord.created_at.desc()).limit(limit).all():
        events.append(
            {
                "id": f"job:{j.id}",
                "kind": f"recovery_{j.gate_decision}",
                "model_id": j.model_id,
                "model_name": model_names.get(j.model_id, j.model_id),
                "summary": (
                    f"Recovery job #{j.id[:8]} ({j.run_source.replace('_', ' ')}): "
                    f"{j.gate_decision.replace('_', ' ')} / {j.approval_status.replace('_', ' ')}"
                ),
                "reason": j.approval_note or j.blocked_reason or j.error_message or "",
                "actor": j.approved_by or j.created_by,
                "created_at": j.approved_at or j.completed_at or j.created_at,
                "sha256": None,
            }
        )

    events.sort(key=lambda e: e["created_at"], reverse=True)
    return events[:limit]


def build_fleet_overview(db: Session) -> dict[str, Any]:
    """Real persisted fleet-level dashboard summary — zero arbitrary scores or fake KPIs."""
    datasets_count = db.query(DatasetRecord).count()
    models = db.query(ModelRecord).order_by(ModelRecord.name.asc()).all()
    versions_count = db.query(ModelVersionRecord).count()
    deployments_count = db.query(DeploymentEventRecord).count()
    reports_count = db.query(ReportRecord).count()

    active_champions = 0
    requiring_investigation = 0
    awaiting_labels = 0
    insufficient_evidence_count = 0
    recent_drift_alerts = 0
    pending_candidates = 0
    rejected_candidates = 0
    model_cards: list[dict[str, Any]] = []

    for m in models:
        active_v = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.id == m.active_version_id)
            .first()
            if m.active_version_id
            else None
        )
        if active_v:
            active_champions += 1

        ds = db.query(DatasetRecord).filter(DatasetRecord.id == m.dataset_id).first()
        state = scope_state(db, m.id, m.active_version_id, "all", "all")
        scope = dict(
            model_id=m.id,
            version_id=m.active_version_id,
            source="all",
            window="all",
            state=state,
            allow_equivalent_single_source=True,
        )
        latest_drift, _ = select_current_run(db, DriftRunRecord, **scope)
        latest_rel, _ = select_current_run(db, ReliabilityRunRecord, **scope)
        latest_diag, _ = select_current_run(db, DiagnosisRecord, **scope)
        latest_shap, _ = select_current_run(db, ShapRunRecord, **scope)
        if not diagnosis_matches(latest_diag, latest_drift, latest_rel, latest_shap):
            latest_diag = None
        # Separate current source/window alerts cannot be masked by an aggregate run.
        alerts = scoped_drift_alerts(db, m.id, m.active_version_id, "all", "all")
        alert_sources = sorted(
            {a["source_type"] for a in alerts}
            | ({latest_drift.source_type} if drift_needs_review(latest_drift) else set())
        )
        drift_alert = bool(alert_sources)
        latest_job = (
            db.query(RetrainingJobRecord)
            .filter(RetrainingJobRecord.model_id == m.id)
            .order_by(RetrainingJobRecord.created_at.desc())
            .first()
        )
        pending_jobs_n = (
            db.query(RetrainingJobRecord)
            .filter(
                RetrainingJobRecord.model_id == m.id,
                RetrainingJobRecord.gate_decision == "candidate_eligible",
                RetrainingJobRecord.approval_status == "pending",
                RetrainingJobRecord.champion_version_id == m.active_version_id,
                RetrainingJobRecord.status == "completed",
            )
            .count()
        )
        rejected_jobs_n = (
            db.query(RetrainingJobRecord)
            .filter(
                RetrainingJobRecord.model_id == m.id,
                (RetrainingJobRecord.approval_status == "rejected")
                | (RetrainingJobRecord.gate_decision == "retain_champion"),
            )
            .count()
        )
        pending_candidates += pending_jobs_n
        rejected_candidates += rejected_jobs_n

        if drift_alert:
            recent_drift_alerts += 1

        mon_sum = compute_monitoring_summary(
            db, model_id=m.id, model_version_id=m.active_version_id
        )
        needs_labels = mon_sum["live_performance"]["evaluated_count"] == 0 or (
            latest_diag is not None
            and any(
                f.get("kind") == "pending_labels" for f in json.loads(latest_diag.findings_json)
            )
        )
        if needs_labels:
            awaiting_labels += 1

        missing_prerequisites: list[str] = []
        monitored = mon_sum["total_predictions"] > 0
        labeled = mon_sum["live_performance"]["evaluated_count"] > 0
        drift_complete = bool(
            latest_drift
            and latest_drift.overall_status in {"no_significant_drift", "drift_detected"}
        )
        rel_complete = bool(latest_rel and latest_rel.status == "evaluated")
        fairness_complete = bool(
            latest_rel and latest_rel.fairness_status in {"evaluated", "not_applicable"}
        )
        diag_complete = bool(latest_diag and latest_diag.overall_status != "insufficient_evidence")
        for key, complete in (
            ("monitoring", monitored),
            ("drift", drift_complete),
            ("labels", labeled),
            ("reliability", rel_complete),
            ("diagnosis", diag_complete),
        ):
            if not complete:
                missing_prerequisites.append(key)
        if rel_complete and not fairness_complete:
            missing_prerequisites.append("fairness")

        if missing_prerequisites:
            insufficient_evidence_count += 1
        if latest_diag and latest_diag.overall_status == "action_required":
            fleet_status = "action_required"
        elif drift_alert or (
            latest_diag and latest_diag.overall_status == "investigation_required"
        ):
            fleet_status = "investigation_required"
        elif missing_prerequisites:
            fleet_status = "insufficient_evidence"
        elif latest_diag and latest_diag.overall_status == "monitor":
            fleet_status = "monitor"
        elif latest_diag and latest_diag.overall_status == "healthy":
            fleet_status = "healthy"
        else:
            fleet_status = "insufficient_evidence"
        if fleet_status in {"investigation_required", "action_required", "monitor"}:
            requiring_investigation += 1

        # Approval queue is independent of health; it must never mask a new alert.
        if not monitored:
            next_action = {"label": "Start Monitoring", "route": "/monitoring"}
        elif not drift_complete:
            next_action = {"label": "Run Drift Check", "route": "/drift"}
        elif not labeled:
            next_action = {"label": "Attach Labels", "route": "/monitoring"}
        elif not rel_complete:
            next_action = {"label": "Run Reliability", "route": "/reliability"}
        elif latest_diag is None:
            next_action = {"label": "Run Diagnosis", "route": "/diagnosis"}
        elif not fairness_complete:
            next_action = {"label": "Review Fairness", "route": "/reliability"}
        elif not diag_complete:
            next_action = {"label": "Inspect Diagnosis", "route": "/diagnosis"}
        elif fleet_status in {"investigation_required", "action_required", "monitor"}:
            next_action = {"label": "Inspect Diagnosis", "route": "/diagnosis"}
        elif pending_jobs_n > 0:
            next_action = {"label": "Review Recovery", "route": "/retraining"}
        else:
            next_action = {"label": "View Reports", "route": "/reports"}

        covered = sum(
            [monitored, drift_complete, rel_complete and fairness_complete, diag_complete]
        )

        current_report = False
        if latest_diag and diag_complete and active_v:
            latest_deployment = (
                db.query(DeploymentEventRecord)
                .filter(DeploymentEventRecord.model_id == m.id)
                .order_by(DeploymentEventRecord.created_at.desc())
                .first()
            )
            # Same model version can become active again after a rollback.
            # Reports issued before that event must not complete the current workflow.
            latest_relevant_job = (
                db.query(RetrainingJobRecord)
                .filter(
                    RetrainingJobRecord.model_id == m.id,
                    (RetrainingJobRecord.champion_version_id == active_v.id)
                    | (RetrainingJobRecord.candidate_version_id == active_v.id),
                )
                .order_by(RetrainingJobRecord.created_at.desc())
                .first()
            )
            latest_change = max(
                latest_diag.created_at,
                latest_deployment.created_at if latest_deployment else "",
                latest_relevant_job.updated_at if latest_relevant_job else "",
            )
            for report in (
                db.query(ReportRecord)
                .filter(
                    ReportRecord.model_id == m.id,
                    ReportRecord.model_version_id == active_v.id,
                    ReportRecord.source_type == "all",
                    ReportRecord.window_label == "all",
                )
                .all()
            ):
                lineage = json.loads(report.lineage_json)
                if (
                    lineage.get("diagnosis_id") == latest_diag.id
                    and report.created_at >= latest_change
                    and lineage.get("retraining_job_id")
                    == (latest_relevant_job.id if latest_relevant_job else None)
                ):
                    current_report = True
                    break

        model_cards.append(
            {
                "id": m.id,
                "name": m.name,
                "dataset_name": ds.name if ds else "Unknown",
                "task_type": m.task_type,
                "active_version_number": active_v.version_number if active_v else None,
                "mlflow_version": active_v.mlflow_version if active_v else None,
                "algorithm": active_v.algorithm if active_v else None,
                "locked_test_metrics": (
                    json.loads(active_v.locked_test_metrics_json) if active_v else {}
                ),
                "fleet_status": fleet_status,
                "evidence_coverage": f"{covered}/4",
                "missing_prerequisites": missing_prerequisites,
                "next_action": next_action,
                "total_predictions": mon_sum["total_predictions"],
                "latest_drift_status": (
                    latest_drift.overall_status if latest_drift else "unavailable"
                ),
                "latest_recovery_decision": latest_job.gate_decision if latest_job else "none",
                "latest_recovery_approval": latest_job.approval_status if latest_job else "none",
                "pending_candidates": pending_jobs_n,
                "recovery_deployment_state": recovery_deployment_state(m, latest_job),
                "drift_alert_sources": alert_sources,
                "current_report": current_report,
            }
        )

    timeline = build_deployment_timeline(db, limit=8)
    return {
        "datasets_count": datasets_count,
        "models_count": len(models),
        "classification_models_count": sum(1 for m in models if m.task_type != "regression"),
        "regression_models_count": sum(1 for m in models if m.task_type == "regression"),
        "active_champions_count": active_champions,
        "requiring_investigation_count": requiring_investigation,
        "awaiting_labels_count": awaiting_labels,
        "insufficient_evidence_count": insufficient_evidence_count,
        "recent_drift_alerts_count": recent_drift_alerts,
        "pending_candidates_count": pending_candidates,
        "rejected_candidates_count": rejected_candidates,
        "versions_count": versions_count,
        "deployment_events_count": deployments_count,
        "reports_count": reports_count,
        "models": model_cards,
        "recent_activity": timeline,
        "methodology_note": (
            "Status categories are derived directly from persisted module outputs with explicit "
            "evidence coverage (Monitoring, Drift, Reliability, Diagnosis). Missing labels or "
            "evaluations never inflate health status."
        ),
    }
