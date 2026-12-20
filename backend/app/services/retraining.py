"""Phase 6 Model Recovery, Controlled Retraining, Champion-vs-Challenger Gate & Safe Promotion.

Core safeguards:
- Never trains on simulated_drift records or unchanged historical labels attached to synthetic data.
- Never mixes locked_test_set into training, tuning, calibration, or threshold selection.
- Tracks every evaluation against locked_test_set in holdout_evaluations to warn on reuse.
- Uses fresh held-out windows from verified non-synthetic labeled monitoring data when available.
- Never auto-promotes candidates; requires explicit user approval + optimistic concurrency check.
- Compensates MLflow alias changes if SQLite commit fails during promotion.
- Distinguishes manual_acknowledged from verified_resolution on linked recommendations.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import canonical_feature_hashes, exclude_original_feature_vectors
from app.db.models import (
    AuditLogRecord,
    DatasetRecord,
    DeploymentEventRecord,
    DiagnosisRecord,
    DriftRunRecord,
    GroundTruthLabelRecord,
    HoldoutEvaluationRecord,
    ModelRecord,
    ModelVersionRecord,
    PredictionLogRecord,
    RecommendationRecord,
    ReliabilityRunRecord,
    RetrainingJobRecord,
    _utc_now_iso,
)
from app.db.session import get_session_factory
from app.services.datasets import load_split_dataframe
from app.services.events import event_broker
from app.services.evidence import diagnosis_matches, scope_state, select_current_run
from app.services.ml_pipeline import (
    ALGORITHM_CATALOG,
    _build_estimator,
    _compute_ece,
    _save_reference_baseline_stats,
    _select_binary_threshold_on_val,
    build_preprocessor,
    enforce_deployment_eligibility,
)
from app.services.registry import MLflowRegistryService

logger = logging.getLogger(__name__)

MIN_VERIFIED_RECENT_LABELS = 30
MIN_FRESH_HOLDOUT_TOTAL = 80
MAX_ESTIMATORS = 160
MAX_TREE_DEPTH = 18

_PROMOTION_LOCK = threading.Lock()


def _is_regression(task_type: str) -> bool:
    return task_type == "regression"


def _verified_monitoring_df(
    db: Session,
    *,
    model_id: str,
    feature_names: list[str],
    target_column: str,
    task_type: str,
    model_version_id: str | None = None,
    source_type: str | None = None,
) -> pd.DataFrame:
    """Return strictly non-synthetic (production / benchmark_replay) rows with verified labels."""
    query = (
        db.query(PredictionLogRecord, GroundTruthLabelRecord)
        .join(
            GroundTruthLabelRecord,
            GroundTruthLabelRecord.prediction_id == PredictionLogRecord.id,
        )
        .filter(
            PredictionLogRecord.model_id == model_id,
            PredictionLogRecord.status == "succeeded",
            PredictionLogRecord.source_type.in_(["production", "benchmark_replay"]),
            GroundTruthLabelRecord.verified.is_(True),
        )
    )
    if model_version_id:
        query = query.filter(PredictionLogRecord.model_version_id == model_version_id)
    if source_type:
        query = query.filter(PredictionLogRecord.source_type == source_type)
    rows = query.order_by(PredictionLogRecord.created_at.asc(), PredictionLogRecord.id.asc()).all()
    records: list[dict[str, Any]] = []
    for r, lbl in rows:
        try:
            feats = json.loads(r.features_json)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping prediction %s with malformed features JSON: %s", r.id, exc)
            continue
        if not isinstance(feats, dict):
            continue
        rec = {col: feats.get(col) for col in feature_names}
        if _is_regression(task_type):
            val = lbl.true_value if lbl.true_value is not None else lbl.true_label
            try:
                rec[target_column] = float(val)
            except (TypeError, ValueError):
                continue
        else:
            rec[target_column] = str(lbl.true_label)
        rec["__prediction_id__"] = r.id
        rec["__input_hash__"] = r.input_hash
        rec["__created_at__"] = r.created_at
        records.append(rec)
    if not records:
        return pd.DataFrame(columns=feature_names + [target_column])
    df = pd.DataFrame(records)
    # Deduplicate repeated monitoring observations by canonical input_hash (keep latest)
    return df.drop_duplicates(subset=["__input_hash__"], keep="last").reset_index(drop=True)


def _count_synthetic_rows(db: Session, model_id: str) -> int:
    return (
        db.query(PredictionLogRecord)
        .filter(
            PredictionLogRecord.model_id == model_id,
            PredictionLogRecord.source_type == "simulated_drift",
        )
        .count()
    )


def _count_locked_test_evals(db: Session, model_id: str) -> int:
    return (
        db.query(HoldoutEvaluationRecord)
        .filter(
            HoldoutEvaluationRecord.model_id == model_id,
            HoldoutEvaluationRecord.evaluation_split_name == "locked_test_set",
        )
        .count()
    )


def _encode_target(series: pd.Series, *, task_type: str, positive_label: str | None) -> np.ndarray:
    if _is_regression(task_type):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    pos = str(positive_label) if positive_label is not None else "1"
    # Match common stringified numeric labels (e.g., "1.0" vs "1")
    cleaned = series.astype(str).str.strip()
    if pos in {"1", "1.0"}:
        return np.where(cleaned.isin({"1", "1.0", "True", "true", ">50K"}), 1, 0)
    return (cleaned == pos).astype(int)


def _available_techniques(model: ModelRecord, verified_recent_count: int) -> list[dict[str, Any]]:
    is_reg = _is_regression(model.task_type)
    has_sensitive = bool(json.loads(model.sensitive_columns_json or "[]"))
    return [
        {
            "key": "use_recent_verified_labels",
            "label": "Include recent verified labeled data",
            "supported": verified_recent_count >= MIN_VERIFIED_RECENT_LABELS,
            "reason": (
                f"{verified_recent_count} verified non-synthetic labeled rows available."
                if verified_recent_count >= MIN_VERIFIED_RECENT_LABELS
                else (
                    f"Requires >= {MIN_VERIFIED_RECENT_LABELS} verified non-synthetic labels "
                    f"(found {verified_recent_count}). Synthetic drift rows are excluded."
                )
            ),
        },
        {
            "key": "recency_weighting",
            "label": "Recency sample weighting",
            "supported": True,
            "reason": "Up-weights newer verified training observations smoothly.",
        },
        {
            "key": "class_weighting",
            "label": "Balanced class weighting",
            "supported": not is_reg,
            "reason": "Classification only." if is_reg else "Addresses class imbalance on train.",
        },
        {
            "key": "hyperparam_tuning",
            "label": "Validation-guided hyperparameter tuning",
            "supported": True,
            "reason": "Evaluates up to 4 Mac-safe candidates strictly on val_set.",
        },
        {
            "key": "alternative_algorithm",
            "label": "Alternative algorithm evaluation",
            "supported": True,
            "reason": "Tests another registered algorithm family from the safe skops catalog.",
        },
        {
            "key": "probability_calibration",
            "label": "Sigmoid probability calibration (Platt)",
            "supported": not is_reg,
            "reason": (
                "Classification only."
                if is_reg
                else "Fits CalibratedClassifierCV(method='sigmoid', cv=3) on train fold."
            ),
        },
        {
            "key": "threshold_optimization",
            "label": "Decision-threshold optimization",
            "supported": not is_reg,
            "reason": (
                "Classification only."
                if is_reg
                else "Selects F1-optimal threshold strictly on val_set."
            ),
        },
        {
            "key": "fairness_mitigation",
            "label": "Group-aware sample reweighting",
            "supported": (not is_reg) and has_sensitive,
            "reason": (
                "Requires binary classification with declared protected attributes."
                if is_reg or not has_sensitive
                else "Kamiran-Calders (group, label) reweighting strictly on train fold."
            ),
        },
    ]


def assess_recovery_eligibility(
    db: Session,
    *,
    model_id: str,
    diagnosis_id: str | None = None,
    run_source: str = "benchmark_recovery",
) -> dict[str, Any]:
    """Dynamically determine recovery actions and retraining eligibility."""
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    if model.task_type == "multiclass_classification":
        return {
            "model_id": model_id,
            "run_source": run_source,
            "outcome": "retraining_blocked",
            "retraining_allowed": False,
            "blocked_reason": (
                "Multiclass recovery/retraining is not yet supported. "
                "Never silently coerces multiclass targets into binary labels."
            ),
            "verified_recent_labels_count": 0,
            "synthetic_rows_excluded_count": _count_synthetic_rows(db, model_id),
            "locked_test_eval_count": _count_locked_test_evals(db, model_id),
            "fresh_holdout_available": False,
            "source_diagnosis_id": None,
            "actions": [],
            "techniques": _available_techniques(model, 0),
        }
    champion = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.id == model.active_version_id)
        .first()
        if model.active_version_id
        else None
    )
    if champion is None:
        return {
            "model_id": model_id,
            "run_source": run_source,
            "outcome": "retraining_blocked",
            "retraining_allowed": False,
            "blocked_reason": "Model has no active champion version to compare against.",
            "verified_recent_labels_count": 0,
            "synthetic_rows_excluded_count": _count_synthetic_rows(db, model_id),
            "locked_test_eval_count": _count_locked_test_evals(db, model_id),
            "fresh_holdout_available": False,
            "source_diagnosis_id": None,
            "actions": [],
            "techniques": _available_techniques(model, 0),
        }

    schema = json.loads(model.feature_schema_json or "{}")
    feature_names = list(schema.get("numeric_features", [])) + list(
        schema.get("categorical_features", [])
    )
    verified_df = _verified_monitoring_df(
        db,
        model_id=model_id,
        feature_names=feature_names,
        target_column=model.target_column,
        task_type=model.task_type,
        model_version_id=champion.id if run_source == "production_recovery" else None,
        source_type="production" if run_source == "production_recovery" else None,
    )
    if not verified_df.empty:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()
        if dataset:
            verified_df = exclude_original_feature_vectors(
                verified_df,
                [load_split_dataframe(dataset, split) for split in ("train", "val", "locked_test")],
                list(schema.get("numeric_features", [])),
                list(schema.get("categorical_features", [])),
            )
    verified_n = len(verified_df)
    synthetic_n = _count_synthetic_rows(db, model_id)
    locked_eval_n = _count_locked_test_evals(db, model_id)

    diag = None
    if diagnosis_id:
        diag = (
            db.query(DiagnosisRecord)
            .filter(DiagnosisRecord.id == diagnosis_id, DiagnosisRecord.model_id == model_id)
            .first()
        )
    else:
        diag = (
            db.query(DiagnosisRecord)
            .filter(DiagnosisRecord.model_id == model_id)
            .order_by(DiagnosisRecord.created_at.desc())
            .first()
        )

    # A production job must use current production evidence from the active champion.
    if run_source == "production_recovery":
        current = None
        if diag and diag.model_version_id == champion.id and diag.source_type == "production":
            state = scope_state(db, model.id, champion.id, "production", diag.window_label)
            scope = dict(
                model_id=model.id,
                version_id=champion.id,
                source="production",
                window=diag.window_label,
                state=state,
            )
            current, _ = select_current_run(db, DiagnosisRecord, **scope)
            drift, _ = select_current_run(db, DriftRunRecord, **scope)
            rel, _ = select_current_run(db, ReliabilityRunRecord, **scope)
            if (
                not current
                or current.id != diag.id
                or not diagnosis_matches(current, drift, rel)
                or not rel
                or rel.status != "evaluated"
            ):
                current = None
        diag = current

    findings = json.loads(diag.findings_json) if diag else []
    finding_kinds = {f.get("kind") for f in findings}
    handoff = json.loads(diag.recovery_handoff_json) if diag else {}

    actions: list[dict[str, str]] = []
    if "data_quality" in finding_kinds:
        actions.append(
            {
                "key": "investigate_data_quality",
                "title": "Investigate incoming data quality",
                "status": "required",
                "detail": (
                    "Fix missing values, schema errors, or unseen categories before retraining."
                ),
            }
        )
    if "pending_labels" in finding_kinds or verified_n < MIN_VERIFIED_RECENT_LABELS:
        actions.append(
            {
                "key": "collect_labels",
                "title": "Collect verified labels",
                "status": "required" if verified_n < MIN_VERIFIED_RECENT_LABELS else "recommended",
                "detail": (
                    f"{verified_n} verified non-synthetic labeled rows available "
                    f"(min {MIN_VERIFIED_RECENT_LABELS}; {synthetic_n} simulated_drift excluded)."
                ),
            }
        )
    if "fairness_disparity" in finding_kinds:
        actions.append(
            {
                "key": "review_fairness",
                "title": "Review fairness disparities",
                "status": "recommended",
                "detail": (
                    "Inspect subgroup denominators and base rates; optional group-aware "
                    "reweighting is available if retraining is approved."
                ),
            }
        )

    # Determine headline eligibility outcome & recovery mode
    evidence_sufficient_for_recovery = False
    if handoff.get("retraining_recommended"):
        if verified_n < MIN_VERIFIED_RECENT_LABELS:
            outcome = "retraining_blocked"
            recovery_mode = "blocked"
            blocked_reason = (
                f"Insufficient verified non-synthetic labeled data ({verified_n}/"
                f"{MIN_VERIFIED_RECENT_LABELS}) for recent-data recovery."
            )
            retraining_rationale = blocked_reason
            actions.append(
                {
                    "key": "retrain_recent",
                    "title": "Retrain with recent verified data",
                    "status": "blocked",
                    "detail": blocked_reason,
                }
            )
        else:
            outcome = "retraining_recommended"
            recovery_mode = "evidence_supported"
            evidence_sufficient_for_recovery = True
            blocked_reason = None
            retraining_rationale = (
                "Evidence-supported recovery: verified performance degradation detected "
                f"with {verified_n} non-synthetic labeled rows available."
            )
            actions.append(
                {
                    "key": "retrain_recent",
                    "title": "Retrain challenger candidate",
                    "status": "ready",
                    "detail": retraining_rationale,
                }
            )
    elif "data_quality" in finding_kinds:
        outcome = "investigate_data_quality"
        recovery_mode = (
            "experimental_benchmark" if run_source == "benchmark_recovery" else "blocked"
        )
        blocked_reason = (
            "Production recovery blocked until incoming data-quality issues are resolved."
            if run_source == "production_recovery"
            else None
        )
        retraining_rationale = (
            "Retraining is unnecessary/premature while input data-quality issues persist. "
            "Benchmark recovery runs are experimental only."
        )
        actions.append(
            {
                "key": "retrain_optional",
                "title": "Experimental benchmark candidate (optional)",
                "status": "available" if run_source == "benchmark_recovery" else "blocked",
                "detail": retraining_rationale,
            }
        )
    elif (
        "pending_labels" in finding_kinds
        or "insufficient_monitoring" in finding_kinds
        or (diag is not None and diag.overall_status == "insufficient_evidence")
    ):
        outcome = "collect_labels"
        recovery_mode = (
            "experimental_benchmark" if run_source == "benchmark_recovery" else "blocked"
        )
        blocked_reason = (
            "Production recovery blocked: insufficient monitoring evidence or verified labels "
            "to justify retraining."
            if run_source == "production_recovery"
            else None
        )
        retraining_rationale = (
            "Insufficient verified evidence to justify production retraining. "
            "Collect predictions and verified labels first; benchmark_recovery mode runs an "
            "experimental candidate only and does not prove production degradation."
        )
        actions.append(
            {
                "key": "retrain_recent",
                "title": (
                    "Experimental benchmark candidate (no prod evidence)"
                    if run_source == "benchmark_recovery"
                    else "Retrain with recent verified data"
                ),
                "status": ("available" if run_source == "benchmark_recovery" else "blocked"),
                "detail": retraining_rationale,
            }
        )
    elif "fairness_disparity" in finding_kinds:
        outcome = "review_fairness"
        recovery_mode = (
            "experimental_benchmark" if run_source == "benchmark_recovery" else "evidence_supported"
        )
        blocked_reason = None
        retraining_rationale = (
            "Aggregate degradation is not confirmed, but Fairlearn observed subgroup disparities. "
            "Optional fairness-mitigated retraining may be evaluated experimentally."
        )
        actions.append(
            {
                "key": "retrain_mitigated",
                "title": "Optional fairness-mitigated candidate",
                "status": "available",
                "detail": retraining_rationale,
            }
        )
    else:
        outcome = "continue_monitoring"
        recovery_mode = (
            "experimental_benchmark" if run_source == "benchmark_recovery" else "blocked"
        )
        blocked_reason = (
            "No verified performance degradation justifies production retraining right now."
            if run_source == "production_recovery"
            else None
        )
        retraining_rationale = (
            "Retraining is not required right now — no verified degradation was diagnosed. "
            "Switch to benchmark recovery only if running an experimental comparison."
        )
        actions.append(
            {
                "key": "continue_monitoring",
                "title": "Continue monitoring",
                "status": "recommended",
                "detail": retraining_rationale,
            }
        )

    if run_source == "production_recovery" and (
        not diag
        or "performance_degradation" not in finding_kinds
        or not handoff.get("retraining_recommended")
        or "data_quality" in finding_kinds
        or verified_n < MIN_VERIFIED_RECENT_LABELS
    ):
        outcome = "retraining_blocked"
        recovery_mode = "blocked"
        evidence_sufficient_for_recovery = False
        blocked_reason = (
            "Production recovery requires current, active-champion production degradation "
            "evidence, verified labels, and no unresolved data-quality finding."
        )
        retraining_rationale = blocked_reason
    elif run_source == "benchmark_recovery" and recovery_mode == "evidence_supported":
        recovery_mode = "experimental_benchmark"
        evidence_sufficient_for_recovery = False
        retraining_rationale = (
            "Experimental benchmark; production recovery requires a current production diagnosis."
        )

    compatible_algos = [
        {"key": k, "label": v["label"]}
        for k, v in ALGORITHM_CATALOG.items()
        if (
            v["task_family"] == "regression"
            if _is_regression(model.task_type)
            else v["task_family"] == "classification"
        )
    ]

    return {
        "model_id": model_id,
        "champion_version_id": champion.id,
        "champion_version_number": champion.version_number,
        "champion_algorithm": champion.algorithm,
        "task_type": model.task_type,
        "run_source": run_source,
        "outcome": outcome,
        "recovery_mode": recovery_mode,
        "evidence_sufficient_for_recovery": evidence_sufficient_for_recovery,
        "retraining_rationale": retraining_rationale,
        "retraining_allowed": outcome != "retraining_blocked" and blocked_reason is None,
        "blocked_reason": blocked_reason,
        "verified_recent_labels_count": verified_n,
        "synthetic_rows_excluded_count": synthetic_n,
        "locked_test_eval_count": locked_eval_n,
        "fresh_holdout_available": verified_n >= MIN_FRESH_HOLDOUT_TOTAL,
        "source_diagnosis_id": diag.id if diag else None,
        "source_diagnosis_status": diag.overall_status if diag else None,
        "actions": actions,
        "techniques": _available_techniques(model, verified_n),
        "compatible_algorithms": compatible_algos,
    }


def _append_stage(
    db: Session,
    job: RetrainingJobRecord,
    *,
    stage: str,
    progress_pct: int,
    message: str,
) -> None:
    log = json.loads(job.stage_log_json or "[]")
    now = _utc_now_iso()
    log.append({"stage": stage, "progress_pct": progress_pct, "message": message, "at": now})
    job.current_stage = stage
    job.progress_pct = progress_pct
    job.stage_log_json = json.dumps(log)
    job.updated_at = now
    db.commit()
    event_broker.publish(
        job.model_id,
        "retraining_progress",
        {
            "job_id": job.id,
            "status": job.status,
            "stage": stage,
            "progress_pct": progress_pct,
            "message": message,
        },
    )


def _check_cancelled(db: Session, job_id: str) -> bool:
    db.expire_all()
    fresh = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
    if fresh and fresh.cancel_requested:
        fresh.status = "cancelled"
        fresh.current_stage = "cancelled"
        fresh.completed_at = _utc_now_iso()
        fresh.updated_at = fresh.completed_at
        fresh.gate_decision = "pending"
        fresh.error_message = "Job cancelled by user before completion."
        db.commit()
        event_broker.publish(
            fresh.model_id,
            "retraining_progress",
            {
                "job_id": fresh.id,
                "status": "cancelled",
                "stage": "cancelled",
                "progress_pct": fresh.progress_pct,
                "message": "Cancelled cleanly; active champion untouched.",
            },
        )
        return True
    return False


def _compute_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_fn: Any,
    *,
    n_boot: int = 120,
    seed: int = 42,
) -> list[float] | None:
    if len(y_true) < 20:
        return None
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(y_true[idx], scores[idx]))
            if np.isfinite(v):
                vals.append(v)
        except (ValueError, ZeroDivisionError):
            logger.debug("Skipping undefined bootstrap resample")
            continue
    if len(vals) < 20:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _compute_calibration_ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    return _compute_ece(y_true, proba, n_bins=n_bins)


def _evaluate_classification(
    y_true: np.ndarray, y_proba: np.ndarray, *, threshold: float = 0.5
) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    preds = (y_proba >= threshold).astype(int)
    both_classes = len(np.unique(y_true)) >= 2
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 6) if both_classes else None,
        "pr_auc": (
            round(float(average_precision_score(y_true, y_proba)), 6) if both_classes else None
        ),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 6),
        "ece": _compute_ece(y_true, y_proba),
        "sample_count": int(len(y_true)),
    }


def _evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6) if r2 is not None else None,
        "sample_count": int(len(y_true)),
    }


def _measure_latency_ms(pipeline: Any, X: pd.DataFrame) -> dict[str, float]:
    sample = X.iloc[: min(len(X), 150)]
    if len(sample) == 0:
        return {"p50": 0.0, "p95": 0.0}
    # Warm-up + single batch timed in ms per row + 5 micro-batches for percentile spread
    t0 = time.perf_counter()
    _ = pipeline.predict(sample)
    batch_ms_per_row = ((time.perf_counter() - t0) * 1000.0) / max(len(sample), 1)
    per_calls: list[float] = []
    chunk = max(1, min(25, len(sample)))
    for start in range(0, min(len(sample), 125), chunk):
        sub = sample.iloc[start : start + chunk]
        s0 = time.perf_counter()
        _ = pipeline.predict(sub)
        per_calls.append(((time.perf_counter() - s0) * 1000.0) / len(sub))
    return {
        "p50": round(float(np.median(per_calls)) if per_calls else batch_ms_per_row, 4),
        "p95": round(float(np.percentile(per_calls, 95)) if per_calls else batch_ms_per_row, 4),
    }


def _compute_fairness_disparity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_df: pd.DataFrame,
    sensitive_cols: list[str],
    min_group_size: int = 30,
) -> dict[str, Any]:
    if not sensitive_cols:
        return {"status": "not_applicable", "max_dp_diff": None, "max_eodds_diff": None}
    from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

    attrs: dict[str, Any] = {}
    dp_vals: list[float] = []
    eo_vals: list[float] = []
    for col in sensitive_cols:
        if col not in eval_df.columns:
            attrs[col] = {"status": "insufficient_evidence"}
            continue
        s = eval_df[col].astype(str)
        counts = s.value_counts()
        valid_groups = [
            g
            for g in counts[counts >= min_group_size].index
            if str(g).lower() not in {"missing", "", "nan", "none"}
            and int(y_true[(s == g).to_numpy()].sum()) >= 10
            and int((s == g).sum()) - int(y_true[(s == g).to_numpy()].sum()) >= 10
        ]
        if len(valid_groups) < 2 or len(valid_groups) != len(counts):
            attrs[col] = {"status": "insufficient_evidence"}
            continue
        mask = s.isin(valid_groups).to_numpy()
        dp = float(
            demographic_parity_difference(y_true[mask], y_pred[mask], sensitive_features=s[mask])
        )
        eo = float(
            equalized_odds_difference(y_true[mask], y_pred[mask], sensitive_features=s[mask])
        )
        attrs[col] = {
            "status": "evaluated",
            "dp_diff": round(dp, 4),
            "eodds_diff": round(eo, 4),
        }
        dp_vals.append(dp)
        eo_vals.append(eo)
    if not dp_vals or any(a["status"] != "evaluated" for a in attrs.values()):
        return {
            "status": "insufficient_evidence",
            "max_dp_diff": None,
            "max_eodds_diff": None,
            "attributes": attrs,
        }
    return {
        "status": "evaluated",
        "max_dp_diff": round(max(dp_vals), 4),
        "max_eodds_diff": round(max(eo_vals), 4),
        "attributes": attrs,
    }


def _kamiran_calders_weights(y: np.ndarray, group_series: pd.Series) -> np.ndarray:
    """Compute non-negative (group, label) reweighting strictly on training fold."""
    g = group_series.astype(str).to_numpy()
    n = len(y)
    weights = np.ones(n, dtype=float)
    if n == 0:
        return weights
    for gv in np.unique(g):
        g_mask = g == gv
        p_g = g_mask.sum() / n
        for yv in np.unique(y):
            y_mask = y == yv
            joint = g_mask & y_mask
            cnt = joint.sum()
            if cnt > 0:
                p_y = y_mask.sum() / n
                p_gy = cnt / n
                weights[joint] = (p_g * p_y) / p_gy
    return np.clip(weights, 0.25, 4.0)


def _compute_sample_weights(
    *,
    y_train: np.ndarray,
    X_train: pd.DataFrame,
    task_type: str,
    use_recency: bool,
    use_class_weight: bool,
    use_fairness_mitigation: bool,
    sensitive_cols: list[str],
    algorithm: str,
) -> np.ndarray | None:
    n = len(y_train)
    w = np.ones(n, dtype=float)
    active = False
    if use_recency and n > 1:
        w *= np.linspace(0.5, 1.5, n)
        active = True
    if use_class_weight and not _is_regression(task_type) and "hist_gradient" in algorithm:
        from sklearn.utils.class_weight import compute_sample_weight

        w *= compute_sample_weight("balanced", y_train)
        active = True
    if use_fairness_mitigation and not _is_regression(task_type) and sensitive_cols:
        col = next((c for c in sensitive_cols if c in X_train.columns), None)
        if col:
            w *= _kamiran_calders_weights(y_train, X_train[col])
            active = True
    return w if active else None


def _cap_params(algorithm: str, params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    if "n_estimators" in out:
        out["n_estimators"] = max(20, min(int(out["n_estimators"]), MAX_ESTIMATORS))
    if "max_depth" in out and out["max_depth"] is not None:
        out["max_depth"] = max(2, min(int(out["max_depth"]), MAX_TREE_DEPTH))
    if "max_iter" in out and "hist_gradient" in algorithm:
        out["max_iter"] = max(30, min(int(out["max_iter"]), 200))
    return out


def _param_candidates(
    algorithm: str, base_params: dict[str, Any], tune: bool
) -> list[dict[str, Any]]:
    capped = _cap_params(algorithm, base_params)
    if not tune:
        return [capped]
    if algorithm == "logistic_regression":
        return [{**capped, "C": c} for c in (0.25, 1.0, 4.0)]
    if algorithm == "ridge":
        return [{**capped, "alpha": a} for a in (0.1, 1.0, 10.0)]
    if "random_forest" in algorithm or "extra_trees" in algorithm:
        return [
            _cap_params(algorithm, {**capped, "n_estimators": 80, "max_depth": 8}),
            _cap_params(algorithm, {**capped, "n_estimators": 120, "max_depth": 12}),
            _cap_params(algorithm, {**capped, "n_estimators": 160, "max_depth": 16}),
        ]
    return [
        _cap_params(algorithm, {**capped, "max_depth": 4, "learning_rate": 0.05}),
        _cap_params(algorithm, {**capped, "max_depth": 6, "learning_rate": 0.08}),
        _cap_params(algorithm, {**capped, "max_depth": 8, "learning_rate": 0.1}),
    ]


def create_retraining_job(
    db: Session,
    *,
    model_id: str,
    config: dict[str, Any],
    source_diagnosis_id: str | None = None,
    run_source: str = "benchmark_recovery",
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> RetrainingJobRecord:
    """Validate eligibility, block duplicates/insufficient labels, and create queued job."""
    cfg = settings or get_settings()
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    if not model.active_version_id:
        raise AppError("NO_ACTIVE_CHAMPION", "Model has no active champion version.", 409)

    active = (
        db.query(RetrainingJobRecord)
        .filter(
            RetrainingJobRecord.model_id == model_id,
            RetrainingJobRecord.status.in_(["queued", "running"]),
        )
        .first()
    )
    if active is not None:
        raise AppError(
            "JOB_ALREADY_RUNNING",
            f"Retraining job {active.id[:8]} is already {active.status} for this model.",
            status_code=409,
        )

    champion = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.id == model.active_version_id)
        .first()
    )
    if champion is None:
        raise AppError("VERSION_NOT_FOUND", "Active champion version record missing.", 404)

    if model.task_type == "multiclass_classification":
        raise AppError(
            "MULTICLASS_RECOVERY_UNSUPPORTED",
            "Multiclass recovery/retraining is not yet supported; refusing to coerce "
            "multiclass labels into binary targets.",
            status_code=400,
        )
    algorithm = str(config.get("algorithm") or champion.algorithm)
    if algorithm not in ALGORITHM_CATALOG:
        raise AppError("UNSUPPORTED_ALGORITHM", f"Unknown algorithm: {algorithm}", 400)
    expected_fam = "regression" if _is_regression(model.task_type) else "classification"
    if ALGORITHM_CATALOG[algorithm]["task_family"] != expected_fam:
        raise AppError(
            "TASK_MISMATCH",
            f"Algorithm '{algorithm}' is incompatible with task '{model.task_type}'.",
            400,
        )

    elig = assess_recovery_eligibility(
        db, model_id=model_id, diagnosis_id=source_diagnosis_id, run_source=run_source
    )
    use_recent = bool(config.get("use_recent_verified_labels", True))
    verified_n = int(elig["verified_recent_labels_count"])
    now = _utc_now_iso()

    # Explicitly block silent repeated reuse of locked_test_set beyond 3 evaluations
    locked_eval_n = int(elig["locked_test_eval_count"])
    eval_mode = str(config.get("eval_window_mode", "auto"))
    will_use_locked = (
        not use_recent or eval_mode == "locked_test_only" or not elig["fresh_holdout_available"]
    )

    # Explicitly block when caller requires recent verified labels that do not exist!
    blocked_reason = None
    if (
        use_recent
        and verified_n < MIN_VERIFIED_RECENT_LABELS
        and config.get("require_recent_labels", False)
    ):
        blocked_reason = (
            f"Blocked: requires >= {MIN_VERIFIED_RECENT_LABELS} verified non-synthetic labeled "
            f"observations (found {verified_n}; {elig['synthetic_rows_excluded_count']} "
            "simulated_drift rows excluded)."
        )
    elif will_use_locked and locked_eval_n >= 3 and not config.get("allow_holdout_reuse", False):
        blocked_reason = (
            f"Blocked: locked_test_set has already been evaluated {locked_eval_n} times. "
            "Collect >= 80 verified non-synthetic labeled rows for a fresh holdout window, "
            "or explicitly set allow_holdout_reuse=true."
        )
    elif elig["outcome"] == "retraining_blocked":
        blocked_reason = elig["blocked_reason"]
    elif run_source == "production_recovery" and not use_recent:
        blocked_reason = "Production recovery requires verified recent production labels."
    elif run_source == "production_recovery" and elig.get("blocked_reason"):
        blocked_reason = elig["blocked_reason"]

    status = "blocked" if blocked_reason else "queued"
    job = RetrainingJobRecord(
        model_id=model_id,
        source_diagnosis_id=elig["source_diagnosis_id"],
        champion_version_id=champion.id,
        run_source=run_source,
        status=status,
        eligibility_outcome="retraining_blocked" if blocked_reason else elig["outcome"],
        blocked_reason=blocked_reason,
        current_stage="blocked" if blocked_reason else "queued",
        progress_pct=100 if blocked_reason else 0,
        stage_log_json=json.dumps(
            [
                {
                    "stage": status,
                    "progress_pct": 100 if blocked_reason else 0,
                    "message": blocked_reason or "Job queued for controlled retraining.",
                    "at": now,
                }
            ]
        ),
        config_json=json.dumps({**config, "algorithm": algorithm}),
        gate_decision="blocked" if blocked_reason else "pending",
        approval_status="not_applicable",
        created_by=actor,
        completed_at=now if blocked_reason else None,
        created_at=now,
        updated_at=now,
    )
    db.add(job)
    db.flush()
    db.add(
        AuditLogRecord(
            actor=actor,
            action=f"retraining.{status}",
            resource_type="retraining_job",
            resource_id=job.id,
            model_id=model_id,
            payload_json=json.dumps(
                {"run_source": run_source, "algorithm": algorithm, "blocked_reason": blocked_reason}
            ),
            created_at=now,
        )
    )
    db.commit()
    db.refresh(job)
    _ = cfg
    return job


def execute_retraining_job(
    db: Session,
    job_id: str,
    *,
    settings: Settings | None = None,
    stage_delay_sec: float = 0.0,
) -> RetrainingJobRecord:
    """Execute a queued retraining job synchronously on the provided session."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline

    cfg = settings or get_settings()
    job = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
    if job is None:
        raise AppError("JOB_NOT_FOUND", f"Retraining job '{job_id}' not found.", 404)
    if job.status != "queued":
        return job

    job.status = "running"
    job.started_at = _utc_now_iso()
    job.updated_at = job.started_at
    db.commit()

    try:
        model = db.query(ModelRecord).filter(ModelRecord.id == job.model_id).first()
        champion = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.id == job.champion_version_id)
            .first()
        )
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()
        if not model or not champion or not dataset:
            raise AppError("MISSING_LINEAGE", "Model, champion version, or dataset missing.", 404)

        _append_stage(
            db, job, stage="validate", progress_pct=10, message="Validating champion integrity."
        )
        if stage_delay_sec > 0:
            time.sleep(stage_delay_sec)
        if _check_cancelled(db, job_id):
            return db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()

        registry = MLflowRegistryService(cfg)
        champion_pipe = registry.load_verified_pipeline(
            artifact_path=champion.artifact_path,
            expected_sha256=champion.artifact_sha256,
            trusted_types=json.loads(champion.skops_trusted_types_json),
        )

        config = json.loads(job.config_json or "{}")
        if model.active_version_id != champion.id:
            raise AppError(
                "CONCURRENT_PROMOTION_CONFLICT",
                "Champion changed; create a new job.",
                409,
            )
        if job.run_source == "production_recovery":
            eligibility = assess_recovery_eligibility(
                db,
                model_id=model.id,
                diagnosis_id=job.source_diagnosis_id,
                run_source=job.run_source,
            )
            if not eligibility.get("evidence_sufficient_for_recovery") or not config.get(
                "use_recent_verified_labels", True
            ):
                raise AppError(
                    "RECOVERY_EVIDENCE_STALE",
                    "Production recovery evidence is unavailable or stale.",
                    409,
                )
        if model.task_type == "multiclass_classification":
            raise AppError(
                "MULTICLASS_RECOVERY_UNSUPPORTED",
                "Multiclass recovery/retraining is not yet supported; refusing to coerce "
                "multiclass labels into binary targets.",
                status_code=400,
            )
        algorithm = str(config.get("algorithm") or champion.algorithm)
        random_seed = int(config.get("random_seed", cfg.modelguard_default_random_seed))
        use_recent = bool(config.get("use_recent_verified_labels", True))
        use_recency = bool(config.get("recency_weighting", False))
        use_class_weight = bool(config.get("class_weighting", False))
        use_tuning = bool(config.get("hyperparam_tuning", False))
        use_calibration = bool(config.get("probability_calibration", False)) and not _is_regression(
            model.task_type
        )
        use_threshold_opt = bool(config.get("threshold_optimization", True)) and not _is_regression(
            model.task_type
        )
        use_fairness_mit = bool(config.get("fairness_mitigation", False)) and not _is_regression(
            model.task_type
        )
        eval_mode = str(config.get("eval_window_mode", "auto"))

        schema = json.loads(model.feature_schema_json)
        num_cols = list(schema.get("numeric_features", []))
        cat_cols = list(schema.get("categorical_features", []))
        feat_cols = num_cols + cat_cols
        sensitive_cols = list(json.loads(model.sensitive_columns_json or "[]"))

        _append_stage(
            db, job, stage="prepare_data", progress_pct=25, message="Preparing leakage-free splits."
        )
        if _check_cancelled(db, job_id):
            return db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()

        train_df = load_split_dataframe(dataset, "train")
        val_df = load_split_dataframe(dataset, "val")
        locked_df = load_split_dataframe(dataset, "locked_test")

        # Strict non-synthetic verified monitoring rows only!
        verified_df = (
            _verified_monitoring_df(
                db,
                model_id=model.id,
                feature_names=feat_cols,
                target_column=model.target_column,
                task_type=model.task_type,
                model_version_id=champion.id if job.run_source == "production_recovery" else None,
                source_type="production" if job.run_source == "production_recovery" else None,
            )
            if use_recent
            else pd.DataFrame(columns=feat_cols + [model.target_column])
        )

        def feature_hashes(frame: pd.DataFrame) -> pd.Series:
            return canonical_feature_hashes(frame, num_cols, cat_cols)

        val_hashes = set(feature_hashes(val_df))
        verified_df = exclude_original_feature_vectors(
            verified_df, [train_df, val_df, locked_df], num_cols, cat_cols
        )

        # Load prior exact train/holdout hashes to guarantee zero overlap & zero silent reuse
        prior_train_hashes: set[str] = set()
        legacy_unknown = False
        legacy_payload_hashes: set[str] = set()
        for pj in (
            db.query(RetrainingJobRecord).filter(RetrainingJobRecord.model_id == model.id).all()
        ):
            hashes = json.loads(pj.train_hashes_json or "[]")
            prior_train_hashes.update(hashes)
            if (
                json.loads(pj.comparison_json or "{}").get("scope_integrity_version") != 2
                and pj.id != job.id
            ):
                # Completed legacy jobs stored input-payload hashes, not feature hashes.
                if pj.status == "completed":
                    legacy_payload_hashes.update(hashes)
            if pj.id != job.id and pj.verified_labels_used_count > 0 and not hashes:
                legacy_unknown = True

        prior_holdout_hashes: set[str] = set()
        for ph in (
            db.query(HoldoutEvaluationRecord)
            .filter(HoldoutEvaluationRecord.model_id == model.id)
            .all()
        ):
            hashes = json.loads(ph.member_hashes_json or "[]")
            prior_holdout_hashes.update(hashes)
            if ph.evaluation_split_name == "fresh_holdout" and not hashes:
                legacy_unknown = True

        # Resolve old payload-hash membership into the same feature hash namespace.
        if prior_train_hashes or prior_holdout_hashes:
            historical = (
                db.query(PredictionLogRecord).filter(PredictionLogRecord.model_id == model.id).all()
            )
            prior_ids = prior_train_hashes | prior_holdout_hashes
            for observation in historical:
                if observation.input_hash not in prior_ids:
                    continue
                features = json.loads(observation.features_json)
                canonical = feature_hashes(pd.DataFrame([features])).iloc[0]
                legacy_payload_hashes.discard(observation.input_hash)
                if observation.input_hash in prior_train_hashes:
                    prior_train_hashes.add(canonical)
                if observation.input_hash in prior_holdout_hashes:
                    prior_holdout_hashes.add(canonical)
        if legacy_unknown or legacy_payload_hashes:
            raise AppError(
                "HISTORICAL_MEMBERSHIP_UNKNOWN",
                "Historical training/holdout membership is incomplete; cannot prove independence.",
                409,
            )

        # Fresh holdout separation prevents repeatedly optimizing on locked_test_set
        eval_split_name = "locked_test_set"
        eval_df = locked_df.copy()
        recent_for_train = verified_df
        fresh_eval_hashes: list[str] = []
        if use_recent and not verified_df.empty and "__input_hash__" in verified_df.columns:
            # Never add previously held-out rows back into training
            eligible_for_train = verified_df[
                ~verified_df["__input_hash__"].isin(prior_holdout_hashes)
            ].copy()
            unseen_for_holdout = eligible_for_train[
                ~eligible_for_train["__input_hash__"].isin(prior_train_hashes)
            ].copy()
            if eval_mode == "auto" and len(unseen_for_holdout) >= MIN_FRESH_HOLDOUT_TOTAL:
                holdout_n = max(30, int(len(unseen_for_holdout) * 0.35))
                eval_df = unseen_for_holdout.iloc[-holdout_n:].copy()
                fresh_eval_hashes = sorted(set(eval_df["__input_hash__"].astype(str).tolist()))
                recent_for_train = eligible_for_train[
                    ~eligible_for_train["__input_hash__"].isin(fresh_eval_hashes)
                ].copy()
                eval_split_name = "fresh_holdout"
            else:
                recent_for_train = eligible_for_train

        verified_used_n = len(recent_for_train) if use_recent else 0
        if verified_used_n > 0:
            # Append only feature + target columns (chronologically after base train_df)
            train_combined = pd.concat(
                [
                    train_df[feat_cols + [model.target_column]],
                    recent_for_train[feat_cols + [model.target_column]],
                ],
                ignore_index=True,
            )
        else:
            train_combined = train_df[feat_cols + [model.target_column]].copy()

        if job.run_source == "production_recovery" and verified_used_n < MIN_VERIFIED_RECENT_LABELS:
            raise AppError(
                "INSUFFICIENT_FRESH_LABELS",
                "Too few distinct eligible production training rows.",
                409,
            )

        # Optional sub-sample cap for responsive local Mac runs if dataset is huge?
        # Keep full real splits intact so metrics match registry truthfully.
        X_train = train_combined[feat_cols]
        y_train = _encode_target(
            train_combined[model.target_column],
            task_type=model.task_type,
            positive_label=model.positive_label,
        )
        X_val = val_df[feat_cols]
        y_val = _encode_target(
            val_df[model.target_column],
            task_type=model.task_type,
            positive_label=model.positive_label,
        )
        X_eval = eval_df[feat_cols]
        y_eval = _encode_target(
            eval_df[model.target_column],
            task_type=model.task_type,
            positive_label=model.positive_label,
        )

        # Never silently fall back to a repeatedly evaluated locked set.
        if not _is_regression(model.task_type) and len(np.unique(y_eval)) < 2:
            raise AppError(
                "EVALUATION_SINGLE_CLASS",
                "Evaluation requires both outcome classes.",
                409,
            )

        actual_eval_hashes = set(feature_hashes(eval_df))
        actual_train_hashes = set(feature_hashes(train_combined))
        independent_rows = not bool(
            actual_eval_hashes & (actual_train_hashes | val_hashes | prior_train_hashes)
        )
        if not independent_rows:
            raise AppError(
                "EVALUATION_FEATURE_OVERLAP",
                "Evaluation overlaps training or validation feature vectors.",
                409,
            )
        if (
            eval_split_name == "locked_test_set"
            and _count_locked_test_evals(db, model.id) >= 3
            and not config.get("allow_holdout_reuse", False)
        ):
            raise AppError(
                "HOLDOUT_REUSE_LIMIT",
                "Locked evaluation reuse requires explicit acknowledgement.",
                409,
            )
        # Persist training membership before fitting, so failed/cancelled jobs cannot hide it.
        job.train_hashes_json = json.dumps(sorted(actual_train_hashes))
        job.verified_labels_used_count = verified_used_n
        db.commit()

        _append_stage(
            db,
            job,
            stage="train_tune",
            progress_pct=55,
            message=f"Training {algorithm} (tuning={'on' if use_tuning else 'off'}).",
        )
        if stage_delay_sec > 0:
            time.sleep(stage_delay_sec)
        if _check_cancelled(db, job_id):
            return db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()

        base_params = dict(ALGORITHM_CATALOG[algorithm]["default_params"])
        if isinstance(config.get("hyperparams"), dict):
            base_params.update(config["hyperparams"])
        if use_class_weight and algorithm in {
            "logistic_regression",
            "random_forest_clf",
            "extra_trees_clf",
        }:
            base_params["class_weight"] = "balanced"

        candidates = _param_candidates(algorithm, base_params, use_tuning)
        best_score = -np.inf
        best_params = candidates[0]
        best_pipe = None
        sample_w = _compute_sample_weights(
            y_train=y_train,
            X_train=X_train,
            task_type=model.task_type,
            use_recency=use_recency,
            use_class_weight=use_class_weight,
            use_fairness_mitigation=use_fairness_mit,
            sensitive_cols=sensitive_cols,
            algorithm=algorithm,
        )

        t_train0 = time.perf_counter()
        for params in candidates:
            est = _build_estimator(algorithm, params, random_seed)
            if use_class_weight and algorithm in {
                "logistic_regression",
                "random_forest_clf",
                "extra_trees_clf",
            }:
                est.set_params(class_weight="balanced")
            pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                    ("model", est),
                ]
            )
            if sample_w is not None:
                pipe.fit(X_train, y_train, model__sample_weight=sample_w)
            else:
                pipe.fit(X_train, y_train)

            if _is_regression(model.task_type):
                preds = pipe.predict(X_val)
                vm = _evaluate_regression(y_val, preds)
                score = -(vm["rmse"] if vm["rmse"] is not None else 1e9)
            else:
                probs = pipe.predict_proba(X_val)[:, 1]
                vm = _evaluate_classification(y_val, probs, threshold=0.5)
                score = vm["roc_auc"] if vm["roc_auc"] is not None else (vm["f1"] or 0.0)

            if score > best_score:
                best_score = score
                best_params = params
                best_pipe = pipe

        if _check_cancelled(db, job_id):
            return db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()

        _append_stage(
            db,
            job,
            stage="calibrate_threshold",
            progress_pct=70,
            message="Calibrating probabilities and selecting val-only threshold.",
        )

        trusted_types = list(ALGORITHM_CATALOG[algorithm]["skops_trusted_types"])
        if use_calibration:
            cal_est = _build_estimator(algorithm, best_params, random_seed)
            if use_class_weight and algorithm in {
                "logistic_regression",
                "random_forest_clf",
                "extra_trees_clf",
            }:
                cal_est.set_params(class_weight="balanced")
            cal_pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                    ("model", CalibratedClassifierCV(cal_est, method="sigmoid", cv=3)),
                ]
            )
            cal_pipe.fit(X_train, y_train)
            best_pipe = cal_pipe
            for t in (
                "sklearn.calibration._CalibratedClassifier",
                "sklearn.calibration._SigmoidCalibration",
            ):
                if t not in trusted_types:
                    trusted_types.append(t)

        train_duration_ms = round((time.perf_counter() - t_train0) * 1000.0, 2)

        # Model selection / threshold strictly on val_set!
        if _is_regression(model.task_type):
            cand_val_metrics = _evaluate_regression(y_val, best_pipe.predict(X_val))
            cand_threshold = None
        else:
            val_probs = best_pipe.predict_proba(X_val)[:, 1]
            cand_threshold = (
                _select_binary_threshold_on_val(y_val, val_probs) if use_threshold_opt else 0.5
            )
            cand_val_metrics = _evaluate_classification(y_val, val_probs, threshold=cand_threshold)

        _append_stage(
            db,
            job,
            stage="compare_gate",
            progress_pct=85,
            message=f"Comparing Champion vs Challenger on {eval_split_name} (n={len(eval_df)}).",
        )
        if _check_cancelled(db, job_id):
            return db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()

        evaluation_record = HoldoutEvaluationRecord(
            model_id=model.id,
            retraining_job_id=job.id,
            evaluation_split_name=eval_split_name,
            member_hashes_json=json.dumps(sorted(actual_eval_hashes)),
            sample_count=len(eval_df),
            actor=job.created_by,
        )
        db.add(evaluation_record)
        db.commit()

        # Champion vs Challenger on the exact same independent evaluation set!
        champ_lat = _measure_latency_ms(champion_pipe, X_eval)
        cand_lat = _measure_latency_ms(best_pipe, X_eval)

        if _is_regression(model.task_type):
            from sklearn.metrics import mean_squared_error, r2_score

            ch_pred = champion_pipe.predict(X_eval)
            ca_pred = best_pipe.predict(X_eval)
            champ_eval = _evaluate_regression(y_eval, ch_pred)
            cand_eval = _evaluate_regression(y_eval, ca_pred)
            rmse_fn = lambda yt, yp: float(np.sqrt(mean_squared_error(yt, yp)))  # noqa: E731
            champ_ci = {
                "rmse": _compute_bootstrap_ci(y_eval, ch_pred, rmse_fn, seed=random_seed),
                "r2": _compute_bootstrap_ci(y_eval, ch_pred, r2_score, seed=random_seed),
            }
            cand_ci = {
                "rmse": _compute_bootstrap_ci(y_eval, ca_pred, rmse_fn, seed=random_seed),
                "r2": _compute_bootstrap_ci(y_eval, ca_pred, r2_score, seed=random_seed),
            }
            primary_metric = "rmse"
            primary_delta = round(float(cand_eval["rmse"] - champ_eval["rmse"]), 4)
            # Lower RMSE is better; require non-regression on R²
            perf_passed = (cand_eval["rmse"] <= champ_eval["rmse"] - 0.002) and (
                cand_eval["r2"] >= champ_eval["r2"] - 0.01
            )
            perf_detail = (
                f"RMSE {champ_eval['rmse']:.4f} → {cand_eval['rmse']:.4f} "
                f"({primary_delta:+.4f}); R² {champ_eval['r2']:.4f} → {cand_eval['r2']:.4f}."
            )
            champ_fair = {
                "status": "insufficient_evidence" if sensitive_cols else "not_applicable",
                "max_dp_diff": None,
                "max_eodds_diff": None,
            }
            cand_fair = dict(champ_fair)
            cal_comp = None
        else:
            from sklearn.metrics import f1_score, roc_auc_score

            ch_prob = champion_pipe.predict_proba(X_eval)[:, 1]
            ca_prob = best_pipe.predict_proba(X_eval)[:, 1]
            ch_thr = champion.decision_threshold if champion.decision_threshold is not None else 0.5
            champ_eval = _evaluate_classification(y_eval, ch_prob, threshold=ch_thr)
            cand_eval = _evaluate_classification(y_eval, ca_prob, threshold=cand_threshold)
            ch_bin = (ch_prob >= ch_thr).astype(int)
            ca_bin = (ca_prob >= cand_threshold).astype(int)
            champ_ci = {
                "roc_auc": _compute_bootstrap_ci(y_eval, ch_prob, roc_auc_score, seed=random_seed),
                "f1": _compute_bootstrap_ci(y_eval, ch_bin, f1_score, seed=random_seed),
            }
            cand_ci = {
                "roc_auc": _compute_bootstrap_ci(y_eval, ca_prob, roc_auc_score, seed=random_seed),
                "f1": _compute_bootstrap_ci(y_eval, ca_bin, f1_score, seed=random_seed),
            }
            ch_ece = _compute_calibration_ece(y_eval, ch_prob)
            ca_ece = _compute_calibration_ece(y_eval, ca_prob)
            cal_comp = {
                "champion_brier": champ_eval.get("brier_score"),
                "candidate_brier": cand_eval.get("brier_score"),
                "champion_ece": ch_ece,
                "candidate_ece": ca_ece,
            }
            primary_metric = "roc_auc"
            ch_auc = float(champ_eval["roc_auc"] or 0.0)
            ca_auc = float(cand_eval["roc_auc"] or 0.0)
            ch_f1 = float(champ_eval["f1"] or 0.0)
            ca_f1 = float(cand_eval["f1"] or 0.0)
            primary_delta = round(ca_auc - ch_auc, 4)
            f1_delta = round(ca_f1 - ch_f1, 4)
            # Require genuine improvement on AUC or F1 without sacrificing the other > 0.015
            min_gain = float(config.get("min_improvement_delta", 0.002))
            perf_passed = (ca_auc >= ch_auc + min_gain and ca_f1 >= ch_f1 - 0.015) or (
                ca_f1 >= ch_f1 + 0.01 and ca_auc >= ch_auc - 0.01
            )
            perf_detail = (
                f"ROC-AUC {ch_auc:.4f} → {ca_auc:.4f} ({primary_delta:+.4f}); "
                f"F1 {ch_f1:.4f} → {ca_f1:.4f} ({f1_delta:+.4f})."
            )
            champ_fair = _compute_fairness_disparity(
                y_eval, ch_bin, eval_df, sensitive_cols, cfg.modelguard_min_fairness_group_size
            )
            cand_fair = _compute_fairness_disparity(
                y_eval, ca_bin, eval_df, sensitive_cols, cfg.modelguard_min_fairness_group_size
            )

        # Register candidate version in MLflow with safe skops serialization & SHA-256 manifest
        _append_stage(
            db,
            job,
            stage="register_candidate",
            progress_pct=95,
            message="Registering candidate artifact via skops & verifying SHA-256.",
        )
        # Fresh-holdout jobs must not also inspect the locked test set.
        locked_metrics_for_ver = cand_eval if eval_split_name == "locked_test_set" else {}

        reg_info = registry.log_and_register_pipeline(
            pipeline=best_pipe,
            mlflow_model_name=champion.mlflow_model_name,
            params={
                "algorithm": algorithm,
                "random_seed": random_seed,
                "run_source": job.run_source,
                "retraining_job_id": job.id,
                **best_params,
            },
            val_metrics=cand_val_metrics,
            locked_test_metrics=locked_metrics_for_ver,
            tags={
                "modelguard_job_id": job.id,
                "modelguard_run_source": job.run_source,
                "modelguard_task_type": model.task_type,
            },
            trusted_types=trusted_types,
        )

        # Verify integrity immediately after registration!
        integrity_res = registry.verify_and_load_model(
            artifact_path=reg_info["artifact_path"],
            expected_sha256=reg_info["artifact_sha256"],
            trusted_types=reg_info["skops_trusted_types"],
        )
        integrity_ok = bool(integrity_res["valid"])

        max_ver = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.model_id == model.id)
            .order_by(ModelVersionRecord.version_number.desc())
            .first()
        )
        next_num = (max_ver.version_number + 1) if max_ver else 1

        # Create version-specific monitoring reference baseline!
        ref_dir = Path(cfg.modelguard_artifacts_dir)
        if not ref_dir.is_absolute():
            ref_dir = BACKEND_DIR / ref_dir
        ref_path = ref_dir / "baselines" / f"{model.id}_v{next_num}_ref.json"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        _save_reference_baseline_stats(train_combined, feature_schema=schema, output_path=ref_path)
        # Save immutable version-specific parquet reference used directly by Drift Detection
        ref_parquet_path = ref_path.with_name(f"{model.id}_v{next_num}_ref.parquet")
        train_combined[feat_cols].to_parquet(ref_parquet_path, index=False)

        now = _utc_now_iso()
        cand_ver = ModelVersionRecord(
            model_id=model.id,
            version_number=next_num,
            mlflow_model_name=champion.mlflow_model_name,
            mlflow_version=reg_info["mlflow_version"],
            mlflow_run_id=reg_info["mlflow_run_id"],
            lifecycle_status="candidate",
            is_active_champion=False,
            algorithm=algorithm,
            hyperparams_json=json.dumps(best_params),
            serialization_format="skops",
            skops_trusted_types_json=json.dumps(reg_info["skops_trusted_types"]),
            artifact_path=reg_info["artifact_path"],
            artifact_sha256=reg_info["artifact_sha256"],
            schema_hash=dataset.schema_hash,
            reference_stats_path=str(ref_path),
            decision_threshold=cand_threshold,
            split_strategy=dataset.split_strategy,
            split_summary_json=dataset.split_summary_json,
            val_metrics_json=json.dumps(cand_val_metrics),
            locked_test_metrics_json=json.dumps(locked_metrics_for_ver),
            training_duration_ms=train_duration_ms,
            random_seed=random_seed,
            notes=f"Recovery candidate from job {job.id[:8]} ({job.run_source}).",
            created_at=now,
        )
        db.add(cand_ver)
        db.flush()

        # Link the already persisted evaluation reservation to the completed candidate.
        evaluation_record.candidate_version_id = cand_ver.id
        db.flush()
        holdout_eval_count = (
            db.query(HoldoutEvaluationRecord)
            .filter(
                HoldoutEvaluationRecord.model_id == model.id,
                HoldoutEvaluationRecord.evaluation_split_name == eval_split_name,
            )
            .count()
        )

        # Fairness regression check
        fairness_ok = True
        fairness_detail = "No protected attributes configured (N/A)."
        if champ_fair["status"] == "evaluated" and cand_fair["status"] == "evaluated":
            dp_delta = (cand_fair["max_dp_diff"] or 0.0) - (champ_fair["max_dp_diff"] or 0.0)
            eo_delta = (cand_fair["max_eodds_diff"] or 0.0) - (champ_fair["max_eodds_diff"] or 0.0)
            fairness_ok = dp_delta <= 0.05 and eo_delta <= 0.05
            fairness_detail = (
                f"Max DP {champ_fair['max_dp_diff']:.3f} → {cand_fair['max_dp_diff']:.3f}; "
                f"Max EOdds {champ_fair['max_eodds_diff']:.3f} → {cand_fair['max_eodds_diff']:.3f}."
            )
        elif champ_fair["status"] != "not_applicable" or cand_fair["status"] != "not_applicable":
            # Insufficient fairness evidence is NEVER treated as a passing fairness validation!
            fairness_ok = False
            fairness_detail = (
                f"Insufficient protected-group or outcome samples on {eval_split_name} — "
                "cannot validate fairness; marked failed/insufficient_evidence."
            )

        latency_ok = cand_lat["p95"] <= max(50.0, champ_lat["p95"] * 3.0)
        schema_ok = cand_ver.schema_hash == champion.schema_hash

        is_reused_locked = eval_split_name == "locked_test_set" and holdout_eval_count >= 2
        gate_checks = [
            {
                "key": "independent_evaluation",
                "label": (
                    "Non-independent holdout (reused)"
                    if is_reused_locked
                    else "Independent evaluation split"
                ),
                "passed": not is_reused_locked,
                "detail": (
                    f"Split: {eval_split_name} (n={len(eval_df)}, eval #{holdout_eval_count})."
                    + (
                        " Non-independent: locked_test_set already evaluated previously — "
                        "collect >= 80 verified rows for a fresh holdout before promotion."
                        if is_reused_locked
                        else ""
                    )
                ),
            },
            {
                "key": "performance_gate",
                "label": "Performance improvement criteria",
                "passed": bool(perf_passed),
                "detail": perf_detail,
            },
            {
                "key": "artifact_integrity",
                "label": "Artifact integrity (SHA-256 + skops)",
                "passed": integrity_ok,
                "detail": str(integrity_res["reason"]),
            },
            {
                "key": "schema_compatibility",
                "label": "Schema compatibility",
                "passed": schema_ok,
                "detail": (
                    "Exact schema_hash match." if schema_ok else "Schema hash mismatch detected."
                ),
            },
            {
                "key": "operational_latency",
                "label": "Prediction latency guardrail",
                "passed": latency_ok,
                "detail": (
                    f"p95 latency {champ_lat['p95']:.3f} ms → {cand_lat['p95']:.3f} ms/row."
                ),
            },
            {
                "key": "subgroup_fairness",
                "label": "Subgroup reliability review",
                "passed": fairness_ok,
                "detail": fairness_detail,
            },
        ]

        all_passed = all(c["passed"] for c in gate_checks)
        gate_decision = "candidate_eligible" if all_passed else "retain_champion"

        job.candidate_version_id = cand_ver.id
        job.verified_labels_used_count = verified_used_n
        job.evaluation_split_name = eval_split_name
        job.holdout_eval_count = holdout_eval_count
        job.comparison_json = json.dumps(
            {
                "scope_integrity_version": 2,
                "evaluation_split_name": eval_split_name,
                "sample_count": len(eval_df),
                "primary_metric": primary_metric,
                "primary_delta": primary_delta,
                "champion": {
                    "version_id": champion.id,
                    "version_number": champion.version_number,
                    "algorithm": champion.algorithm,
                    "threshold": champion.decision_threshold,
                    "metrics": champ_eval,
                    "confidence_intervals": champ_ci,
                    "latency_ms": champ_lat,
                    "fairness": champ_fair,
                },
                "candidate": {
                    "version_id": cand_ver.id,
                    "version_number": cand_ver.version_number,
                    "algorithm": cand_ver.algorithm,
                    "threshold": cand_ver.decision_threshold,
                    "metrics": cand_eval,
                    "confidence_intervals": cand_ci,
                    "latency_ms": cand_lat,
                    "fairness": cand_fair,
                },
                "calibration": cal_comp,
                "holdout_reuse_warning": (
                    eval_split_name == "locked_test_set" and holdout_eval_count >= 2
                ),
            }
        )
        job.gate_checks_json = json.dumps(gate_checks)
        job.gate_decision = gate_decision
        job.approval_status = "pending" if all_passed else "not_applicable"
        job.status = "completed"
        job.completed_at = _utc_now_iso()
        _append_stage(
            db,
            job,
            stage="completed",
            progress_pct=100,
            message=(
                "Candidate eligible — awaiting explicit approval."
                if all_passed
                else "Gate recommended retaining current champion."
            ),
        )
        return job
    except Exception as exc:
        db.rollback()
        failed = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
        if failed is not None:
            failed.status = "failed"
            failed.current_stage = "failed"
            failed.gate_decision = "failed"
            failed.error_message = f"{type(exc).__name__}: {exc}"
            failed.completed_at = _utc_now_iso()
            failed.updated_at = failed.completed_at
            db.commit()
            event_broker.publish(
                failed.model_id,
                "retraining_progress",
                {
                    "job_id": failed.id,
                    "status": "failed",
                    "stage": "failed",
                    "progress_pct": failed.progress_pct,
                    "message": failed.error_message,
                },
            )
            return failed
        raise


def start_retraining_background(job_id: str, settings: Settings | None = None) -> None:
    """Spawn a daemon worker thread with its own SQLAlchemy session."""
    cfg = settings or get_settings()

    def _worker() -> None:
        SessionLocal = get_session_factory()
        with SessionLocal() as worker_db:
            execute_retraining_job(worker_db, job_id, settings=cfg)

    t = threading.Thread(target=_worker, name=f"mg-retrain-{job_id[:8]}", daemon=True)
    t.start()


def cancel_retraining_job(db: Session, *, job_id: str, actor: str) -> RetrainingJobRecord:
    job = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
    if job is None:
        raise AppError("JOB_NOT_FOUND", f"Retraining job '{job_id}' not found.", 404)
    if job.status not in {"queued", "running"}:
        raise AppError(
            "JOB_NOT_CANCELLABLE",
            f"Job is already '{job.status}' and cannot be cancelled.",
            409,
        )
    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
        job.current_stage = "cancelled"
        job.completed_at = _utc_now_iso()
        job.error_message = "Job cancelled while queued."
    job.updated_at = _utc_now_iso()
    db.add(
        AuditLogRecord(
            actor=actor,
            action="retraining.cancelled",
            resource_type="retraining_job",
            resource_id=job.id,
            model_id=job.model_id,
            payload_json=json.dumps({"previous_status": job.status}),
            created_at=job.updated_at,
        )
    )
    db.commit()
    db.refresh(job)
    return job


def approve_and_promote_job(
    db: Session,
    *,
    job_id: str,
    note: str,
    actor: str,
    settings: Settings | None = None,
) -> tuple[RetrainingJobRecord, DeploymentEventRecord]:
    """Safely promote an eligible candidate with concurrency guard & MLflow compensation."""
    cfg = settings or get_settings()
    with _PROMOTION_LOCK:
        job = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
        if job is None:
            raise AppError("JOB_NOT_FOUND", f"Retraining job '{job_id}' not found.", 404)
        if job.status != "completed" or job.gate_decision != "candidate_eligible":
            raise AppError(
                "NOT_ELIGIBLE_FOR_PROMOTION",
                f"Job gate_decision='{job.gate_decision}' is not eligible for promotion.",
                409,
            )
        if job.approval_status != "pending":
            raise AppError(
                "ALREADY_DECIDED",
                f"Job approval_status is already '{job.approval_status}'.",
                409,
            )

        model = db.query(ModelRecord).filter(ModelRecord.id == job.model_id).first()
        prev_champion = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.id == job.champion_version_id)
            .first()
        )
        candidate = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.id == job.candidate_version_id)
            .first()
        )
        if not model or not prev_champion or not candidate:
            raise AppError("MISSING_LINEAGE", "Model or version lineage missing.", 404)

        # Centralized deployment eligibility guard (shared across promote, rollback & recovery)
        enforce_deployment_eligibility(db, candidate, "promote", approved_via_gate=True)

        # Optimistic concurrency protection!
        if model.active_version_id != job.champion_version_id:
            raise AppError(
                "CONCURRENT_PROMOTION_CONFLICT",
                "Active champion changed after this job started. "
                "Re-run evaluation before approving.",
                409,
            )

        if json.loads(job.comparison_json or "{}").get("scope_integrity_version") != 2:
            raise AppError(
                "REVALIDATION_REQUIRED",
                "Candidate predates tightened independence checks; create a new evaluation.",
                409,
            )
        registry = MLflowRegistryService(cfg)
        integrity = registry.verify_and_load_model(
            artifact_path=candidate.artifact_path,
            expected_sha256=candidate.artifact_sha256,
            trusted_types=json.loads(candidate.skops_trusted_types_json),
        )
        if not integrity["valid"]:
            raise AppError(
                "ARTIFACT_INTEGRITY_FAILED",
                f"Candidate failed integrity check: {integrity['reason']}",
                409,
            )
        if not Path(candidate.reference_stats_path).is_file():
            raise AppError(
                "MISSING_REFERENCE_BASELINE",
                "Candidate is missing its version-specific monitoring reference file.",
                409,
            )

        # Move MLflow @champion pointer first; compensate back if SQLite commit fails!
        registry.set_champion_alias(candidate.mlflow_model_name, candidate.mlflow_version)
        now = _utc_now_iso()
        try:
            for v in (
                db.query(ModelVersionRecord).filter(ModelVersionRecord.model_id == model.id).all()
            ):
                if v.id == candidate.id:
                    v.is_active_champion = True
                    v.lifecycle_status = "champion"
                elif v.is_active_champion:
                    v.is_active_champion = False
                    v.lifecycle_status = "superseded"

            model.active_version_id = candidate.id
            model.updated_at = now
            job.approval_status = "approved"
            job.approval_note = (
                note.strip() or f"Approved promotion of v{candidate.version_number}."
            )
            job.approved_by = actor
            job.approved_at = now
            job.updated_at = now

            event = DeploymentEventRecord(
                model_id=model.id,
                from_version_id=prev_champion.id,
                to_version_id=candidate.id,
                to_mlflow_version=candidate.mlflow_version,
                to_artifact_sha256=candidate.artifact_sha256,
                event_type="recovery_promote",
                actor=actor,
                reason=job.approval_note,
                metrics_snapshot_json=json.dumps(
                    {
                        "job_id": job.id,
                        "evaluation_split_name": job.evaluation_split_name,
                        "gate_decision": job.gate_decision,
                    }
                ),
                created_at=now,
            )
            db.add(event)

            # Only resolve the retraining evaluation recommendation upon approved promotion!
            # Fairness and drift recommendations require post-deployment verification evidence.
            if job.source_diagnosis_id:
                linked_recs = (
                    db.query(RecommendationRecord)
                    .filter(
                        RecommendationRecord.diagnosis_id == job.source_diagnosis_id,
                        RecommendationRecord.category == "evaluate_retraining",
                        RecommendationRecord.status != "resolved",
                    )
                    .all()
                )
                for rec in linked_recs:
                    rec.status = "resolved"
                    rec.resolution_type = "verified_resolution"
                    rec.verification_note = (
                        f"Verified via job {job.id[:8]} promoting v{candidate.version_number}."
                    )
                    rec.verification_evidence_json = json.dumps(
                        {
                            "source": "retraining_gate",
                            "job_id": job.id,
                            "promoted_version_id": candidate.id,
                            "evaluation_split_name": job.evaluation_split_name,
                            "gate_decision": job.gate_decision,
                        }
                    )
                    rec.updated_by = actor
                    rec.updated_at = now

            db.add(
                AuditLogRecord(
                    actor=actor,
                    action="retraining.promoted",
                    resource_type="retraining_job",
                    resource_id=job.id,
                    model_id=model.id,
                    payload_json=json.dumps(
                        {
                            "from_version_id": prev_champion.id,
                            "to_version_id": candidate.id,
                            "evaluation_split_name": job.evaluation_split_name,
                        }
                    ),
                    created_at=now,
                )
            )
            db.commit()
            db.refresh(job)
            db.refresh(event)
            return job, event
        except Exception:
            db.rollback()
            # Best-effort compensation: revert MLflow alias back to previous champion
            try:
                registry.set_champion_alias(
                    prev_champion.mlflow_model_name, prev_champion.mlflow_version
                )
            except Exception as comp_exc:
                logger.exception(
                    "MLflow alias compensation failed for %s -> %s: %s",
                    prev_champion.mlflow_model_name,
                    prev_champion.mlflow_version,
                    comp_exc,
                )
            raise


def reject_candidate_job(
    db: Session,
    *,
    job_id: str,
    note: str,
    actor: str,
) -> RetrainingJobRecord:
    job = db.query(RetrainingJobRecord).filter(RetrainingJobRecord.id == job_id).first()
    if job is None:
        raise AppError("JOB_NOT_FOUND", f"Retraining job '{job_id}' not found.", 404)
    if job.status != "completed":
        raise AppError("JOB_NOT_COMPLETED", "Only completed jobs can be rejected.", 409)
    if job.approval_status in {"approved", "rejected"}:
        raise AppError(
            "ALREADY_DECIDED",
            f"Job approval_status is already '{job.approval_status}'.",
            409,
        )
    now = _utc_now_iso()
    job.approval_status = "rejected"
    job.approval_note = note.strip() or "Candidate rejected by reviewer."
    job.approved_by = actor
    job.approved_at = now
    job.updated_at = now
    if job.candidate_version_id:
        cand = (
            db.query(ModelVersionRecord)
            .filter(ModelVersionRecord.id == job.candidate_version_id)
            .first()
        )
        if cand and not cand.is_active_champion:
            cand.lifecycle_status = "rejected"
    db.add(
        AuditLogRecord(
            actor=actor,
            action="retraining.rejected",
            resource_type="retraining_job",
            resource_id=job.id,
            model_id=job.model_id,
            payload_json=json.dumps({"note": job.approval_note}),
            created_at=now,
        )
    )
    db.commit()
    db.refresh(job)
    return job


def recover_interrupted_jobs_on_startup(db: Session) -> int:
    """Mark any orphaned queued/running jobs left after server restart as failed."""
    orphans = (
        db.query(RetrainingJobRecord)
        .filter(RetrainingJobRecord.status.in_(["queued", "running"]))
        .all()
    )
    now = _utc_now_iso()
    for job in orphans:
        job.status = "failed"
        job.current_stage = "interrupted"
        job.gate_decision = "failed"
        job.error_message = "Job interrupted by server restart before completion."
        job.completed_at = now
        job.updated_at = now
        log = json.loads(job.stage_log_json or "[]")
        log.append(
            {
                "stage": "interrupted",
                "progress_pct": job.progress_pct,
                "message": job.error_message,
                "at": now,
            }
        )
        job.stage_log_json = json.dumps(log)
    if orphans:
        db.commit()
    return len(orphans)
