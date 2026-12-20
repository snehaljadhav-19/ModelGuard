"""Task-aware Model Reliability & Fairlearn Fairness evaluation engine (verified labels only)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skew
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import (
    AuditLogRecord,
    FairnessGroupMetricRecord,
    GroundTruthLabelRecord,
    ModelRecord,
    ModelVersionRecord,
    PredictionLogRecord,
    ReliabilityRunRecord,
    _utc_now_iso,
)
from app.services.evidence import scope_state, window_cutoff


def wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _bootstrap_ci(
    fn: Any, n: int, *, n_boot: int = 250, seed: int = 42
) -> tuple[float | None, float | None]:
    if n < 10:
        return None, None
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = fn(idx)
        if val is not None and math.isfinite(val):
            vals.append(float(val))
    if len(vals) < 30:
        return None, None
    return round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)


def _downsample_curve(
    xs: np.ndarray, ys: np.ndarray, max_points: int = 40
) -> list[dict[str, float]]:
    if len(xs) <= max_points:
        return [
            {"x": round(float(x), 4), "y": round(float(y), 4)} for x, y in zip(xs, ys, strict=True)
        ]
    idxs = np.linspace(0, len(xs) - 1, max_points).astype(int)
    return [{"x": round(float(xs[i]), 4), "y": round(float(ys[i]), 4)} for i in idxs]


def _load_matched_labeled_pairs(
    db: Session,
    *,
    model_id: str,
    model_version_id: str,
    source_type: str,
    window_label: str,
    as_of: datetime | None = None,
) -> tuple[list[tuple[PredictionLogRecord, GroundTruthLabelRecord]], int]:
    """Return strictly matched verified non-synthetic (prediction, label) pairs & eligible count."""
    q = db.query(PredictionLogRecord).filter(
        PredictionLogRecord.model_id == model_id,
        PredictionLogRecord.model_version_id == model_version_id,
        PredictionLogRecord.status == "succeeded",
        PredictionLogRecord.source_type != "simulated_drift",
    )
    if source_type != "all":
        q = q.filter(PredictionLogRecord.source_type == source_type)
    as_of = as_of or datetime.now(UTC)
    q = q.filter(PredictionLogRecord.created_at <= as_of.isoformat())
    cutoff = window_cutoff(window_label, as_of)
    if cutoff:
        q = q.filter(PredictionLogRecord.created_at >= cutoff)

    eligible = q.order_by(PredictionLogRecord.created_at.desc()).all()
    if not eligible:
        return [], 0

    pids = [p.id for p in eligible]
    lbl_map = {
        lbl.prediction_id: lbl
        for lbl in db.query(GroundTruthLabelRecord)
        .filter(
            GroundTruthLabelRecord.prediction_id.in_(pids),
            GroundTruthLabelRecord.verified.is_(True),
        )
        .all()
    }
    pairs = [(p, lbl_map[p.id]) for p in eligible if p.id in lbl_map]
    return pairs, len(eligible)


def _compute_classification_reliability(
    model: ModelRecord,
    pairs: list[tuple[PredictionLogRecord, GroundTruthLabelRecord]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )

    n = len(pairs)
    yt_str = [str(lbl.true_label) for _, lbl in pairs]
    yp_str = [str(p.predicted_label) for p, _ in pairs]
    acc = float(accuracy_score(yt_str, yp_str))
    acc_hits = int(sum(1 for a, b in zip(yt_str, yp_str, strict=True) if a == b))
    acc_ci = wilson_ci(acc_hits, n)

    warnings: list[str] = []
    if model.task_type == "binary_classification":
        pos = str(model.positive_label)
        yb = np.array([1 if y == pos else 0 for y in yt_str], dtype=int)
        yp = np.array([1 if y == pos else 0 for y in yp_str], dtype=int)
        proba = np.array([float(p.predicted_proba or 0.0) for p, _ in pairs], dtype=float)
        unique_classes = np.unique(yb)
        single_class = len(unique_classes) < 2

        prec = float(precision_score(yb, yp, zero_division=0))
        rec = float(recall_score(yb, yp, zero_division=0))
        f1 = float(f1_score(yb, yp, zero_division=0))
        brier = float(brier_score_loss(yb, proba))
        ll = float(log_loss(yb, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1]))

        roc_auc: float | None = None
        pr_auc: float | None = None
        roc_pts: list[dict[str, float]] = []
        pr_pts: list[dict[str, float]] = []
        if single_class:
            warnings.append(
                f"Single ground-truth class ({unique_classes.tolist()}): "
                "ROC-AUC and PR-AUC are undefined."
            )
        else:
            roc_auc = round(float(roc_auc_score(yb, proba)), 4)
            pr_auc = round(float(average_precision_score(yb, proba)), 4)
            fpr_arr, tpr_arr, _ = roc_curve(yb, proba)
            prec_arr, rec_arr, _ = precision_recall_curve(yb, proba)
            roc_pts = _downsample_curve(fpr_arr, tpr_arr)
            pr_pts = _downsample_curve(rec_arr, prec_arr)

        cm = confusion_matrix(yb, yp, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        # 10-bin calibration / ECE curve
        edges = np.linspace(0.0, 1.0, 11)
        cal_bins: list[dict[str, Any]] = []
        ece = 0.0
        for i in range(10):
            lo, hi = edges[i], edges[i + 1]
            mask = (proba >= lo) & (proba <= hi if i == 9 else proba < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                mean_p = float(proba[mask].mean())
                frac_pos = float(yb[mask].mean())
                ece += (cnt / n) * abs(frac_pos - mean_p)
                cal_bins.append(
                    {
                        "bin": f"{lo:.1f}–{hi:.1f}",
                        "mean_predicted": round(mean_p, 4),
                        "observed_rate": round(frac_pos, 4),
                        "count": cnt,
                    }
                )

        metrics: dict[str, Any] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": round(brier, 4),
            "log_loss": round(ll, 4),
            "ece": round(ece, 4),
            "positive_rate_true": round(float(yb.mean()), 4),
        }
        cis: dict[str, Any] = {
            "accuracy": list(acc_ci),
            "precision": list(wilson_ci(tp, tp + fp)),
            "recall": list(wilson_ci(tp, tp + fn)),
            "f1": list(
                _bootstrap_ci(lambda idx: float(f1_score(yb[idx], yp[idx], zero_division=0)), n)
            ),
            "roc_auc": (
                list(
                    _bootstrap_ci(
                        lambda idx: (
                            float(roc_auc_score(yb[idx], proba[idx]))
                            if len(np.unique(yb[idx])) == 2
                            else None
                        ),
                        n,
                    )
                )
                if not single_class
                else [None, None]
            ),
        }
        diagnostics: dict[str, Any] = {
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc_curve": roc_pts,
            "pr_curve": pr_pts,
            "calibration_bins": cal_bins,
            "warnings": warnings,
        }
        return metrics, cis, diagnostics

    # Multiclass fallback
    prec_m = float(precision_score(yt_str, yp_str, average="macro", zero_division=0))
    rec_m = float(recall_score(yt_str, yp_str, average="macro", zero_division=0))
    f1_m = float(f1_score(yt_str, yp_str, average="macro", zero_division=0))
    return (
        {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_m, 4),
            "recall_macro": round(rec_m, 4),
            "f1_macro": round(f1_m, 4),
        },
        {"accuracy": list(acc_ci)},
        {"warnings": warnings},
    )


def _compute_regression_reliability(
    pairs: list[tuple[PredictionLogRecord, GroundTruthLabelRecord]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    yt = np.array([float(lbl.true_value) for _, lbl in pairs], dtype=float)
    yp = np.array([float(p.predicted_value) for p, _ in pairs], dtype=float)
    res = yt - yp
    n = len(yt)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if n >= 2 and float(np.std(yt)) > 0 else None
    warnings: list[str] = []
    if r2 is None:
        warnings.append("R² is undefined (fewer than 2 rows or zero target variance).")

    metrics = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if r2 is not None else None,
        "residual_mean": round(float(np.mean(res)), 4),
        "residual_std": round(float(np.std(res)), 4),
        "residual_skew": round(float(skew(res)), 4) if n >= 3 and float(np.std(res)) > 0 else 0.0,
    }
    cis = {
        "mae": list(_bootstrap_ci(lambda idx: float(mean_absolute_error(yt[idx], yp[idx])), n)),
        "rmse": list(
            _bootstrap_ci(lambda idx: float(np.sqrt(mean_squared_error(yt[idx], yp[idx]))), n)
        ),
        "r2": list(
            _bootstrap_ci(
                lambda idx: (
                    float(r2_score(yt[idx], yp[idx])) if float(np.std(yt[idx])) > 0 else None
                ),
                n,
            )
        ),
    }

    # Actual vs Predicted scatter (capped cleanly at 160 points)
    step = max(1, n // 160)
    scatter = [
        {
            "actual": round(float(yt[i]), 4),
            "predicted": round(float(yp[i]), 4),
            "residual": round(float(res[i]), 4),
        }
        for i in range(0, n, step)
    ]

    # Residual histogram
    hist_c, hist_e = np.histogram(res, bins=min(10, max(4, n // 6)))
    residual_hist = [
        {"bin": f"{hist_e[i]:.2f}–{hist_e[i + 1]:.2f}", "count": int(hist_c[i])}
        for i in range(len(hist_c))
    ]

    # Residual analysis across predicted-value quantile bins
    bin_rows: list[dict[str, Any]] = []
    if n >= 8:
        edges = np.unique(np.quantile(yp, np.linspace(0, 1, 5)))
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            mask = (yp >= lo) & (yp <= hi if i == len(edges) - 2 else yp < hi)
            if int(mask.sum()) > 0:
                bin_rows.append(
                    {
                        "range": f"{lo:.2f}–{hi:.2f}",
                        "count": int(mask.sum()),
                        "mae": round(float(np.mean(np.abs(res[mask]))), 4),
                        "residual_mean": round(float(np.mean(res[mask])), 4),
                    }
                )

    return (
        metrics,
        cis,
        {
            "actual_vs_predicted": scatter,
            "residual_histogram": residual_hist,
            "error_by_prediction_range": bin_rows,
            "warnings": warnings,
        },
    )


def _compute_fairness_audit(
    model: ModelRecord,
    pairs: list[tuple[PredictionLogRecord, GroundTruthLabelRecord]],
    min_group_size: int,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Fairlearn MetricFrame evaluation ONLY when suitable group attrs & samples exist."""
    from fairlearn.metrics import (
        MetricFrame,
        demographic_parity_difference,
        equalized_odds_difference,
        false_negative_rate,
        false_positive_rate,
        selection_rate,
        true_positive_rate,
    )
    from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error

    sensitive_cols: list[str] = json.loads(model.sensitive_columns_json)
    # Repeated replay of the same input cannot increase subgroup evidence.
    unique_pairs = {}
    for prediction, label in pairs:
        key = getattr(prediction, "input_hash", None)
        unique_pairs.setdefault(key or id(prediction), (prediction, label))
    pairs = list(unique_pairs.values())
    if not sensitive_cols:
        return (
            "not_applicable",
            {
                "reason": (
                    "No protected group attributes are defined for this model/dataset. "
                    "ModelGuard never infers sensitive attributes."
                ),
                "attributes": {},
            },
            [],
        )

    if len(pairs) < min_group_size:
        return (
            "insufficient_evidence",
            {
                "reason": (
                    f"Only {len(pairs)} labeled rows (< {min_group_size}) "
                    "available for fairness evaluation."
                ),
                "attributes": {},
            },
            [],
        )

    caveat = (
        "Statistical disparities alone do NOT prove discrimination, and absence of disparity "
        "does NOT guarantee fairness. No universal fairness pass/fail score is assigned."
    )
    group_rows: list[dict[str, Any]] = []
    attr_summaries: dict[str, Any] = {}
    any_evaluated = False
    min_outcome_count = 10

    sens_df = pd.DataFrame([json.loads(p.sensitive_attrs_json) for p, _ in pairs])

    if model.task_type == "binary_classification":
        pos = str(model.positive_label)
        yb = np.array([1 if str(lbl.true_label) == pos else 0 for _, lbl in pairs], dtype=int)
        yp = np.array([1 if str(p.predicted_label) == pos else 0 for p, _ in pairs], dtype=int)

        for attr in sensitive_cols:
            if attr not in sens_df.columns:
                attr_summaries[attr] = {
                    "status": "insufficient_evidence",
                    "reason": "Protected attribute unavailable.",
                }
                continue
            s_vals = sens_df[attr].fillna("missing").astype(str)
            if s_vals.nunique() < 2:
                attr_summaries[attr] = {
                    "status": "insufficient_evidence",
                    "reason": "Fewer than 2 subgroups observed in evaluated window.",
                }
                continue

            mf = MetricFrame(
                metrics={
                    "selection_rate": selection_rate,
                    "accuracy": accuracy_score,
                    "tpr": true_positive_rate,
                    "fpr": false_positive_rate,
                    "fnr": false_negative_rate,
                },
                y_true=yb,
                y_pred=yp,
                sensitive_features=s_vals,
            )
            by_g = mf.by_group
            reliable_groups: list[str] = []
            for g_name in by_g.index:
                mask = (s_vals == g_name).to_numpy()
                g_n = int(mask.sum())
                g_pos = int(yb[mask].sum())
                g_neg = int(g_n - g_pos)
                low_warn = (
                    g_n < min_group_size
                    or str(g_name).lower() in {"missing", "", "nan", "none"}
                    or g_pos < min_outcome_count or g_neg < min_outcome_count
                )
                if not low_warn:
                    reliable_groups.append(str(g_name))
                sel_hits = int(yp[mask].sum())
                tp_g = int(((yb[mask] == 1) & (yp[mask] == 1)).sum())
                fp_g = int(((yb[mask] == 0) & (yp[mask] == 1)).sum())
                fn_g = int(((yb[mask] == 1) & (yp[mask] == 0)).sum())

                g_metrics = {
                    "selection_rate": round(float(by_g.loc[g_name, "selection_rate"]), 4),
                    "accuracy": round(float(by_g.loc[g_name, "accuracy"]), 4),
                    "tpr": (round(float(by_g.loc[g_name, "tpr"]), 4)
                            if g_pos >= min_outcome_count else None),
                    "fpr": (round(float(by_g.loc[g_name, "fpr"]), 4)
                            if g_neg >= min_outcome_count else None),
                    "fnr": (round(float(by_g.loc[g_name, "fnr"]), 4)
                            if g_pos >= min_outcome_count else None),
                    "positive_count": g_pos,
                    "negative_count": g_neg,
                }
                g_cis = {
                    "selection_rate": list(wilson_ci(sel_hits, g_n)),
                    "tpr": (list(wilson_ci(tp_g, g_pos))
                            if g_pos >= min_outcome_count else [None, None]),
                    "fpr": (list(wilson_ci(fp_g, g_neg))
                            if g_neg >= min_outcome_count else [None, None]),
                    "fnr": (list(wilson_ci(fn_g, g_pos))
                            if g_pos >= min_outcome_count else [None, None]),
                }
                group_rows.append(
                    {
                        "sensitive_attribute": attr,
                        "group_value": str(g_name),
                        "group_size": g_n,
                        "low_sample_warning": low_warn,
                        "metrics": g_metrics,
                        "confidence_intervals": g_cis,
                    }
                )

            if len(reliable_groups) >= 2:
                rel_mask = s_vals.isin(reliable_groups).to_numpy()
                dpd = float(
                    demographic_parity_difference(
                        yb[rel_mask], yp[rel_mask], sensitive_features=s_vals.iloc[rel_mask]
                    )
                )
                eod = float(
                    equalized_odds_difference(
                        yb[rel_mask], yp[rel_mask], sensitive_features=s_vals.iloc[rel_mask]
                    )
                )
                tprs = [
                    r["metrics"]["tpr"]
                    for r in group_rows
                    if r["sensitive_attribute"] == attr
                    and r["group_value"] in reliable_groups
                    and r["metrics"]["tpr"] is not None
                ]
                eopp = (max(tprs) - min(tprs)) if len(tprs) >= 2 else None
                attr_summaries[attr] = {
                    "status": (
                        "evaluated" if len(reliable_groups) == s_vals.nunique()
                        else "partially_evaluated"
                    ),
                    "reliable_group_count": len(reliable_groups),
                    "total_group_count": int(s_vals.nunique()),
                    "demographic_parity_difference": round(dpd, 4),
                    "equal_opportunity_difference": round(eopp, 4) if eopp is not None else None,
                    "equalized_odds_difference": round(eod, 4),
                }
                any_evaluated = True
            else:
                attr_summaries[attr] = {
                    "status": "insufficient_evidence",
                    "reason": (
                        f"Fewer than 2 subgroups meet n >= {min_group_size} "
                        f"and >= {min_outcome_count} of each outcome."
                    ),
                }
    elif model.task_type == "regression":
        yt = np.array([float(lbl.true_value) for _, lbl in pairs], dtype=float)
        yp = np.array([float(p.predicted_value) for p, _ in pairs], dtype=float)
        for attr in sensitive_cols:
            if attr not in sens_df.columns:
                attr_summaries[attr] = {
                    "status": "insufficient_evidence",
                    "reason": "Protected attribute unavailable.",
                }
                continue
            s_vals = sens_df[attr].fillna("missing").astype(str)
            maes: list[float] = []
            for g_name in sorted(s_vals.unique()):
                mask = (s_vals == g_name).to_numpy()
                g_n = int(mask.sum())
                low_warn = (
                    g_n < min_group_size
                    or str(g_name).lower() in {"missing", "", "nan", "none"}
                )
                g_mae = float(mean_absolute_error(yt[mask], yp[mask]))
                g_rmse = float(np.sqrt(mean_squared_error(yt[mask], yp[mask])))
                if not low_warn:
                    maes.append(g_mae)
                group_rows.append(
                    {
                        "sensitive_attribute": attr,
                        "group_value": str(g_name),
                        "group_size": g_n,
                        "low_sample_warning": low_warn,
                        "metrics": {"mae": round(g_mae, 4), "rmse": round(g_rmse, 4)},
                        "confidence_intervals": {},
                    }
                )
            if len(maes) >= 2:
                attr_summaries[attr] = {
                    "status": (
                        "evaluated" if len(maes) == s_vals.nunique() else "partially_evaluated"
                    ),
                    "mae_gap": round(max(maes) - min(maes), 4),
                }
                any_evaluated = True
            else:
                attr_summaries[attr] = {
                    "status": "insufficient_evidence",
                    "reason": f"Fewer than 2 subgroups meet n >= {min_group_size}.",
                }
    else:
        return (
            "not_applicable",
            {
                "reason": (
                    "Fairness metrics currently support binary classification and regression."
                ),
                "attributes": {},
            },
            [],
        )

    final_status = (
        "evaluated" if any_evaluated and all(
            a["status"] == "evaluated" for a in attr_summaries.values()
        ) else "partially_evaluated" if any_evaluated else "insufficient_evidence"
    )
    return (
        final_status,
        {
            "caveat": caveat,
            "min_group_size": min_group_size,
            "min_outcome_count": min_outcome_count,
            "attributes": attr_summaries,
        },
        group_rows,
    )


def run_reliability_and_fairness(
    db: Session,
    *,
    model_id: str,
    model_version_id: str | None = None,
    source_type: str = "all",
    window_label: str = "all",
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> ReliabilityRunRecord:
    cfg = settings or get_settings()
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    target_vid = model_version_id or model.active_version_id
    if not target_vid:
        raise AppError("NO_ACTIVE_CHAMPION", "Model has no active champion version.", 409)
    version = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.id == target_vid, ModelVersionRecord.model_id == model_id)
        .first()
    )
    if version is None:
        raise AppError("VERSION_NOT_FOUND", f"Version '{target_vid}' not found.", 404)

    as_of = datetime.now(UTC)
    state = scope_state(db, model.id, version.id, source_type, window_label, as_of=as_of)
    pairs, eligible_count = _load_matched_labeled_pairs(
        db,
        model_id=model.id,
        model_version_id=version.id,
        source_type=source_type,
        window_label=window_label,
        as_of=as_of,
    )
    evaluated = len(pairs)
    coverage = round((evaluated / eligible_count) * 100.0, 2) if eligible_count else 0.0
    baseline = json.loads(version.val_metrics_json)

    if evaluated == 0:
        status = "pending_labels"
        metrics: dict[str, Any] = {}
        cis: dict[str, Any] = {}
        diagnostics: dict[str, Any] = {
            "warnings": ["No verified matched ground-truth labels found for selected scope."]
        }
        fair_status = (
            "pending_labels" if json.loads(model.sensitive_columns_json) else "not_applicable"
        )
        fair_summary: dict[str, Any] = {
            "reason": "Pending verified ground-truth labels.",
            "attributes": {},
        }
        group_rows: list[dict[str, Any]] = []
    else:
        status = "evaluated"
        if model.task_type == "regression":
            metrics, cis, diagnostics = _compute_regression_reliability(pairs)
        else:
            metrics, cis, diagnostics = _compute_classification_reliability(model, pairs)
        fair_status, fair_summary, group_rows = _compute_fairness_audit(
            model, pairs, cfg.modelguard_min_fairness_group_size
        )

    diagnostics["_scope_fingerprint"] = state["fingerprint"]
    run = ReliabilityRunRecord(
        model_id=model.id,
        model_version_id=version.id,
        version_number=version.version_number,
        source_type=source_type,
        window_label=window_label,
        task_type=model.task_type,
        status=status,
        eligible_count=eligible_count,
        evaluated_count=evaluated,
        label_coverage_pct=coverage,
        metrics_json=json.dumps(metrics),
        baseline_metrics_json=json.dumps(baseline),
        confidence_intervals_json=json.dumps(cis),
        diagnostics_json=json.dumps(diagnostics),
        fairness_status=fair_status,
        fairness_summary_json=json.dumps(fair_summary),
        actor=actor,
        created_at=_utc_now_iso(),
    )
    db.add(run)
    db.flush()

    for g in group_rows:
        db.add(
            FairnessGroupMetricRecord(
                reliability_run_id=run.id,
                sensitive_attribute=g["sensitive_attribute"],
                group_value=g["group_value"],
                group_size=g["group_size"],
                low_sample_warning=g["low_sample_warning"],
                metrics_json=json.dumps(g["metrics"]),
                confidence_intervals_json=json.dumps(g["confidence_intervals"]),
            )
        )

    db.add(
        AuditLogRecord(
            actor=actor,
            action="reliability.audit_completed",
            resource_type="reliability_run",
            resource_id=run.id,
            model_id=model.id,
            payload_json=json.dumps(
                {
                    "status": status,
                    "fairness_status": fair_status,
                    "evaluated_count": evaluated,
                    "source_type": source_type,
                }
            ),
            created_at=_utc_now_iso(),
        )
    )
    db.commit()
    db.refresh(run)
    return run


def evaluate_exploratory_threshold(
    db: Session,
    *,
    model_id: str,
    threshold: float,
    model_version_id: str | None = None,
    source_type: str = "all",
    window_label: str = "all",
) -> dict[str, Any]:
    """Exploratory threshold analysis on verified labeled monitoring rows ONLY.

    Never modifies the active production champion decision_threshold or touches locked_test.
    """
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    if model.task_type != "binary_classification":
        raise AppError(
            "THRESHOLD_NOT_APPLICABLE",
            "Decision threshold exploration applies only to binary classification models.",
            status_code=400,
        )
    target_vid = model_version_id or model.active_version_id
    pairs, _ = _load_matched_labeled_pairs(
        db,
        model_id=model.id,
        model_version_id=str(target_vid),
        source_type=source_type,
        window_label=window_label,
    )
    if not pairs:
        return {"status": "pending_labels", "threshold": threshold, "evaluated_count": 0}

    pos = str(model.positive_label)
    yb = np.array([1 if str(lbl.true_label) == pos else 0 for _, lbl in pairs], dtype=int)
    proba = np.array([float(p.predicted_proba or 0.0) for p, _ in pairs], dtype=float)
    yp = (proba >= threshold).astype(int)
    cm = confusion_matrix(yb, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "status": "exploratory_only",
        "note": "Exploratory analysis only — does NOT modify the production champion threshold.",
        "threshold": round(float(threshold), 4),
        "evaluated_count": len(pairs),
        "accuracy": round(float(accuracy_score(yb, yp)), 4),
        "precision": round(float(precision_score(yb, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yb, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yb, yp, zero_division=0)), 4),
        "positive_rate_pred": round(float(yp.mean()), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
