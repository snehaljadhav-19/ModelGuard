"""Authoritative statistical drift engine (SciPy + Effect Sizes + BH-FDR) & Evidently 0.7 report.

AUTHORITATIVE DECISION POLICY:
ModelGuard's SciPy + practical effect-size + Benjamini-Hochberg FDR engine determines the
final drift status for every feature and overall run. Evidently 0.7 runs alongside as a
visual diagnostic cross-check; any disagreement is surfaced via `reconciliation_note`.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, power_divergence, wasserstein_distance
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import resolve_safe_path
from app.db.models import (
    AuditLogRecord,
    DatasetRecord,
    DriftRunRecord,
    FeatureDriftResultRecord,
    GroundTruthLabelRecord,
    ModelRecord,
    ModelVersionRecord,
    PredictionLogRecord,
    _utc_now_iso,
)
from app.services.datasets import load_split_dataframe
from app.services.evidence import scope_state
from app.services.monitoring import _get_verified_pipeline

EPS = 1e-6

DEFAULT_THRESHOLDS: dict[str, float | int] = {
    "alpha_fdr": 0.05,
    "psi_threshold": 0.20,
    "psi_mild_threshold": 0.10,
    "wasserstein_norm_threshold": 0.15,
    "js_threshold": 0.10,
    "missing_rate_delta_threshold": 0.05,
    "unseen_category_rate_threshold": 0.02,
    "share_drifted_features_threshold": 0.20,
    "min_sample_size": 30,
    "low_sample_warning_size": 100,
}

WINDOW_DELTAS: dict[str, timedelta | None] = {
    "all": None,
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
}


def bh_fdr_adjust(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg step-up FDR adjustment preserving None entries."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and not math.isnan(p)]
    result: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return result

    indexed.sort(key=lambda item: item[1])
    running_min = 1.0
    adjusted = [0.0] * m
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        val = min(1.0, (indexed[rank_idx][1] * m) / rank)
        running_min = min(running_min, val)
        adjusted[rank_idx] = running_min

    for (orig_idx, _), q_val in zip(indexed, adjusted, strict=True):
        result[orig_idx] = round(float(q_val), 8)
    return result


def compute_psi_from_edges(ref_vals: np.ndarray, cur_vals: np.ndarray, edges: np.ndarray) -> float:
    """Compute PSI using fixed reference-defined bin edges and Laplace smoothing."""
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)
    ref_p = (ref_counts + EPS) / (ref_counts.sum() + EPS * len(ref_counts))
    cur_p = (cur_counts + EPS) / (cur_counts.sum() + EPS * len(cur_counts))
    psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    return round(max(0.0, psi), 6)


def _reference_bin_edges(ref_vals: np.ndarray, n_bins: int = 10) -> np.ndarray:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))
    if len(edges) < 3:
        lo, hi = float(np.min(ref_vals)), float(np.max(ref_vals))
        if hi <= lo:
            return np.array([lo - 0.5, lo + 0.5])
        edges = np.linspace(lo, hi, 6)
    # Expand outer edges slightly so extreme current observations fall inside bins
    edges[0] = min(edges[0], float(np.min(ref_vals))) - 1e9
    edges[-1] = max(edges[-1], float(np.max(ref_vals))) + 1e9
    return edges


def _distribution_bins_numeric(
    ref_vals: np.ndarray, cur_vals: np.ndarray, n_bins: int = 10
) -> list[dict[str, Any]]:
    raw_edges = np.unique(np.quantile(ref_vals, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(raw_edges) < 3:
        lo = float(min(np.min(ref_vals), np.min(cur_vals)))
        hi = float(max(np.max(ref_vals), np.max(cur_vals)))
        if hi <= lo:
            return [{"bin": f"{lo:.2f}", "reference_pct": 100.0, "current_pct": 100.0}]
        raw_edges = np.linspace(lo, hi, 6)
    plot_edges = raw_edges.copy()
    plot_edges[0] = min(plot_edges[0], float(np.min(cur_vals)))
    plot_edges[-1] = max(plot_edges[-1], float(np.max(cur_vals)))
    ref_c, _ = np.histogram(ref_vals, bins=plot_edges)
    cur_c, _ = np.histogram(cur_vals, bins=plot_edges)
    ref_tot = max(1, int(ref_c.sum()))
    cur_tot = max(1, int(cur_c.sum()))
    return [
        {
            "bin": f"{plot_edges[i]:.2f}–{plot_edges[i + 1]:.2f}",
            "reference_pct": round((int(ref_c[i]) / ref_tot) * 100.0, 2),
            "current_pct": round((int(cur_c[i]) / cur_tot) * 100.0, 2),
        }
        for i in range(len(ref_c))
    ]


def _evaluate_numeric_feature(
    name: str,
    ref_series: pd.Series,
    cur_series: pd.Series,
    thresholds: dict[str, float | int],
) -> dict[str, Any]:
    miss_ref = float(ref_series.isna().mean())
    miss_cur = float(cur_series.isna().mean())
    miss_delta = miss_cur - miss_ref
    ref_vals = pd.to_numeric(ref_series, errors="coerce").dropna().to_numpy(dtype=float)
    cur_vals = pd.to_numeric(cur_series, errors="coerce").dropna().to_numpy(dtype=float)
    min_n = int(thresholds["min_sample_size"])

    base: dict[str, Any] = {
        "feature_name": name,
        "feature_type": "numeric",
        "missing_rate_ref": round(miss_ref, 4),
        "missing_rate_cur": round(miss_cur, 4),
        "missing_rate_delta": round(miss_delta, 4),
        "unseen_category_rate": 0.0,
        "js_distance": None,
    }

    if len(cur_series) < min_n or len(ref_vals) < min_n:
        return {
            **base,
            "status": "insufficient_evidence",
            "severity": "none",
            "test_name": "ks_2samp",
            "test_statistic": None,
            "p_value": None,
            "psi": None,
            "wasserstein_norm": None,
            "practical_trigger": False,
            "statistical_trigger": False,
            "explanation": f"Sample size below minimum threshold (n={len(cur_series)} < {min_n}).",
            "distribution": {"bins": []},
        }

    # Check missingness-only severe case if all current values became null
    if len(cur_vals) < min_n:
        miss_trigger = abs(miss_delta) >= float(thresholds["missing_rate_delta_threshold"])
        return {
            **base,
            "status": "drift_detected" if miss_trigger else "insufficient_evidence",
            "severity": "severe" if miss_trigger else "none",
            "test_name": "missingness_check",
            "test_statistic": round(abs(miss_delta), 6),
            "p_value": None,
            "psi": None,
            "wasserstein_norm": None,
            "practical_trigger": miss_trigger,
            "statistical_trigger": False,
            "explanation": (
                f"Missingness surged from {miss_ref:.1%} to {miss_cur:.1%}, leaving too few "
                "non-null values for KS testing."
            ),
            "distribution": {"bins": []},
        }

    ref_std = float(np.std(ref_vals))
    cur_std = float(np.std(cur_vals))
    if ref_std == 0.0 and cur_std == 0.0 and float(ref_vals[0]) == float(cur_vals[0]):
        if abs(miss_delta) >= float(thresholds["missing_rate_delta_threshold"]):
            return {
                **base,
                "status": "drift_detected",
                "severity": "moderate",
                "test_name": "missingness_check",
                "test_statistic": round(abs(miss_delta), 6),
                "p_value": None,
                "psi": 0.0,
                "wasserstein_norm": 0.0,
                "practical_trigger": True,
                "statistical_trigger": False,
                "explanation": (
                    f"Non-null values are constant, but missingness shifted by {miss_delta:+.1%}."
                ),
                "distribution": {"bins": _distribution_bins_numeric(ref_vals, cur_vals)},
            }
        return {
            **base,
            "status": "not_applicable",
            "severity": "none",
            "test_name": "constant_check",
            "test_statistic": 0.0,
            "p_value": None,
            "psi": 0.0,
            "wasserstein_norm": 0.0,
            "practical_trigger": False,
            "statistical_trigger": False,
            "explanation": "Constant zero-variance feature in both reference and current data.",
            "distribution": {"bins": _distribution_bins_numeric(ref_vals, cur_vals)},
        }

    if ref_std == 0.0 and (cur_std > 0.0 or float(ref_vals[0]) != float(cur_vals[0])):
        ks = ks_2samp(ref_vals, cur_vals)
        return {
            **base,
            "status": "drift_detected",
            "severity": "severe",
            "test_name": "constant_ref_violation",
            "test_statistic": round(float(ks.statistic), 6),
            "p_value": float(ks.pvalue),
            "psi": None,
            "wasserstein_norm": None,
            "practical_trigger": True,
            "statistical_trigger": True,
            "explanation": (
                f"Reference feature was constant ({ref_vals[0]:.4g}), "
                f"but current data introduced new values (std={cur_std:.4g})."
            ),
            "distribution": {"bins": _distribution_bins_numeric(ref_vals, cur_vals)},
        }

    ks = ks_2samp(ref_vals, cur_vals)
    edges = _reference_bin_edges(ref_vals)
    psi = compute_psi_from_edges(ref_vals, cur_vals, edges)
    q75, q25 = np.percentile(ref_vals, [75, 25])
    iqr_scale = float(q75 - q25) / 1.349
    scale = max(iqr_scale, ref_std, EPS)
    w_norm = round(float(wasserstein_distance(ref_vals, cur_vals)) / scale, 6)

    practical = (
        psi >= float(thresholds["psi_threshold"])
        or w_norm >= float(thresholds["wasserstein_norm_threshold"])
        or abs(miss_delta) >= float(thresholds["missing_rate_delta_threshold"])
    )

    return {
        **base,
        "status": "pending_fdr",
        "severity": "none",
        "test_name": "ks_2samp",
        "test_statistic": round(float(ks.statistic), 6),
        "p_value": float(ks.pvalue),
        "psi": psi,
        "wasserstein_norm": w_norm,
        "practical_trigger": practical,
        "statistical_trigger": False,
        "explanation": "",
        "distribution": {"bins": _distribution_bins_numeric(ref_vals, cur_vals)},
    }


def _evaluate_categorical_feature(
    name: str,
    ref_series: pd.Series,
    cur_series: pd.Series,
    thresholds: dict[str, float | int],
) -> dict[str, Any]:
    miss_ref = float(ref_series.isna().mean())
    miss_cur = float(cur_series.isna().mean())
    miss_delta = miss_cur - miss_ref
    min_n = int(thresholds["min_sample_size"])

    ref_str = ref_series.dropna().astype(str)
    cur_str = cur_series.dropna().astype(str)
    ref_cats = set(ref_str.unique())
    unseen_rate = float((~cur_str.isin(ref_cats)).mean()) if len(cur_str) > 0 and ref_cats else 0.0

    base: dict[str, Any] = {
        "feature_name": name,
        "feature_type": "categorical",
        "missing_rate_ref": round(miss_ref, 4),
        "missing_rate_cur": round(miss_cur, 4),
        "missing_rate_delta": round(miss_delta, 4),
        "unseen_category_rate": round(unseen_rate, 4),
        "wasserstein_norm": None,
    }

    if len(cur_series) < min_n or len(ref_str) < min_n:
        return {
            **base,
            "status": "insufficient_evidence",
            "severity": "none",
            "test_name": "chi2_or_g_test",
            "test_statistic": None,
            "p_value": None,
            "psi": None,
            "js_distance": None,
            "practical_trigger": False,
            "statistical_trigger": False,
            "explanation": f"Sample size below minimum threshold (n={len(cur_series)} < {min_n}).",
            "distribution": {"bins": []},
        }

    all_cats = sorted(ref_cats | set(cur_str.unique()))
    if len(all_cats) <= 1:
        return {
            **base,
            "status": "not_applicable",
            "severity": "none",
            "test_name": "constant_check",
            "test_statistic": 0.0,
            "p_value": None,
            "psi": 0.0,
            "js_distance": 0.0,
            "practical_trigger": False,
            "statistical_trigger": False,
            "explanation": "Single constant category in both reference and current data.",
            "distribution": {"bins": []},
        }

    ref_vc = ref_str.value_counts()
    cur_vc = cur_str.value_counts()
    ref_counts = np.array([int(ref_vc.get(c, 0)) for c in all_cats], dtype=float)
    cur_counts = np.array([int(cur_vc.get(c, 0)) for c in all_cats], dtype=float)

    ref_p = (ref_counts + EPS) / (ref_counts.sum() + EPS * len(all_cats))
    cur_p = (cur_counts + EPS) / (cur_counts.sum() + EPS * len(all_cats))
    psi = round(max(0.0, float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))), 6)
    js_dist = round(float(jensenshannon(ref_p, cur_p)), 6)

    table = np.vstack([ref_counts, cur_counts])
    # Check expected counts to choose Chi-square vs G-test (log-likelihood)
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    total = max(1.0, float(table.sum()))
    expected = (row_sums @ col_sums) / total
    sparse = bool((expected < 5.0).any())

    if sparse:
        # Exact Fisher test for 2x2 or Monte Carlo G-test for multi-category sparse tables
        rng = np.random.default_rng(42)
        if len(all_cats) == 2:
            from scipy.stats import fisher_exact

            test_name = "fisher_exact_sparse"
            try:
                res_fe = fisher_exact(table.astype(int))
                stat_val = round(float(res_fe.statistic), 6)
                p_val = float(res_fe.pvalue)
            except Exception:
                stat_val, p_val = None, None
        else:
            test_name = "g_test_mc_sparse"
            try:
                n_ref = int(ref_counts.sum())
                n_cur = int(cur_counts.sum())
                pooled_p = (ref_counts + cur_counts) / max(1.0, float(n_ref + n_cur))
                obs_g, _ = power_divergence(
                    cur_counts + EPS,
                    f_exp=(ref_p * (n_cur + EPS * len(all_cats))),
                    lambda_="log-likelihood",
                )
                mc_draws = rng.multinomial(n_cur, pooled_p, size=499)
                exp_cur = np.maximum(EPS, ref_p * n_cur)
                mc_g = 2.0 * np.sum(
                    np.where(
                        mc_draws > 0,
                        mc_draws * np.log(np.maximum(mc_draws, EPS) / exp_cur),
                        0.0,
                    ),
                    axis=1,
                )
                stat_val = round(float(obs_g), 6)
                p_val = float((1 + np.sum(mc_g >= obs_g)) / 500.0)
            except Exception:
                stat_val, p_val = None, None
    else:
        test_name = "chi2_contingency"
        chi2, p_val_raw, _, _ = chi2_contingency(table)
        stat_val = round(float(chi2), 6)
        p_val = float(p_val_raw)

    # Top 8 categories by reference share + unseen bucket for clean charts
    top_cats = list(ref_vc.head(8).index)
    bins = [
        {
            "bin": str(c),
            "reference_pct": round((int(ref_vc.get(c, 0)) / max(1, len(ref_str))) * 100.0, 2),
            "current_pct": round((int(cur_vc.get(c, 0)) / max(1, len(cur_str))) * 100.0, 2),
        }
        for c in top_cats
    ]
    if unseen_rate > 0:
        bins.append(
            {
                "bin": "__UNSEEN__",
                "reference_pct": 0.0,
                "current_pct": round(unseen_rate * 100.0, 2),
            }
        )

    practical = (
        js_dist >= float(thresholds["js_threshold"])
        or psi >= float(thresholds["psi_threshold"])
        or unseen_rate >= float(thresholds["unseen_category_rate_threshold"])
        or abs(miss_delta) >= float(thresholds["missing_rate_delta_threshold"])
    )

    return {
        **base,
        "status": "pending_fdr",
        "severity": "none",
        "test_name": test_name,
        "test_statistic": stat_val,
        "p_value": p_val,
        "psi": psi,
        "js_distance": js_dist,
        "practical_trigger": practical,
        "statistical_trigger": False,
        "explanation": "",
        "distribution": {"bins": bins},
    }


def _finalize_feature_decisions(
    features: list[dict[str, Any]], thresholds: dict[str, float | int]
) -> None:
    pending_idxs = [i for i, f in enumerate(features) if f["status"] == "pending_fdr"]
    p_vals = [features[i]["p_value"] for i in pending_idxs]
    q_vals = bh_fdr_adjust(p_vals)
    alpha = float(thresholds["alpha_fdr"])
    psi_thr = float(thresholds["psi_threshold"])
    psi_mild = float(thresholds["psi_mild_threshold"])
    miss_thr = float(thresholds["missing_rate_delta_threshold"])
    unseen_thr = float(thresholds["unseen_category_rate_threshold"])

    for idx, q_val in zip(pending_idxs, q_vals, strict=True):
        f = features[idx]
        f["fdr_q_value"] = q_val
        stat_trig = q_val is not None and q_val < alpha
        f["statistical_trigger"] = stat_trig
        miss_spike = abs(float(f["missing_rate_delta"])) >= miss_thr
        unseen_spike = float(f["unseen_category_rate"]) >= unseen_thr

        # Require BOTH statistical AND practical trigger, EXCEPT explicit severe data-quality spikes
        if (stat_trig and f["practical_trigger"]) or (
            f["missing_rate_delta"] >= miss_thr * 2 or unseen_spike
        ):
            f["status"] = "drift_detected"
            psi_val = float(f["psi"] or 0.0)
            w_val = float(f["wasserstein_norm"] or 0.0)
            if (
                psi_val >= psi_thr * 1.5
                or w_val >= 0.50
                or unseen_spike
                and f["unseen_category_rate"] >= 0.05
            ):
                f["severity"] = "severe"
            elif psi_val >= psi_thr or w_val >= 0.25 or miss_spike:
                f["severity"] = "moderate"
            else:
                f["severity"] = "mild"

            reasons: list[str] = []
            if stat_trig and q_val is not None:
                reasons.append(f"FDR q={q_val:.3g} < {alpha}")
            if f["psi"] is not None and float(f["psi"]) >= psi_mild:
                reasons.append(f"PSI={f['psi']:.3f}")
            if f["wasserstein_norm"] is not None and float(f["wasserstein_norm"]) >= float(
                thresholds["wasserstein_norm_threshold"]
            ):
                reasons.append(f"norm W={f['wasserstein_norm']:.3f}")
            if f["js_distance"] is not None and float(f["js_distance"]) >= float(
                thresholds["js_threshold"]
            ):
                reasons.append(f"JS={f['js_distance']:.3f}")
            if miss_spike:
                reasons.append(f"missingness {f['missing_rate_delta']:+.1%}")
            if unseen_spike:
                reasons.append(f"unseen categories {f['unseen_category_rate']:.1%}")
            f["explanation"] = "Drift detected (" + ", ".join(reasons) + ")."
        else:
            f["status"] = "no_significant_drift"
            f["severity"] = "none"
            if stat_trig and not f["practical_trigger"]:
                f["explanation"] = (
                    f"Statistically significant (FDR q={q_val:.3g}), but effect size is below "
                    "practical threshold — not flagged as important drift."
                )
            elif f["practical_trigger"] and not stat_trig:
                f["explanation"] = (
                    "Observed distance exceeds practical threshold, but did not pass "
                    f"BH-FDR significance (q={q_val:.3g} >= {alpha})."
                )
            else:
                f["explanation"] = "Distribution remains consistent with frozen reference baseline."


def _get_or_compute_val_predictions(
    model: ModelRecord,
    version: ModelVersionRecord,
    dataset: DatasetRecord,
    settings: Settings,
) -> dict[str, Any]:
    """Compute & freeze val_set predictions for prediction-drift reference (never locked_test!)."""
    artifacts_root = Path(settings.modelguard_artifacts_dir)
    if not artifacts_root.is_absolute():
        artifacts_root = BACKEND_DIR / artifacts_root
    cache_path = resolve_safe_path(
        artifacts_root,
        "baselines",
        version.mlflow_model_name,
        f"v{version.version_number}_val_predictions.json",
    )
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    val_df = load_split_dataframe(dataset, "val")
    feature_schema = json.loads(model.feature_schema_json)
    x_val = val_df[feature_schema["feature_columns"]]
    pipeline = _get_verified_pipeline(version, settings)

    if model.task_type == "regression":
        preds = pipeline.predict(x_val).astype(float).tolist()
        payload: dict[str, Any] = {
            "kind": "regression",
            "values": [round(float(v), 6) for v in preds],
        }
    elif model.task_type == "binary_classification":
        proba_mat = pipeline.predict_proba(x_val)
        classes = [str(c) for c in pipeline.classes_]
        pos_str = str(model.positive_label)
        pos_idx = classes.index(pos_str) if pos_str in classes else len(classes) - 1
        probs = proba_mat[:, pos_idx].astype(float).tolist()
        payload = {"kind": "binary_proba", "values": [round(float(v), 6) for v in probs]}
    else:
        labels = [str(c) for c in pipeline.predict(x_val).tolist()]
        payload = {"kind": "multiclass_label", "values": labels}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _evaluate_prediction_drift(
    model: ModelRecord,
    ref_preds: dict[str, Any],
    cur_logs: list[PredictionLogRecord],
    thresholds: dict[str, float | int],
) -> dict[str, Any]:
    min_n = int(thresholds["min_sample_size"])
    if model.task_type == "regression":
        ref_arr = np.array(ref_preds["values"], dtype=float)
        cur_arr = np.array(
            [float(p.predicted_value) for p in cur_logs if p.predicted_value is not None]
        )
        if len(cur_arr) < min_n:
            return {
                "status": "insufficient_evidence",
                "sample_size": len(cur_arr),
                "metric": "value",
            }
        res = _evaluate_numeric_feature(
            "predicted_value", pd.Series(ref_arr), pd.Series(cur_arr), thresholds
        )
        _finalize_feature_decisions([res], thresholds)
        return {
            "status": res["status"],
            "severity": res["severity"],
            "target": "predicted_value",
            "test_name": res["test_name"],
            "p_value": res["p_value"],
            "psi": res["psi"],
            "wasserstein_norm": res["wasserstein_norm"],
            "sample_size": len(cur_arr),
            "explanation": res["explanation"],
            "bins": res["distribution"]["bins"],
        }

    if model.task_type == "binary_classification":
        ref_arr = np.array(ref_preds["values"], dtype=float)
        cur_arr = np.array(
            [float(p.predicted_proba) for p in cur_logs if p.predicted_proba is not None]
        )
        if len(cur_arr) < min_n:
            return {
                "status": "insufficient_evidence",
                "sample_size": len(cur_arr),
                "metric": "proba",
            }
        res = _evaluate_numeric_feature(
            "predicted_proba", pd.Series(ref_arr), pd.Series(cur_arr), thresholds
        )
        _finalize_feature_decisions([res], thresholds)
        return {
            "status": res["status"],
            "severity": res["severity"],
            "target": "predicted_proba",
            "test_name": res["test_name"],
            "p_value": res["p_value"],
            "psi": res["psi"],
            "wasserstein_norm": res["wasserstein_norm"],
            "sample_size": len(cur_arr),
            "explanation": res["explanation"],
            "bins": res["distribution"]["bins"],
        }

    # Multiclass label distribution drift
    ref_s = pd.Series(ref_preds["values"])
    cur_s = pd.Series([str(p.predicted_label) for p in cur_logs if p.predicted_label is not None])
    res_mc = _evaluate_categorical_feature("predicted_label", ref_s, cur_s, thresholds)
    _finalize_feature_decisions([res_mc], thresholds)
    return {
        "status": res_mc["status"],
        "severity": res_mc["severity"],
        "target": "predicted_label",
        "test_name": res_mc["test_name"],
        "p_value": res_mc["p_value"],
        "psi": res_mc["psi"],
        "js_distance": res_mc["js_distance"],
        "sample_size": len(cur_s),
        "explanation": res_mc["explanation"],
        "bins": res_mc["distribution"]["bins"],
    }


def _evaluate_performance_and_concept_drift(
    db: Session,
    model: ModelRecord,
    version: ModelVersionRecord,
    cur_logs: list[PredictionLogRecord],
    data_drift_status: str,
    prediction_drift_status: str,
    thresholds: dict[str, float | int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    eligible = [p for p in cur_logs if p.source_type != "simulated_drift"]
    pids = [p.id for p in eligible]
    lbl_map: dict[str, GroundTruthLabelRecord] = {}
    if pids:
        for lbl in (
            db.query(GroundTruthLabelRecord)
            .filter(
                GroundTruthLabelRecord.prediction_id.in_(pids),
                GroundTruthLabelRecord.verified.is_(True),
            )
            .all()
        ):
            lbl_map[lbl.prediction_id] = lbl

    pairs = [(p, lbl_map[p.id]) for p in eligible if p.id in lbl_map]
    val_baseline = json.loads(version.val_metrics_json)
    min_n = int(thresholds["min_sample_size"])

    if len(pairs) == 0:
        return (
            {
                "status": "pending_labels",
                "evaluated_count": 0,
                "baseline_source": "val_set",
                "primary_metric": "rmse" if model.task_type == "regression" else "f1",
                "baseline_value": None,
                "current_value": None,
                "delta": None,
                "degraded": False,
            },
            {
                "status": "pending_labels",
                "summary": (
                    "Verified ground-truth labels are required before assessing possible "
                    "concept drift. Data drift alone does not prove concept drift."
                ),
                "caveats": [],
            },
        )

    if len(pairs) < min_n:
        return (
            {
                "status": "insufficient_evidence",
                "evaluated_count": len(pairs),
                "baseline_source": "val_set",
                "primary_metric": "rmse" if model.task_type == "regression" else "f1",
                "baseline_value": None,
                "current_value": None,
                "delta": None,
                "degraded": False,
            },
            {
                "status": "insufficient_evidence",
                "summary": (f"Only {len(pairs)} labeled rows (< {min_n}) for concept-drift check."),
                "caveats": [],
            },
        )

    if model.task_type == "regression":
        from sklearn.metrics import mean_squared_error

        rng = np.random.default_rng(42)
        yt = np.array([float(lbl.true_value) for _, lbl in pairs], dtype=float)
        yp = np.array([float(p.predicted_value) for p, _ in pairs], dtype=float)
        cur_rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        boot_vals = [
            float(
                np.sqrt(
                    mean_squared_error(yt[idx := rng.integers(0, len(yt), size=len(yt))], yp[idx])
                )
            )
            for _ in range(200)
        ]
        ci_low, ci_high = float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))
        base_rmse = float(val_baseline.get("rmse", cur_rmse))
        delta = cur_rmse - base_rmse
        degraded = ci_low > base_rmse and delta > max(0.05, 0.15 * base_rmse)
        perf_delta = {
            "status": "evaluated",
            "evaluated_count": len(pairs),
            "baseline_source": "val_set",
            "primary_metric": "rmse",
            "baseline_value": round(base_rmse, 4),
            "current_value": round(cur_rmse, 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "delta": round(delta, 4),
            "degraded": degraded,
        }
    else:
        from sklearn.metrics import accuracy_score, f1_score

        rng = np.random.default_rng(42)
        yt_s = [str(lbl.true_label) for _, lbl in pairs]
        yp_s = [str(p.predicted_label) for p, _ in pairs]
        if model.task_type == "binary_classification":
            pos = str(model.positive_label)
            yt_b = np.array([1 if y == pos else 0 for y in yt_s])
            yp_b = np.array([1 if y == pos else 0 for y in yp_s])
            cur_f1 = float(f1_score(yt_b, yp_b, zero_division=0))
            boot_vals = [
                float(
                    f1_score(
                        yt_b[idx := rng.integers(0, len(yt_b), size=len(yt_b))],
                        yp_b[idx],
                        zero_division=0,
                    )
                )
                for _ in range(200)
            ]
            base_f1 = float(val_baseline.get("f1", cur_f1))
            primary_name = "f1"
        else:
            yt_arr = np.array(yt_s)
            yp_arr = np.array(yp_s)
            cur_f1 = float(f1_score(yt_arr, yp_arr, average="macro", zero_division=0))
            boot_vals = [
                float(
                    f1_score(
                        yt_arr[idx := rng.integers(0, len(yt_arr), size=len(yt_arr))],
                        yp_arr[idx],
                        average="macro",
                        zero_division=0,
                    )
                )
                for _ in range(200)
            ]
            base_f1 = float(val_baseline.get("f1_macro", cur_f1))
            primary_name = "f1_macro"
        ci_low, ci_high = float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))
        delta = cur_f1 - base_f1
        degraded = ci_high < base_f1 and delta < -0.05
        perf_delta = {
            "status": "evaluated",
            "evaluated_count": len(pairs),
            "baseline_source": "val_set",
            "primary_metric": primary_name,
            "baseline_value": round(base_f1, 4),
            "current_value": round(cur_f1, 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "current_accuracy": round(float(accuracy_score(yt_s, yp_s)), 4),
            "delta": round(delta, 4),
            "degraded": degraded,
        }

    caveats = [
        "Label noise or delayed reporting bias",
        "Upstream feature pipeline or encoding changes",
        "Under-represented regions or population mix shifts",
    ]
    if perf_delta["degraded"]:
        concept = {
            "status": "suspected_evidence",
            "summary": (
                f"Possible evidence of concept drift: verified {perf_delta['primary_metric']} "
                f"shifted {perf_delta['delta']:+.4f} vs val baseline (n={len(pairs)}). "
                "Requires investigation — not conclusive proof of P(y|X) change."
            ),
            "caveats": caveats,
        }
    else:
        note = (
            "Input data drift detected without verified performance drop — monitor closely."
            if data_drift_status == "drift_detected" or prediction_drift_status == "drift_detected"
            else "No performance deterioration observed in verified labeled window."
        )
        concept = {"status": "no_evidence", "summary": note, "caveats": []}
    return perf_delta, concept


def _run_evidently_report(
    run_id: str,
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    settings: Settings,
) -> tuple[dict[str, Any], str | None]:
    """Generate Evidently 0.7 DataDriftPreset report & cross-check summary."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    artifacts_root = Path(settings.modelguard_artifacts_dir)
    if not artifacts_root.is_absolute():
        artifacts_root = BACKEND_DIR / artifacts_root
    report_dir = resolve_safe_path(artifacts_root, "drift", run_id)
    report_dir.mkdir(parents=True, exist_ok=True)
    html_path = resolve_safe_path(report_dir, "evidently_report.html")

    # Exclude zero-variance constant columns from Evidently to prevent divide-by-zero
    # RuntimeWarnings inside Evidently's internal drift/correlation stats.
    ev_num = [
        c
        for c in numeric_cols
        if pd.to_numeric(ref_df[c], errors="coerce").nunique(dropna=True) > 1
        or pd.to_numeric(cur_df[c], errors="coerce").nunique(dropna=True) > 1
    ]
    ev_cat = [
        c
        for c in categorical_cols
        if ref_df[c].dropna().nunique() > 1 or cur_df[c].dropna().nunique() > 1
    ]
    excluded_const = sorted(
        (set(numeric_cols) - set(ev_num)) | (set(categorical_cols) - set(ev_cat))
    )

    ref_sub = ref_df[ev_num + ev_cat].copy()
    if len(ref_sub) > 1500:
        ref_sub = ref_sub.sample(n=1500, random_state=42)
    cur_sub = cur_df[ev_num + ev_cat].copy()
    if len(cur_sub) > 1500:
        cur_sub = cur_sub.sample(n=1500, random_state=42)

    data_def = DataDefinition(
        numerical_columns=ev_num,
        categorical_columns=ev_cat,
    )
    ref_ds = Dataset.from_pandas(ref_sub, data_definition=data_def)
    cur_ds = Dataset.from_pandas(cur_sub, data_definition=data_def)

    eval_result = Report(metrics=[DataDriftPreset()]).run(
        current_data=cur_ds, reference_data=ref_ds
    )
    eval_result.save_html(str(html_path))
    raw_dict = eval_result.dict()

    drifted_count: int | None = None
    drifted_share: float | None = None
    feature_flags: dict[str, dict[str, Any]] = {}
    for metric in raw_dict.get("metrics", []):
        m_name = str(metric.get("metric_name", "") or metric.get("metric_id", ""))
        val = metric.get("value")
        cfg_map = metric.get("config") or {}
        if "DriftedColumnsCount" in m_name and isinstance(val, dict):
            drifted_count = int(val.get("count", 0))
            drifted_share = round(float(val.get("share", 0.0)), 4)
        elif "ValueDrift" in m_name and isinstance(cfg_map, dict) and cfg_map.get("column"):
            col_name = str(cfg_map["column"])
            thr = float(cfg_map.get("threshold", 0.1))
            if isinstance(val, (int, float)):
                method = str(cfg_map.get("method", "")).lower()
                is_p_val = any(k in method for k in ("ks", "chi", "z", "t_test", "mann", "fisher"))
                drifted_col = (float(val) < thr) if is_p_val else (float(val) >= thr)
                feature_flags[col_name] = {
                    "drifted": drifted_col,
                    "method": method or "default",
                    "score": round(float(val), 6),
                    "threshold": thr,
                }

    summary = {
        "engine": "evidently",
        "preset": "DataDriftPreset",
        "drifted_columns_count": drifted_count,
        "drifted_columns_share": drifted_share,
        "dataset_drift_detected": (drifted_share >= 0.5 if drifted_share is not None else None),
        "excluded_constant_columns": excluded_const,
        "feature_flags": feature_flags,
        "reference_rows_used": len(ref_sub),
        "current_rows_used": len(cur_sub),
    }
    return summary, str(html_path)


def run_drift_check(
    db: Session,
    *,
    model_id: str,
    model_version_id: str | None = None,
    source_type: str = "all",
    window_label: str = "all",
    threshold_overrides: dict[str, float | int] | None = None,
    generate_evidently: bool = True,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> DriftRunRecord:
    """Execute full drift check (authoritative SciPy+BH-FDR + Evidently cross-check)."""
    cfg = settings or get_settings()
    if window_label not in WINDOW_DELTAS:
        raise AppError("INVALID_WINDOW", f"Unsupported window: {window_label}", 400)
    if source_type not in {"all", "production", "benchmark_replay", "simulated_drift"}:
        raise AppError("INVALID_SOURCE_TYPE", f"Unsupported source_type: {source_type}", 400)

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
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()
    if dataset is None:
        raise AppError("DATASET_NOT_FOUND", "Bound dataset not found.", 404)

    thresholds: dict[str, float | int] = {
        **DEFAULT_THRESHOLDS,
        "min_sample_size": cfg.modelguard_min_drift_sample_size,
        **(threshold_overrides or {}),
    }

    as_of = datetime.now(UTC)
    state = scope_state(db, model.id, version.id, source_type, window_label, as_of=as_of)
    q = db.query(PredictionLogRecord).filter(
        PredictionLogRecord.created_at <= as_of.isoformat(),
        PredictionLogRecord.model_id == model.id,
        PredictionLogRecord.model_version_id == version.id,
        PredictionLogRecord.status == "succeeded",
    )
    if source_type != "all":
        q = q.filter(PredictionLogRecord.source_type == source_type)
    delta = WINDOW_DELTAS[window_label]
    if delta is not None:
        cutoff = (as_of - delta).isoformat()
        q = q.filter(PredictionLogRecord.created_at >= cutoff)

    raw_logs = q.order_by(PredictionLogRecord.created_at.desc()).all()
    if not raw_logs:
        raise AppError(
            "NO_MONITORING_DATA",
            "No succeeded predictions match the selected version, source, and window.",
            status_code=400,
        )

    # Deduplicate repeated replayed records by input_hash to prevent artificial p-value inflation!
    seen_hashes: set[str] = set()
    unique_logs: list[PredictionLogRecord] = []
    for log in raw_logs:
        if log.input_hash not in seen_hashes:
            seen_hashes.add(log.input_hash)
            unique_logs.append(log)
    dedup_removed = len(raw_logs) - len(unique_logs)

    feature_schema = json.loads(model.feature_schema_json)
    num_cols: list[str] = feature_schema["numeric_features"]
    cat_cols: list[str] = feature_schema["categorical_features"]
    all_cols = num_cols + cat_cols

    # Load version-specific immutable reference parquet (including post-retraining baselines!)
    ref_candidates: list[Path] = []
    if version.reference_stats_path:
        rs = Path(version.reference_stats_path)
        if not rs.is_absolute():
            rs = BACKEND_DIR / rs
        if rs.name.endswith("_reference_stats.json"):
            ref_candidates.append(
                rs.with_name(rs.name.replace("_reference_stats.json", "_reference_data.parquet"))
            )
        if rs.name.endswith("_ref.json"):
            ref_candidates.append(rs.with_name(rs.name.replace("_ref.json", "_ref.parquet")))
    ref_parquet = next((p for p in ref_candidates if p.suffix == ".parquet" and p.is_file()), None)
    if ref_parquet is not None:
        ref_df = pd.read_parquet(ref_parquet)[all_cols].copy()
        reference_source = f"version_immutable_ref:{ref_parquet.name}"
    else:
        ref_df = load_split_dataframe(dataset, "train")[all_cols].copy()
        reference_source = "dataset_train_split_fallback"
    if len(ref_df) > 5000:
        ref_df = ref_df.sample(n=5000, random_state=version.random_seed)
    cur_df = pd.DataFrame([json.loads(p.features_json) for p in unique_logs], columns=all_cols)

    feature_results: list[dict[str, Any]] = []
    for col in num_cols:
        feature_results.append(_evaluate_numeric_feature(col, ref_df[col], cur_df[col], thresholds))
    for col in cat_cols:
        feature_results.append(
            _evaluate_categorical_feature(col, ref_df[col], cur_df[col], thresholds)
        )
    _finalize_feature_decisions(feature_results, thresholds)

    drifted_n = sum(1 for f in feature_results if f["status"] == "drift_detected")
    insufficient_n = sum(1 for f in feature_results if f["status"] == "insufficient_evidence")
    na_n = sum(1 for f in feature_results if f["status"] == "not_applicable")
    evaluated_n = sum(
        1 for f in feature_results if f["status"] in {"drift_detected", "no_significant_drift"}
    )
    share_drifted = round(drifted_n / evaluated_n, 4) if evaluated_n > 0 else 0.0

    if evaluated_n == 0:
        overall_status = "insufficient_evidence" if insufficient_n > 0 else "not_applicable"
    elif share_drifted >= float(thresholds["share_drifted_features_threshold"]) or drifted_n >= 2:
        overall_status = "drift_detected"
    else:
        overall_status = "no_significant_drift"

    # Prediction drift vs frozen val.parquet predictions
    ref_preds = _get_or_compute_val_predictions(model, version, dataset, cfg)
    pred_drift = _evaluate_prediction_drift(model, ref_preds, unique_logs, thresholds)

    # Verified performance delta & suspected concept-drift assessment (labels-gated!)
    perf_delta, concept = _evaluate_performance_and_concept_drift(
        db,
        model,
        version,
        unique_logs,
        overall_status,
        str(pred_drift.get("status", "insufficient_evidence")),
        thresholds,
    )

    run = DriftRunRecord(
        model_id=model.id,
        model_version_id=version.id,
        version_number=version.version_number,
        source_type=source_type,
        window_label=window_label,
        overall_status=overall_status,
        raw_sample_size=len(raw_logs),
        unique_sample_size=len(unique_logs),
        reference_sample_size=len(ref_df),
        dedup_removed_count=dedup_removed,
        low_sample_warning=(
            int(thresholds["min_sample_size"])
            <= len(unique_logs)
            < int(thresholds["low_sample_warning_size"])
        ),
        features_evaluated=evaluated_n,
        features_drifted=drifted_n,
        features_insufficient=insufficient_n,
        features_not_applicable=na_n,
        share_drifted_features=share_drifted,
        prediction_drift_json=json.dumps(pred_drift),
        performance_delta_json=json.dumps(perf_delta),
        concept_drift_assessment_json=json.dumps(concept),
        thresholds_json=json.dumps(thresholds),
        actor=actor,
        created_at=_utc_now_iso(),
    )
    db.add(run)
    db.flush()

    ev_summary: dict[str, Any] = {"status": "skipped"}
    ev_path: str | None = None
    reconciliation = ""
    if generate_evidently and len(unique_logs) >= int(thresholds["min_sample_size"]):
        try:
            ev_summary, ev_path = _run_evidently_report(
                run.id, ref_df, cur_df, num_cols, cat_cols, cfg
            )
            ev_flags = ev_summary.get("feature_flags") or {}
            disagreements: list[str] = []
            for f in feature_results:
                ev_f = ev_flags.get(f["feature_name"])
                if not ev_f or f["status"] not in {"drift_detected", "no_significant_drift"}:
                    continue
                if bool(ev_f["drifted"]) != (f["status"] == "drift_detected"):
                    disagreements.append(f["feature_name"])
            ev_summary["feature_disagreements"] = disagreements

            ev_flag = ev_summary.get("dataset_drift_detected")
            mg_flag = overall_status == "drift_detected"
            if ev_flag is not None and ev_flag != mg_flag:
                reconciliation = (
                    f"Evidently reported dataset_drift={ev_flag} "
                    f"(share={ev_summary.get('drifted_columns_share')}), while ModelGuard's "
                    f"authoritative SciPy+BH-FDR engine reported '{overall_status}' "
                    f"(share={share_drifted:.2f}). Feature disagreements ({len(disagreements)}): "
                    f"{', '.join(disagreements[:8]) or 'see report'}. Evidently omits BH-FDR "
                    "correction and ModelGuard's practical PSI/Wasserstein floor."
                )
            elif disagreements:
                reconciliation = (
                    f"Both engines agree on overall status ('{overall_status}'), but disagree "
                    f"on {len(disagreements)} feature(s): {', '.join(disagreements[:8])} "
                    "(BH-FDR + practical effect-size floor vs Evidently default test)."
                )
        except Exception as exc:
            ev_summary = {"status": "error", "error": str(exc)}
            reconciliation = f"Evidently HTML report skipped due to error: {exc}"

    ev_summary["reference_source"] = reference_source
    reconciliation = (
        f"{reconciliation} [Reference: {reference_source}]".strip()
        if reconciliation
        else f"Reference: {reference_source}"
    )
    ev_summary["_scope_fingerprint"] = state["fingerprint"]
    run.evidently_summary_json = json.dumps(ev_summary)
    run.evidently_report_path = ev_path
    run.reconciliation_note = reconciliation

    for feat in feature_results:
        db.add(
            FeatureDriftResultRecord(
                drift_run_id=run.id,
                feature_name=feat["feature_name"],
                feature_type=feat["feature_type"],
                status=feat["status"],
                severity=feat["severity"],
                test_name=feat["test_name"],
                test_statistic=feat["test_statistic"],
                p_value=feat["p_value"],
                fdr_q_value=feat.get("fdr_q_value"),
                psi=feat["psi"],
                wasserstein_norm=feat["wasserstein_norm"],
                js_distance=feat.get("js_distance"),
                missing_rate_ref=feat["missing_rate_ref"],
                missing_rate_cur=feat["missing_rate_cur"],
                missing_rate_delta=feat["missing_rate_delta"],
                unseen_category_rate=feat["unseen_category_rate"],
                practical_trigger=feat["practical_trigger"],
                statistical_trigger=feat["statistical_trigger"],
                explanation=feat["explanation"],
                distribution_json=json.dumps(feat["distribution"]),
            )
        )

    db.add(
        AuditLogRecord(
            actor=actor,
            action="drift.check_completed",
            resource_type="drift_run",
            resource_id=run.id,
            model_id=model.id,
            payload_json=json.dumps(
                {
                    "overall_status": overall_status,
                    "source_type": source_type,
                    "window_label": window_label,
                    "unique_sample_size": len(unique_logs),
                    "features_drifted": drifted_n,
                }
            ),
            created_at=_utc_now_iso(),
        )
    )
    db.commit()
    db.refresh(run)
    return run
