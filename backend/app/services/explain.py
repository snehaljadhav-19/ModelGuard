"""Dynamic SHAP explainability engine with one-hot aggregation & additivity verification."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import (
    DatasetRecord,
    ModelRecord,
    ModelVersionRecord,
    PredictionLogRecord,
    ShapRunRecord,
    _utc_now_iso,
)
from app.services.datasets import load_split_dataframe
from app.services.monitoring import _get_verified_pipeline


def _build_transformed_name_mapping(
    preprocessor: Any,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[list[str], list[str]]:
    """Return (transformed_names, parent_original_feature_names) in exact matrix column order."""
    trans_names: list[str] = []
    parent_names: list[str] = []

    if numeric_features:
        for col in numeric_features:
            trans_names.append(col)
            parent_names.append(col)

    if categorical_features and "cat" in preprocessor.named_transformers_:
        cat_pipe = preprocessor.named_transformers_["cat"]
        ohe = cat_pipe.named_steps["encoder"]
        for orig_col, cats in zip(categorical_features, ohe.categories_, strict=True):
            for c_val in cats:
                trans_names.append(f"{orig_col}={c_val}")
                parent_names.append(orig_col)

    return trans_names, parent_names


def _extract_shap_and_base(
    explainer: Any,
    estimator: Any,
    x_trans: np.ndarray,
    *,
    task_type: str,
    positive_idx: int,
    explainer_type: str,
) -> tuple[np.ndarray, float, str, np.ndarray]:
    """Return (shap_matrix [n, d], base_value, output_scale, target_model_output)."""
    raw_vals = explainer.shap_values(x_trans)
    exp_val = explainer.expected_value

    if task_type == "regression":
        arr = np.asarray(raw_vals, dtype=float)
        base = float(np.asarray(exp_val).reshape(-1)[0])
        target_out = estimator.predict(x_trans).astype(float)
        return arr, base, "predicted_value", target_out

    if task_type == "binary_classification":
        if isinstance(raw_vals, list):
            arr = np.asarray(raw_vals[positive_idx], dtype=float)
            base = float(np.asarray(exp_val).reshape(-1)[positive_idx])
        elif np.asarray(raw_vals).ndim == 3:
            arr = np.asarray(raw_vals[:, :, positive_idx], dtype=float)
            exp_arr = np.asarray(exp_val).reshape(-1)
            base = float(exp_arr[positive_idx] if len(exp_arr) > positive_idx else exp_arr[0])
        else:
            arr = np.asarray(raw_vals, dtype=float)
            base = float(np.asarray(exp_val).reshape(-1)[0])

        # Determine exact output scale matching explainer's raw output
        if explainer_type == "LinearExplainer":
            target_out = estimator.decision_function(x_trans).astype(float)
            return arr, base, "log_odds", target_out

        # TreeExplainer: RF/ET explain probabilities, HistGB explains raw log-odds margin
        cls_name = type(estimator).__name__
        if "HistGradientBoosting" in cls_name:
            target_out = estimator.decision_function(x_trans).astype(float)
            return arr, base, "log_odds", target_out
        target_out = estimator.predict_proba(x_trans)[:, positive_idx].astype(float)
        return arr, base, "probability", target_out

    raise AppError(
        "SHAP_MULTICLASS_UNSUPPORTED",
        "SHAP explanations currently support binary classification and regression models.",
        status_code=400,
    )


def _create_explainer(estimator: Any, background_x: np.ndarray) -> tuple[Any, str]:
    import shap

    cls_name = type(estimator).__name__
    if cls_name in {
        "RandomForestClassifier",
        "RandomForestRegressor",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
        "HistGradientBoostingClassifier",
        "HistGradientBoostingRegressor",
    }:
        return shap.TreeExplainer(estimator), "TreeExplainer"
    if cls_name in {"LogisticRegression", "Ridge"}:
        return shap.LinearExplainer(estimator, background_x), "LinearExplainer"
    raise AppError(
        "UNSUPPORTED_SHAP_MODEL",
        f"SHAP explainer is not supported for estimator type '{cls_name}'.",
        status_code=400,
    )


def _aggregate_by_original_feature(
    shap_matrix: np.ndarray, parent_names: list[str]
) -> dict[str, np.ndarray]:
    """Sum SHAP contributions across one-hot encoded columns back to original parent features."""
    agg: dict[str, np.ndarray] = {}
    for col_idx, orig_name in enumerate(parent_names):
        if orig_name not in agg:
            agg[orig_name] = np.zeros(shap_matrix.shape[0], dtype=float)
        agg[orig_name] += shap_matrix[:, col_idx]
    return agg


def _positive_class_idx(model: ModelRecord, estimator: Any) -> int:
    if model.task_type != "binary_classification":
        return 0
    classes = [str(c) for c in estimator.classes_]
    pos_str = str(model.positive_label)
    return classes.index(pos_str) if pos_str in classes else len(classes) - 1


def run_global_shap(
    db: Session,
    *,
    model_id: str,
    model_version_id: str | None = None,
    source_type: str = "all",
    max_eval_rows: int = 120,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> ShapRunRecord:
    """Compute global SHAP importance (baseline val vs current monitoring) + additivity check."""
    cfg = settings or get_settings()
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)
    target_vid = model_version_id or model.active_version_id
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

    q = db.query(PredictionLogRecord).filter(
        PredictionLogRecord.model_id == model.id,
        PredictionLogRecord.model_version_id == version.id,
        PredictionLogRecord.status == "succeeded",
    )
    if source_type != "all":
        q = q.filter(PredictionLogRecord.source_type == source_type)
    cur_logs = q.order_by(PredictionLogRecord.created_at.desc()).limit(max_eval_rows).all()
    if not cur_logs:
        raise AppError(
            "NO_MONITORING_DATA",
            "No predictions available for SHAP analysis under selected source/version.",
            status_code=400,
        )

    schema = json.loads(model.feature_schema_json)
    feature_cols: list[str] = schema["feature_columns"]
    num_cols: list[str] = schema["numeric_features"]
    cat_cols: list[str] = schema["categorical_features"]

    pipeline = _get_verified_pipeline(version, cfg)
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    pos_idx = _positive_class_idx(model, estimator)

    train_df = load_split_dataframe(dataset, "train")[feature_cols]
    bg_n = min(cfg.modelguard_shap_background_samples, len(train_df))
    bg_df = train_df.sample(n=bg_n, random_state=version.random_seed)
    bg_x = preprocessor.transform(bg_df)

    val_df = load_split_dataframe(dataset, "val")[feature_cols]
    base_eval_n = min(max_eval_rows, len(val_df))
    val_sub = val_df.sample(n=base_eval_n, random_state=version.random_seed)
    val_x = preprocessor.transform(val_sub)

    cur_df = pd.DataFrame([json.loads(p.features_json) for p in cur_logs], columns=feature_cols)
    cur_x = preprocessor.transform(cur_df)

    explainer, explainer_type = _create_explainer(estimator, bg_x)
    _trans_names, parent_names = _build_transformed_name_mapping(preprocessor, num_cols, cat_cols)

    cur_shap, cur_base, output_scale, cur_target = _extract_shap_and_base(
        explainer,
        estimator,
        cur_x,
        task_type=model.task_type,
        positive_idx=pos_idx,
        explainer_type=explainer_type,
    )
    base_shap, _b, _os, _bo = _extract_shap_and_base(
        explainer,
        estimator,
        val_x,
        task_type=model.task_type,
        positive_idx=pos_idx,
        explainer_type=explainer_type,
    )

    recon = cur_base + cur_shap.sum(axis=1)
    max_err = float(np.max(np.abs(recon - cur_target)))
    additivity_passed = max_err < 1e-3

    cur_agg = _aggregate_by_original_feature(cur_shap, parent_names)
    base_agg = _aggregate_by_original_feature(base_shap, parent_names)

    rows: list[dict[str, Any]] = []
    base_means: list[float] = []
    cur_means: list[float] = []
    for feat in feature_cols:
        b_mean = float(np.mean(np.abs(base_agg.get(feat, np.zeros(1)))))
        c_mean = float(np.mean(np.abs(cur_agg.get(feat, np.zeros(1)))))
        base_means.append(b_mean)
        cur_means.append(c_mean)
        rows.append(
            {
                "feature": feat,
                "baseline_mean_abs_shap": round(b_mean, 5),
                "current_mean_abs_shap": round(c_mean, 5),
                "delta": round(c_mean - b_mean, 5),
            }
        )
    rows.sort(key=lambda r: -r["current_mean_abs_shap"])

    corr: float | None = None
    if len(feature_cols) >= 3:
        rho, _ = spearmanr(base_means, cur_means)
        if rho == rho:
            corr = round(float(rho), 4)

    record = ShapRunRecord(
        model_id=model.id,
        model_version_id=version.id,
        version_number=version.version_number,
        source_type=source_type,
        explainer_type=explainer_type,
        output_scale=output_scale,
        background_sample_size=bg_n,
        evaluated_sample_size=len(cur_logs),
        additivity_max_error=round(max_err, 8),
        additivity_passed=additivity_passed,
        spearman_rank_corr=corr,
        global_importance_json=json.dumps(rows),
        notes=("SHAP values explain model output sensitivity — not causal relationships."),
        actor=actor,
        created_at=_utc_now_iso(),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def explain_single_prediction(
    db: Session,
    *,
    model_id: str,
    prediction_id: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Generate exact local SHAP waterfall explanation mapped to original feature names."""
    cfg = settings or get_settings()
    pred = (
        db.query(PredictionLogRecord)
        .filter(
            PredictionLogRecord.id == prediction_id,
            PredictionLogRecord.model_id == model_id,
            PredictionLogRecord.status == "succeeded",
        )
        .first()
    )
    if pred is None:
        raise AppError("PREDICTION_NOT_FOUND", f"Prediction '{prediction_id}' not found.", 404)

    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    version = (
        db.query(ModelVersionRecord).filter(ModelVersionRecord.id == pred.model_version_id).first()
    )
    dataset = (
        db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()
        if model
        else None
    )
    if not model or not version or not dataset:
        raise AppError("LINEAGE_MISSING", "Model/version/dataset lineage incomplete.", 404)

    schema = json.loads(model.feature_schema_json)
    feature_cols: list[str] = schema["feature_columns"]
    num_cols: list[str] = schema["numeric_features"]
    cat_cols: list[str] = schema["categorical_features"]

    pipeline = _get_verified_pipeline(version, cfg)
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    pos_idx = _positive_class_idx(model, estimator)

    train_df = load_split_dataframe(dataset, "train")[feature_cols]
    bg_x = preprocessor.transform(
        train_df.sample(
            n=min(cfg.modelguard_shap_background_samples, len(train_df)),
            random_state=version.random_seed,
        )
    )
    explainer, explainer_type = _create_explainer(estimator, bg_x)
    _trans_names, parent_names = _build_transformed_name_mapping(preprocessor, num_cols, cat_cols)

    feat_dict = json.loads(pred.features_json)
    x_df = pd.DataFrame([feat_dict], columns=feature_cols)
    x_trans = preprocessor.transform(x_df)

    shap_mat, base_val, output_scale, target_out = _extract_shap_and_base(
        explainer,
        estimator,
        x_trans,
        task_type=model.task_type,
        positive_idx=pos_idx,
        explainer_type=explainer_type,
    )
    agg = _aggregate_by_original_feature(shap_mat, parent_names)
    contributions = [
        {
            "feature": feat,
            "feature_value": feat_dict.get(feat),
            "shap_value": round(float(agg[feat][0]), 5),
        }
        for feat in feature_cols
        if feat in agg
    ]
    contributions.sort(key=lambda c: -abs(c["shap_value"]))

    model_val = float(target_out[0])
    recon_val = float(base_val + shap_mat[0].sum())
    additivity_err = abs(recon_val - model_val)

    return {
        "prediction_id": pred.id,
        "request_id": pred.request_id,
        "version_number": pred.version_number,
        "explainer_type": explainer_type,
        "output_scale": output_scale,
        "base_value": round(base_val, 5),
        "model_output": round(model_val, 5),
        "reconstructed_output": round(recon_val, 5),
        "additivity_error": round(additivity_err, 8),
        "additivity_passed": additivity_err < 1e-3,
        "predicted_label": pred.predicted_label,
        "predicted_proba": pred.predicted_proba,
        "predicted_value": pred.predicted_value,
        "contributions": contributions[:12],
        "disclaimer": "SHAP contributions explain this model's output — not causal effects.",
    }
