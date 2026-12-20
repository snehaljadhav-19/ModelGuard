"""Leakage-free sklearn pipeline training, evaluation, and reference baseline builder."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import resolve_safe_path
from app.db.models import (
    AuditLogRecord,
    DatasetRecord,
    DeploymentEventRecord,
    ModelRecord,
    ModelVersionRecord,
    _utc_now_iso,
)
from app.services.datasets import load_split_dataframe
from app.services.registry import MLflowRegistryService

ALGORITHM_CATALOG: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "label": "Logistic Regression",
        "task_family": "classification",
        "default_params": {"C": 1.0, "max_iter": 1000},
        "skops_trusted_types": ["numpy.dtype"],
    },
    "random_forest_clf": {
        "label": "Random Forest Classifier",
        "task_family": "classification",
        "default_params": {"n_estimators": 120, "max_depth": 12},
        "skops_trusted_types": ["numpy.dtype", "sklearn.tree._tree.Tree"],
    },
    "extra_trees_clf": {
        "label": "Extra Trees Classifier",
        "task_family": "classification",
        "default_params": {"n_estimators": 120, "max_depth": 14},
        "skops_trusted_types": ["numpy.dtype", "sklearn.tree._tree.Tree"],
    },
    "hist_gradient_boosting_clf": {
        "label": "HistGradientBoosting Classifier",
        "task_family": "classification",
        "default_params": {"max_iter": 120, "max_depth": 6, "learning_rate": 0.08},
        "skops_trusted_types": [
            "numpy.dtype",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ],
    },
    "ridge": {
        "label": "Ridge Regression",
        "task_family": "regression",
        "default_params": {"alpha": 1.0},
        "skops_trusted_types": ["numpy.dtype"],
    },
    "random_forest_reg": {
        "label": "Random Forest Regressor",
        "task_family": "regression",
        "default_params": {"n_estimators": 120, "max_depth": 14},
        "skops_trusted_types": ["numpy.dtype", "sklearn.tree._tree.Tree"],
    },
    "extra_trees_reg": {
        "label": "Extra Trees Regressor",
        "task_family": "regression",
        "default_params": {"n_estimators": 120, "max_depth": 16},
        "skops_trusted_types": ["numpy.dtype", "sklearn.tree._tree.Tree"],
    },
    "hist_gradient_boosting_reg": {
        "label": "HistGradientBoosting Regressor",
        "task_family": "regression",
        "default_params": {"max_iter": 150, "max_depth": 6, "learning_rate": 0.08},
        "skops_trusted_types": [
            "numpy.dtype",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ],
    },
}


def _safe_mlflow_name(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", model_name.strip()).strip("-").lower() or "model"


def _build_estimator(algorithm: str, params: dict[str, Any], random_seed: int) -> Any:
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge

    if algorithm == "logistic_regression":
        return LogisticRegression(
            C=float(params.get("C", 1.0)),
            max_iter=int(params.get("max_iter", 1000)),
            random_state=random_seed,
        )
    if algorithm == "random_forest_clf":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else None,
            random_state=random_seed,
            n_jobs=-1,
        )
    if algorithm == "extra_trees_clf":
        return ExtraTreesClassifier(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else None,
            random_state=random_seed,
            n_jobs=-1,
        )
    if algorithm == "hist_gradient_boosting_clf":
        return HistGradientBoostingClassifier(
            max_iter=int(params.get("max_iter", 120)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else None,
            learning_rate=float(params.get("learning_rate", 0.08)),
            random_state=random_seed,
        )
    if algorithm == "ridge":
        return Ridge(alpha=float(params.get("alpha", 1.0)))
    if algorithm == "random_forest_reg":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else None,
            random_state=random_seed,
            n_jobs=-1,
        )
    if algorithm == "extra_trees_reg":
        return ExtraTreesRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else None,
            random_state=random_seed,
            n_jobs=-1,
        )
    if algorithm == "hist_gradient_boosting_reg":
        return HistGradientBoostingRegressor(
            max_iter=int(params.get("max_iter", 150)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else None,
            learning_rate=float(params.get("learning_rate", 0.08)),
            random_state=random_seed,
        )
    raise AppError("UNSUPPORTED_ALGORITHM", f"Unknown algorithm: {algorithm}", 400)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> Any:
    """Build sklearn ColumnTransformer encapsulating all imputation, scaling, and encoding."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _compute_ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_proba >= lo) & (y_proba <= hi)
        else:
            mask = (y_proba >= lo) & (y_proba < hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(y_true[mask].mean()) - float(y_proba[mask].mean()))
    return round(float(ece), 6)


def _select_binary_threshold_on_val(y_val: np.ndarray, proba_val: np.ndarray) -> float:
    """Select decision threshold strictly on validation set (never locked_test!)."""
    from sklearn.metrics import f1_score

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, 71):
        score = float(f1_score(y_val, (proba_val >= thr).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def _evaluate_classification(
    pipeline: Any,
    x_df: pd.DataFrame,
    y_series: pd.Series,
    *,
    task_type: str,
    positive_label: str | None,
    threshold: float | None = None,
) -> tuple[dict[str, Any], float | None]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    if task_type == "binary_classification":
        pos_str = str(positive_label)
        y_bin = (y_series.astype(str) == pos_str).astype(int).to_numpy()
        classes = [str(c) for c in pipeline.classes_]
        pos_idx = classes.index(pos_str) if pos_str in classes else len(classes) - 1
        proba = pipeline.predict_proba(x_df)[:, pos_idx]
        active_thr = (
            _select_binary_threshold_on_val(y_bin, proba) if threshold is None else threshold
        )
        preds = (proba >= active_thr).astype(int)
        metrics: dict[str, Any] = {
            "accuracy": round(float(accuracy_score(y_bin, preds)), 6),
            "precision": round(float(precision_score(y_bin, preds, zero_division=0)), 6),
            "recall": round(float(recall_score(y_bin, preds, zero_division=0)), 6),
            "f1": round(float(f1_score(y_bin, preds, zero_division=0)), 6),
            "mcc": round(float(matthews_corrcoef(y_bin, preds)), 6),
            "roc_auc": round(float(roc_auc_score(y_bin, proba)), 6),
            "pr_auc": round(float(average_precision_score(y_bin, proba)), 6),
            "brier_score": round(float(brier_score_loss(y_bin, proba)), 6),
            "log_loss": round(float(log_loss(y_bin, np.clip(proba, 1e-6, 1 - 1e-6))), 6),
            "ece": _compute_ece(y_bin, proba),
            "positive_rate_true": round(float(y_bin.mean()), 6),
            "positive_rate_pred": round(float(preds.mean()), 6),
            "sample_count": int(len(y_bin)),
        }
        return metrics, active_thr

    # Multiclass classification
    y_true = y_series.astype(str).to_numpy()
    preds_mc = pipeline.predict(x_df).astype(str)
    proba_mc = pipeline.predict_proba(x_df)
    metrics_mc: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, preds_mc)), 6),
        "precision_macro": round(
            float(precision_score(y_true, preds_mc, average="macro", zero_division=0)), 6
        ),
        "recall_macro": round(
            float(recall_score(y_true, preds_mc, average="macro", zero_division=0)), 6
        ),
        "f1_macro": round(
            float(f1_score(y_true, preds_mc, average="macro", zero_division=0)), 6
        ),
        "log_loss": round(
            float(log_loss(y_true, np.clip(proba_mc, 1e-6, 1 - 1e-6), labels=pipeline.classes_)),
            6,
        ),
        "sample_count": int(len(y_true)),
    }
    return metrics_mc, None


def _evaluate_regression(
    pipeline: Any,
    x_df: pd.DataFrame,
    y_series: pd.Series,
) -> dict[str, Any]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = pd.to_numeric(y_series, errors="coerce").to_numpy(dtype=float)
    y_pred = pipeline.predict(x_df).astype(float)
    residuals = y_true - y_pred
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    smape = float(np.mean(2.0 * np.abs(residuals) / denom) * 100.0)
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "r2": round(float(r2_score(y_true, y_pred)), 6),
        "smape_pct": round(smape, 4),
        "residual_mean": round(float(np.mean(residuals)), 6),
        "residual_std": round(float(np.std(residuals)), 6),
        "residual_abs_p90": round(float(np.quantile(np.abs(residuals), 0.90)), 6),
        "sample_count": int(len(y_true)),
    }


def _save_reference_baseline_stats(
    train_df: pd.DataFrame,
    *,
    feature_schema: dict[str, Any],
    output_path: Path,
) -> None:
    """Freeze training-set reference feature distributions for downstream drift checks."""
    stats: dict[str, Any] = {
        "row_count": int(len(train_df)),
        "numeric": {},
        "categorical": {},
    }
    for col in feature_schema["numeric_features"]:
        vals = pd.to_numeric(train_df[col], errors="coerce").dropna()
        if len(vals) > 0:
            stats["numeric"][col] = {
                "mean": round(float(vals.mean()), 6),
                "std": round(float(vals.std(ddof=0)), 6),
                "min": round(float(vals.min()), 6),
                "q25": round(float(vals.quantile(0.25)), 6),
                "median": round(float(vals.median()), 6),
                "q75": round(float(vals.quantile(0.75)), 6),
                "max": round(float(vals.max()), 6),
                "missing_rate": round(float(train_df[col].isna().mean()), 6),
            }
    for col in feature_schema["categorical_features"]:
        counts = train_df[col].astype("object").fillna("__MISSING__").value_counts(normalize=True)
        stats["categorical"][col] = {
            "top_frequencies": {str(k): round(float(v), 6) for k, v in counts.head(15).items()},
            "cardinality": int(train_df[col].nunique(dropna=True)),
            "missing_rate": round(float(train_df[col].isna().mean()), 6),
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def train_and_register_model(
    db: Session,
    *,
    dataset_id: str,
    model_name: str,
    algorithm: str,
    description: str = "",
    hyperparams: dict[str, Any] | None = None,
    random_seed: int = 42,
    auto_promote_first: bool = True,
    actor: str = "local-dev",
    notes: str = "",
    settings: Settings | None = None,
) -> tuple[ModelRecord, ModelVersionRecord]:
    """Train leakage-free pipeline on train_set, tune threshold on val_set,
    evaluate once on locked_test_set, register via MLflow skops, and append immutable lineage.
    """
    from sklearn.pipeline import Pipeline

    cfg = settings or get_settings()
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if dataset is None:
        raise AppError("DATASET_NOT_FOUND", f"Dataset '{dataset_id}' not found.", 404)

    if algorithm not in ALGORITHM_CATALOG:
        raise AppError("UNSUPPORTED_ALGORITHM", f"Unsupported algorithm: {algorithm}", 400)

    spec = ALGORITHM_CATALOG[algorithm]
    expected_family = "regression" if dataset.task_type == "regression" else "classification"
    if spec["task_family"] != expected_family:
        raise AppError(
            "TASK_ALGORITHM_MISMATCH",
            f"Algorithm '{algorithm}' ({spec['task_family']}) is incompatible with "
            f"dataset task '{dataset.task_type}'.",
            status_code=400,
        )

    merged_params = {**spec["default_params"], **(hyperparams or {})}
    feature_schema = json.loads(dataset.feature_schema_json)
    feature_cols: list[str] = feature_schema["feature_columns"]
    target_col = dataset.target_column

    train_df = load_split_dataframe(dataset, "train")
    val_df = load_split_dataframe(dataset, "val")
    locked_test_df = load_split_dataframe(dataset, "locked_test")

    x_train, y_train = train_df[feature_cols], train_df[target_col]
    x_val, y_val = val_df[feature_cols], val_df[target_col]
    x_test, y_test = locked_test_df[feature_cols], locked_test_df[target_col]

    if dataset.task_type in {"binary_classification", "multiclass_classification"}:
        y_train_fit: Any = y_train.astype(str)
    else:
        y_train_fit = pd.to_numeric(y_train, errors="coerce").astype(float)

    pre = build_preprocessor(
        feature_schema["numeric_features"],
        feature_schema["categorical_features"],
    )
    estimator = _build_estimator(algorithm, merged_params, random_seed)
    pipeline = Pipeline([("preprocessor", pre), ("model", estimator)])

    started = time.perf_counter()
    # Preprocessing AND model fitted EXCLUSIVELY on train_set
    pipeline.fit(x_train, y_train_fit)
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

    if dataset.task_type == "regression":
        val_metrics = _evaluate_regression(pipeline, x_val, y_val)
        locked_test_metrics = _evaluate_regression(pipeline, x_test, y_test)
        selected_threshold: float | None = None
    else:
        # Threshold selection happens strictly on val_set
        val_metrics, selected_threshold = _evaluate_classification(
            pipeline,
            x_val,
            y_val,
            task_type=dataset.task_type,
            positive_label=dataset.positive_label,
            threshold=None,
        )
        # Final independent evaluation strictly once on locked_test_set
        locked_test_metrics, _ = _evaluate_classification(
            pipeline,
            x_test,
            y_test,
            task_type=dataset.task_type,
            positive_label=dataset.positive_label,
            threshold=selected_threshold,
        )

    clean_name = model_name.strip()
    model = db.query(ModelRecord).filter(ModelRecord.name == clean_name).first()
    if model is not None and model.dataset_id != dataset.id:
        raise AppError(
            "MODEL_DATASET_MISMATCH",
            f"Model '{clean_name}' is already bound to a different dataset.",
            status_code=409,
        )

    mlflow_model_name = (
        model.mlflow_model_name if model is not None else _safe_mlflow_name(clean_name)
    )
    registry = MLflowRegistryService(cfg)
    reg_info = registry.log_and_register_pipeline(
        pipeline=pipeline,
        mlflow_model_name=mlflow_model_name,
        params={
            "algorithm": algorithm,
            "random_seed": random_seed,
            "task_type": dataset.task_type,
            "dataset_slug": dataset.slug,
            "split_strategy": dataset.split_strategy,
            "decision_threshold": selected_threshold,
            **merged_params,
        },
        val_metrics=val_metrics,
        locked_test_metrics=locked_test_metrics,
        tags={
            "modelguard.dataset_id": dataset.id,
            "modelguard.task_type": dataset.task_type,
            "modelguard.split_strategy": dataset.split_strategy,
            "modelguard.serialization": "skops",
            "modelguard.actor": actor,
        },
        trusted_types=spec["skops_trusted_types"],
    )

    now = _utc_now_iso()
    if model is None:
        model = ModelRecord(
            name=clean_name,
            mlflow_model_name=mlflow_model_name,
            dataset_id=dataset.id,
            description=description.strip(),
            task_type=dataset.task_type,
            target_column=dataset.target_column,
            positive_label=dataset.positive_label,
            sensitive_columns_json=dataset.sensitive_columns_json,
            feature_schema_json=dataset.feature_schema_json,
            created_at=now,
            updated_at=now,
        )
        db.add(model)
        db.flush()

    existing_versions = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.model_id == model.id)
        .order_by(ModelVersionRecord.version_number.desc())
        .all()
    )
    next_version_num = (existing_versions[0].version_number + 1) if existing_versions else 1

    artifacts_root = Path(cfg.modelguard_artifacts_dir)
    if not artifacts_root.is_absolute():
        artifacts_root = BACKEND_DIR / artifacts_root
    baseline_path = resolve_safe_path(
        artifacts_root,
        "baselines",
        mlflow_model_name,
        f"v{next_version_num}_reference_stats.json",
    )
    _save_reference_baseline_stats(
        train_df, feature_schema=feature_schema, output_path=baseline_path
    )
    # Persist immutable version-specific feature reference parquet for Drift Detection
    ref_parquet_path = resolve_safe_path(
        artifacts_root,
        "baselines",
        mlflow_model_name,
        f"v{next_version_num}_reference_data.parquet",
    )
    train_df[feature_schema["feature_columns"]].to_parquet(ref_parquet_path, index=False)

    should_promote = auto_promote_first and model.active_version_id is None
    version = ModelVersionRecord(
        model_id=model.id,
        version_number=next_version_num,
        mlflow_model_name=mlflow_model_name,
        mlflow_version=reg_info["mlflow_version"],
        mlflow_run_id=reg_info["mlflow_run_id"],
        lifecycle_status="champion" if should_promote else "registered",
        is_active_champion=should_promote,
        algorithm=algorithm,
        hyperparams_json=json.dumps(merged_params),
        serialization_format="skops",
        skops_trusted_types_json=json.dumps(reg_info["skops_trusted_types"]),
        artifact_path=reg_info["artifact_path"],
        artifact_sha256=reg_info["artifact_sha256"],
        schema_hash=dataset.schema_hash,
        reference_stats_path=str(baseline_path),
        decision_threshold=selected_threshold,
        split_strategy=dataset.split_strategy,
        split_summary_json=dataset.split_summary_json,
        val_metrics_json=json.dumps(val_metrics),
        locked_test_metrics_json=json.dumps(locked_test_metrics),
        training_duration_ms=duration_ms,
        random_seed=random_seed,
        notes=notes.strip(),
        created_at=now,
    )
    db.add(version)
    db.flush()

    if should_promote:
        registry.set_champion_alias(mlflow_model_name, version.mlflow_version)
        model.active_version_id = version.id
        model.updated_at = now
        db.add(
            DeploymentEventRecord(
                model_id=model.id,
                from_version_id=None,
                to_version_id=version.id,
                to_mlflow_version=version.mlflow_version,
                to_artifact_sha256=version.artifact_sha256,
                event_type="initial_register",
                actor=actor,
                reason=notes.strip() or "Initial baseline champion registered.",
                metrics_snapshot_json=json.dumps(
                    {"val": val_metrics, "locked_test": locked_test_metrics}
                ),
                created_at=now,
            )
        )

    db.add(
        AuditLogRecord(
            actor=actor,
            action="model.version_registered",
            resource_type="model_version",
            resource_id=version.id,
            model_id=model.id,
            payload_json=json.dumps(
                {
                    "model_name": clean_name,
                    "version_number": next_version_num,
                    "mlflow_version": version.mlflow_version,
                    "algorithm": algorithm,
                    "promoted": should_promote,
                    "artifact_sha256": version.artifact_sha256,
                }
            ),
            created_at=now,
        )
    )
    db.commit()
    db.refresh(model)
    db.refresh(version)
    return model, version


def enforce_deployment_eligibility(
    db: Session,
    target: ModelVersionRecord,
    event_type: str,
    *,
    approved_via_gate: bool = False,
) -> None:
    """Single source of truth enforcing promotion and rollback eligibility safeguards."""
    from app.db.models import RetrainingJobRecord

    linked_job = (
        db.query(RetrainingJobRecord)
        .filter(RetrainingJobRecord.candidate_version_id == target.id)
        .order_by(RetrainingJobRecord.created_at.desc())
        .first()
    )

    if event_type == "promote":
        if not approved_via_gate and (
            target.lifecycle_status in {"candidate", "rejected"}
            or (linked_job is not None and linked_job.approval_status != "approved")
        ):
            raise AppError(
                "GATE_APPROVAL_REQUIRED",
                "Recovery candidate versions cannot bypass validation and approval gates. "
                "Use POST /api/v1/retraining/jobs/{job_id}/approve after all gates pass.",
                status_code=409,
                details={
                    "lifecycle_status": target.lifecycle_status,
                    "retraining_job_id": linked_job.id if linked_job else None,
                    "gate_decision": linked_job.gate_decision if linked_job else None,
                    "approval_status": linked_job.approval_status if linked_job else None,
                },
            )
    elif event_type == "rollback":
        was_deployed = (
            db.query(DeploymentEventRecord)
            .filter(
                DeploymentEventRecord.model_id == target.model_id,
                DeploymentEventRecord.to_version_id == target.id,
                DeploymentEventRecord.event_type.in_(
                    ["initial_register", "promote", "recovery_promote", "rollback"]
                ),
            )
            .first()
            is not None
        )
        if (
            target.lifecycle_status in {"candidate", "rejected"}
            or (linked_job is not None and linked_job.approval_status != "approved")
            or (not was_deployed and target.lifecycle_status != "superseded")
        ):
            raise AppError(
                "ROLLBACK_TARGET_NOT_DEPLOYED",
                f"Cannot roll back to v{target.version_number}: only previously deployed, "
                "approved versions are valid rollback targets.",
                status_code=409,
                details={
                    "lifecycle_status": target.lifecycle_status,
                    "was_previously_deployed": was_deployed,
                    "retraining_job_id": linked_job.id if linked_job else None,
                },
            )


def promote_or_rollback_version(
    db: Session,
    *,
    model_id: str,
    target_version_id: str,
    event_type: str,  # "promote" | "rollback"
    reason: str,
    actor: str,
    settings: Settings | None = None,
    approved_via_gate: bool = False,
) -> tuple[ModelRecord, ModelVersionRecord, DeploymentEventRecord]:
    """Verify eligibility, SHA-256 + skops integrity, move @champion, append immutable history."""
    cfg = settings or get_settings()
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)

    target = (
        db.query(ModelVersionRecord)
        .filter(
            ModelVersionRecord.id == target_version_id,
            ModelVersionRecord.model_id == model_id,
        )
        .first()
    )
    if target is None:
        raise AppError("VERSION_NOT_FOUND", f"Version '{target_version_id}' not found.", 404)

    enforce_deployment_eligibility(db, target, event_type, approved_via_gate=approved_via_gate)

    registry = MLflowRegistryService(cfg)
    integrity = registry.verify_and_load_model(
        artifact_path=target.artifact_path,
        expected_sha256=target.artifact_sha256,
        trusted_types=json.loads(target.skops_trusted_types_json),
    )
    if not integrity["valid"]:
        raise AppError(
            "ARTIFACT_INTEGRITY_FAILED",
            f"Cannot activate version v{target.version_number}: {integrity['reason']}",
            status_code=409,
            details=integrity,
        )

    previous_id = model.active_version_id
    if previous_id == target.id:
        raise AppError(
            "ALREADY_CHAMPION",
            f"Version v{target.version_number} is already the active champion.",
            status_code=409,
        )

    registry.set_champion_alias(target.mlflow_model_name, target.mlflow_version)

    now = _utc_now_iso()
    for v in db.query(ModelVersionRecord).filter(ModelVersionRecord.model_id == model.id).all():
        if v.id == target.id:
            v.is_active_champion = True
            v.lifecycle_status = "champion"
        elif v.is_active_champion:
            v.is_active_champion = False
            v.lifecycle_status = "superseded"

    model.active_version_id = target.id
    model.updated_at = now

    event = DeploymentEventRecord(
        model_id=model.id,
        from_version_id=previous_id,
        to_version_id=target.id,
        to_mlflow_version=target.mlflow_version,
        to_artifact_sha256=target.artifact_sha256,
        event_type=event_type,
        actor=actor,
        reason=reason.strip() or f"{event_type.capitalize()} to v{target.version_number}.",
        metrics_snapshot_json=json.dumps(
            {
                "val": json.loads(target.val_metrics_json),
                "locked_test": json.loads(target.locked_test_metrics_json),
            }
        ),
        created_at=now,
    )
    db.add(event)
    db.add(
        AuditLogRecord(
            actor=actor,
            action=f"model.{event_type}",
            resource_type="model_version",
            resource_id=target.id,
            model_id=model.id,
            payload_json=json.dumps(
                {
                    "from_version_id": previous_id,
                    "to_version_id": target.id,
                    "to_mlflow_version": target.mlflow_version,
                    "reason": event.reason,
                }
            ),
            created_at=now,
        )
    )
    db.commit()
    db.refresh(model)
    db.refresh(target)
    db.refresh(event)
    return model, target, event
