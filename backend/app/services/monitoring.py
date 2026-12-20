"""Live monitoring inference, validation, controlled drift replay, labels & summaries."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.db.models import (
    AuditLogRecord,
    DatasetRecord,
    GroundTruthLabelRecord,
    LabelRevisionLogRecord,
    ModelRecord,
    ModelVersionRecord,
    MonitoringBatchRecord,
    PredictionLogRecord,
    _utc_now_iso,
)
from app.services.datasets import load_split_dataframe
from app.services.events import event_broker
from app.services.evidence import window_cutoff
from app.services.registry import MLflowRegistryService

# Physically/logically bounded numeric constraints for synthetic drift replay
NON_NEGATIVE_HINTS = (
    "age",
    "limit_bal",
    "pay_amt",
    "hours",
    "capital",
    "fnlwgt",
    "medinc",
    "houseage",
    "averooms",
    "avebedrms",
    "population",
    "aveoccup",
    "income",
    "sqft",
    "rooms",
)

INTEGER_LIKE_HINTS = ("age", "houseage", "population", "education-num", "hours-per-week")

HARD_BOUNDS: dict[str, tuple[float, float]] = {
    "latitude": (32.5, 42.0),
    "longitude": (-124.5, -114.0),
    "age": (18.0, 95.0),
    "houseage": (1.0, 52.0),
    "hours-per-week": (1.0, 99.0),
    "pay_0": (-2.0, 8.0),
    "pay_2": (-2.0, 8.0),
    "pay_3": (-2.0, 8.0),
    "pay_4": (-2.0, 8.0),
    "pay_5": (-2.0, 8.0),
    "pay_6": (-2.0, 8.0),
}

SHIFT_MAGNITUDE = {
    "none": 0.0,
    "mild": 0.35,
    "moderate": 0.85,
    "severe": 1.50,
}

# Verified pipeline cache keyed by (artifact_path, artifact_sha256)
_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}


def _get_verified_pipeline(version: ModelVersionRecord, settings: Settings) -> Any:
    cache_key = (version.artifact_path, version.artifact_sha256)
    cached = _PIPELINE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    registry = MLflowRegistryService(settings)
    pipeline = registry.load_verified_pipeline(
        artifact_path=version.artifact_path,
        expected_sha256=version.artifact_sha256,
        trusted_types=json.loads(version.skops_trusted_types_json),
    )
    _PIPELINE_CACHE[cache_key] = pipeline
    return pipeline


def _load_reference_stats(version: ModelVersionRecord) -> dict[str, Any]:
    path = Path(version.reference_stats_path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"numeric": {}, "categorical": {}}


def _sanitize_for_json(value: Any) -> Any:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _hash_payload(record: dict[str, Any]) -> str:
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_model_and_version(
    db: Session, model_id: str, model_version_id: str | None = None
) -> tuple[ModelRecord, ModelVersionRecord]:
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)

    target_vid = model_version_id or model.active_version_id
    if not target_vid:
        raise AppError("NO_ACTIVE_CHAMPION", f"Model '{model.name}' has no active champion.", 409)

    version = (
        db.query(ModelVersionRecord)
        .filter(ModelVersionRecord.id == target_vid, ModelVersionRecord.model_id == model_id)
        .first()
    )
    if version is None:
        raise AppError("VERSION_NOT_FOUND", f"Version '{target_vid}' not found.", 404)
    return model, version


def _validate_and_prepare_row(
    raw_record: dict[str, Any],
    *,
    feature_schema: dict[str, Any],
    ref_stats: dict[str, Any],
) -> tuple[dict[str, Any], list[str], dict[str, str], list[str], bool]:
    """Validate incoming features, strip target strictly, track missing & unseen values."""
    target_col = feature_schema["target_column"]
    feature_cols: list[str] = feature_schema["feature_columns"]
    numeric_cols: set[str] = set(feature_schema["numeric_features"])
    categorical_cols: set[str] = set(feature_schema["categorical_features"])
    ref_cats: dict[str, Any] = ref_stats.get("categorical", {})

    target_ignored = target_col in raw_record
    # Strictly exclude target column from inference input
    cleaned: dict[str, Any] = {}
    missing_fields: list[str] = []
    unseen_cats: dict[str, str] = {}
    warnings: list[str] = []

    if target_ignored:
        warnings.append(f"Target column '{target_col}' ignored during inference.")

    extra_cols = [
        k
        for k in raw_record.keys()
        if k not in feature_cols and k != target_col and k != "external_row_id"
    ]
    if extra_cols:
        warnings.append(f"Ignored unexpected field(s): {', '.join(sorted(extra_cols)[:5])}.")

    for col in feature_cols:
        val = raw_record.get(col, None)
        if (
            val is None
            or (isinstance(val, str) and val.strip() == "")
            or (isinstance(val, float) and math.isnan(val))
        ):
            cleaned[col] = np.nan if col in numeric_cols else None
            missing_fields.append(col)
            continue

        if col in numeric_cols:
            try:
                num_val = float(val)
                if math.isnan(num_val) or math.isinf(num_val):
                    raise ValueError("non-finite")
                cleaned[col] = num_val
            except (TypeError, ValueError):
                raise ValueError(
                    f"Numeric feature '{col}' received invalid value '{val}'."
                ) from None
        else:
            str_val = str(val).strip()
            cleaned[col] = str_val
            known = set((ref_cats.get(col) or {}).get("top_frequencies", {}).keys())
            if col in categorical_cols and known and str_val not in known:
                # Only treat as unseen if cardinality is tracked within top_frequencies
                cardinality = int((ref_cats.get(col) or {}).get("cardinality", len(known)))
                if cardinality <= len(known):
                    unseen_cats[col] = str_val

    return cleaned, missing_fields, unseen_cats, warnings, target_ignored


def run_predictions(
    db: Session,
    *,
    model_id: str,
    records: list[dict[str, Any]],
    source_type: str,
    ingestion_mode: str,
    model_version_id: str | None = None,
    scenario_config: dict[str, Any] | None = None,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> tuple[MonitoringBatchRecord, list[PredictionLogRecord]]:
    """Run verified inference on 1..N records, separating latency from batch duration."""
    if source_type not in {"production", "benchmark_replay", "simulated_drift"}:
        raise AppError("INVALID_SOURCE_TYPE", f"Unsupported source_type: {source_type}", 400)
    if not records:
        raise AppError("EMPTY_PAYLOAD", "At least one record is required for prediction.", 400)

    cfg = settings or get_settings()
    if len(records) > cfg.modelguard_max_upload_rows:
        raise AppError(
            "TOO_MANY_ROWS",
            f"Batch exceeds limit of {cfg.modelguard_max_upload_rows} rows.",
            status_code=400,
        )

    model, version = _resolve_model_and_version(db, model_id, model_version_id)
    pipeline = _get_verified_pipeline(version, cfg)
    feature_schema = json.loads(model.feature_schema_json)
    feature_cols: list[str] = feature_schema["feature_columns"]
    sensitive_cols: list[str] = json.loads(model.sensitive_columns_json)
    ref_stats = _load_reference_stats(version)

    batch_start = time.perf_counter()
    batch_id = uuid.uuid4().hex
    now_iso = _utc_now_iso()

    # Validate rows first; collect per-row failures separately from model errors
    valid_indices: list[int] = []
    valid_rows: list[dict[str, Any]] = []
    row_meta: list[dict[str, Any]] = []
    any_target_ignored = False

    for idx, raw in enumerate(records):
        ext_id = raw.get("external_row_id")
        try:
            cleaned, miss, unseen, warns, tgt_ignored = _validate_and_prepare_row(
                raw, feature_schema=feature_schema, ref_stats=ref_stats
            )
            any_target_ignored = any_target_ignored or tgt_ignored
            valid_indices.append(idx)
            valid_rows.append(cleaned)
            row_meta.append(
                {
                    "ok": True,
                    "cleaned": cleaned,
                    "missing": miss,
                    "unseen": unseen,
                    "warnings": warns,
                    "external_row_id": str(ext_id) if ext_id is not None else None,
                    "sensitive": {c: _sanitize_for_json(cleaned.get(c)) for c in sensitive_cols},
                }
            )
        except ValueError as exc:
            row_meta.append(
                {
                    "ok": False,
                    "error": str(exc),
                    "raw": {
                        k: _sanitize_for_json(v)
                        for k, v in raw.items()
                        if k != feature_schema["target_column"]
                    },
                    "external_row_id": str(ext_id) if ext_id is not None else None,
                }
            )

    # Create batch parent before prediction_logs (FK constraint)
    batch = MonitoringBatchRecord(
        id=batch_id,
        model_id=model.id,
        model_version_id=version.id,
        source_type=source_type,
        ingestion_mode=ingestion_mode,
        scenario_config_json=json.dumps(scenario_config or {}),
        total_rows_received=len(records),
        target_column_ignored=any_target_ignored,
        synthetic_labels_blocked=(source_type == "simulated_drift"),
        actor=actor,
        ingested_at=now_iso,
    )
    db.add(batch)
    db.flush()

    # Run inference cleanly on valid rows only
    preds_map: dict[int, dict[str, Any]] = {}
    latencies: list[float] = []
    if valid_rows:
        x_df = pd.DataFrame(valid_rows, columns=feature_cols)
        inf_start = time.perf_counter()
        if model.task_type == "regression":
            y_pred = pipeline.predict(x_df).astype(float)
            inf_total_ms = (time.perf_counter() - inf_start) * 1000.0
            per_row_ms = inf_total_ms / len(valid_rows)
            for pos, orig_idx in enumerate(valid_indices):
                preds_map[orig_idx] = {
                    "predicted_label": None,
                    "predicted_proba": None,
                    "predicted_value": round(float(y_pred[pos]), 6),
                    "latency_ms": round(per_row_ms, 4),
                }
                latencies.append(per_row_ms)
        else:
            proba_mat = pipeline.predict_proba(x_df)
            classes = [str(c) for c in pipeline.classes_]
            if model.task_type == "binary_classification":
                pos_str = str(model.positive_label)
                pos_idx = classes.index(pos_str) if pos_str in classes else len(classes) - 1
                neg_label = next((c for c in classes if c != pos_str), "0")
                thr = version.decision_threshold if version.decision_threshold is not None else 0.5
                inf_total_ms = (time.perf_counter() - inf_start) * 1000.0
                per_row_ms = inf_total_ms / len(valid_rows)
                for pos, orig_idx in enumerate(valid_indices):
                    p = float(proba_mat[pos, pos_idx])
                    lbl = pos_str if p >= thr else neg_label
                    preds_map[orig_idx] = {
                        "predicted_label": lbl,
                        "predicted_proba": round(p, 6),
                        "predicted_value": None,
                        "latency_ms": round(per_row_ms, 4),
                    }
                    latencies.append(per_row_ms)
            else:
                pred_cls = np.argmax(proba_mat, axis=1)
                inf_total_ms = (time.perf_counter() - inf_start) * 1000.0
                per_row_ms = inf_total_ms / len(valid_rows)
                for pos, orig_idx in enumerate(valid_indices):
                    cls_i = int(pred_cls[pos])
                    preds_map[orig_idx] = {
                        "predicted_label": classes[cls_i],
                        "predicted_proba": round(float(proba_mat[pos, cls_i]), 6),
                        "predicted_value": None,
                        "latency_ms": round(per_row_ms, 4),
                    }
                    latencies.append(per_row_ms)

    logs: list[PredictionLogRecord] = []
    succeeded = 0
    failed = 0
    miss_rows = 0
    unseen_rows = 0
    warn_rows = 0

    for idx, meta in enumerate(row_meta):
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        if meta["ok"]:
            cleaned_json = {k: _sanitize_for_json(v) for k, v in meta["cleaned"].items()}
            pred = preds_map[idx]
            if meta["missing"]:
                miss_rows += 1
            if meta["unseen"]:
                unseen_rows += 1
            if meta["warnings"] or meta["missing"] or meta["unseen"]:
                warn_rows += 1
            log = PredictionLogRecord(
                id=uuid.uuid4().hex,
                request_id=req_id,
                batch_id=batch.id,
                model_id=model.id,
                model_version_id=version.id,
                version_number=version.version_number,
                mlflow_version=version.mlflow_version,
                source_type=source_type,
                status="succeeded",
                error_message=None,
                external_row_id=meta["external_row_id"],
                input_hash=_hash_payload(cleaned_json),
                features_json=json.dumps(cleaned_json),
                sensitive_attrs_json=json.dumps(meta["sensitive"]),
                predicted_label=pred["predicted_label"],
                predicted_proba=pred["predicted_proba"],
                predicted_value=pred["predicted_value"],
                inference_latency_ms=pred["latency_ms"],
                missing_fields_json=json.dumps(meta["missing"]),
                unseen_categories_json=json.dumps(meta["unseen"]),
                schema_warnings_json=json.dumps(meta["warnings"]),
                created_at=_utc_now_iso(),
            )
            succeeded += 1
        else:
            failed += 1
            raw_json = meta["raw"]
            log = PredictionLogRecord(
                id=uuid.uuid4().hex,
                request_id=req_id,
                batch_id=batch.id,
                model_id=model.id,
                model_version_id=version.id,
                version_number=version.version_number,
                mlflow_version=version.mlflow_version,
                source_type=source_type,
                status="failed",
                error_message=meta["error"],
                external_row_id=meta["external_row_id"],
                input_hash=_hash_payload(raw_json),
                features_json=json.dumps(raw_json),
                sensitive_attrs_json="{}",
                inference_latency_ms=0.0,
                missing_fields_json="[]",
                unseen_categories_json="{}",
                schema_warnings_json=json.dumps([meta["error"]]),
                created_at=_utc_now_iso(),
            )
        db.add(log)
        logs.append(log)

    batch_ms = round((time.perf_counter() - batch_start) * 1000.0, 2)
    batch.succeeded_count = succeeded
    batch.failed_count = failed
    batch.missing_value_rows = miss_rows
    batch.unseen_category_rows = unseen_rows
    batch.schema_warning_rows = warn_rows
    batch.avg_inference_latency_ms = round(float(np.mean(latencies)), 4) if latencies else 0.0
    batch.p95_inference_latency_ms = (
        round(float(np.quantile(latencies, 0.95)), 4) if latencies else 0.0
    )
    batch.batch_processing_ms = batch_ms

    db.add(
        AuditLogRecord(
            actor=actor,
            action="monitoring.batch_ingested",
            resource_type="monitoring_batch",
            resource_id=batch.id,
            model_id=model.id,
            payload_json=json.dumps(
                {
                    "source_type": source_type,
                    "ingestion_mode": ingestion_mode,
                    "total_rows": len(records),
                    "succeeded": succeeded,
                    "failed": failed,
                    "model_version_id": version.id,
                    "batch_processing_ms": batch_ms,
                }
            ),
            created_at=_utc_now_iso(),
        )
    )
    db.commit()
    db.refresh(batch)

    event_broker.publish(
        model.id,
        "batch_completed",
        {
            "batch_id": batch.id,
            "model_id": model.id,
            "model_version_id": version.id,
            "version_number": version.version_number,
            "source_type": source_type,
            "ingestion_mode": ingestion_mode,
            "succeeded_count": succeeded,
            "failed_count": failed,
            "avg_inference_latency_ms": batch.avg_inference_latency_ms,
            "batch_processing_ms": batch_ms,
            "ingested_at": batch.ingested_at,
        },
    )
    return batch, logs


def run_csv_batch_prediction(
    db: Session,
    *,
    model_id: str,
    filename: str,
    raw_bytes: bytes,
    source_type: str = "production",
    model_version_id: str | None = None,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> tuple[MonitoringBatchRecord, list[PredictionLogRecord]]:
    cfg = settings or get_settings()
    if not filename.lower().endswith(".csv"):
        raise AppError("INVALID_FILE_TYPE", "Only .csv batch files are allowed.", 400)
    if not raw_bytes:
        raise AppError("EMPTY_FILE", "Uploaded CSV batch file is empty.", 400)
    if len(raw_bytes) > cfg.modelguard_max_upload_mb * 1024 * 1024:
        raise AppError(
            "FILE_TOO_LARGE",
            f"CSV exceeds max upload size of {cfg.modelguard_max_upload_mb} MB.",
            status_code=413,
        )
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except Exception as exc:
        raise AppError("MALFORMED_CSV", f"Unable to parse CSV: {exc}", 400) from exc
    if df.empty:
        raise AppError("EMPTY_FILE", "Uploaded CSV contains zero rows.", 400)

    records = df.where(pd.notna(df), None).to_dict(orient="records")
    return run_predictions(
        db,
        model_id=model_id,
        records=records,
        source_type=source_type,
        ingestion_mode="csv_batch",
        model_version_id=model_version_id,
        scenario_config={"filename": Path(filename).name},
        actor=actor,
        settings=cfg,
    )


def _apply_physically_valid_drift(
    df: pd.DataFrame,
    *,
    feature_schema: dict[str, Any],
    ref_stats: dict[str, Any],
    severity: str,
    shift_types: list[str],
    seed: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply reproducible, physically & logically bounded drift transforms."""
    rng = np.random.default_rng(seed)
    shifted = df.copy()
    applied: list[dict[str, Any]] = []
    mag = SHIFT_MAGNITUDE[severity]
    num_cols: list[str] = feature_schema["numeric_features"]
    cat_cols: list[str] = feature_schema["categorical_features"]

    if mag == 0.0:
        return shifted, applied

    if "numeric_shift" in shift_types and num_cols:
        # Pick up to 3 numeric features deterministically
        chosen = num_cols[:3]
        for col in chosen:
            col_stats = ref_stats.get("numeric", {}).get(col, {})
            std = float(col_stats.get("std", 0.0)) or float(
                pd.to_numeric(shifted[col], errors="coerce").std(ddof=0) or 1.0
            )
            delta = mag * std
            vals = pd.to_numeric(shifted[col], errors="coerce").to_numpy(dtype=float)
            new_vals = vals + delta

            low_col = col.lower()
            if low_col in HARD_BOUNDS:
                lo, hi = HARD_BOUNDS[low_col]
                new_vals = np.clip(new_vals, lo, hi)
            elif any(hint in low_col for hint in NON_NEGATIVE_HINTS):
                new_vals = np.clip(new_vals, 0.0, None)

            if any(hint == low_col for hint in INTEGER_LIKE_HINTS):
                new_vals = np.round(new_vals)

            shifted[col] = new_vals
            applied.append(
                {
                    "type": "numeric_shift",
                    "feature": col,
                    "delta_approx": round(delta, 4),
                    "severity": severity,
                }
            )

    if "missingness_spike" in shift_types and num_cols:
        rate = min(0.35, 0.08 + 0.12 * mag)
        col = num_cols[min(1, len(num_cols) - 1)]
        mask = rng.random(len(shifted)) < rate
        shifted.loc[mask, col] = np.nan
        applied.append(
            {
                "type": "missingness_spike",
                "feature": col,
                "injected_missing_rate": round(float(mask.mean()), 4),
            }
        )

    if "unseen_category" in shift_types and cat_cols:
        rate = min(0.30, 0.06 + 0.10 * mag)
        col = cat_cols[0]
        mask = rng.random(len(shifted)) < rate
        shifted.loc[mask, col] = "__NEW_CATEGORY_SIM__"
        applied.append(
            {
                "type": "unseen_category",
                "feature": col,
                "injected_unseen_rate": round(float(mask.mean()), 4),
            }
        )

    return shifted, applied


def run_controlled_replay(
    db: Session,
    *,
    model_id: str,
    sample_size: int = 100,
    severity: str = "none",
    shift_types: list[str] | None = None,
    attach_benchmark_labels: bool = False,
    random_seed: int = 42,
    model_version_id: str | None = None,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Replay held-out monitoring_pool rows with optional physically valid synthetic drift.

    CRITICAL SAFEGUARDS:
    - Never touches locked_test_set.
    - Unmodified replay uses source_type="benchmark_replay" (may optionally attach true labels).
    - Modified replay uses source_type="simulated_drift" and REFUSES to attach unchanged
      historical labels as verified real-world outcomes.
    """
    if severity not in SHIFT_MAGNITUDE:
        raise AppError("INVALID_SEVERITY", f"Unknown severity: {severity}", 400)

    cfg = settings or get_settings()
    model, version = _resolve_model_and_version(db, model_id, model_version_id)
    dataset = db.query(DatasetRecord).filter(DatasetRecord.id == model.dataset_id).first()
    if dataset is None:
        raise AppError("DATASET_NOT_FOUND", "Bound dataset not found.", 404)

    pool_df = load_split_dataframe(dataset, "monitoring_pool")
    n_take = min(sample_size, len(pool_df))
    sampled = pool_df.sample(n=n_take, random_state=random_seed).reset_index(drop=True)

    target_col = dataset.target_column
    # Extract true labels separately — NEVER pass into prediction pipeline!
    historical_labels = sampled[target_col].tolist() if target_col in sampled.columns else []
    feature_only = sampled.drop(columns=[target_col], errors="ignore")

    feature_schema = json.loads(model.feature_schema_json)
    ref_stats = _load_reference_stats(version)
    is_drift = severity != "none"
    active_shifts = (
        shift_types if shift_types is not None else (["numeric_shift"] if is_drift else [])
    )

    if is_drift:
        feature_only, applied_transforms = _apply_physically_valid_drift(
            feature_only,
            feature_schema=feature_schema,
            ref_stats=ref_stats,
            severity=severity,
            shift_types=active_shifts,
            seed=random_seed,
        )
        source_type = "simulated_drift"
    else:
        applied_transforms = []
        source_type = "benchmark_replay"

    records = feature_only.where(pd.notna(feature_only), None).to_dict(orient="records")
    for i, rec in enumerate(records):
        rec["external_row_id"] = f"pool_{random_seed}_{i}"

    scenario_cfg = {
        "severity": severity,
        "shift_types": active_shifts,
        "random_seed": random_seed,
        "sample_size": n_take,
        "pool_source": "monitoring_pool",
        "applied_transforms": applied_transforms,
    }
    batch, logs = run_predictions(
        db,
        model_id=model.id,
        records=records,
        source_type=source_type,
        ingestion_mode="replay",
        model_version_id=version.id,
        scenario_config=scenario_cfg,
        actor=actor,
        settings=cfg,
    )

    labels_attached = 0
    labels_blocked_reason: str | None = None
    if attach_benchmark_labels:
        if is_drift:
            # Never treat unchanged historical labels after synthetic feature changes as verified!
            labels_blocked_reason = (
                "Historical labels were NOT attached because synthetic drift modified input "
                "features. Unchanged historical labels cannot be treated as verified real outcomes."
            )
        elif historical_labels:
            label_rows = [
                {
                    "prediction_id": log.id,
                    "true_label": str(historical_labels[i]),
                    "label_source": "benchmark_monitoring_pool",
                }
                for i, log in enumerate(logs)
                if log.status == "succeeded"
            ]
            attach_res = attach_ground_truth_labels(
                db,
                model_id=model.id,
                items=label_rows,
                allow_correction=False,
                reason="Verified held-out monitoring_pool benchmark replay labels.",
                actor=actor,
            )
            labels_attached = attach_res["attached_count"]

    return {
        "batch_id": batch.id,
        "source_type": source_type,
        "sample_size": n_take,
        "succeeded_count": batch.succeeded_count,
        "failed_count": batch.failed_count,
        "applied_transforms": applied_transforms,
        "labels_attached": labels_attached,
        "labels_blocked_reason": labels_blocked_reason,
    }


def attach_ground_truth_labels(
    db: Session,
    *,
    model_id: str,
    items: list[dict[str, str]],
    allow_correction: bool = False,
    reason: str = "",
    actor: str = "local-dev",
) -> dict[str, Any]:
    """Attach delayed ground-truth labels with duplicate prevention & auditable corrections."""
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)

    attached = 0
    corrected = 0
    rejected_duplicates = 0
    rejected_synthetic = 0
    rejected_invalid = 0
    errors: list[dict[str, str]] = []
    now_iso = _utc_now_iso()

    seen_in_request: set[str] = set()
    for item in items:
        pid = str(item.get("prediction_id", "")).strip()
        raw_label = str(item.get("true_label", "")).strip()
        label_source = (
            str(item.get("label_source", "delayed_verified")).strip() or "delayed_verified"
        )

        if not pid or not raw_label:
            rejected_invalid += 1
            errors.append({"prediction_id": pid, "reason": "Missing prediction_id or true_label."})
            continue
        if pid in seen_in_request:
            rejected_duplicates += 1
            errors.append({"prediction_id": pid, "reason": "Duplicate prediction_id in request."})
            continue
        seen_in_request.add(pid)

        pred = (
            db.query(PredictionLogRecord)
            .filter(PredictionLogRecord.id == pid, PredictionLogRecord.model_id == model_id)
            .first()
        )
        if pred is None:
            rejected_invalid += 1
            errors.append({"prediction_id": pid, "reason": "Prediction ID not found for model."})
            continue
        if pred.status != "succeeded":
            rejected_invalid += 1
            errors.append({"prediction_id": pid, "reason": "Cannot label a failed prediction."})
            continue
        if pred.source_type == "simulated_drift":
            rejected_synthetic += 1
            errors.append(
                {
                    "prediction_id": pid,
                    "reason": ("Blocked: cannot attach verified label to simulated_drift record."),
                }
            )
            continue

        true_val: float | None = None
        if model.task_type == "regression":
            try:
                true_val = float(raw_label)
                if math.isnan(true_val) or math.isinf(true_val):
                    raise ValueError("non-finite")
            except ValueError:
                rejected_invalid += 1
                errors.append(
                    {
                        "prediction_id": pid,
                        "reason": f"Regression label must be numeric: {raw_label}",
                    }
                )
                continue

        existing = (
            db.query(GroundTruthLabelRecord)
            .filter(GroundTruthLabelRecord.prediction_id == pid)
            .first()
        )
        if existing is not None:
            if not allow_correction:
                rejected_duplicates += 1
                errors.append(
                    {
                        "prediction_id": pid,
                        "reason": (
                            "Label exists. Enable auditable correction with a reason to revise."
                        ),
                    }
                )
                continue
            if len(reason.strip()) < 3:
                rejected_invalid += 1
                errors.append(
                    {
                        "prediction_id": pid,
                        "reason": "Audit reason (min 3 chars) required for label correction.",
                    }
                )
                continue
            prev = existing.true_label
            existing.true_label = raw_label
            existing.true_value = true_val
            existing.label_source = label_source
            existing.revision_count += 1
            existing.labeled_by = actor
            existing.updated_at = now_iso
            db.add(
                LabelRevisionLogRecord(
                    prediction_id=pid,
                    model_id=model_id,
                    previous_label=prev,
                    new_label=raw_label,
                    action="corrected",
                    reason=reason.strip(),
                    actor=actor,
                    created_at=now_iso,
                )
            )
            corrected += 1
        else:
            db.add(
                GroundTruthLabelRecord(
                    prediction_id=pid,
                    true_label=raw_label,
                    true_value=true_val,
                    label_source=label_source,
                    revision_count=1,
                    verified=True,
                    labeled_by=actor,
                    labeled_at=now_iso,
                    updated_at=now_iso,
                )
            )
            db.add(
                LabelRevisionLogRecord(
                    prediction_id=pid,
                    model_id=model_id,
                    previous_label=None,
                    new_label=raw_label,
                    action="attached",
                    reason=reason.strip() or "Initial ground-truth label attached.",
                    actor=actor,
                    created_at=now_iso,
                )
            )
            attached += 1

    db.commit()
    if attached or corrected:
        event_broker.publish(
            model_id,
            "labels_updated",
            {
                "model_id": model_id,
                "attached_count": attached,
                "corrected_count": corrected,
                "rejected_duplicates": rejected_duplicates,
                "rejected_synthetic": rejected_synthetic,
            },
        )
    return {
        "attached_count": attached,
        "corrected_count": corrected,
        "rejected_duplicates": rejected_duplicates,
        "rejected_synthetic": rejected_synthetic,
        "rejected_invalid": rejected_invalid,
        "errors": errors[:25],
    }


def compute_monitoring_summary(
    db: Session,
    *,
    model_id: str,
    model_version_id: str | None = None,
    source_type: str | None = None,
    window_label: str = "all",
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Compute real live monitoring KPIs, distributions & label-gated performance."""
    model = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if model is None:
        raise AppError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.", 404)

    q = db.query(PredictionLogRecord).filter(PredictionLogRecord.model_id == model_id)
    bq = db.query(MonitoringBatchRecord).filter(MonitoringBatchRecord.model_id == model_id)
    if model_version_id:
        q = q.filter(PredictionLogRecord.model_version_id == model_version_id)
        bq = bq.filter(MonitoringBatchRecord.model_version_id == model_version_id)
    if source_type and source_type != "all":
        q = q.filter(PredictionLogRecord.source_type == source_type)
        bq = bq.filter(MonitoringBatchRecord.source_type == source_type)

    now = as_of or datetime.now(UTC)
    cutoff = window_cutoff(window_label, now)
    q = q.filter(PredictionLogRecord.created_at <= now.isoformat())
    bq = bq.filter(MonitoringBatchRecord.ingested_at <= now.isoformat())
    if cutoff:
        q = q.filter(PredictionLogRecord.created_at >= cutoff)
        bq = bq.filter(MonitoringBatchRecord.ingested_at >= cutoff)

    preds = q.order_by(PredictionLogRecord.created_at.desc()).all()
    batches = bq.order_by(MonitoringBatchRecord.ingested_at.desc()).all()

    total = len(preds)
    succeeded = [p for p in preds if p.status == "succeeded"]
    failed = [p for p in preds if p.status == "failed"]

    latencies = [p.inference_latency_ms for p in succeeded]
    batch_durations = [b.batch_processing_ms for b in batches if b.batch_processing_ms > 0]

    # Source breakdown across unfiltered-by-source query or active set
    source_counts = {"production": 0, "benchmark_replay": 0, "simulated_drift": 0}
    for p in preds:
        if p.source_type in source_counts:
            source_counts[p.source_type] += 1

    # Missing & unseen counts
    missing_rows = sum(1 for p in succeeded if json.loads(p.missing_fields_json))
    unseen_rows = sum(1 for p in succeeded if json.loads(p.unseen_categories_json))

    # Ground-truth eligible rows strictly EXCLUDE simulated_drift!
    eligible_for_labels = [p for p in succeeded if p.source_type != "simulated_drift"]
    pred_ids = [p.id for p in eligible_for_labels]
    labels_by_pid: dict[str, GroundTruthLabelRecord] = {}
    if pred_ids:
        for lbl in (
            db.query(GroundTruthLabelRecord)
            .filter(
                GroundTruthLabelRecord.prediction_id.in_(pred_ids),
                GroundTruthLabelRecord.verified.is_(True),
            )
            .all()
        ):
            labels_by_pid[lbl.prediction_id] = lbl

    matched_pairs = [(p, labels_by_pid[p.id]) for p in eligible_for_labels if p.id in labels_by_pid]
    labeled_count = len(matched_pairs)
    eligible_count = len(eligible_for_labels)
    coverage_pct = round((labeled_count / eligible_count) * 100.0, 2) if eligible_count else 0.0

    # Performance computed ONLY from valid matched verified labels
    live_performance: dict[str, Any] = {
        "status": "pending_labels",
        "evaluated_count": labeled_count,
        "eligible_count": eligible_count,
        "label_coverage_pct": coverage_pct,
        "metrics": None,
        "model_error_count": None,
        "model_error_rate_pct": None,
    }

    if labeled_count > 0:
        if model.task_type == "regression":
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

            y_true = np.array([float(lbl.true_value) for _, lbl in matched_pairs], dtype=float)
            y_pred = np.array([float(p.predicted_value) for p, _ in matched_pairs], dtype=float)
            residuals = y_true - y_pred
            live_performance["status"] = "evaluated"
            live_performance["metrics"] = {
                "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
                "r2": round(float(r2_score(y_true, y_pred)), 4) if labeled_count >= 2 else None,
                "residual_mean": round(float(np.mean(residuals)), 4),
            }
        else:
            from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

            y_true_str = [str(lbl.true_label) for _, lbl in matched_pairs]
            y_pred_str = [str(p.predicted_label) for p, _ in matched_pairs]
            wrong_count = sum(1 for yt, yp in zip(y_true_str, y_pred_str, strict=True) if yt != yp)
            metrics_dict: dict[str, Any] = {
                "accuracy": round(float(accuracy_score(y_true_str, y_pred_str)), 4),
            }
            if model.task_type == "binary_classification":
                pos_str = str(model.positive_label)
                yb = np.array([1 if yt == pos_str else 0 for yt in y_true_str])
                yp_b = np.array([1 if yp == pos_str else 0 for yp in y_pred_str])
                proba = np.array([float(p.predicted_proba or 0.0) for p, _ in matched_pairs])
                metrics_dict["f1"] = round(float(f1_score(yb, yp_b, zero_division=0)), 4)
                metrics_dict["brier_score"] = round(float(brier_score_loss(yb, proba)), 4)
                metrics_dict["roc_auc"] = (
                    round(float(roc_auc_score(yb, proba)), 4) if len(np.unique(yb)) == 2 else None
                )
            else:
                metrics_dict["f1_macro"] = round(
                    float(f1_score(y_true_str, y_pred_str, average="macro", zero_division=0)), 4
                )
            live_performance["status"] = "evaluated"
            live_performance["metrics"] = metrics_dict
            live_performance["model_error_count"] = wrong_count
            live_performance["model_error_rate_pct"] = round(
                (wrong_count / labeled_count) * 100.0, 2
            )

    # Prediction distribution histogram (works for classification probabilities & regression values)
    distribution: list[dict[str, Any]] = []
    if succeeded:
        if model.task_type == "regression":
            vals = np.array(
                [float(p.predicted_value) for p in succeeded if p.predicted_value is not None]
            )
            if len(vals) > 0:
                counts, edges = np.histogram(vals, bins=min(10, max(3, len(vals) // 5 or 3)))
                for i, c in enumerate(counts):
                    distribution.append(
                        {"bin": f"{edges[i]:.2f}–{edges[i + 1]:.2f}", "count": int(c)}
                    )
        elif model.task_type == "binary_classification":
            probs = np.array(
                [float(p.predicted_proba) for p in succeeded if p.predicted_proba is not None]
            )
            if len(probs) > 0:
                counts, edges = np.histogram(probs, bins=np.linspace(0.0, 1.0, 11))
                for i, c in enumerate(counts):
                    distribution.append(
                        {"bin": f"{edges[i]:.1f}–{edges[i + 1]:.1f}", "count": int(c)}
                    )
        else:
            vc = pd.Series([p.predicted_label for p in succeeded]).value_counts()
            distribution = [{"bin": str(k), "count": int(v)} for k, v in vc.items()]

    # Throughput estimate (predictions per minute across span)
    throughput_per_min = 0.0
    if len(preds) >= 2:
        times = [datetime.fromisoformat(p.created_at).astimezone(UTC).timestamp() for p in preds]
        span_sec = max(1.0, max(times) - min(times))
        throughput_per_min = round((len(preds) / span_sec) * 60.0, 2)

    return {
        "model_id": model.id,
        "task_type": model.task_type,
        "total_predictions": total,
        "succeeded_count": len(succeeded),
        "prediction_failure_count": len(failed),
        "prediction_failure_rate_pct": round((len(failed) / total) * 100.0, 2) if total else 0.0,
        "missing_value_rows": missing_rows,
        "unseen_category_rows": unseen_rows,
        "inference_latency_ms": {
            "p50": round(float(np.quantile(latencies, 0.50)), 4) if latencies else 0.0,
            "p95": round(float(np.quantile(latencies, 0.95)), 4) if latencies else 0.0,
            "p99": round(float(np.quantile(latencies, 0.99)), 4) if latencies else 0.0,
            "avg": round(float(np.mean(latencies)), 4) if latencies else 0.0,
        },
        "batch_processing_ms": {
            "avg": round(float(np.mean(batch_durations)), 2) if batch_durations else 0.0,
            "latest": round(float(batch_durations[0]), 2) if batch_durations else 0.0,
        },
        "throughput_per_min": throughput_per_min,
        "source_breakdown": source_counts,
        "live_performance": live_performance,
        "prediction_distribution": distribution,
        "batches_count": len(batches),
    }
