"""Dataset ingestion, validation, leakage-free splitting, and verified benchmark loaders."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any
from urllib.error import URLError

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.errors import AppError
from app.core.hashing import canonical_row_hashes, resolve_safe_path, sha256_file, sha256_json
from app.db.models import AuditLogRecord, DatasetRecord

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "credit_default": {
        "name": "Credit Default Risk (UCI)",
        "slug": "credit-default-risk",
        "source_reference": (
            "OpenML ID 42477 / UCI Default of Credit Card Clients (I. C. Yeh, 2009)"
        ),
        "license": "CC BY 4.0",
        "task_type": "binary_classification",
        "target_column": "target",
        "positive_label": "1",
        "sensitive_columns": ["SEX", "age_group"],
        "openml_data_id": 42477,
    },
    "adult_income": {
        "name": "Adult Census Income (UCI)",
        "slug": "adult-census-income",
        "source_reference": "OpenML ID 1590 / UCI Census Income (Barry Becker, 1994)",
        "license": "CC BY 4.0",
        "task_type": "binary_classification",
        "target_column": "target",
        "positive_label": "1",
        "sensitive_columns": ["sex", "race", "age_group"],
        "openml_data_id": 1590,
    },
    "california_housing": {
        "name": "California Housing (StatLib)",
        "slug": "california-housing",
        "source_reference": "sklearn.datasets.fetch_california_housing (Pace & Barry, 1997)",
        "license": "StatLib public research data; scikit-learn loader BSD-3-Clause",
        "task_type": "regression",
        "target_column": "MedHouseVal",
        "positive_label": None,
        "sensitive_columns": [],
        "openml_data_id": None,
    },
}


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:80] or "dataset"


def _resolve_dir(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = BACKEND_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _age_bucket(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.cut(
        numeric,
        bins=[0, 29, 44, 59, 200],
        labels=["18-29", "30-44", "45-59", "60+"],
        include_lowest=True,
    ).astype(str)


def load_benchmark_dataframe(key: str, raw_data_dir: Path) -> pd.DataFrame:
    """Fetch and reproducibly cache one of the 3 verified benchmark datasets."""
    import os

    import certifi
    from sklearn.datasets import fetch_california_housing, fetch_openml

    # macOS Framework Python lacks system CA symlink; point TLS verification to certifi bundle
    # (never disables certificate verification).
    if not os.environ.get("SSL_CERT_FILE"):
        os.environ["SSL_CERT_FILE"] = certifi.where()

    cache_path = resolve_safe_path(raw_data_dir, f"{key}.parquet")
    if cache_path.is_file():
        return pd.read_parquet(cache_path)

    if key == "credit_default":
        bunch = fetch_openml(
            data_id=42477, as_frame=True, parser="auto", data_home=str(raw_data_dir)
        )
        df = bunch.frame.copy()
        target_col = bunch.target_names[0] if bunch.target_names else df.columns[-1]
        df["target"] = pd.to_numeric(df[target_col], errors="coerce").astype("Int64")
        if target_col != "target":
            df = df.drop(columns=[target_col])
        # Drop pure row identifier if present
        for id_col in ("ID", "id"):
            if id_col in df.columns:
                df = df.drop(columns=[id_col])
        if "AGE" in df.columns:
            df["age_group"] = _age_bucket(df["AGE"])
        elif "x5" in df.columns:
            # Some OpenML revisions encode anonymized column names x1..x23
            df["age_group"] = _age_bucket(df["x5"])
            if "x2" in df.columns:
                df["SEX"] = df["x2"].astype(str)
        if "SEX" in df.columns:
            df["SEX"] = df["SEX"].astype(str)
        df = df.dropna(subset=["target"]).copy()
        df["target"] = df["target"].astype(int)

    elif key == "adult_income":
        bunch = fetch_openml(
            data_id=1590, as_frame=True, parser="auto", data_home=str(raw_data_dir)
        )
        df = bunch.frame.copy()
        target_col = bunch.target_names[0] if bunch.target_names else "class"
        raw_target = df[target_col].astype(str).str.strip().str.rstrip(".")
        df["target"] = (raw_target == ">50K").astype(int)
        if target_col != "target":
            df = df.drop(columns=[target_col])
        if "age" in df.columns:
            df["age_group"] = _age_bucket(df["age"])
        for cat_col in df.select_dtypes(include=["category", "object"]).columns:
            df[cat_col] = df[cat_col].astype("string").str.strip()
            df[cat_col] = df[cat_col].replace("?", pd.NA)

    elif key == "california_housing":
        bunch = fetch_california_housing(as_frame=True, data_home=str(raw_data_dir))
        df = bunch.frame.copy()
        df["MedHouseVal"] = pd.to_numeric(df["MedHouseVal"], errors="coerce")
        df = df.dropna(subset=["MedHouseVal"]).copy()

    else:
        raise AppError("UNKNOWN_BENCHMARK", f"Unknown benchmark key: {key}", status_code=404)

    # Convert pandas nullable string/category dtypes cleanly for parquet
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("object")
        elif pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("object")

    df.to_parquet(cache_path, index=False)
    return df


def _validate_target_and_task(
    df: pd.DataFrame,
    *,
    task_type: str,
    target_column: str,
    positive_label: str | None,
) -> tuple[pd.DataFrame, str | None, int]:
    if target_column not in df.columns:
        raise AppError(
            "MISSING_TARGET_COLUMN",
            f"Target column '{target_column}' was not found in dataset columns.",
            status_code=400,
        )

    missing_target = int(df[target_column].isna().sum())
    cleaned = df.dropna(subset=[target_column]).copy()
    if len(cleaned) < 40:
        raise AppError(
            "INSUFFICIENT_ROWS",
            f"Dataset requires at least 40 valid labeled rows (found {len(cleaned)}).",
            status_code=400,
        )

    resolved_positive: str | None = positive_label
    if task_type in {"binary_classification", "multiclass_classification"}:
        n_unique = int(cleaned[target_column].nunique(dropna=True))
        if n_unique < 2:
            raise AppError(
                "CONSTANT_TARGET",
                "Classification target must contain at least 2 distinct classes.",
                status_code=400,
            )
        if task_type == "binary_classification" and n_unique != 2:
            raise AppError(
                "INVALID_BINARY_TARGET",
                f"Binary classification expects exactly 2 classes (found {n_unique}).",
                status_code=400,
            )
        if task_type == "multiclass_classification" and n_unique > 20:
            raise AppError(
                "HIGH_CARDINALITY_TARGET",
                f"Multiclass target exceeds maximum of 20 classes (found {n_unique}).",
                status_code=400,
            )
        unique_str = sorted(str(v) for v in cleaned[target_column].dropna().unique())
        if task_type == "binary_classification":
            if resolved_positive is None or str(resolved_positive) not in unique_str:
                resolved_positive = unique_str[-1]
    elif task_type == "regression":
        numeric_y = pd.to_numeric(cleaned[target_column], errors="coerce")
        if numeric_y.isna().any():
            raise AppError(
                "NON_NUMERIC_REGRESSION_TARGET",
                "Regression target column must contain strictly numeric values.",
                status_code=400,
            )
        if float(numeric_y.std(ddof=0)) == 0.0:
            raise AppError(
                "CONSTANT_TARGET",
                "Regression target has zero variance.",
                status_code=400,
            )
        cleaned[target_column] = numeric_y.astype(float)
        resolved_positive = None
    else:
        raise AppError(
            "UNSUPPORTED_TASK_TYPE",
            f"Unsupported task type: {task_type}",
            status_code=400,
        )

    return cleaned, resolved_positive, missing_target


def _profile_schema_and_quality(
    df: pd.DataFrame,
    *,
    target_column: str,
    entity_column: str | None,
    timestamp_column: str | None,
    sensitive_columns: list[str],
    task_type: str,
    duplicates_removed: int,
    missing_target_dropped: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    excluded = {target_column}
    if entity_column:
        excluded.add(entity_column)
    if timestamp_column:
        excluded.add(timestamp_column)

    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise AppError(
            "NO_FEATURE_COLUMNS",
            "Dataset contains no input feature columns after excluding target/entity/timestamp.",
            status_code=400,
        )

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    missing_rates: dict[str, float] = {}
    warnings: list[str] = []

    for col in feature_cols:
        miss_rate = float(df[col].isna().mean())
        missing_rates[col] = round(miss_rate, 6)
        if miss_rate > 0.3:
            warnings.append(f"High missingness ({miss_rate:.1%}) in feature '{col}'.")
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_features.append(col)
            # Potential leakage warning on near-perfect correlation
            if task_type == "regression":
                corr = df[col].corr(df[target_column])
            else:
                y_num = pd.factorize(df[target_column])[0]
                corr = df[col].corr(pd.Series(y_num, index=df.index))
            if pd.notna(corr) and abs(float(corr)) > 0.98:
                warnings.append(
                    f"Possible leakage: '{col}' has |corr|={abs(float(corr)):.3f} with target."
                )
        else:
            categorical_features.append(col)
            n_uniq = int(df[col].nunique(dropna=True))
            if n_uniq == len(df) and len(df) > 20:
                warnings.append(
                    f"'{col}' has unique values for every row — verify it is not an ID column."
                )

    schema = {
        "feature_columns": feature_cols,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target_column": target_column,
        "entity_column": entity_column,
        "timestamp_column": timestamp_column,
        "sensitive_columns": sensitive_columns,
    }
    quality = {
        "duplicates_removed": duplicates_removed,
        "missing_target_dropped": missing_target_dropped,
        "missing_rates": missing_rates,
        "high_missing_columns": [k for k, v in missing_rates.items() if v > 0.3],
        "leakage_warnings": warnings,
        "total_features": len(feature_cols),
    }
    return schema, quality


def split_dataframe_leakage_free(
    df: pd.DataFrame,
    *,
    task_type: str,
    target_column: str,
    entity_column: str | None = None,
    timestamp_column: str | None = None,
    random_seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], str, dict[str, Any]]:
    """Split dataset into train (60%), val (15%), locked_test (10%), monitoring_pool (15%).

    Priority order prevents leakage across records, entities, and time:
    1. Strict chronological split when timestamp_column is specified.
    2. Entity-grouped split (GroupShuffleSplit) when entity_column is specified.
    3. Stratified (classification) or quantile-binned (regression) seeded split otherwise.
    """
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    work = df.reset_index(drop=True).copy()
    n = len(work)
    if n < 40:
        raise AppError("INSUFFICIENT_ROWS", "At least 40 rows required for 4-way split.", 400)

    if timestamp_column and timestamp_column in work.columns:
        ts = pd.to_datetime(work[timestamp_column], errors="coerce")
        if ts.isna().any():
            raise AppError(
                "INVALID_TIMESTAMP_COLUMN",
                f"Timestamp column '{timestamp_column}' contains unparseable values.",
                status_code=400,
            )
        work = work.assign(_sort_ts=ts).sort_values("_sort_ts", kind="mergesort")
        work = work.drop(columns=["_sort_ts"]).reset_index(drop=True)
        i1 = int(n * 0.60)
        i2 = int(n * 0.75)
        i3 = int(n * 0.85)
        splits = {
            "train": work.iloc[:i1].reset_index(drop=True),
            "val": work.iloc[i1:i2].reset_index(drop=True),
            "locked_test": work.iloc[i2:i3].reset_index(drop=True),
            "monitoring_pool": work.iloc[i3:].reset_index(drop=True),
        }
        strategy = "temporal_chronological"

    elif entity_column and entity_column in work.columns:
        groups = work[entity_column].astype(str)
        if groups.nunique() < 8:
            raise AppError(
                "INSUFFICIENT_GROUPS",
                "Entity-grouped split requires at least 8 unique entities.",
                status_code=400,
            )
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=random_seed)
        train_idx, hold_idx = next(gss1.split(work, groups=groups))
        hold_df = work.iloc[hold_idx].reset_index(drop=True)
        hold_groups = hold_df[entity_column].astype(str)

        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.625, random_state=random_seed)
        val_rel, rem_rel = next(gss2.split(hold_df, groups=hold_groups))
        rem_df = hold_df.iloc[rem_rel].reset_index(drop=True)
        rem_groups = rem_df[entity_column].astype(str)

        gss3 = GroupShuffleSplit(n_splits=1, test_size=0.60, random_state=random_seed)
        test_rel, mon_rel = next(gss3.split(rem_df, groups=rem_groups))

        splits = {
            "train": work.iloc[train_idx].reset_index(drop=True),
            "val": hold_df.iloc[val_rel].reset_index(drop=True),
            "locked_test": rem_df.iloc[test_rel].reset_index(drop=True),
            "monitoring_pool": rem_df.iloc[mon_rel].reset_index(drop=True),
        }
        strategy = "entity_grouped"
        # Verify zero entity leakage across every pair of splits
        keys = list(splits.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                g_i = set(splits[keys[i]][entity_column].astype(str))
                g_j = set(splits[keys[j]][entity_column].astype(str))
                overlap = g_i & g_j
                if overlap:
                    raise AssertionError(
                        f"Entity leakage detected between {keys[i]} and {keys[j]}: {len(overlap)}"
                    )
    else:
        if task_type in {"binary_classification", "multiclass_classification"}:
            strat: pd.Series | None = work[target_column].astype(str)
            if strat.value_counts().min() < 4:
                strat = None
            strategy = "stratified_random" if strat is not None else "random_seeded"
        else:
            try:
                strat = pd.qcut(work[target_column], q=5, labels=False, duplicates="drop")
                if strat.value_counts().min() < 4:
                    strat = None
            except ValueError:
                strat = None
            strategy = "quantile_stratified_random" if strat is not None else "random_seeded"

        train_df, hold_df = train_test_split(
            work, test_size=0.40, random_state=random_seed, stratify=strat
        )
        hold_strat = None
        if strat is not None:
            cand = strat.loc[hold_df.index]
            if cand.value_counts().min() >= 3:
                hold_strat = cand
        val_df, rem_df = train_test_split(
            hold_df, test_size=0.625, random_state=random_seed, stratify=hold_strat
        )
        rem_strat = None
        if strat is not None:
            cand2 = strat.loc[rem_df.index]
            if cand2.value_counts().min() >= 2:
                rem_strat = cand2
        test_df, mon_df = train_test_split(
            rem_df, test_size=0.60, random_state=random_seed, stratify=rem_strat
        )
        splits = {
            "train": train_df.reset_index(drop=True),
            "val": val_df.reset_index(drop=True),
            "locked_test": test_df.reset_index(drop=True),
            "monitoring_pool": mon_df.reset_index(drop=True),
        }

    # Verify zero canonical row-hash overlap across all split pairs
    hash_sets = {name: set(canonical_row_hashes(part)) for name, part in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = hash_sets[names[i]] & hash_sets[names[j]]
            if overlap:
                raise AssertionError(
                    f"Duplicate row leakage detected between {names[i]} and {names[j]}"
                )

    summary = {
        "train_rows": len(splits["train"]),
        "val_rows": len(splits["val"]),
        "locked_test_rows": len(splits["locked_test"]),
        "monitoring_pool_rows": len(splits["monitoring_pool"]),
        "roles": {
            "train": "Model fitting & preprocessing fit ONLY",
            "val": "Model selection, tuning, calibration & threshold selection",
            "locked_test": "Final independent evaluation & Champion-vs-Challenger gate ONLY",
            "monitoring_pool": "Held-out unseen records for Phase 2 live monitoring & replay",
        },
        "row_hash_overlap_verified_zero": True,
        "entity_overlap_verified_zero": strategy == "entity_grouped",
    }
    return splits, strategy, summary


def ingest_dataframe_as_dataset(
    db: Session,
    *,
    df: pd.DataFrame,
    name: str,
    source_type: str,
    source_reference: str,
    license_name: str,
    task_type: str,
    target_column: str,
    positive_label: str | None = None,
    entity_column: str | None = None,
    timestamp_column: str | None = None,
    sensitive_columns: list[str] | None = None,
    random_seed: int = 42,
    raw_sha256: str | None = None,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> DatasetRecord:
    """Validate, deduplicate, split leak-free, persist Parquet splits, and record DB metadata."""
    cfg = settings or get_settings()
    if len(df) > cfg.modelguard_max_upload_rows:
        raise AppError(
            "TOO_MANY_ROWS",
            f"Dataset exceeds max limit of {cfg.modelguard_max_upload_rows} rows.",
            status_code=400,
        )

    slug = _slugify(name)
    existing = db.query(DatasetRecord).filter(DatasetRecord.slug == slug).first()
    if existing is not None:
        return existing

    clean_sensitive = [
        c for c in (sensitive_columns or []) if c in df.columns and c != target_column
    ]
    if entity_column and entity_column not in df.columns:
        raise AppError(
            "MISSING_ENTITY_COLUMN",
            f"Entity column '{entity_column}' not found in dataset.",
            status_code=400,
        )
    if timestamp_column and timestamp_column not in df.columns:
        raise AppError(
            "MISSING_TIMESTAMP_COLUMN",
            f"Timestamp column '{timestamp_column}' not found in dataset.",
            status_code=400,
        )

    raw_rows = len(df)
    validated, resolved_positive, missing_target_dropped = _validate_target_and_task(
        df,
        task_type=task_type,
        target_column=target_column,
        positive_label=positive_label,
    )

    # Deduplicate exact canonicalized records BEFORE splitting
    row_hashes = canonical_row_hashes(validated)
    dedup_mask = ~row_hashes.duplicated(keep="first")
    dedup_df = validated.loc[dedup_mask].reset_index(drop=True)
    duplicates_removed = int(len(validated) - len(dedup_df))

    schema, quality = _profile_schema_and_quality(
        dedup_df,
        target_column=target_column,
        entity_column=entity_column,
        timestamp_column=timestamp_column,
        sensitive_columns=clean_sensitive,
        task_type=task_type,
        duplicates_removed=duplicates_removed,
        missing_target_dropped=missing_target_dropped,
    )

    splits, split_strategy, split_summary = split_dataframe_leakage_free(
        dedup_df,
        task_type=task_type,
        target_column=target_column,
        entity_column=entity_column,
        timestamp_column=timestamp_column,
        random_seed=random_seed,
    )

    artifacts_dir = _resolve_dir(cfg.modelguard_artifacts_dir)
    dataset_dir = resolve_safe_path(artifacts_dir, "datasets", slug)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for split_name, part in splits.items():
        part_out = part.copy()
        for col in part_out.select_dtypes(include=["category", "string"]).columns:
            part_out[col] = part_out[col].astype("object")
        part_out.to_parquet(dataset_dir / f"{split_name}.parquet", index=False)

    manifest = {
        "name": name,
        "slug": slug,
        "source_type": source_type,
        "source_reference": source_reference,
        "license": license_name,
        "task_type": task_type,
        "split_strategy": split_strategy,
        "split_summary": split_summary,
        "schema": schema,
        "quality": quality,
        "random_seed": random_seed,
    }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    schema_hash = sha256_json(schema)
    computed_raw_sha = raw_sha256 or sha256_file(dataset_dir / "train.parquet")

    record = DatasetRecord(
        name=name,
        slug=slug,
        source_type=source_type,
        source_reference=source_reference,
        license=license_name,
        task_type=task_type,
        target_column=target_column,
        positive_label=resolved_positive,
        entity_column=entity_column,
        timestamp_column=timestamp_column,
        sensitive_columns_json=json.dumps(clean_sensitive),
        feature_schema_json=json.dumps(schema),
        quality_profile_json=json.dumps(quality),
        split_strategy=split_strategy,
        split_summary_json=json.dumps(split_summary),
        raw_sha256=computed_raw_sha,
        schema_hash=schema_hash,
        row_count_raw=raw_rows,
        row_count_dedup=len(dedup_df),
        duplicates_removed=duplicates_removed,
        storage_dir=str(dataset_dir),
        random_seed=random_seed,
    )
    db.add(record)
    db.flush()
    db.add(
        AuditLogRecord(
            actor=actor,
            action="dataset.ingested",
            resource_type="dataset",
            resource_id=record.id,
            payload_json=json.dumps(
                {
                    "name": name,
                    "source_type": source_type,
                    "task_type": task_type,
                    "split_strategy": split_strategy,
                    "row_count_dedup": len(dedup_df),
                    "duplicates_removed": duplicates_removed,
                }
            ),
        )
    )
    db.commit()
    db.refresh(record)
    return record


def ingest_csv_upload(
    db: Session,
    *,
    filename: str,
    raw_bytes: bytes,
    name: str,
    task_type: str,
    target_column: str,
    positive_label: str | None = None,
    entity_column: str | None = None,
    timestamp_column: str | None = None,
    sensitive_columns: list[str] | None = None,
    random_seed: int = 42,
    actor: str = "local-dev",
    settings: Settings | None = None,
) -> DatasetRecord:
    """Safely parse and ingest an uploaded CSV file."""
    cfg = settings or get_settings()
    if not filename.lower().endswith(".csv"):
        raise AppError("INVALID_FILE_TYPE", "Only .csv dataset uploads are allowed.", 400)
    if not raw_bytes:
        raise AppError("EMPTY_FILE", "Uploaded CSV file is empty.", 400)
    max_bytes = cfg.modelguard_max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise AppError(
            "FILE_TOO_LARGE",
            f"Uploaded CSV exceeds maximum size of {cfg.modelguard_max_upload_mb} MB.",
            status_code=413,
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except Exception as exc:
        raise AppError(
            "MALFORMED_CSV",
            f"Unable to parse uploaded CSV file: {exc}",
            status_code=400,
        ) from exc

    if df.empty or len(df.columns) < 2:
        raise AppError(
            "INVALID_DATASET_SHAPE",
            "CSV must contain at least 2 columns and non-empty rows.",
            status_code=400,
        )

    # Guard against duplicate slug collision on user uploads
    base_slug = _slugify(name)
    if db.query(DatasetRecord).filter(DatasetRecord.slug == base_slug).first() is not None:
        raise AppError(
            "DUPLICATE_DATASET_NAME",
            f"A dataset named '{name}' already exists. Choose a unique name.",
            status_code=409,
        )

    import hashlib

    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    return ingest_dataframe_as_dataset(
        db,
        df=df,
        name=name.strip(),
        source_type="uploaded_csv",
        source_reference=f"upload:{Path(filename).name}",
        license_name="User-supplied dataset",
        task_type=task_type,
        target_column=target_column.strip(),
        positive_label=positive_label,
        entity_column=entity_column.strip() if entity_column else None,
        timestamp_column=timestamp_column.strip() if timestamp_column else None,
        sensitive_columns=sensitive_columns,
        random_seed=random_seed,
        raw_sha256=raw_hash,
        actor=actor,
        settings=cfg,
    )


def load_split_dataframe(dataset: DatasetRecord, split_name: str) -> pd.DataFrame:
    if split_name not in {"train", "val", "locked_test", "monitoring_pool"}:
        raise AppError("INVALID_SPLIT", f"Unknown split name: {split_name}", 400)
    path = resolve_safe_path(Path(dataset.storage_dir), f"{split_name}.parquet")
    if not path.is_file():
        raise AppError("SPLIT_MISSING", f"Split file missing: {path.name}", 500)
    return pd.read_parquet(path)


def seed_benchmark_dataset(
    db: Session,
    key: str,
    *,
    actor: str = "system-seed",
    settings: Settings | None = None,
) -> DatasetRecord:
    """Download/cache and register one verified benchmark dataset."""
    cfg = settings or get_settings()
    if key not in BENCHMARK_SPECS:
        raise AppError("UNKNOWN_BENCHMARK", f"Unknown benchmark key: {key}", 404)
    spec = BENCHMARK_SPECS[key]
    existing = db.query(DatasetRecord).filter(DatasetRecord.slug == spec["slug"]).first()
    if existing is not None:
        return existing

    raw_dir = _resolve_dir(cfg.modelguard_raw_data_dir)
    try:
        df = load_benchmark_dataframe(key, raw_dir)
    except (URLError, TimeoutError, ConnectionError) as exc:
        raise AppError(
            "BENCHMARK_SOURCE_UNAVAILABLE",
            f"Could not download {spec['name']} from its public source. "
            "Check your network connection or upload a labeled CSV instead; "
            "retry seeding when the source is reachable.",
            status_code=503,
            details={"benchmark_key": key},
        ) from exc
    raw_cache = resolve_safe_path(raw_dir, f"{key}.parquet")
    raw_sha = sha256_file(raw_cache)

    return ingest_dataframe_as_dataset(
        db,
        df=df,
        name=spec["name"],
        source_type="benchmark",
        source_reference=spec["source_reference"],
        license_name=spec["license"],
        task_type=spec["task_type"],
        target_column=spec["target_column"],
        positive_label=spec["positive_label"],
        sensitive_columns=[c for c in spec["sensitive_columns"] if c in df.columns],
        random_seed=cfg.modelguard_default_random_seed,
        raw_sha256=raw_sha,
        actor=actor,
        settings=cfg,
    )
