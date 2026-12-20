"""Canonical SHA-256 hashing and path-containment safety helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a single file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory(directory: Path) -> str:
    """Compute deterministic SHA-256 manifest digest across all files in a directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {directory}")
    digest = hashlib.sha256()
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    for file_path in files:
        rel = file_path.relative_to(directory).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(file_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable structure."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def canonical_row_hashes(df: pd.DataFrame) -> pd.Series:
    """Compute canonical per-row SHA-256 hashes for exact-duplicate and leakage checks."""
    ordered_cols = sorted(df.columns.tolist())
    normalized = df[ordered_cols].copy()
    for col in ordered_cols:
        series = normalized[col]
        if pd.api.types.is_float_dtype(series):
            normalized[col] = series.round(10).map(
                lambda v: "__NA__" if pd.isna(v) else f"{float(v):.10g}"
            )
        else:
            normalized[col] = series.map(
                lambda v: "__NA__" if pd.isna(v) else str(v).strip()
            )
    joined = normalized.agg("\x1f".join, axis=1)
    return joined.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())


def resolve_safe_path(base_dir: Path, *parts: str) -> Path:
    """Resolve a path strictly confined within base_dir to prevent path traversal."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved.joinpath(*parts)).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError(f"Path traversal attempt detected outside {base_resolved}")
    return candidate


def canonical_feature_hashes(
    df: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]
) -> pd.Series:
    """Hash the same feature vector across parquet and inference JSON representations.

    Length-delimited JSON prevents delimiter and missing-value sentinel collisions.
    Targets and metadata deliberately do not participate.
    """
    columns = sorted(numeric_features + categorical_features)
    numeric = set(numeric_features)
    normalized = df.reindex(columns=columns).copy()
    for col in columns:
        if col in numeric:
            normalized[col] = pd.to_numeric(normalized[col], errors="coerce").map(
                lambda v: None if pd.isna(v) else format(float(v) or 0.0, ".10g")
            )
        else:
            normalized[col] = normalized[col].map(
                lambda v: None if pd.isna(v) else str(v).strip()
            )
    return pd.Series(
        [sha256_json(list(row)) for row in normalized.itertuples(index=False, name=None)],
        index=df.index, dtype="object",
    )


def exclude_original_feature_vectors(
    observations: pd.DataFrame,
    original_splits: list[pd.DataFrame],
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Return distinct observations absent from every original development/test split."""
    if observations.empty:
        return observations.copy()
    blocked = set()
    for split in original_splits:
        blocked.update(canonical_feature_hashes(split, numeric_features, categorical_features))
    result = observations.copy()
    if "__input_hash__" in result:
        result["__legacy_input_hash__"] = result["__input_hash__"]
    result["__input_hash__"] = canonical_feature_hashes(
        result, numeric_features, categorical_features
    )
    return result[~result["__input_hash__"].isin(blocked)].drop_duplicates(
        "__input_hash__", keep="last"
    ).reset_index(drop=True)
