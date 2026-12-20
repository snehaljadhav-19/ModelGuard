"""Datasets REST router: benchmark catalog, seeding, CSV upload, and metadata."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.security import require_admin_access
from app.db.models import DatasetRecord, ModelRecord
from app.db.session import get_db
from app.schemas.registry import DatasetOut, SeedBenchmarksRequest
from app.services.datasets import BENCHMARK_SPECS, ingest_csv_upload, seed_benchmark_dataset
from app.services.ml_pipeline import train_and_register_model

router = APIRouter(prefix="/datasets", tags=["datasets"])

BENCHMARK_BASELINES: dict[str, dict[str, str]] = {
    "credit_default": {
        "model_name": "Credit Default Risk Baseline",
        "algorithm": "random_forest_clf",
        "description": (
            "Primary binary classification baseline on UCI Credit Default (OpenML 42477)."
        ),
    },
    "adult_income": {
        "model_name": "Adult Income Fairness Baseline",
        "algorithm": "logistic_regression",
        "description": (
            "Secondary classification & fairness audit baseline on UCI Adult Income (1590)."
        ),
    },
    "california_housing": {
        "model_name": "California Housing Regression Baseline",
        "algorithm": "random_forest_reg",
        "description": "Regression baseline on California Housing (Pace & Barry 1997).",
    },
}


def serialize_dataset(record: DatasetRecord) -> DatasetOut:
    return DatasetOut(
        id=record.id,
        name=record.name,
        slug=record.slug,
        source_type=record.source_type,
        source_reference=record.source_reference,
        license=record.license,
        task_type=record.task_type,
        target_column=record.target_column,
        positive_label=record.positive_label,
        entity_column=record.entity_column,
        timestamp_column=record.timestamp_column,
        sensitive_columns=json.loads(record.sensitive_columns_json),
        feature_schema=json.loads(record.feature_schema_json),
        quality_profile=json.loads(record.quality_profile_json),
        split_strategy=record.split_strategy,
        split_summary=json.loads(record.split_summary_json),
        raw_sha256=record.raw_sha256,
        schema_hash=record.schema_hash,
        row_count_raw=record.row_count_raw,
        row_count_dedup=record.row_count_dedup,
        duplicates_removed=record.duplicates_removed,
        random_seed=record.random_seed,
        created_at=record.created_at,
    )


@router.get("/benchmarks")
def list_benchmark_specs() -> dict[str, list[dict[str, object]]]:
    items = []
    for key, spec in BENCHMARK_SPECS.items():
        items.append(
            {
                "key": key,
                "name": spec["name"],
                "task_type": spec["task_type"],
                "source_reference": spec["source_reference"],
                "license": spec["license"],
                "sensitive_columns": spec["sensitive_columns"],
                "default_algorithm": BENCHMARK_BASELINES[key]["algorithm"],
            }
        )
    return {"benchmarks": items}


@router.get("", response_model=list[DatasetOut])
def list_datasets(db: Annotated[Session, Depends(get_db)]) -> list[DatasetOut]:
    rows = db.query(DatasetRecord).order_by(DatasetRecord.created_at.desc()).all()
    return [serialize_dataset(r) for r in rows]


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, db: Annotated[Session, Depends(get_db)]) -> DatasetOut:
    record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if record is None:
        raise AppError("DATASET_NOT_FOUND", f"Dataset '{dataset_id}' not found.", 404)
    return serialize_dataset(record)


@router.post("/seed-benchmarks")
def seed_benchmarks(
    payload: SeedBenchmarksRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
) -> dict[str, object]:
    seeded_datasets: list[DatasetOut] = []
    trained_models: list[dict[str, object]] = []

    for key in payload.keys:
        ds = seed_benchmark_dataset(db, key, actor=actor, settings=settings)
        seeded_datasets.append(serialize_dataset(ds))
        if payload.train_baselines:
            base_cfg = BENCHMARK_BASELINES[key]
            existing_model = (
                db.query(ModelRecord).filter(ModelRecord.name == base_cfg["model_name"]).first()
            )
            if existing_model is None:
                model, ver = train_and_register_model(
                    db,
                    dataset_id=ds.id,
                    model_name=base_cfg["model_name"],
                    algorithm=base_cfg["algorithm"],
                    description=base_cfg["description"],
                    random_seed=settings.modelguard_default_random_seed,
                    auto_promote_first=True,
                    actor=actor,
                    notes="Phase 1 verified benchmark baseline.",
                    settings=settings,
                )
                trained_models.append(
                    {
                        "model_id": model.id,
                        "model_name": model.name,
                        "version_number": ver.version_number,
                        "mlflow_version": ver.mlflow_version,
                        "task_type": model.task_type,
                    }
                )

    return {
        "seeded_datasets": [d.model_dump() for d in seeded_datasets],
        "trained_models": trained_models,
    }


@router.post("/upload", response_model=DatasetOut, status_code=201)
async def upload_csv_dataset(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    actor: Annotated[str, Depends(require_admin_access)],
    file: UploadFile = File(...),  # noqa: B008
    name: str = Form(...),
    task_type: str = Form(...),
    target_column: str = Form(...),
    positive_label: str = Form(default=""),
    entity_column: str = Form(default=""),
    timestamp_column: str = Form(default=""),
    sensitive_columns: str = Form(default=""),
    random_seed: int = Form(default=42),
) -> DatasetOut:
    raw_bytes = await file.read()
    sens_list = [s.strip() for s in sensitive_columns.split(",") if s.strip()]
    record = ingest_csv_upload(
        db,
        filename=file.filename or "upload.csv",
        raw_bytes=raw_bytes,
        name=name,
        task_type=task_type,
        target_column=target_column,
        positive_label=positive_label.strip() or None,
        entity_column=entity_column.strip() or None,
        timestamp_column=timestamp_column.strip() or None,
        sensitive_columns=sens_list,
        random_seed=random_seed,
        actor=actor,
        settings=settings,
    )
    return serialize_dataset(record)
