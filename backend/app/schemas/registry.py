"""Pydantic v2 request and response schemas for Phase 1 Registry & Datasets API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DatasetOut(BaseModel):
    id: str
    name: str
    slug: str
    source_type: str
    source_reference: str
    license: str
    task_type: str
    target_column: str
    positive_label: str | None
    entity_column: str | None
    timestamp_column: str | None
    sensitive_columns: list[str]
    feature_schema: dict[str, Any]
    quality_profile: dict[str, Any]
    split_strategy: str
    split_summary: dict[str, Any]
    raw_sha256: str
    schema_hash: str
    row_count_raw: int
    row_count_dedup: int
    duplicates_removed: int
    random_seed: int
    created_at: str


class ModelVersionOut(BaseModel):
    id: str
    model_id: str
    version_number: int
    mlflow_model_name: str
    mlflow_version: str
    mlflow_run_id: str
    lifecycle_status: str
    is_active_champion: bool
    algorithm: str
    hyperparams: dict[str, Any]
    serialization_format: str
    skops_trusted_types: list[str]
    artifact_sha256: str
    schema_hash: str
    decision_threshold: float | None
    split_strategy: str
    split_summary: dict[str, Any]
    val_metrics: dict[str, Any]
    locked_test_metrics: dict[str, Any]
    training_duration_ms: float
    random_seed: int
    notes: str
    created_at: str


class ModelSummaryOut(BaseModel):
    id: str
    name: str
    mlflow_model_name: str
    dataset_id: str
    dataset_name: str
    description: str
    task_type: str
    target_column: str
    positive_label: str | None
    sensitive_columns: list[str]
    active_version_id: str | None
    version_count: int
    active_version: ModelVersionOut | None
    created_at: str
    updated_at: str


class ModelDetailOut(ModelSummaryOut):
    feature_schema: dict[str, Any]
    versions: list[ModelVersionOut]
    mlflow_champion_alias_version: str | None


class TrainModelRequest(BaseModel):
    dataset_id: str = Field(min_length=8, max_length=64)
    model_name: str = Field(min_length=2, max_length=120)
    algorithm: str = Field(min_length=2, max_length=80)
    description: str = Field(default="", max_length=500)
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    random_seed: int = Field(default=42, ge=0, le=999999)
    auto_promote_first: bool = True
    notes: str = Field(default="", max_length=500)


class PromoteRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=500)


class RollbackRequest(BaseModel):
    target_version_id: str = Field(min_length=8, max_length=64)
    reason: str = Field(min_length=3, max_length=500)


class SeedBenchmarksRequest(BaseModel):
    keys: list[Literal["credit_default", "adult_income", "california_housing"]] = Field(
        default_factory=lambda: ["credit_default", "adult_income", "california_housing"]
    )
    train_baselines: bool = True


class DeploymentEventOut(BaseModel):
    id: str
    model_id: str
    from_version_id: str | None
    to_version_id: str
    to_mlflow_version: str
    to_artifact_sha256: str
    event_type: str
    actor: str
    reason: str
    metrics_snapshot: dict[str, Any]
    created_at: str


class AuditLogOut(BaseModel):
    id: str
    actor: str
    action: str
    resource_type: str
    resource_id: str
    model_id: str | None
    payload: dict[str, Any]
    created_at: str


class ArtifactVerifyOut(BaseModel):
    valid: bool
    reason: str
    computed_sha256: str | None
    expected_sha256: str
    serialization_format: str | None = None
    skops_file: str | None = None
