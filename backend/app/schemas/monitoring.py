"""Pydantic v2 contracts for Phase 2 Live Monitoring API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SinglePredictRequest(BaseModel):
    features: dict[str, Any]
    source_type: Literal["production", "benchmark_replay", "simulated_drift"] = "production"
    model_version_id: str | None = None
    external_row_id: str | None = None


class ControlledReplayRequest(BaseModel):
    sample_size: int = Field(default=80, ge=10, le=500)
    severity: Literal["none", "mild", "moderate", "severe"] = "none"
    shift_types: list[Literal["numeric_shift", "missingness_spike", "unseen_category"]] = Field(
        default_factory=lambda: ["numeric_shift"]
    )
    attach_benchmark_labels: bool = False
    random_seed: int = Field(default=42, ge=0, le=999999)
    model_version_id: str | None = None


class LabelItem(BaseModel):
    prediction_id: str = Field(min_length=8, max_length=64)
    true_label: str = Field(min_length=1, max_length=64)
    label_source: str = Field(default="delayed_verified", max_length=64)


class AttachLabelsRequest(BaseModel):
    labels: list[LabelItem] = Field(min_length=1, max_length=5000)
    allow_correction: bool = False
    reason: str = Field(default="", max_length=500)


class PredictionLogOut(BaseModel):
    id: str
    request_id: str
    batch_id: str
    model_id: str
    model_version_id: str
    version_number: int
    mlflow_version: str
    source_type: str
    status: str
    error_message: str | None
    external_row_id: str | None
    predicted_label: str | None
    predicted_proba: float | None
    predicted_value: float | None
    inference_latency_ms: float
    missing_fields: list[str]
    unseen_categories: dict[str, str]
    schema_warnings: list[str]
    true_label: str | None
    label_revision_count: int
    created_at: str


class MonitoringBatchOut(BaseModel):
    id: str
    model_id: str
    model_version_id: str
    source_type: str
    ingestion_mode: str
    scenario_config: dict[str, Any]
    total_rows_received: int
    succeeded_count: int
    failed_count: int
    missing_value_rows: int
    unseen_category_rows: int
    schema_warning_rows: int
    avg_inference_latency_ms: float
    p95_inference_latency_ms: float
    batch_processing_ms: float
    target_column_ignored: bool
    synthetic_labels_blocked: bool
    actor: str
    ingested_at: str


class LabelRevisionOut(BaseModel):
    id: str
    prediction_id: str
    previous_label: str | None
    new_label: str
    action: str
    reason: str
    actor: str
    created_at: str
