"""Pydantic v2 contracts for Phase 4 Reliability, Fairness & SHAP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RunReliabilityRequest(BaseModel):
    model_version_id: str | None = None
    source_type: Literal["all", "production", "benchmark_replay"] = "all"
    window_label: Literal["all", "1h", "24h", "7d", "30d"] = "all"


class ExploratoryThresholdRequest(BaseModel):
    threshold: float = Field(ge=0.01, le=0.99)
    model_version_id: str | None = None
    source_type: Literal["all", "production", "benchmark_replay"] = "all"
    window_label: Literal["all", "1h", "24h", "7d", "30d"] = "all"


class RunShapRequest(BaseModel):
    model_version_id: str | None = None
    source_type: Literal["all", "production", "benchmark_replay", "simulated_drift"] = "all"
    max_eval_rows: int = Field(default=120, ge=10, le=300)


class FairnessGroupOut(BaseModel):
    id: str
    sensitive_attribute: str
    group_value: str
    group_size: int
    low_sample_warning: bool
    metrics: dict[str, Any]
    confidence_intervals: dict[str, Any]


class ReliabilityRunOut(BaseModel):
    id: str
    model_id: str
    model_version_id: str
    version_number: int
    source_type: str
    window_label: str
    task_type: str
    status: str
    eligible_count: int
    evaluated_count: int
    label_coverage_pct: float
    metrics: dict[str, Any]
    baseline_metrics: dict[str, Any]
    confidence_intervals: dict[str, Any]
    diagnostics: dict[str, Any]
    fairness_status: str
    fairness_summary: dict[str, Any]
    fairness_groups: list[FairnessGroupOut]
    actor: str
    created_at: str


class ShapRunOut(BaseModel):
    id: str
    model_id: str
    model_version_id: str
    version_number: int
    source_type: str
    explainer_type: str
    output_scale: str
    background_sample_size: int
    evaluated_sample_size: int
    additivity_max_error: float | None
    additivity_passed: bool
    spearman_rank_corr: float | None
    global_importance: list[dict[str, Any]]
    notes: str
    actor: str
    created_at: str
