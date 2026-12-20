"""Pydantic v2 request and response schemas for Phase 3 Drift Detection API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DriftThresholdsOverride(BaseModel):
    alpha_fdr: float | None = Field(default=None, gt=0.0, lt=1.0)
    psi_threshold: float | None = Field(default=None, gt=0.0, le=2.0)
    wasserstein_norm_threshold: float | None = Field(default=None, gt=0.0, le=5.0)
    js_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    missing_rate_delta_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    unseen_category_rate_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    share_drifted_features_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    min_sample_size: int | None = Field(default=None, ge=10, le=5000)


class RunDriftRequest(BaseModel):
    model_version_id: str | None = None
    source_type: Literal["all", "production", "benchmark_replay", "simulated_drift"] = "all"
    window_label: Literal["all", "1h", "24h", "7d", "30d"] = "all"
    generate_evidently: bool = True
    thresholds: DriftThresholdsOverride | None = None


class FeatureDriftOut(BaseModel):
    id: str
    feature_name: str
    feature_type: str
    status: str
    severity: str
    test_name: str
    test_statistic: float | None
    p_value: float | None
    fdr_q_value: float | None
    psi: float | None
    wasserstein_norm: float | None
    js_distance: float | None
    missing_rate_ref: float
    missing_rate_cur: float
    missing_rate_delta: float
    unseen_category_rate: float
    practical_trigger: bool
    statistical_trigger: bool
    explanation: str
    distribution: dict[str, Any]


class DriftRunSummaryOut(BaseModel):
    id: str
    model_id: str
    model_version_id: str
    version_number: int
    source_type: str
    window_label: str
    overall_status: str
    raw_sample_size: int
    unique_sample_size: int
    reference_sample_size: int
    dedup_removed_count: int
    low_sample_warning: bool
    features_evaluated: int
    features_drifted: int
    features_insufficient: int
    features_not_applicable: int
    share_drifted_features: float
    prediction_drift: dict[str, Any]
    performance_delta: dict[str, Any]
    concept_drift_assessment: dict[str, Any]
    thresholds: dict[str, Any]
    evidently_summary: dict[str, Any]
    reconciliation_note: str
    has_evidently_report: bool
    actor: str
    created_at: str


class DriftRunDetailOut(DriftRunSummaryOut):
    features: list[FeatureDriftOut]
