"""Pydantic v2 contracts for Phase 6 Model Recovery & Retraining API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateRetrainingJobRequest(BaseModel):
    source_diagnosis_id: str | None = None
    run_source: Literal["benchmark_recovery", "production_recovery"] = "benchmark_recovery"
    algorithm: str | None = None
    use_recent_verified_labels: bool = True
    require_recent_labels: bool = False
    recency_weighting: bool = False
    class_weighting: bool = False
    hyperparam_tuning: bool = False
    probability_calibration: bool = False
    threshold_optimization: bool = True
    fairness_mitigation: bool = False
    eval_window_mode: Literal["auto", "locked_test_only"] = "auto"
    allow_holdout_reuse: bool = False
    min_improvement_delta: float = Field(default=0.002, ge=0.0, le=0.2)
    random_seed: int = Field(default=42, ge=0, le=1_000_000)
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    run_async: bool = True


class JobDecisionRequest(BaseModel):
    note: str = Field(default="", max_length=500)


class RetrainingJobOut(BaseModel):
    id: str
    model_id: str
    source_diagnosis_id: str | None
    champion_version_id: str
    candidate_version_id: str | None
    run_source: str
    status: str
    eligibility_outcome: str
    blocked_reason: str | None
    error_message: str | None
    cancel_requested: bool
    current_stage: str
    progress_pct: int
    stage_log: list[dict[str, Any]]
    config: dict[str, Any]
    verified_labels_used_count: int
    evaluation_split_name: str
    holdout_eval_count: int
    comparison: dict[str, Any]
    gate_decision: str
    gate_checks: list[dict[str, Any]]
    approval_status: str
    approval_note: str
    approved_by: str | None
    approved_at: str | None
    created_by: str
    started_at: str | None
    completed_at: str | None
    created_at: str
    updated_at: str
