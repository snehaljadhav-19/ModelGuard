"""Pydantic v2 contracts for Phase 5 AI Diagnosis & Recommendations API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RunDiagnosisRequest(BaseModel):
    model_version_id: str | None = None
    source_type: Literal["all", "production", "benchmark_replay", "simulated_drift"] = "all"
    window_label: Literal["all", "1h", "24h", "7d", "30d"] = "all"
    drift_run_id: str | None = None
    reliability_run_id: str | None = None
    shap_run_id: str | None = None
    use_gemini: bool = True


class UpdateRecommendationRequest(BaseModel):
    status: Literal["new", "needs_investigation", "ready_for_action", "deferred", "resolved"]
    verification_note: str = Field(default="", max_length=500)


class AskDiagnosisRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class RecommendationOut(BaseModel):
    id: str
    diagnosis_id: str
    model_id: str
    priority: int
    category: str
    action_title: str
    purpose: str
    evidence_strength: str
    evidence_ids: list[str]
    target_route: str
    status: str
    resolution_type: str = ""
    verification_evidence: dict[str, Any] = Field(default_factory=dict)
    verification_note: str
    updated_by: str
    updated_at: str
    created_at: str


class DiagnosisOut(BaseModel):
    id: str
    model_id: str
    model_version_id: str
    version_number: int
    source_type: str
    window_label: str
    drift_run_id: str | None
    reliability_run_id: str | None
    shap_run_id: str | None
    source_mode: str
    llm_model: str | None
    fallback_reason: str | None
    overall_status: str
    summary: str
    findings: list[dict[str, Any]]
    contradictions: list[str]
    stale_warnings: list[str]
    evidence_packet: dict[str, Any]
    recovery_handoff: dict[str, Any]
    recommendations: list[RecommendationOut]
    actor: str
    created_at: str
