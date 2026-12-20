"""Pydantic v2 contracts for Phase 7 Reports & Deployment History API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


class GenerateReportRequest(BaseModel):
    model_version_id: str | None = None
    template_type: Literal[
        "model_health", "drift_analysis", "fairness_reliability", "executive_governance"
    ] = "executive_governance"
    detail_level: Literal["executive", "technical"] = "executive"
    report_format: Literal["json", "csv", "html"] = "html"
    source_type: Literal["all", "production", "benchmark_replay", "simulated_drift"] = "all"
    window_label: Literal["all", "1h", "24h", "7d", "30d"] = "all"


class ReportOut(BaseModel):
    id: str
    model_id: str
    model_version_id: str
    version_number: int
    template_type: str
    detail_level: str
    report_format: str
    source_type: str
    window_label: str
    title: str
    artifact_sha256: str
    file_size_bytes: int
    lineage: dict[str, Any]
    evidence_coverage: dict[str, Any]
    generated_by: str
    created_at: str
