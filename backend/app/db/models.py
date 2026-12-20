"""Normalized SQLAlchemy 2.0 ORM models for Phase 1 Registry & Lineage Core."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _new_id() -> str:
    return uuid.uuid4().hex


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class DatasetRecord(Base):
    """Ingested benchmark or custom CSV dataset with immutable split manifests."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    slug: Mapped[str] = mapped_column(String(120), nullable=False, unique=True)
    source_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # "benchmark" | "uploaded_csv"
    source_reference: Mapped[str] = mapped_column(String(500), nullable=False)
    license: Mapped[str] = mapped_column(String(200), nullable=False)
    task_type: Mapped[str] = mapped_column(
        String(40), nullable=False
    )  # binary_classification | multiclass_classification | regression
    target_column: Mapped[str] = mapped_column(String(120), nullable=False)
    positive_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    entity_column: Mapped[str | None] = mapped_column(String(120), nullable=True)
    timestamp_column: Mapped[str | None] = mapped_column(String(120), nullable=True)
    sensitive_columns_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    feature_schema_json: Mapped[str] = mapped_column(Text, nullable=False)
    quality_profile_json: Mapped[str] = mapped_column(Text, nullable=False)
    split_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    split_summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    raw_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    row_count_raw: Mapped[int] = mapped_column(Integer, nullable=False)
    row_count_dedup: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicates_removed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    storage_dir: Mapped[str] = mapped_column(String(500), nullable=False)
    random_seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    models: Mapped[list[ModelRecord]] = relationship(back_populates="dataset")


class ModelRecord(Base):
    """Logical ML model tracked by ModelGuard and MLflow."""

    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(140), nullable=False, unique=True)
    mlflow_model_name: Mapped[str] = mapped_column(String(140), nullable=False, unique=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="RESTRICT"), nullable=False
    )
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    target_column: Mapped[str] = mapped_column(String(120), nullable=False)
    positive_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sensitive_columns_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    feature_schema_json: Mapped[str] = mapped_column(Text, nullable=False)
    active_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    dataset: Mapped[DatasetRecord] = relationship(back_populates="models")
    versions: Mapped[list[ModelVersionRecord]] = relationship(
        back_populates="model",
        order_by="desc(ModelVersionRecord.version_number)",
    )


class ModelVersionRecord(Base):
    """Immutable registered model version history (never overwritten by aliases)."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_id", "version_number", name="uq_model_version_number"),
        UniqueConstraint("mlflow_model_name", "mlflow_version", name="uq_mlflow_model_version"),
        Index("ix_model_versions_model_created", "model_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    mlflow_model_name: Mapped[str] = mapped_column(String(140), nullable=False)
    mlflow_version: Mapped[str] = mapped_column(String(32), nullable=False)
    mlflow_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    lifecycle_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="registered"
    )  # registered | champion | superseded
    is_active_champion: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    algorithm: Mapped[str] = mapped_column(String(80), nullable=False)
    hyperparams_json: Mapped[str] = mapped_column(Text, nullable=False)
    serialization_format: Mapped[str] = mapped_column(String(32), nullable=False, default="skops")
    skops_trusted_types_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    artifact_path: Mapped[str] = mapped_column(String(600), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    reference_stats_path: Mapped[str] = mapped_column(String(600), nullable=False)
    decision_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    split_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    split_summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    val_metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    locked_test_metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    training_duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    random_seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    model: Mapped[ModelRecord] = relationship(back_populates="versions")


class DeploymentEventRecord(Base):
    """Append-only promotion, registration, and rollback lineage ledger."""

    __tablename__ = "deployment_events"
    __table_args__ = (Index("ix_deployment_events_model_created", "model_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    from_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    to_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    to_mlflow_version: Mapped[str] = mapped_column(String(32), nullable=False)
    to_artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    event_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # initial_register | promote | rollback
    actor: Mapped[str] = mapped_column(String(80), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    metrics_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class AuditLogRecord(Base):
    """Append-only security and governance audit trail."""

    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_logs_created", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    actor: Mapped[str] = mapped_column(String(80), nullable=False)
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class MonitoringBatchRecord(Base):
    """Batch metadata separating production, benchmark_replay, and simulated_drift traffic."""

    __tablename__ = "monitoring_batches"
    __table_args__ = (
        Index("ix_monitoring_batches_model_created", "model_id", "ingested_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # production | benchmark_replay | simulated_drift
    ingestion_mode: Mapped[str] = mapped_column(
        String(24), nullable=False
    )  # single | csv_batch | replay
    scenario_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    total_rows_received: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    succeeded_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    missing_value_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unseen_category_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    schema_warning_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_inference_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    p95_inference_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    batch_processing_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    target_column_ignored: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    synthetic_labels_blocked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    actor: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    ingested_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class PredictionLogRecord(Base):
    """Persistent prediction record keyed by unique prediction_id and request_id."""

    __tablename__ = "prediction_logs"
    __table_args__ = (
        Index("ix_prediction_logs_model_created", "model_id", "created_at"),
        Index("ix_prediction_logs_version_created", "model_version_id", "created_at"),
        Index("ix_prediction_logs_batch", "batch_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    request_id: Mapped[str] = mapped_column(String(48), nullable=False, unique=True)
    batch_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("monitoring_batches.id", ondelete="CASCADE"), nullable=False
    )
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    mlflow_version: Mapped[str] = mapped_column(String(32), nullable=False)
    source_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # production | benchmark_replay | simulated_drift
    status: Mapped[str] = mapped_column(String(16), nullable=False)  # succeeded | failed
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    external_row_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)
    sensitive_attrs_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    predicted_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    predicted_proba: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    inference_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    missing_fields_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    unseen_categories_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    schema_warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    label: Mapped[GroundTruthLabelRecord | None] = relationship(
        back_populates="prediction", uselist=False
    )


class GroundTruthLabelRecord(Base):
    """Verified delayed ground-truth label linked 1:1 to a prediction_id."""

    __tablename__ = "ground_truth_labels"

    prediction_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("prediction_logs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    true_label: Mapped[str] = mapped_column(String(64), nullable=False)
    true_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    label_source: Mapped[str] = mapped_column(String(64), nullable=False)
    revision_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    labeled_by: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    labeled_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    prediction: Mapped[PredictionLogRecord] = relationship(back_populates="label")


class LabelRevisionLogRecord(Base):
    """Append-only audit trail for delayed label attachments and auditable corrections."""

    __tablename__ = "label_revision_logs"
    __table_args__ = (
        Index("ix_label_revisions_prediction", "prediction_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    prediction_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("prediction_logs.id", ondelete="CASCADE"), nullable=False
    )
    model_id: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    new_label: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(24), nullable=False)  # attached | corrected
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    actor: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class DriftRunRecord(Base):
    """Persistent drift check run combining authoritative SciPy/BH-FDR stats & Evidently report."""

    __tablename__ = "drift_runs"
    __table_args__ = (
        Index("ix_drift_runs_model_created", "model_id", "created_at"),
        Index("ix_drift_runs_version_created", "model_version_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # all | production | benchmark_replay | simulated_drift
    window_label: Mapped[str] = mapped_column(String(32), nullable=False, default="all")
    overall_status: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # no_significant_drift | drift_detected | insufficient_evidence | not_applicable
    raw_sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    unique_sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    reference_sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    dedup_removed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    low_sample_warning: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    features_evaluated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    features_drifted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    features_insufficient: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    features_not_applicable: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    share_drifted_features: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prediction_drift_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    performance_delta_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    concept_drift_assessment_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    thresholds_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    evidently_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    reconciliation_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidently_report_path: Mapped[str | None] = mapped_column(String(600), nullable=True)
    actor: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    feature_results: Mapped[list[FeatureDriftResultRecord]] = relationship(
        back_populates="drift_run",
        cascade="all, delete-orphan",
    )


class FeatureDriftResultRecord(Base):
    """Per-feature drift decision (one authoritative record per feature per run)."""

    __tablename__ = "feature_drift_results"
    __table_args__ = (
        Index("ix_feature_drift_run_status", "drift_run_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    drift_run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("drift_runs.id", ondelete="CASCADE"), nullable=False
    )
    feature_name: Mapped[str] = mapped_column(String(140), nullable=False)
    feature_type: Mapped[str] = mapped_column(String(24), nullable=False)  # numeric | categorical
    status: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # no_significant_drift | drift_detected | insufficient_evidence | not_applicable
    severity: Mapped[str] = mapped_column(
        String(20), nullable=False
    )  # none | mild | moderate | severe
    test_name: Mapped[str] = mapped_column(String(64), nullable=False)
    test_statistic: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    fdr_q_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    psi: Mapped[float | None] = mapped_column(Float, nullable=True)
    wasserstein_norm: Mapped[float | None] = mapped_column(Float, nullable=True)
    js_distance: Mapped[float | None] = mapped_column(Float, nullable=True)
    missing_rate_ref: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    missing_rate_cur: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    missing_rate_delta: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    unseen_category_rate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    practical_trigger: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    statistical_trigger: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    distribution_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    drift_run: Mapped[DriftRunRecord] = relationship(back_populates="feature_results")


class ReliabilityRunRecord(Base):
    """Task-aware reliability and Fairlearn fairness audit run (verified labels only)."""

    __tablename__ = "reliability_runs"
    __table_args__ = (
        Index("ix_reliability_runs_model_created", "model_id", "created_at"),
        Index("ix_reliability_runs_version_created", "model_version_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    window_label: Mapped[str] = mapped_column(String(32), nullable=False, default="all")
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # evaluated | pending_labels | insufficient_evidence
    eligible_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    evaluated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    label_coverage_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    baseline_metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    confidence_intervals_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    diagnostics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    fairness_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="not_applicable"
    )  # evaluated | not_applicable | insufficient_evidence | pending_labels
    fairness_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    actor: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    fairness_groups: Mapped[list[FairnessGroupMetricRecord]] = relationship(
        back_populates="reliability_run",
        cascade="all, delete-orphan",
    )


class FairnessGroupMetricRecord(Base):
    """Subgroup-level Fairlearn MetricFrame metrics (aggregated only, no raw rows)."""

    __tablename__ = "fairness_group_metrics"
    __table_args__ = (
        Index("ix_fairness_group_run_attr", "reliability_run_id", "sensitive_attribute"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    reliability_run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("reliability_runs.id", ondelete="CASCADE"), nullable=False
    )
    sensitive_attribute: Mapped[str] = mapped_column(String(120), nullable=False)
    group_value: Mapped[str] = mapped_column(String(120), nullable=False)
    group_size: Mapped[int] = mapped_column(Integer, nullable=False)
    low_sample_warning: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    confidence_intervals_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    reliability_run: Mapped[ReliabilityRunRecord] = relationship(back_populates="fairness_groups")


class ShapRunRecord(Base):
    """Persistent global SHAP importance and baseline-vs-current rank drift run."""

    __tablename__ = "shap_runs"
    __table_args__ = (
        Index("ix_shap_runs_model_created", "model_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    explainer_type: Mapped[str] = mapped_column(String(64), nullable=False)
    output_scale: Mapped[str] = mapped_column(String(40), nullable=False)
    background_sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluated_sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    additivity_max_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    additivity_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    spearman_rank_corr: Mapped[float | None] = mapped_column(Float, nullable=True)
    global_importance_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    actor: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class DiagnosisRecord(Base):
    """Persistent evidence-linked diagnosis combining deterministic rules & optional Gemini."""

    __tablename__ = "diagnoses"
    __table_args__ = (
        Index("ix_diagnoses_model_created", "model_id", "created_at"),
        Index("ix_diagnoses_version_created", "model_version_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    window_label: Mapped[str] = mapped_column(String(32), nullable=False, default="all")
    drift_run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reliability_run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    shap_run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_mode: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # deterministic_only | gemini_assisted | gemini_fallback
    llm_model: Mapped[str | None] = mapped_column(String(80), nullable=True)
    fallback_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    overall_status: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # healthy | monitor | investigation_required | action_required | insufficient_evidence
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    contradictions_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    stale_warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    evidence_packet_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    recovery_handoff_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    actor: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    recommendations: Mapped[list[RecommendationRecord]] = relationship(
        back_populates="diagnosis",
        cascade="all, delete-orphan",
    )


class RecommendationRecord(Base):
    """Actionable recommendation with verified lifecycle tracking & evidence links."""

    __tablename__ = "recommendations"
    __table_args__ = (
        Index("ix_recommendations_diagnosis", "diagnosis_id"),
        Index("ix_recommendations_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    diagnosis_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("diagnoses.id", ondelete="CASCADE"), nullable=False
    )
    model_id: Mapped[str] = mapped_column(String(32), nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    category: Mapped[str] = mapped_column(String(48), nullable=False)
    action_title: Mapped[str] = mapped_column(String(200), nullable=False)
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_strength: Mapped[str] = mapped_column(
        String(24), nullable=False
    )  # low | moderate | strong
    evidence_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    target_route: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="new"
    )  # new | needs_investigation | ready_for_action | deferred | resolved
    resolution_type: Mapped[str] = mapped_column(
        String(32), nullable=False, default=""
    )  # "" | manual_acknowledged | verified_resolution
    verification_evidence_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    verification_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    updated_by: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)

    diagnosis: Mapped[DiagnosisRecord] = relationship(back_populates="recommendations")


class RetrainingJobRecord(Base):
    """Persistent controlled recovery/retraining job with gate checks & approval audit."""

    __tablename__ = "retraining_jobs"
    __table_args__ = (
        Index("ix_retraining_jobs_model_created", "model_id", "created_at"),
        Index("ix_retraining_jobs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    source_diagnosis_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("diagnoses.id", ondelete="SET NULL"), nullable=True
    )
    champion_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    candidate_version_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    run_source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="benchmark_recovery"
    )  # benchmark_recovery | production_recovery
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="queued"
    )  # queued | running | completed | failed | cancelled | blocked
    eligibility_outcome: Mapped[str] = mapped_column(
        String(40), nullable=False, default="retraining_recommended"
    )
    blocked_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    current_stage: Mapped[str] = mapped_column(String(48), nullable=False, default="queued")
    progress_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    stage_log_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    train_hashes_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    verified_labels_used_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    evaluation_split_name: Mapped[str] = mapped_column(
        String(48), nullable=False, default="locked_test_set"
    )
    holdout_eval_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    comparison_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    gate_decision: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending"
    )  # pending | candidate_eligible | retain_champion | blocked | failed
    gate_checks_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    approval_status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="not_applicable"
    )  # not_applicable | pending | approved | rejected
    approval_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    approved_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    approved_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_by: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    started_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    completed_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class HoldoutEvaluationRecord(Base):
    """Audit trail tracking every evaluation run against a held-out split to guard reuse."""

    __tablename__ = "holdout_evaluations"
    __table_args__ = (
        Index("ix_holdout_evals_model_split", "model_id", "evaluation_split_name"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    retraining_job_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("retraining_jobs.id", ondelete="SET NULL"), nullable=True
    )
    candidate_version_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    evaluation_split_name: Mapped[str] = mapped_column(String(48), nullable=False)
    member_hashes_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    actor: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)


class ReportRecord(Base):
    """Immutable generated report snapshot with SHA-256 checksum & lineage pointers."""

    __tablename__ = "reports"
    __table_args__ = (
        Index("ix_reports_model_created", "model_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    model_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    model_version_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    template_type: Mapped[str] = mapped_column(
        String(40), nullable=False
    )  # model_health | drift_analysis | fairness_reliability | executive_governance
    detail_level: Mapped[str] = mapped_column(
        String(20), nullable=False, default="executive"
    )  # executive | technical
    report_format: Mapped[str] = mapped_column(String(12), nullable=False)  # json | csv | html
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="all")
    window_label: Mapped[str] = mapped_column(String(32), nullable=False, default="all")
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    artifact_rel_path: Mapped[str] = mapped_column(String(400), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lineage_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    evidence_coverage_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    generated_by: Mapped[str] = mapped_column(String(80), nullable=False, default="local-dev")
    created_at: Mapped[str] = mapped_column(String(40), nullable=False, default=_utc_now_iso)
