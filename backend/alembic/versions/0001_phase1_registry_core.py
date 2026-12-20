"""Phase 1 registry core schema: datasets, models, versions, deployments, audit logs.

Revision ID: 0001_phase1_registry_core
Revises:
Create Date: 2026-12-19
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_phase1_registry_core"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("slug", sa.String(length=120), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_reference", sa.String(length=500), nullable=False),
        sa.Column("license", sa.String(length=200), nullable=False),
        sa.Column("task_type", sa.String(length=40), nullable=False),
        sa.Column("target_column", sa.String(length=120), nullable=False),
        sa.Column("positive_label", sa.String(length=64), nullable=True),
        sa.Column("entity_column", sa.String(length=120), nullable=True),
        sa.Column("timestamp_column", sa.String(length=120), nullable=True),
        sa.Column("sensitive_columns_json", sa.Text(), nullable=False),
        sa.Column("feature_schema_json", sa.Text(), nullable=False),
        sa.Column("quality_profile_json", sa.Text(), nullable=False),
        sa.Column("split_strategy", sa.String(length=64), nullable=False),
        sa.Column("split_summary_json", sa.Text(), nullable=False),
        sa.Column("raw_sha256", sa.String(length=64), nullable=False),
        sa.Column("schema_hash", sa.String(length=64), nullable=False),
        sa.Column("row_count_raw", sa.Integer(), nullable=False),
        sa.Column("row_count_dedup", sa.Integer(), nullable=False),
        sa.Column("duplicates_removed", sa.Integer(), nullable=False),
        sa.Column("storage_dir", sa.String(length=500), nullable=False),
        sa.Column("random_seed", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
        sa.UniqueConstraint("slug"),
    )

    op.create_table(
        "models",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=140), nullable=False),
        sa.Column("mlflow_model_name", sa.String(length=140), nullable=False),
        sa.Column("dataset_id", sa.String(length=32), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("task_type", sa.String(length=40), nullable=False),
        sa.Column("target_column", sa.String(length=120), nullable=False),
        sa.Column("positive_label", sa.String(length=64), nullable=True),
        sa.Column("sensitive_columns_json", sa.Text(), nullable=False),
        sa.Column("feature_schema_json", sa.Text(), nullable=False),
        sa.Column("active_version_id", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.Column("updated_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("mlflow_model_name"),
        sa.UniqueConstraint("name"),
    )

    op.create_table(
        "model_versions",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("mlflow_model_name", sa.String(length=140), nullable=False),
        sa.Column("mlflow_version", sa.String(length=32), nullable=False),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=False),
        sa.Column("lifecycle_status", sa.String(length=32), nullable=False),
        sa.Column("is_active_champion", sa.Boolean(), nullable=False),
        sa.Column("algorithm", sa.String(length=80), nullable=False),
        sa.Column("hyperparams_json", sa.Text(), nullable=False),
        sa.Column("serialization_format", sa.String(length=32), nullable=False),
        sa.Column("skops_trusted_types_json", sa.Text(), nullable=False),
        sa.Column("artifact_path", sa.String(length=600), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("schema_hash", sa.String(length=64), nullable=False),
        sa.Column("reference_stats_path", sa.String(length=600), nullable=False),
        sa.Column("decision_threshold", sa.Float(), nullable=True),
        sa.Column("split_strategy", sa.String(length=64), nullable=False),
        sa.Column("split_summary_json", sa.Text(), nullable=False),
        sa.Column("val_metrics_json", sa.Text(), nullable=False),
        sa.Column("locked_test_metrics_json", sa.Text(), nullable=False),
        sa.Column("training_duration_ms", sa.Float(), nullable=False),
        sa.Column("random_seed", sa.Integer(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("mlflow_model_name", "mlflow_version", name="uq_mlflow_model_version"),
        sa.UniqueConstraint("model_id", "version_number", name="uq_model_version_number"),
    )
    op.create_index(
        "ix_model_versions_model_created",
        "model_versions",
        ["model_id", "created_at"],
        unique=False,
    )

    op.create_table(
        "deployment_events",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("from_version_id", sa.String(length=32), nullable=True),
        sa.Column("to_version_id", sa.String(length=32), nullable=False),
        sa.Column("to_mlflow_version", sa.String(length=32), nullable=False),
        sa.Column("to_artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("metrics_snapshot_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["to_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_deployment_events_model_created",
        "deployment_events",
        ["model_id", "created_at"],
        unique=False,
    )

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("action", sa.String(length=80), nullable=False),
        sa.Column("resource_type", sa.String(length=64), nullable=False),
        sa.Column("resource_id", sa.String(length=64), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=True),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audit_logs_created", "audit_logs", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_audit_logs_created", table_name="audit_logs")
    op.drop_table("audit_logs")
    op.drop_index("ix_deployment_events_model_created", table_name="deployment_events")
    op.drop_table("deployment_events")
    op.drop_index("ix_model_versions_model_created", table_name="model_versions")
    op.drop_table("model_versions")
    op.drop_table("models")
    op.drop_table("datasets")
