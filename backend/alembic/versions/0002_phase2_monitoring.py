"""Phase 2 live monitoring schema: batches, prediction logs, labels, label revision logs.

Revision ID: 0002_phase2_monitoring
Revises: 0001_phase1_registry_core
Create Date: 2026-12-20
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_phase2_monitoring"
down_revision: str | None = "0001_phase1_registry_core"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "monitoring_batches",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("ingestion_mode", sa.String(length=24), nullable=False),
        sa.Column("scenario_config_json", sa.Text(), nullable=False),
        sa.Column("total_rows_received", sa.Integer(), nullable=False),
        sa.Column("succeeded_count", sa.Integer(), nullable=False),
        sa.Column("failed_count", sa.Integer(), nullable=False),
        sa.Column("missing_value_rows", sa.Integer(), nullable=False),
        sa.Column("unseen_category_rows", sa.Integer(), nullable=False),
        sa.Column("schema_warning_rows", sa.Integer(), nullable=False),
        sa.Column("avg_inference_latency_ms", sa.Float(), nullable=False),
        sa.Column("p95_inference_latency_ms", sa.Float(), nullable=False),
        sa.Column("batch_processing_ms", sa.Float(), nullable=False),
        sa.Column("target_column_ignored", sa.Boolean(), nullable=False),
        sa.Column("synthetic_labels_blocked", sa.Boolean(), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("ingested_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_monitoring_batches_model_created",
        "monitoring_batches",
        ["model_id", "ingested_at"],
        unique=False,
    )

    op.create_table(
        "prediction_logs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("request_id", sa.String(length=48), nullable=False),
        sa.Column("batch_id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("mlflow_version", sa.String(length=32), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("external_row_id", sa.String(length=120), nullable=True),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("features_json", sa.Text(), nullable=False),
        sa.Column("sensitive_attrs_json", sa.Text(), nullable=False),
        sa.Column("predicted_label", sa.String(length=64), nullable=True),
        sa.Column("predicted_proba", sa.Float(), nullable=True),
        sa.Column("predicted_value", sa.Float(), nullable=True),
        sa.Column("inference_latency_ms", sa.Float(), nullable=False),
        sa.Column("missing_fields_json", sa.Text(), nullable=False),
        sa.Column("unseen_categories_json", sa.Text(), nullable=False),
        sa.Column("schema_warnings_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["batch_id"], ["monitoring_batches.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("request_id"),
    )
    op.create_index(
        "ix_prediction_logs_model_created",
        "prediction_logs",
        ["model_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_prediction_logs_version_created",
        "prediction_logs",
        ["model_version_id", "created_at"],
        unique=False,
    )
    op.create_index("ix_prediction_logs_batch", "prediction_logs", ["batch_id"], unique=False)

    op.create_table(
        "ground_truth_labels",
        sa.Column("prediction_id", sa.String(length=32), nullable=False),
        sa.Column("true_label", sa.String(length=64), nullable=False),
        sa.Column("true_value", sa.Float(), nullable=True),
        sa.Column("label_source", sa.String(length=64), nullable=False),
        sa.Column("revision_count", sa.Integer(), nullable=False),
        sa.Column("verified", sa.Boolean(), nullable=False),
        sa.Column("labeled_by", sa.String(length=80), nullable=False),
        sa.Column("labeled_at", sa.String(length=40), nullable=False),
        sa.Column("updated_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["prediction_id"], ["prediction_logs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("prediction_id"),
    )

    op.create_table(
        "label_revision_logs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("prediction_id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("previous_label", sa.String(length=64), nullable=True),
        sa.Column("new_label", sa.String(length=64), nullable=False),
        sa.Column("action", sa.String(length=24), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["prediction_id"], ["prediction_logs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_label_revisions_prediction",
        "label_revision_logs",
        ["prediction_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_label_revisions_prediction", table_name="label_revision_logs")
    op.drop_table("label_revision_logs")
    op.drop_table("ground_truth_labels")
    op.drop_index("ix_prediction_logs_batch", table_name="prediction_logs")
    op.drop_index("ix_prediction_logs_version_created", table_name="prediction_logs")
    op.drop_index("ix_prediction_logs_model_created", table_name="prediction_logs")
    op.drop_table("prediction_logs")
    op.drop_index("ix_monitoring_batches_model_created", table_name="monitoring_batches")
    op.drop_table("monitoring_batches")
