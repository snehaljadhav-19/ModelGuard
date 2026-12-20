"""Phase 3 drift detection schema: drift_runs and feature_drift_results.

Revision ID: 0003_phase3_drift
Revises: 0002_phase2_monitoring
Create Date: 2026-12-20
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003_phase3_drift"
down_revision: str | None = "0002_phase2_monitoring"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "drift_runs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("window_label", sa.String(length=32), nullable=False),
        sa.Column("overall_status", sa.String(length=32), nullable=False),
        sa.Column("raw_sample_size", sa.Integer(), nullable=False),
        sa.Column("unique_sample_size", sa.Integer(), nullable=False),
        sa.Column("reference_sample_size", sa.Integer(), nullable=False),
        sa.Column("dedup_removed_count", sa.Integer(), nullable=False),
        sa.Column("low_sample_warning", sa.Boolean(), nullable=False),
        sa.Column("features_evaluated", sa.Integer(), nullable=False),
        sa.Column("features_drifted", sa.Integer(), nullable=False),
        sa.Column("features_insufficient", sa.Integer(), nullable=False),
        sa.Column("features_not_applicable", sa.Integer(), nullable=False),
        sa.Column("share_drifted_features", sa.Float(), nullable=False),
        sa.Column("prediction_drift_json", sa.Text(), nullable=False),
        sa.Column("performance_delta_json", sa.Text(), nullable=False),
        sa.Column("concept_drift_assessment_json", sa.Text(), nullable=False),
        sa.Column("thresholds_json", sa.Text(), nullable=False),
        sa.Column("evidently_summary_json", sa.Text(), nullable=False),
        sa.Column("reconciliation_note", sa.Text(), nullable=False),
        sa.Column("evidently_report_path", sa.String(length=600), nullable=True),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_drift_runs_model_created",
        "drift_runs",
        ["model_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_drift_runs_version_created",
        "drift_runs",
        ["model_version_id", "created_at"],
        unique=False,
    )

    op.create_table(
        "feature_drift_results",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("drift_run_id", sa.String(length=32), nullable=False),
        sa.Column("feature_name", sa.String(length=140), nullable=False),
        sa.Column("feature_type", sa.String(length=24), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("severity", sa.String(length=20), nullable=False),
        sa.Column("test_name", sa.String(length=64), nullable=False),
        sa.Column("test_statistic", sa.Float(), nullable=True),
        sa.Column("p_value", sa.Float(), nullable=True),
        sa.Column("fdr_q_value", sa.Float(), nullable=True),
        sa.Column("psi", sa.Float(), nullable=True),
        sa.Column("wasserstein_norm", sa.Float(), nullable=True),
        sa.Column("js_distance", sa.Float(), nullable=True),
        sa.Column("missing_rate_ref", sa.Float(), nullable=False),
        sa.Column("missing_rate_cur", sa.Float(), nullable=False),
        sa.Column("missing_rate_delta", sa.Float(), nullable=False),
        sa.Column("unseen_category_rate", sa.Float(), nullable=False),
        sa.Column("practical_trigger", sa.Boolean(), nullable=False),
        sa.Column("statistical_trigger", sa.Boolean(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("distribution_json", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["drift_run_id"], ["drift_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feature_drift_run_status",
        "feature_drift_results",
        ["drift_run_id", "status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_feature_drift_run_status", table_name="feature_drift_results")
    op.drop_table("feature_drift_results")
    op.drop_index("ix_drift_runs_version_created", table_name="drift_runs")
    op.drop_index("ix_drift_runs_model_created", table_name="drift_runs")
    op.drop_table("drift_runs")
