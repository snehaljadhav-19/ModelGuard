"""Phase 4 reliability, fairness, and SHAP tables.

Revision ID: 0004_phase4_reliability
Revises: 0003_phase3_drift
Create Date: 2026-12-20
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004_phase4_reliability"
down_revision: str | None = "0003_phase3_drift"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "reliability_runs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("window_label", sa.String(length=32), nullable=False),
        sa.Column("task_type", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("eligible_count", sa.Integer(), nullable=False),
        sa.Column("evaluated_count", sa.Integer(), nullable=False),
        sa.Column("label_coverage_pct", sa.Float(), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("baseline_metrics_json", sa.Text(), nullable=False),
        sa.Column("confidence_intervals_json", sa.Text(), nullable=False),
        sa.Column("diagnostics_json", sa.Text(), nullable=False),
        sa.Column("fairness_status", sa.String(length=32), nullable=False),
        sa.Column("fairness_summary_json", sa.Text(), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_reliability_runs_model_created", "reliability_runs", ["model_id", "created_at"]
    )
    op.create_index(
        "ix_reliability_runs_version_created",
        "reliability_runs",
        ["model_version_id", "created_at"],
    )

    op.create_table(
        "fairness_group_metrics",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("reliability_run_id", sa.String(length=32), nullable=False),
        sa.Column("sensitive_attribute", sa.String(length=120), nullable=False),
        sa.Column("group_value", sa.String(length=120), nullable=False),
        sa.Column("group_size", sa.Integer(), nullable=False),
        sa.Column("low_sample_warning", sa.Boolean(), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("confidence_intervals_json", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["reliability_run_id"], ["reliability_runs.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_fairness_group_run_attr",
        "fairness_group_metrics",
        ["reliability_run_id", "sensitive_attribute"],
    )

    op.create_table(
        "shap_runs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("explainer_type", sa.String(length=64), nullable=False),
        sa.Column("output_scale", sa.String(length=40), nullable=False),
        sa.Column("background_sample_size", sa.Integer(), nullable=False),
        sa.Column("evaluated_sample_size", sa.Integer(), nullable=False),
        sa.Column("additivity_max_error", sa.Float(), nullable=True),
        sa.Column("additivity_passed", sa.Boolean(), nullable=False),
        sa.Column("spearman_rank_corr", sa.Float(), nullable=True),
        sa.Column("global_importance_json", sa.Text(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_shap_runs_model_created", "shap_runs", ["model_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_shap_runs_model_created", table_name="shap_runs")
    op.drop_table("shap_runs")
    op.drop_index("ix_fairness_group_run_attr", table_name="fairness_group_metrics")
    op.drop_table("fairness_group_metrics")
    op.drop_index("ix_reliability_runs_version_created", table_name="reliability_runs")
    op.drop_index("ix_reliability_runs_model_created", table_name="reliability_runs")
    op.drop_table("reliability_runs")
