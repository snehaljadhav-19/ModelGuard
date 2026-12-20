"""Phase 6 model recovery, retraining jobs, holdout audit & resolution provenance."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0006_phase6_retraining"
down_revision = "0005_phase5_diagnosis"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "recommendations",
        sa.Column("resolution_type", sa.String(length=32), nullable=False, server_default=""),
    )
    op.add_column(
        "recommendations",
        sa.Column(
            "verification_evidence_json",
            sa.Text(),
            nullable=False,
            server_default="{}",
        ),
    )

    op.create_table(
        "retraining_jobs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("source_diagnosis_id", sa.String(length=32), nullable=True),
        sa.Column("champion_version_id", sa.String(length=32), nullable=False),
        sa.Column("candidate_version_id", sa.String(length=32), nullable=True),
        sa.Column("run_source", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("eligibility_outcome", sa.String(length=40), nullable=False),
        sa.Column("blocked_reason", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("current_stage", sa.String(length=48), nullable=False),
        sa.Column("progress_pct", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("stage_log_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("config_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("verified_labels_used_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("evaluation_split_name", sa.String(length=48), nullable=False),
        sa.Column("holdout_eval_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("comparison_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("gate_decision", sa.String(length=32), nullable=False),
        sa.Column("gate_checks_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("approval_status", sa.String(length=24), nullable=False),
        sa.Column("approval_note", sa.Text(), nullable=False, server_default=""),
        sa.Column("approved_by", sa.String(length=80), nullable=True),
        sa.Column("approved_at", sa.String(length=40), nullable=True),
        sa.Column("created_by", sa.String(length=80), nullable=False),
        sa.Column("started_at", sa.String(length=40), nullable=True),
        sa.Column("completed_at", sa.String(length=40), nullable=True),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.Column("updated_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_diagnosis_id"], ["diagnoses.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(
            ["champion_version_id"], ["model_versions.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["candidate_version_id"], ["model_versions.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_retraining_jobs_model_created", "retraining_jobs", ["model_id", "created_at"]
    )
    op.create_index("ix_retraining_jobs_status", "retraining_jobs", ["status"])

    op.create_table(
        "holdout_evaluations",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("retraining_job_id", sa.String(length=32), nullable=True),
        sa.Column("candidate_version_id", sa.String(length=32), nullable=True),
        sa.Column("evaluation_split_name", sa.String(length=48), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["retraining_job_id"], ["retraining_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(
            ["candidate_version_id"], ["model_versions.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_holdout_evals_model_split",
        "holdout_evaluations",
        ["model_id", "evaluation_split_name"],
    )


def downgrade() -> None:
    op.drop_index("ix_holdout_evals_model_split", table_name="holdout_evaluations")
    op.drop_table("holdout_evaluations")
    op.drop_index("ix_retraining_jobs_status", table_name="retraining_jobs")
    op.drop_index("ix_retraining_jobs_model_created", table_name="retraining_jobs")
    op.drop_table("retraining_jobs")
    with op.batch_alter_table("recommendations") as batch_op:
        batch_op.drop_column("verification_evidence_json")
        batch_op.drop_column("resolution_type")
