"""Phase 5 AI diagnosis and recommendations schema.

Revision ID: 0005_phase5_diagnosis
Revises: 0004_phase4_reliability
Create Date: 2026-12-20
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0005_phase5_diagnosis"
down_revision: str | None = "0004_phase4_reliability"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "diagnoses",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("window_label", sa.String(length=32), nullable=False),
        sa.Column("drift_run_id", sa.String(length=32), nullable=True),
        sa.Column("reliability_run_id", sa.String(length=32), nullable=True),
        sa.Column("shap_run_id", sa.String(length=32), nullable=True),
        sa.Column("source_mode", sa.String(length=32), nullable=False),
        sa.Column("llm_model", sa.String(length=80), nullable=True),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("overall_status", sa.String(length=32), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("findings_json", sa.Text(), nullable=False),
        sa.Column("contradictions_json", sa.Text(), nullable=False),
        sa.Column("stale_warnings_json", sa.Text(), nullable=False),
        sa.Column("evidence_packet_json", sa.Text(), nullable=False),
        sa.Column("recovery_handoff_json", sa.Text(), nullable=False),
        sa.Column("actor", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_diagnoses_model_created", "diagnoses", ["model_id", "created_at"])
    op.create_index(
        "ix_diagnoses_version_created", "diagnoses", ["model_version_id", "created_at"]
    )

    op.create_table(
        "recommendations",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("diagnosis_id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("category", sa.String(length=48), nullable=False),
        sa.Column("action_title", sa.String(length=200), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("evidence_strength", sa.String(length=24), nullable=False),
        sa.Column("evidence_ids_json", sa.Text(), nullable=False),
        sa.Column("target_route", sa.String(length=120), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("verification_note", sa.Text(), nullable=False),
        sa.Column("updated_by", sa.String(length=80), nullable=False),
        sa.Column("updated_at", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["diagnosis_id"], ["diagnoses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_recommendations_diagnosis", "recommendations", ["diagnosis_id"])
    op.create_index("ix_recommendations_status", "recommendations", ["status"])


def downgrade() -> None:
    op.drop_index("ix_recommendations_status", table_name="recommendations")
    op.drop_index("ix_recommendations_diagnosis", table_name="recommendations")
    op.drop_table("recommendations")
    op.drop_index("ix_diagnoses_version_created", table_name="diagnoses")
    op.drop_index("ix_diagnoses_model_created", table_name="diagnoses")
    op.drop_table("diagnoses")
