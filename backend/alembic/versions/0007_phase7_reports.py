"""Phase 7 reports table with immutable checksums and lineage metadata."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0007_phase7_reports"
down_revision = "0006_phase6_retraining"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "reports",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=32), nullable=False),
        sa.Column("model_version_id", sa.String(length=32), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("template_type", sa.String(length=40), nullable=False),
        sa.Column("detail_level", sa.String(length=20), nullable=False),
        sa.Column("report_format", sa.String(length=12), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("window_label", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("artifact_rel_path", sa.String(length=400), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("lineage_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("evidence_coverage_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("generated_by", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.String(length=40), nullable=False),
        sa.ForeignKeyConstraint(["model_id"], ["models.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_reports_model_created", "reports", ["model_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_reports_model_created", table_name="reports")
    op.drop_table("reports")
