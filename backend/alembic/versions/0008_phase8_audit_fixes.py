"""Phase 8 audit fixes: holdout membership & train hash overlap tracking."""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0008_phase8_audit_fixes"
down_revision = "0007_phase7_reports"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "retraining_jobs",
        sa.Column("train_hashes_json", sa.Text(), nullable=False, server_default="[]"),
    )
    op.add_column(
        "holdout_evaluations",
        sa.Column("member_hashes_json", sa.Text(), nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    with op.batch_alter_table("holdout_evaluations") as batch_op:
        batch_op.drop_column("member_hashes_json")
    with op.batch_alter_table("retraining_jobs") as batch_op:
        batch_op.drop_column("train_hashes_json")
