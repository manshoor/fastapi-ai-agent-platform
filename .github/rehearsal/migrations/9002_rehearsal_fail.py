"""Rehearsal only: a migration that fails half way. Never part of a published image."""

import sqlalchemy as sa
from alembic import op

revision = "9002_rehearsal_fail"
down_revision = "9001_rehearsal"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("rehearsal_half", sa.Column("id", sa.Integer, primary_key=True))
    op.execute("SELECT 1 / 0")
