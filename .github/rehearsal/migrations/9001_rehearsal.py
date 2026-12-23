"""Rehearsal only: a release that changes the schema. Never part of a published image."""

import sqlalchemy as sa
from alembic import op

revision = "9001_rehearsal"
# Replaced with the real head when the rehearsal builds its image.
down_revision = "@HEAD@"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("rehearsal_added", sa.Column("id", sa.Integer, primary_key=True))
