"""Accounts: verified email, invites, refresh tokens, email codes and the email outbox.

Revision ID: 0014_accounts
Revises: 0013_memory_tools
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0014_accounts"
down_revision: str | None = "0013_memory_tools"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

UUID = postgresql.UUID(as_uuid=True)
# Literal copy of the model list: a migration must not change when the models do.
EMAIL_KINDS = "'verify','reset'"


def _id() -> sa.Column:
    return sa.Column("id", UUID, primary_key=True)


def _user_id() -> sa.Column:
    return sa.Column("user_id", UUID, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False)


def _time(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=True)


def _due(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False)


def _created(name: str = "created_at") -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    # Fail fast instead of queueing every API statement behind a blocked ALTER.
    op.execute("SET LOCAL lock_timeout = '5s'")
    # Nullable without a default: no table rewrite, and the previous app version ignores it.
    op.add_column("users", _time("email_verified_at"))

    op.create_table(
        "invites",
        _id(),
        sa.Column("code_hash", sa.String(64), nullable=False),
        sa.Column("email", sa.String(254), nullable=True),
        _due("expires_at"),
        sa.Column("used_by", UUID, sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        _time("used_at"),
        _time("revoked_at"),
        _created(),
        sa.UniqueConstraint("code_hash", name="uq_invites_code_hash"),
        sa.CheckConstraint("used_by IS NULL OR used_at IS NOT NULL", name="ck_invites_used"),
    )
    op.create_index("ix_invites_used_by", "invites", ["used_by"])

    op.create_table(
        "refresh_tokens",
        _id(),
        sa.Column("token_hash", sa.String(64), nullable=False),
        _user_id(),
        sa.Column("family_id", UUID, nullable=False),
        _due("expires_at"),
        _time("used_at"),
        _time("revoked_at"),
        _created(),
        sa.UniqueConstraint("token_hash", name="uq_refresh_tokens_token_hash"),
    )
    op.create_index("ix_refresh_tokens_user", "refresh_tokens", ["user_id"])
    op.create_index("ix_refresh_tokens_family", "refresh_tokens", ["family_id"])
    op.create_index("ix_refresh_tokens_expires", "refresh_tokens", ["expires_at"])

    op.create_table(
        "email_tokens",
        _id(),
        sa.Column("code_hash", sa.String(64), nullable=False),
        _user_id(),
        sa.Column("kind", sa.String(8), nullable=False),
        _due("expires_at"),
        _time("used_at"),
        _created(),
        sa.UniqueConstraint("code_hash", name="uq_email_tokens_code_hash"),
        sa.CheckConstraint(f"kind IN ({EMAIL_KINDS})", name="ck_email_tokens_kind"),
    )
    op.create_index("ix_email_tokens_user_kind", "email_tokens", ["user_id", "kind"])
    op.create_index("ix_email_tokens_expires", "email_tokens", ["expires_at"])

    op.create_table(
        "email_outbox",
        _id(),
        _user_id(),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("lease_token", UUID, nullable=True),
        _time("lease_expires_at"),
        _time("sent_at"),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        _created("available_at"),
        _created(),
        sa.CheckConstraint(f"kind IN ({EMAIL_KINDS})", name="ck_email_outbox_kind"),
        sa.CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)", name="ck_email_outbox_lease"
        ),
        sa.CheckConstraint("attempts >= 0", name="ck_email_outbox_attempts"),
    )
    op.create_index("ix_email_outbox_user_created", "email_outbox", ["user_id", "created_at"])
    op.create_index(
        "ix_email_outbox_due",
        "email_outbox",
        ["available_at"],
        postgresql_where=sa.text("sent_at IS NULL"),
    )


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    # Drops every session, invite and pending mail; accounts and items are untouched.
    for table in ("email_outbox", "email_tokens", "refresh_tokens", "invites"):
        op.drop_table(table)
    op.drop_column("users", "email_verified_at")
