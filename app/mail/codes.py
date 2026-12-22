"""Outbox rows and single-use email codes. The caller owns the transaction.

Take the user lock (`security.lock_user`) before any function that writes for an
existing account.
"""

from datetime import timedelta
from enum import StrEnum
from uuid import UUID

from sqlalchemy import func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import EmailOutbox, EmailToken
from app.tokens import hash_secret, new_secret


class EmailKind(StrEnum):
    VERIFY = "verify"
    RESET = "reset"


CODE_LIFETIMES = {
    EmailKind.VERIFY: timedelta(hours=24),
    EmailKind.RESET: timedelta(minutes=30),
}
# Mails one account may cause per hour, of both kinds together.
HOURLY_MAIL_LIMIT = 3


async def queue_email(session: AsyncSession, user_id: UUID, kind: EmailKind) -> None:
    """Ask the mailer for one mail, unless the account has had its hourly share."""
    recent = await session.scalar(
        select(func.count())
        .select_from(EmailOutbox)
        .where(
            EmailOutbox.user_id == user_id,
            EmailOutbox.created_at > func.clock_timestamp() - timedelta(hours=1),
        )
    )
    if recent < HOURLY_MAIL_LIMIT:
        await session.execute(insert(EmailOutbox).values(user_id=user_id, kind=kind))


async def void_codes(session: AsyncSession, user_id: UUID, kind: EmailKind) -> None:
    await session.execute(
        update(EmailToken)
        .where(
            EmailToken.user_id == user_id,
            EmailToken.kind == kind,
            EmailToken.used_at.is_(None),
        )
        .values(used_at=func.clock_timestamp())
    )


async def drop_waiting_mail(session: AsyncSession, user_id: UUID, kind: EmailKind) -> None:
    """Settle unsent mail so it brings no new code. It still counts for the hour."""
    await session.execute(
        update(EmailOutbox)
        .where(
            EmailOutbox.user_id == user_id,
            EmailOutbox.kind == kind,
            EmailOutbox.sent_at.is_(None),
        )
        .values(sent_at=func.clock_timestamp(), lease_token=None, lease_expires_at=None)
    )


async def issue_code(session: AsyncSession, user_id: UUID, kind: EmailKind) -> str:
    """A new code that replaces the account's earlier ones of this kind."""
    await void_codes(session, user_id, kind)
    code = new_secret()
    await session.execute(
        insert(EmailToken).values(
            code_hash=hash_secret(code),
            user_id=user_id,
            kind=kind,
            expires_at=func.clock_timestamp() + CODE_LIFETIMES[kind],
        )
    )
    return code


def _usable(code: str, kind: EmailKind):
    return (
        EmailToken.code_hash == hash_secret(code),
        EmailToken.kind == kind,
        EmailToken.used_at.is_(None),
        EmailToken.expires_at > func.clock_timestamp(),
    )


async def code_owner(session: AsyncSession, code: str, kind: EmailKind) -> UUID | None:
    """Who a usable code belongs to. Spends nothing: lock that user, then `spend_code`."""
    return await session.scalar(select(EmailToken.user_id).where(*_usable(code, kind)))


async def spend_code(session: AsyncSession, code: str, kind: EmailKind) -> bool:
    spent = await session.scalar(
        update(EmailToken)
        .where(*_usable(code, kind))
        .values(used_at=func.clock_timestamp())
        .returning(EmailToken.id)
    )
    return spent is not None
