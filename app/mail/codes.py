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


async def draft_code(session: AsyncSession, user_id: UUID, kind: EmailKind) -> tuple[UUID, str]:
    """A code that works only after `activate_code`: its mail is not accepted yet.

    It is stored as already expired, so earlier codes stay the only usable ones.
    """
    code = new_secret()
    code_id = await session.scalar(
        insert(EmailToken)
        .values(
            code_hash=hash_secret(code),
            user_id=user_id,
            kind=kind,
            expires_at=func.clock_timestamp(),
        )
        .returning(EmailToken.id)
    )
    return code_id, code


async def activate_code(session: AsyncSession, code_id: UUID, kind: EmailKind) -> None:
    """Start the code's lifetime and void the older ones of this kind.

    Nothing happens to a code that was voided since it was drafted.
    """
    activated = (
        await session.execute(
            update(EmailToken)
            .where(EmailToken.id == code_id, EmailToken.used_at.is_(None))
            .values(expires_at=func.clock_timestamp() + CODE_LIFETIMES[kind])
            .returning(EmailToken.user_id, EmailToken.created_at)
        )
    ).one_or_none()
    if activated is None:
        return
    await session.execute(
        update(EmailToken)
        .where(
            EmailToken.user_id == activated.user_id,
            EmailToken.kind == kind,
            EmailToken.used_at.is_(None),
            EmailToken.created_at < activated.created_at,
        )
        .values(used_at=func.clock_timestamp())
    )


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
