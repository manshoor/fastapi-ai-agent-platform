"""Invite codes for invite-only registration. Only a code's hash is stored.

Every function runs inside the caller's transaction; the caller commits.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import Row, func, insert, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Invite, User
from app.tokens import hash_secret, new_secret

LIST_LIMIT = 500


@dataclass(frozen=True)
class NewInvite:
    id: UUID
    expires_at: datetime
    # Shown once to the operator; never stored.
    code: str = field(repr=False)


# An invite works when unused, unrevoked, unexpired and not bound to another address.
def _usable(code: str, email: str):
    return (
        Invite.code_hash == hash_secret(code),
        Invite.used_at.is_(None),
        Invite.revoked_at.is_(None),
        Invite.expires_at > func.clock_timestamp(),
        or_(Invite.email.is_(None), Invite.email == email),
    )


async def create_invite(
    session: AsyncSession, *, email: str | None, lifetime: timedelta
) -> NewInvite:
    code = new_secret()
    row = (
        await session.execute(
            insert(Invite)
            .values(
                code_hash=hash_secret(code),
                email=email,
                expires_at=func.clock_timestamp() + lifetime,
            )
            .returning(Invite.id, Invite.expires_at)
        )
    ).one()
    return NewInvite(row.id, row.expires_at, code)


async def is_usable(session: AsyncSession, code: str, email: str) -> bool:
    return await session.scalar(select(Invite.id).where(*_usable(code, email))) is not None


async def claim_invite(session: AsyncSession, code: str, email: str) -> UUID | None:
    """Mark the invite used. A parallel claim waits for this row, then finds it used."""
    return await session.scalar(
        update(Invite)
        .where(*_usable(code, email))
        .values(used_at=func.clock_timestamp())
        .returning(Invite.id)
    )


async def set_invite_user(session: AsyncSession, invite_id: UUID, user_id: UUID) -> None:
    await session.execute(update(Invite).where(Invite.id == invite_id).values(used_by=user_id))


async def forget_address(session: AsyncSession, user_id: UUID) -> None:
    """Remove an account's address from invites when it is deleted."""
    address = select(User.email).where(User.id == user_id).scalar_subquery()
    # Unbound, an unused invite would work for any address: revoke it too.
    await session.execute(
        update(Invite)
        .where(Invite.email == address, Invite.used_at.is_(None))
        .values(email=None, revoked_at=func.coalesce(Invite.revoked_at, func.clock_timestamp()))
    )
    await session.execute(update(Invite).where(Invite.used_by == user_id).values(email=None))


async def list_invites(session: AsyncSession) -> list[Row]:
    """The newest invites first, with the database's view of expiry."""
    statement = (
        select(
            Invite.id,
            Invite.email,
            Invite.expires_at,
            Invite.used_at,
            Invite.revoked_at,
            (Invite.expires_at <= func.clock_timestamp()).label("expired"),
        )
        .order_by(Invite.created_at.desc(), Invite.id)
        .limit(LIST_LIMIT)
    )
    return list((await session.execute(statement)).all())


async def revoke_invite(session: AsyncSession, invite_id: UUID) -> bool:
    revoked = await session.scalar(
        update(Invite)
        .where(Invite.id == invite_id, Invite.used_at.is_(None), Invite.revoked_at.is_(None))
        .values(revoked_at=func.clock_timestamp())
        .returning(Invite.id)
    )
    return revoked is not None
