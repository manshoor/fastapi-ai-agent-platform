"""Opaque single-use credentials: refresh tokens and the hashing every code shares.

    login    -> new family, expires_at = now + lifetime
    refresh  -> lock user -> unused: mark used, child in the same family, same expiry
                          -> used:   revoke the whole family (someone has a copy)
    logout, password change, account deletion -> revoke under the same user lock

Only SHA-256 hashes are stored. The values are 32 random bytes, so a fast hash is enough.
Every function runs inside the caller's transaction; the caller commits.
"""

import hashlib
import secrets
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import RefreshToken
from app.security import lock_user

SECRET_BYTES = 32


def hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_secret() -> str:
    return secrets.token_urlsafe(SECRET_BYTES)


async def issue_refresh(
    session: AsyncSession, user_id: UUID, family_id: UUID, expires_at: datetime
) -> str:
    token = new_secret()
    await session.execute(
        insert(RefreshToken).values(
            token_hash=hash_secret(token),
            user_id=user_id,
            family_id=family_id,
            expires_at=expires_at,
        )
    )
    return token


async def start_family(session: AsyncSession, user_id: UUID, lifetime: timedelta) -> str:
    """A login's first refresh token. The caller holds the user lock."""
    # Expired rows are no longer needed for reuse detection.
    await session.execute(
        delete(RefreshToken).where(
            RefreshToken.user_id == user_id, RefreshToken.expires_at <= func.clock_timestamp()
        )
    )
    now = await session.scalar(select(func.clock_timestamp()))
    return await issue_refresh(session, user_id, uuid4(), now + lifetime)


async def _find(session: AsyncSession, token: str) -> tuple[UUID, UUID] | None:
    """The user and family of a token, read before the user lock."""
    row = (
        await session.execute(
            select(RefreshToken.user_id, RefreshToken.family_id).where(
                RefreshToken.token_hash == hash_secret(token)
            )
        )
    ).one_or_none()
    return None if row is None else (row.user_id, row.family_id)


async def _revoke(session: AsyncSession, *conditions) -> None:
    await session.execute(
        update(RefreshToken)
        .where(*conditions, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=func.clock_timestamp())
    )


async def revoke_all(session: AsyncSession, user_id: UUID) -> None:
    """The caller holds the user lock, so no rotation can add a token meanwhile."""
    await _revoke(session, RefreshToken.user_id == user_id)


async def revoke_token_family(session: AsyncSession, token: str) -> None:
    """Sign one login out. An unknown token changes nothing."""
    found = await _find(session, token)
    if found is None:
        return
    user_id, family_id = found
    await lock_user(session, user_id)
    await _revoke(session, RefreshToken.family_id == family_id)


async def rotate_refresh(session: AsyncSession, token: str) -> tuple[UUID, str] | None:
    """Spend a token for its successor; None when it may not be used.

    The caller commits in both cases: a reused token's family revocation must persist.
    """
    found = await _find(session, token)
    if found is None:
        return None
    user_id, family_id = found
    if await lock_user(session, user_id) is None:
        return None

    # Read again under the lock: a rotation or revocation may have just committed.
    row = (
        await session.execute(
            select(
                RefreshToken.id,
                RefreshToken.expires_at,
                RefreshToken.used_at,
                RefreshToken.revoked_at,
                (RefreshToken.expires_at <= func.clock_timestamp()).label("expired"),
            ).where(RefreshToken.token_hash == hash_secret(token))
        )
    ).one_or_none()
    if row is None:
        return None
    if row.used_at is not None:
        await _revoke(session, RefreshToken.family_id == family_id)
        return None
    if row.revoked_at is not None or row.expired:
        return None

    await session.execute(
        update(RefreshToken).where(RefreshToken.id == row.id).values(used_at=func.clock_timestamp())
    )
    return user_id, await issue_refresh(session, user_id, family_id, row.expires_at)
