"""Opaque single-use credentials: refresh tokens and the hashing every code shares.

    token    <family id, 32 hex>.<secret>   one row per login, updated in place
    login    -> lock user -> drop expired and the oldest above the limit -> new row
    refresh  -> lock user -> secret matches: new secret, same expiry
                          -> it does not:   delete the login (someone has a copy)
    logout, sign out everywhere, password change, account deletion -> delete rows

One row per login bounds the table however often a token is refreshed. The family id is
random and appears nowhere else: never log it. Only the secret's SHA-256 hash is stored;
the secret is 32 random bytes, so a fast hash is enough. Every function runs inside the
caller's transaction; the caller commits.
"""

import hashlib
import hmac
import re
import secrets
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import RefreshToken
from app.security import lock_user

SECRET_BYTES = 32
# A further login signs the oldest one out; it is never refused.
MAX_LIVE_LOGINS = 50
_TOKEN = re.compile(r"([0-9a-f]{32})\.([A-Za-z0-9_-]{43})")


def hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_secret() -> str:
    return secrets.token_urlsafe(SECRET_BYTES)


def _parse(token: str) -> tuple[UUID, str] | None:
    matched = _TOKEN.fullmatch(token)
    return None if matched is None else (UUID(hex=matched[1]), matched[2])


async def _lock_login(session: AsyncSession, family_id: UUID) -> UUID | None:
    """Lock the login's user and return their id; None when there is no such login."""
    owner = select(RefreshToken.user_id).where(RefreshToken.id == family_id)
    user_id = await session.scalar(owner)
    if user_id is None or await lock_user(session, user_id) is None:
        return None
    return user_id


async def _delete(session: AsyncSession, *conditions) -> None:
    await session.execute(delete(RefreshToken).where(*conditions))


async def start_family(session: AsyncSession, user_id: UUID, lifetime: timedelta) -> str:
    """A new login's first refresh token. The caller holds the user lock."""
    owned = RefreshToken.user_id == user_id
    await _delete(session, owned, RefreshToken.expires_at <= func.clock_timestamp())

    # Keep the newest ones, leaving room for this login.
    newest = (
        select(RefreshToken.id)
        .where(owned)
        .order_by(RefreshToken.created_at.desc(), RefreshToken.id.desc())
        .limit(MAX_LIVE_LOGINS - 1)
    )
    await _delete(session, owned, RefreshToken.id.not_in(newest))

    family_id, secret = uuid4(), new_secret()
    await session.execute(
        insert(RefreshToken).values(
            id=family_id,
            user_id=user_id,
            token_hash=hash_secret(secret),
            expires_at=func.clock_timestamp() + lifetime,
            created_at=func.clock_timestamp(),
        )
    )
    return f"{family_id.hex}.{secret}"


async def revoke_all(session: AsyncSession, user_id: UUID) -> None:
    """The caller holds the user lock, so no login or rotation can run meanwhile."""
    await _delete(session, RefreshToken.user_id == user_id)


async def revoke_token_family(session: AsyncSession, token: str) -> None:
    """Sign one login out. An unknown or malformed token changes nothing.

    The secret need not match: a current one is a sign-out, and any other is reuse.
    Both end this login.
    """
    parsed = _parse(token)
    if parsed is None:
        return
    family_id, _ = parsed
    if await _lock_login(session, family_id) is not None:
        await _delete(session, RefreshToken.id == family_id)


async def _replace_secret(session: AsyncSession, family_id: UUID) -> str:
    secret = new_secret()
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.id == family_id)
        .values(token_hash=hash_secret(secret))
    )
    return f"{family_id.hex}.{secret}"


async def rotate_refresh(session: AsyncSession, token: str) -> tuple[UUID, str] | None:
    """Spend a token for its successor; None when it may not be used.

    The caller commits in both cases: ending a reused login must persist.
    """
    parsed = _parse(token)
    if parsed is None:
        return None
    family_id, secret = parsed
    user_id = await _lock_login(session, family_id)
    if user_id is None:
        return None

    # Read under the lock: a rotation or sign-out may have just committed.
    row = (
        await session.execute(
            select(
                RefreshToken.token_hash,
                (RefreshToken.expires_at <= func.clock_timestamp()).label("expired"),
            ).where(RefreshToken.id == family_id)
        )
    ).one_or_none()
    if row is None or row.expired:
        return None
    if not hmac.compare_digest(row.token_hash, hash_secret(secret)):
        await _delete(session, RefreshToken.id == family_id)
        return None
    return user_id, await _replace_secret(session, family_id)
