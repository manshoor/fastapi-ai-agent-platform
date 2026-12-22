"""Run with ``python -m app.mail.worker``.

    claim     one due row, SKIP LOCKED -> lease, attempts + 1, commit
    prepare   lock user -> new code, older ones of that kind voided, commit
    send      SMTP over TLS in a thread, no transaction open
    settle    fenced by the lease: sent, or back off

A send whose outcome is unknown is retried with a new code. After MAX_ATTEMPTS a row is
left unsent for the operator, and purged with the rest after a week.
"""

import asyncio
import logging
import smtplib
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ai.dispatcher import install_stop_signals, wait_for_tick
from app.db import create_engine, create_session_factory
from app.mail import smtp
from app.mail.codes import CODE_LIFETIMES, EmailKind, issue_code
from app.mail.config import MailSettings
from app.models import EmailOutbox, EmailToken, RefreshToken, User
from app.security import lock_user

# Named explicitly: `python -m` would call this module __main__, outside app.mail.
logger = logging.getLogger("app.mail.worker")
SessionFactory = async_sessionmaker[AsyncSession]
MAX_ATTEMPTS = 5
# Longer than any send: each socket operation is bounded by SMTP_TIMEOUT_SECONDS.
LEASE = timedelta(minutes=3)
FIRST_RETRY_SECONDS = 30
RETENTION = timedelta(days=7)
PURGE_EVERY_SECONDS = 3600
PURGE_BATCH = 1000

# Kind -> subject, what to do with the code, link path.
MAIL_TEXT = {
    EmailKind.VERIFY: (
        "Verify your email",
        "Sign in, then use this code to verify your email address",
        "verify-email",
    ),
    EmailKind.RESET: (
        "Reset your password",
        "Use this code to set a new password",
        "reset-password",
    ),
}


@dataclass(frozen=True)
class Claim:
    row_id: UUID
    user_id: UUID
    kind: EmailKind
    attempt: int
    lease: UUID


@dataclass(frozen=True)
class Mail:
    recipient: str = field(repr=False)
    code: str = field(repr=False)


async def _claim(session_factory: SessionFactory) -> Claim | None:
    async with session_factory() as session:
        row = await session.scalar(
            select(EmailOutbox)
            .where(
                EmailOutbox.sent_at.is_(None),
                EmailOutbox.attempts < MAX_ATTEMPTS,
                EmailOutbox.available_at <= func.clock_timestamp(),
                or_(
                    EmailOutbox.lease_token.is_(None),
                    EmailOutbox.lease_expires_at <= func.clock_timestamp(),
                ),
            )
            .order_by(EmailOutbox.available_at, EmailOutbox.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if row is None:
            return None
        now = await session.scalar(select(func.clock_timestamp()))
        row.lease_token = uuid4()
        row.lease_expires_at = now + LEASE
        row.attempts += 1
        claim = Claim(row.id, row.user_id, EmailKind(row.kind), row.attempts, row.lease_token)
        await session.commit()
        return claim


async def _prepare(session_factory: SessionFactory, claim: Claim) -> Mail | None:
    """The address and a fresh code; None when there is nothing left to send."""
    async with session_factory() as session:
        if await lock_user(session, claim.user_id) is None:
            return None
        user = (
            await session.execute(
                select(User.email, User.email_verified_at).where(User.id == claim.user_id)
            )
        ).one()
        if claim.kind is EmailKind.VERIFY and user.email_verified_at is not None:
            return None
        code = await issue_code(session, claim.user_id, claim.kind)
        await session.commit()
        return Mail(user.email, code)


async def _settle(session_factory: SessionFactory, claim: Claim, **values) -> None:
    async with session_factory() as session:
        await session.execute(
            update(EmailOutbox)
            .where(EmailOutbox.id == claim.row_id, EmailOutbox.lease_token == claim.lease)
            .values(lease_token=None, lease_expires_at=None, **values)
        )
        await session.commit()


def _body(settings: MailSettings, kind: EmailKind, code: str) -> str:
    _, action, path = MAIL_TEXT[kind]
    hours, remainder = divmod(int(CODE_LIFETIMES[kind].total_seconds()), 3600)
    lifetime = f"{hours} hours" if hours else f"{remainder // 60} minutes"
    lines = [f"{action}. It expires in {lifetime}.", "", f"Code: {code}"]

    # The code goes after "#", which browsers never send to the server or its logs.
    if settings.email_link_base_url is not None:
        base = settings.email_link_base_url.rstrip("/")
        lines += ["", f"{base}/{path}#code={code}"]

    lines += ["", "If you did not ask for this, ignore this mail.", ""]
    return "\n".join(lines)


async def deliver_once(session_factory: SessionFactory, settings: MailSettings) -> bool:
    """Handle one due row. False when none is due."""
    claim = await _claim(session_factory)
    if claim is None:
        return False

    mail = await _prepare(session_factory, claim)
    if mail is None:
        await _settle(session_factory, claim, sent_at=func.clock_timestamp())
        return True

    subject = MAIL_TEXT[claim.kind][0]
    body = _body(settings, claim.kind, mail.code)
    message = smtp.compose(settings, mail.recipient, subject, body)
    try:
        await asyncio.to_thread(smtp.send, settings, message)
    except (smtplib.SMTPException, OSError) as error:
        # SMTP errors quote addresses: log the class only.
        logger.warning(
            "Mail send failed exception=%s attempt=%d of %d",
            type(error).__name__,
            claim.attempt,
            MAX_ATTEMPTS,
        )
        delay = timedelta(seconds=FIRST_RETRY_SECONDS * 2 ** (claim.attempt - 1))
        await _settle(session_factory, claim, available_at=func.clock_timestamp() + delay)
        return True

    await _settle(session_factory, claim, sent_at=func.clock_timestamp())
    logger.info("Mail sent kind=%s", claim.kind)
    return True


async def purge(session_factory: SessionFactory) -> None:
    """Drop old mail rows, spent codes and expired refresh tokens, a batch at a time."""
    old = func.clock_timestamp() - RETENTION
    expired = (
        (EmailOutbox, EmailOutbox.created_at < old),
        (EmailToken, EmailToken.expires_at < old),
        # Users who never sign in again keep no expired tokens.
        (RefreshToken, RefreshToken.expires_at <= func.clock_timestamp()),
    )
    async with session_factory() as session:
        for model, condition in expired:
            batch = select(model.id).where(condition).limit(PURGE_BATCH)
            await session.execute(delete(model).where(model.id.in_(batch)))
        await session.commit()


async def run_mailer(settings: MailSettings) -> None:
    stop = asyncio.Event()
    install_stop_signals(stop)
    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    loop = asyncio.get_running_loop()
    next_purge = loop.time()
    try:
        while not stop.is_set():
            if loop.time() >= next_purge:
                await purge(session_factory)
                next_purge = loop.time() + PURGE_EVERY_SECONDS
            if not await deliver_once(session_factory, settings):
                await wait_for_tick(stop, settings.mail_poll_seconds)
    finally:
        await engine.dispose()


def main() -> None:
    # Dependency exceptions may embed URLs or addresses: only this module logs below critical.
    logging.basicConfig(level=logging.CRITICAL)
    logging.getLogger("app.mail").setLevel(logging.INFO)
    try:
        asyncio.run(run_mailer(MailSettings()))
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(f"Mailer stopped: {type(error).__name__}") from None


if __name__ == "__main__":
    main()
