"""Run with ``python -m app.mail.worker``.

    claim     one due row, SKIP LOCKED -> too old: delete
                                       -> a newer row of its kind exists: settle
                                       -> lease, attempts + 1, commit
    prepare   lock user -> draft a code that does not work yet, commit
    send      SMTP over TLS in a thread, no transaction open; the whole send has its own
              deadline (`smtp.send_budget`), well inside the lease
    activate  accepted: lock user -> the code works, older ones of its kind are voided
    settle    fenced by the lease: sent or back off

A failure is retried with a delay up to MAX_RETRY until the mail is too old (MAX_AGE);
a retry carries a new code. Only a 5xx on the recipient fails at once: that row is kept
as settled (`sent_at`), so it still counts towards the hourly limit. Only rows that are
too old are deleted. When the server is unreachable or refuses the sign-in or sender,
the whole mailer pauses.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ai.dispatcher import install_stop_signals, wait_for_tick
from app.config import SettingsRule
from app.db import create_engine, create_session_factory
from app.mail import smtp
from app.mail.codes import CODE_LIFETIMES, EmailKind, activate_code, draft_code
from app.mail.config import MailSettings
from app.models import EmailOutbox, EmailToken, RefreshToken, User
from app.security import lock_user

# Named explicitly: `python -m` would call this module __main__, outside app.mail.
logger = logging.getLogger("app.mail.worker")
SessionFactory = async_sessionmaker[AsyncSession]
# After this age a mail no longer helps: the user has to ask again.
MAX_AGE = {EmailKind.VERIFY: timedelta(hours=24), EmailKind.RESET: timedelta(hours=1)}
# Longer than any send: see `smtp.send_budget`.
LEASE = timedelta(minutes=3)
FIRST_RETRY = timedelta(seconds=30)
MAX_RETRY = timedelta(minutes=15)
SERVER_PAUSE_SECONDS = 30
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


class SendResult(StrEnum):
    SENT = "sent"
    SKIPPED = "skipped"  # no longer needed


class Delivery(StrEnum):
    IDLE = "idle"  # nothing was due
    HANDLED = "handled"
    SERVER_DOWN = "server_down"  # pause before the next row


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
    code_id: UUID


async def _is_superseded(session: AsyncSession, row: EmailOutbox) -> bool:
    """Whether the account asked again for this kind of mail after this row."""
    newer = select(EmailOutbox.id).where(
        EmailOutbox.user_id == row.user_id,
        EmailOutbox.kind == row.kind,
        EmailOutbox.created_at > row.created_at,
    )
    return await session.scalar(select(newer.exists()))


async def _claim(session_factory: SessionFactory) -> Claim | Delivery:
    """Lease one due row. HANDLED means the row needed no send."""
    async with session_factory() as session:
        row = await session.scalar(
            select(EmailOutbox)
            .where(
                EmailOutbox.sent_at.is_(None),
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
            return Delivery.IDLE
        now = await session.scalar(select(func.clock_timestamp()))
        if row.created_at <= now - MAX_AGE[EmailKind(row.kind)]:
            logger.warning("Mail dropped: too old kind=%s attempts=%d", row.kind, row.attempts)
            await session.delete(row)
            await session.commit()
            return Delivery.HANDLED

        # Only the newest mail of a kind is worth sending: settle the older one unsent.
        if await _is_superseded(session, row):
            logger.info("Mail superseded kind=%s attempts=%d", row.kind, row.attempts)
            row.sent_at = now
            row.lease_token = row.lease_expires_at = None
            await session.commit()
            return Delivery.HANDLED
        row.lease_token = uuid4()
        row.lease_expires_at = now + LEASE
        row.attempts += 1
        claim = Claim(row.id, row.user_id, EmailKind(row.kind), row.attempts, row.lease_token)
        await session.commit()
        return claim


async def _prepare(session_factory: SessionFactory, claim: Claim) -> Mail | None:
    """The address and a drafted code; None when there is nothing left to send."""
    async with session_factory() as session:
        if await lock_user(session, claim.user_id) is None:
            return None
        # Under the lock: a password change may have settled the row since the claim.
        if await session.scalar(select(EmailOutbox.id).where(*_mine(claim))) is None:
            return None
        user = (
            await session.execute(
                select(User.email, User.email_verified_at).where(User.id == claim.user_id)
            )
        ).one()
        if claim.kind is EmailKind.VERIFY and user.email_verified_at is not None:
            return None
        code_id, code = await draft_code(session, claim.user_id, claim.kind)
        await session.commit()
        return Mail(user.email, code, code_id)


async def _activate(session_factory: SessionFactory, claim: Claim, code_id: UUID) -> None:
    async with session_factory() as session:
        if await lock_user(session, claim.user_id) is None:
            return
        await activate_code(session, code_id, claim.kind)
        await session.commit()


def _mine(claim: Claim):
    return (EmailOutbox.id == claim.row_id, EmailOutbox.lease_token == claim.lease)


async def _back_off(session_factory: SessionFactory, claim: Claim) -> None:
    # The exponent is bounded so a long outage cannot overflow it.
    delay = min(FIRST_RETRY * 2 ** min(claim.attempt - 1, 10), MAX_RETRY)
    await _settle(session_factory, claim, available_at=func.clock_timestamp() + delay)


async def _settle(session_factory: SessionFactory, claim: Claim, **values) -> None:
    async with session_factory() as session:
        await session.execute(
            update(EmailOutbox)
            .where(*_mine(claim))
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


async def _send(
    session_factory: SessionFactory, settings: MailSettings, claim: Claim
) -> SendResult:
    """Build and send one mail; nothing is sent when it is no longer needed."""
    mail = await _prepare(session_factory, claim)
    if mail is None:
        return SendResult.SKIPPED
    subject = MAIL_TEXT[claim.kind][0]
    body = _body(settings, claim.kind, mail.code)
    message = smtp.compose(settings, mail.recipient, subject, body)
    await asyncio.to_thread(smtp.send, settings, message)
    await _activate(session_factory, claim, mail.code_id)
    return SendResult.SENT


def _log_failure(error: Exception, claim: Claim) -> None:
    # Messages quote addresses: log the class name only.
    reason, detail = type(error).__name__, ""
    if isinstance(error, smtp.MailError):
        reason = str(error)
        detail = f" step={error.step} code={error.code}"
    logger.warning("Mail send failed exception=%s attempt=%d%s", reason, claim.attempt, detail)


async def deliver_once(session_factory: SessionFactory, settings: MailSettings) -> Delivery:
    """Handle one due row."""
    claim = await _claim(session_factory)
    if isinstance(claim, Delivery):
        return claim

    try:
        result = await _send(session_factory, settings, claim)
    except smtp.RecipientRefused as error:
        # Kept and settled: it counts towards the hourly limit. No address, no server text.
        logger.warning("Mail refused kind=%s code=%s", claim.kind, error.code)
        await _settle(session_factory, claim, sent_at=func.clock_timestamp())
        return Delivery.HANDLED
    except smtp.ServerUnavailable as error:
        _log_failure(error, claim)
        await _back_off(session_factory, claim)
        return Delivery.SERVER_DOWN
    except Exception as error:
        # Whatever else one mail does, it must not stop the mailer or hold up the rest.
        _log_failure(error, claim)
        await _back_off(session_factory, claim)
        return Delivery.HANDLED

    await _settle(session_factory, claim, sent_at=func.clock_timestamp())
    logger.info("Mail %s kind=%s", result, claim.kind)
    return Delivery.HANDLED


async def purge(session_factory: SessionFactory) -> None:
    """Drop old mail rows, spent codes and expired refresh tokens, a batch at a time.

    It takes no user lock, so it skips rows someone else holds and never waits.
    """
    old = func.clock_timestamp() - RETENTION
    expired = (
        (EmailOutbox, EmailOutbox.created_at < old),
        (EmailToken, EmailToken.expires_at < old),
        # Users who never sign in again keep no expired tokens.
        (RefreshToken, RefreshToken.expires_at <= func.clock_timestamp()),
    )
    async with session_factory() as session:
        for model, condition in expired:
            batch = (
                select(model.id)
                .where(condition)
                .limit(PURGE_BATCH)
                .with_for_update(skip_locked=True)
            )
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
            outcome = await deliver_once(session_factory, settings)
            if outcome is Delivery.IDLE:
                await wait_for_tick(stop, settings.mail_poll_seconds)
            elif outcome is Delivery.SERVER_DOWN:
                await wait_for_tick(stop, SERVER_PAUSE_SECONDS)
    finally:
        await engine.dispose()


def _settings_problem(error: ValidationError) -> str:
    """Which settings are wrong, in fixed words. Never a value or another error's text."""
    problems = []
    for entry in error.errors(include_input=False, include_url=False):
        if not entry["loc"]:
            # A rule over several settings: only our own rules have safe messages.
            rule = entry.get("ctx", {}).get("error")
            fallback = "a combination of settings is invalid"
            problems.append(str(rule) if isinstance(rule, SettingsRule) else fallback)
            continue
        state = "missing" if entry["type"] == "missing" else "invalid"
        problems.append(f"{str(entry['loc'][0]).upper()} {state}")
    return "; ".join(problems)


def main() -> None:
    # Dependency exceptions may embed URLs or addresses: only this module logs below critical.
    logging.basicConfig(level=logging.CRITICAL)
    logging.getLogger("app.mail").setLevel(logging.INFO)
    try:
        asyncio.run(run_mailer(MailSettings()))
    except KeyboardInterrupt:
        pass
    except ValidationError as error:
        raise SystemExit(f"Mailer settings: {_settings_problem(error)}") from None
    except Exception as error:
        raise SystemExit(f"Mailer stopped: {type(error).__name__}") from None


if __name__ == "__main__":
    main()
