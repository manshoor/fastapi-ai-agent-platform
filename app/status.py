"""Counts for the operator's status check. No address, content or identifier.

Every age is measured on the database clock.
"""

import os

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AIJob, AIOutbox, AIUsage, EmailOutbox

REWRITE_SECONDS = 300
PUBLISH_SECONDS = 300
MAIL_SECONDS = 900
FAILED_PER_HOUR = 5
UNFINISHED = ("pending", "leased", "calling")


async def _age(session: AsyncSession, column, *conditions) -> int:
    """Seconds since the oldest matching time; 0 when there is none."""
    oldest = func.extract("epoch", func.clock_timestamp() - func.min(column))
    return int(await session.scalar(select(func.coalesce(oldest, 0)).where(*conditions)))


async def _count(session: AsyncSession, model, column, hours: int, *conditions) -> int:
    recent = column > func.clock_timestamp() - func.make_interval(0, 0, 0, 0, hours)
    query = select(func.count()).select_from(model).where(recent, *conditions)
    return await session.scalar(query)


async def read_status(session: AsyncSession) -> dict:
    """{"alerts": {name: what is wrong}, "report": {name: number}}"""
    unfinished = AIJob.status.in_(UNFINISHED)
    due = (AIOutbox.published_at.is_(None), AIOutbox.available_at <= func.clock_timestamp())
    report = {
        "oldest_rewrite_seconds": await _age(session, AIJob.created_at, unfinished),
        "oldest_unpublished_seconds": await _age(session, AIOutbox.available_at, *due),
        "oldest_unsent_mail_seconds": await _age(
            session, EmailOutbox.created_at, EmailOutbox.sent_at.is_(None)
        ),
        "unknown_rewrites_24h": await _count(
            session, AIJob, AIJob.finished_at, 24, AIJob.status == "needs_reconciliation"
        ),
        "failed_rewrites_1h": await _count(
            session, AIJob, AIJob.finished_at, 1, AIJob.status == "failed"
        ),
        # Reaching the daily limit is not an outage, so this never alerts.
        "rewrites_24h": await _count(session, AIUsage, AIUsage.created_at, 24),
        "rewrite_daily_limit": int(os.environ.get("AI_GLOBAL_DAILY_LIMIT", "500")),
    }

    checks = (
        ("rewrite-waiting", "oldest_rewrite_seconds", REWRITE_SECONDS, "a rewrite has waited long"),
        ("events-unpublished", "oldest_unpublished_seconds", PUBLISH_SECONDS, "events are stuck"),
        (
            "mail-waiting",
            "oldest_unsent_mail_seconds",
            MAIL_SECONDS,
            "mail is not going out: check the SMTP password first",
        ),
        ("rewrite-unknown", "unknown_rewrites_24h", 0, "rewrites need reconciliation"),
        ("rewrites-failing", "failed_rewrites_1h", FAILED_PER_HOUR, "many rewrites fail"),
    )
    alerts = {
        name: f"{text} ({field}={report[field]})"
        for name, field, limit, text in checks
        if report[field] > limit
    }
    return {"alerts": alerts, "report": report}
