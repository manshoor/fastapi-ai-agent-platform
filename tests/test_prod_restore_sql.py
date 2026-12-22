"""The restore clean-up, against a real database."""

import json
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.models import Base

SQL = (Path(__file__).resolve().parents[1] / "scripts" / "prod_restore.sql").read_text()
# What the clean-up does with every table. A new table needs a decision here.
KEPT = {"users", "items", "ai_usage", "ai_admission", "rag_event_sinks", "auth_failures"}
CHANGED = {"ai_jobs", "invites", "email_outbox", "ai_outbox"}
EMPTIED = {"email_tokens", "refresh_tokens"}
# RAG and the assistant are off in production: any row stops the restore.
MUST_BE_EMPTY = {
    name
    for name in Base.metadata.tables
    if name not in KEPT | CHANGED | EMPTIED and name != "rag_event_sinks"
}
STATUSES = ("pending", "leased", "calling", "succeeded", "failed", "needs_reconciliation")


def test_every_table_has_an_action():
    assert MUST_BE_EMPTY == {
        name
        for name in Base.metadata.tables
        if name.startswith("rag_") and name != "rag_event_sinks"
    } | {
        "buildings",
        "apartments",
        "memberships",
        "devices",
        "bookings",
        "tickets",
        "assistant_turns",
        "pending_actions",
        "assistant_tool_calls",
        "totp_credentials",
        "assistant_memories",
        "assistant_memory_writes",
    }
    for name in Base.metadata.tables:
        assert (f"public.{name}" in SQL) == (name not in KEPT), name


async def restore_clean_up(app, expected: dict[str, int] | None = None) -> None:
    async with app.state.engine.connect() as connection:
        raw = await connection.get_raw_connection()
        async with raw.driver_connection.transaction():
            await raw.driver_connection.execute(
                f"SELECT set_config('restore.expected', '{json.dumps(expected or {})}', true)"
            )
            await raw.driver_connection.execute(SQL)


async def rows(app, query: str) -> list:
    async with app.state.engine.connect() as connection:
        return (await connection.execute(text(query))).all()


async def run(app, *statements: str, **values) -> None:
    async with app.state.engine.begin() as connection:
        for statement in statements:
            await connection.execute(text(statement), values)


async def seed(app) -> None:
    user = uuid4()
    await run(
        app,
        "INSERT INTO users (id, email, password_hash) VALUES (:user, 'a@example.com', 'x')",
        "INSERT INTO items (id, owner_id, title) VALUES (gen_random_uuid(), :user, 't')",
        "INSERT INTO ai_usage (id, owner_id) VALUES (gen_random_uuid(), :user)",
        "INSERT INTO refresh_tokens (id, token_hash, user_id, expires_at)"
        " VALUES (gen_random_uuid(), 'h', :user, now() + interval '1 day')",
        "INSERT INTO email_tokens (id, code_hash, user_id, kind, expires_at)"
        " VALUES (gen_random_uuid(), 'c', :user, 'reset', now() + interval '1 hour')",
        "INSERT INTO email_outbox (id, user_id, kind, sent_at) VALUES"
        " (gen_random_uuid(), :user, 'reset', now()), (gen_random_uuid(), :user, 'verify', NULL)",
        "INSERT INTO invites (id, code_hash, expires_at, used_at, revoked_at) VALUES"
        " (gen_random_uuid(), 'open', now() + interval '1 day', NULL, NULL),"
        " (gen_random_uuid(), 'used', now() + interval '1 day', now(), NULL)",
        user=user,
    )
    for status in STATUSES:
        done = status in ("succeeded", "failed", "needs_reconciliation")
        job = uuid4()
        await run(
            app,
            "INSERT INTO ai_jobs (id, owner_id, item_id, source_item_updated_at, source_title,"
            " source_description, idempotency_key_hash, request_fingerprint, status, deadline_at,"
            " model, prompt_version, schema_version, finished_at, content_expires_at,"
            " result_title, result_description) VALUES (:job, :user, gen_random_uuid(), now(),"
            f" 's', 's', :key, 'f', '{status}', now() + interval '1 hour', 'm', 'p', '1',"
            f" {'now()' if done else 'NULL'}, {'now()' if done else 'NULL'},"
            f" {repr('r') if status == 'succeeded' else 'NULL'},"
            f" {repr('r') if status == 'succeeded' else 'NULL'})",
            "INSERT INTO ai_outbox (id, job_id, event_kind, attempt, published_at) VALUES"
            " (gen_random_uuid(), :job, 'requested', 1, NULL),"
            " (gen_random_uuid(), :job, 'dead_letter', 1, now())",
            job=job,
            user=user,
            key=status,
        )


async def test_nothing_unfinished_unsent_or_live_is_left(app):
    await seed(app)
    await restore_clean_up(app)

    jobs = await rows(
        app,
        "SELECT idempotency_key_hash, status, error_code, admission_released_at IS NOT NULL,"
        " content_expires_at - finished_at FROM ai_jobs",
    )
    found = {row[0]: (row[1], row[2], row[3]) for row in jobs}
    assert found == {
        "pending": ("failed", "restored", True),
        "leased": ("failed", "restored", True),
        "calling": ("needs_reconciliation", "restored_call_unknown", True),
        "succeeded": ("succeeded", None, True),
        "failed": ("failed", None, True),
        "needs_reconciliation": ("needs_reconciliation", None, True),
    }
    kept = {row[0]: row[4] for row in jobs if row[0] in ("pending", "calling")}
    assert set(kept.values()) == {timedelta(days=7)}
    assert await rows(app, "SELECT DISTINCT event_kind FROM ai_outbox") == [("dead_letter",)]
    assert await rows(app, "SELECT kind FROM email_outbox") == [("reset",)]
    assert await rows(app, "SELECT count(*) FROM email_tokens") == [(0,)]
    assert await rows(app, "SELECT count(*) FROM refresh_tokens") == [(0,)]
    assert await rows(app, "SELECT code_hash FROM invites WHERE revoked_at IS NULL") == [("used",)]
    assert await rows(app, "SELECT count(*) FROM items") == [(1,)]
    assert await rows(app, "SELECT count(*) FROM ai_usage") == [(1,)]


async def test_a_started_call_of_a_waiting_job_is_not_run_again(app):
    await seed(app)
    await run(app, "UPDATE ai_jobs SET provider_started_at = now() WHERE status = 'pending'")
    await restore_clean_up(app)
    query = "SELECT status FROM ai_jobs WHERE idempotency_key_hash = 'pending'"
    assert await rows(app, query) == [("needs_reconciliation",)]


async def test_a_wrong_row_count_changes_nothing(app):
    await seed(app)
    with pytest.raises(Exception, match="manifest"):
        await restore_clean_up(app, {"users": 1, "items": 2})
    assert await rows(app, "SELECT count(*) FROM refresh_tokens") == [(1,)]


async def test_right_row_counts_pass(app):
    await seed(app)
    await restore_clean_up(app, {"users": 1, "items": 1, "ai_jobs": 6})
    assert await rows(app, "SELECT count(*) FROM refresh_tokens") == [(0,)]


async def test_assistant_data_stops_the_restore(app):
    await seed(app)
    await run(app, "INSERT INTO buildings (id, name) VALUES (gen_random_uuid(), 'b')")
    with pytest.raises((DBAPIError, Exception), match="does not run"):
        await restore_clean_up(app)
    assert await rows(app, "SELECT count(*) FROM refresh_tokens") == [(1,)]
    await run(app, "DELETE FROM buildings")
