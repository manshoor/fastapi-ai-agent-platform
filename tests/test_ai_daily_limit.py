"""Daily rewrite limit: counted in ai_usage, per account and in total, over 24 hours."""

import asyncio
from datetime import timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete, event, func, select

from app.ai import dispatcher
from app.ai.config import AISettings
from app.ai.processing import prune_usage
from app.config import Settings
from app.models import AIUsage, User
from tests.support.busy import timed_out

DAY = 86400
# Retry-After is computed on the database clock; allow for a slow test run.
SLACK = 60


@pytest.fixture
def settings() -> Settings:
    return Settings(ai_enabled=True)


def limits(app: FastAPI, *, owner: int = 20, total: int = 500) -> None:
    app.state.ai_settings = app.state.ai_settings.model_copy(
        update={
            "ai_owner_daily_limit": owner,
            "ai_global_daily_limit": total,
            "ai_owner_limit": 100,
        }
    )


async def submit(client: httpx.AsyncClient, owner: dict, created: dict, key: str | None = None):
    return await client.post(
        f"/api/v1/items/{created['id']}/ai/rewrite",
        headers={**owner["headers"], "Idempotency-Key": key or uuid4().hex},
        json={"instruction": "Make it clearer"},
    )


async def usage_count(app: FastAPI) -> int:
    async with app.state.session_factory() as session:
        return await session.scalar(select(func.count()).select_from(AIUsage))


async def add_usage(app: FastAPI, owner: dict | None, *ages: timedelta) -> None:
    async with app.state.session_factory() as session:
        now = await session.scalar(select(func.clock_timestamp()))
        owner_id = UUID(owner["id"]) if owner else None
        session.add_all(AIUsage(owner_id=owner_id, created_at=now - age) for age in ages)
        await session.commit()


def retry_after(response: httpx.Response) -> int:
    return int(response.headers["retry-after"])


def test_default_daily_limits():
    settings = AISettings(database_url="postgresql+asyncpg://u:p@localhost/app_test")
    assert (settings.ai_owner_daily_limit, settings.ai_global_daily_limit) == (20, 500)


async def test_owner_daily_limit_is_429_with_retry_after(app, client, account, item):
    limits(app, owner=2)
    owner, other = await account(), await account()
    created, foreign = await item(owner), await item(other)
    for _ in range(2):
        assert (await submit(client, owner, created)).status_code == 202
    refused = await submit(client, owner, created)
    assert refused.status_code == 429
    assert refused.json() == {"detail": "Daily rewrite limit reached"}
    assert DAY - SLACK <= retry_after(refused) <= DAY
    assert (await submit(client, other, foreign)).status_code == 202
    assert await usage_count(app) == 3


async def test_global_daily_limit_is_503_with_retry_after(app, client, account, item):
    limits(app, total=1)
    owner, other = await account(), await account()
    created, foreign = await item(owner), await item(other)
    assert (await submit(client, owner, created)).status_code == 202
    refused = await submit(client, other, foreign)
    assert refused.status_code == 503
    assert refused.json() == {"detail": "Daily rewrite capacity reached"}
    assert DAY - SLACK <= retry_after(refused) <= DAY


async def test_parallel_requests_never_pass_the_owner_limit(app, client, account, item):
    limits(app, owner=2)
    owner = await account()
    created = await item(owner)
    responses = await asyncio.gather(*(submit(client, owner, created) for _ in range(6)))
    # Any submit may time out on a busy runner; none may pass the limit.
    assert await usage_count(app) <= 2
    assert all(r.status_code in (202, 429) or timed_out(r) for r in responses)
    assert any(r.status_code == 202 for r in responses)
    another = await submit(client, owner, created)
    assert another.status_code in (202, 429)
    assert await usage_count(app) <= 2


async def test_parallel_requests_never_pass_the_global_limit(app, client, account, item):
    limits(app, total=3)
    owners = [await account() for _ in range(4)]
    items = [await item(owner) for owner in owners]
    responses = await asyncio.gather(
        *(submit(client, o, i) for o, i in zip(owners, items, strict=True) for _ in range(2))
    )

    def full(response) -> bool:
        detail = {"detail": "Daily rewrite capacity reached"}
        return response.status_code == 503 and response.json() == detail

    # Any submit may time out on a busy runner; none may pass the limit.
    assert await usage_count(app) <= 3
    assert all(r.status_code == 202 or full(r) or timed_out(r) for r in responses)
    assert any(r.status_code == 202 for r in responses)
    another = await submit(client, owners[0], items[0])
    assert another.status_code == 202 or full(another)
    assert await usage_count(app) <= 3


async def test_replay_of_a_key_counts_once(app, client, account, item):
    limits(app, owner=1)
    owner = await account()
    created = await item(owner)
    key = uuid4().hex
    responses = await asyncio.gather(*(submit(client, owner, created, key) for _ in range(5)))
    assert [r.status_code for r in responses] == [202] * 5
    assert len({r.json()["id"] for r in responses}) == 1
    assert (await submit(client, owner, created, key)).status_code == 202
    assert (await submit(client, owner, created)).status_code == 429
    assert await usage_count(app) == 1


async def test_refused_submissions_are_not_counted(app, client, account, item):
    owner = await account()
    assert (await submit(client, owner, {"id": str(uuid4())})).status_code == 404
    assert await usage_count(app) == 0


async def test_retry_after_is_the_row_that_frees_a_place(app, client, account, item):
    # Three uses against a lowered limit of two: the second newest must age out.
    limits(app, owner=2)
    owner = await account()
    created = await item(owner)
    await add_usage(app, owner, timedelta(hours=23), timedelta(hours=12), timedelta(hours=1))
    refused = await submit(client, owner, created)
    assert refused.status_code == 429
    assert DAY / 2 - SLACK <= retry_after(refused) <= DAY / 2


async def test_uses_older_than_a_day_do_not_count(app, client, account, item):
    limits(app, owner=1, total=1)
    owner = await account()
    created = await item(owner)
    await add_usage(app, owner, timedelta(hours=24, seconds=1))
    assert (await submit(client, owner, created)).status_code == 202


async def test_deleting_an_account_does_not_free_the_global_count(app, client, account, item):
    limits(app, total=1)
    owner, other = await account(), await account()
    created, foreign = await item(owner), await item(other)
    assert (await submit(client, owner, created)).status_code == 202
    async with app.state.session_factory() as session:
        await session.execute(delete(User).where(User.id == UUID(owner["id"])))
        await session.commit()
        assert (await session.scalars(select(AIUsage.owner_id))).all() == [None]
    assert (await submit(client, other, foreign)).status_code == 503


async def test_account_deletion_keeps_usage_and_blocks_rewrites(app, client, account, item):
    limits(app, owner=1)
    owner = await account()
    created = await item(owner)
    assert (await submit(client, owner, created)).status_code == 202
    deleted = await client.request(
        "DELETE",
        "/api/v1/auth/me",
        headers=owner["headers"],
        json={"password": "a-secure-password-123"},
    )
    assert deleted.status_code == 204

    async with app.state.session_factory() as session:
        assert (await session.scalars(select(AIUsage.owner_id))).all() == [None]
    # The token is still valid: a new key and a second try both say the account is gone.
    for _ in range(2):
        assert (await submit(client, owner, created)).status_code == 401
    assert await usage_count(app) == 1


async def test_prune_removes_only_rows_older_than_thirty_days(app):
    await add_usage(app, None, timedelta(days=31), timedelta(days=32), timedelta(days=29))
    factory = app.state.session_factory
    assert await prune_usage(session_factory=factory, batch_size=1) == 1
    assert await prune_usage(session_factory=factory) == 1
    assert await prune_usage(session_factory=factory) == 0
    assert await usage_count(app) == 1


async def test_prune_can_use_the_created_at_index(app):
    # A volatile clock_timestamp() in the filter would force a scan of the whole table.
    executed: list[tuple[str, tuple]] = []

    def capture(_conn, _cursor, statement, parameters, _context, _many):
        if statement.startswith("DELETE FROM ai_usage"):
            executed.append((statement, parameters))

    engine = app.state.engine.sync_engine
    event.listen(engine, "before_cursor_execute", capture)
    try:
        await prune_usage(session_factory=app.state.session_factory)
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    ((statement, parameters),) = executed
    async with app.state.engine.connect() as connection:
        await connection.exec_driver_sql("SET LOCAL enable_seqscan = off")
        plan = await connection.exec_driver_sql(f"EXPLAIN {statement}", parameters)
        assert "Index Cond: (created_at <=" in "\n".join(plan.scalars())


async def test_dispatcher_prunes_old_usage(app, monkeypatch):
    await add_usage(app, None, timedelta(days=31))
    stops: list[asyncio.Event] = []

    async def no_producer(_settings):
        return None

    async def one_tick(stop, _seconds):
        stop.set()

    monkeypatch.setattr(dispatcher, "create_producer", no_producer)
    monkeypatch.setattr(dispatcher, "install_stop_signals", stops.append)
    monkeypatch.setattr(dispatcher, "wait_for_tick", one_tick)
    await dispatcher.run_dispatcher(AISettings(ai_enabled=True, rag_enabled=False))
    assert stops and await usage_count(app) == 0
