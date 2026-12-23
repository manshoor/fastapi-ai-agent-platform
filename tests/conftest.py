"""Integration fixtures clean only explicitly dedicated test destinations."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from uuid import uuid4

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from redis.asyncio import Redis
from redis.asyncio.connection import parse_url
from redis.exceptions import RedisError
from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import Settings

# Cleanup runs before every test on its own connections: the app's 100 ms Redis and 1 s
# database connect timeouts fail on a busy runner, where a name lookup alone can be slower.
CLEANUP_CONNECT_SECONDS = 10
# A lock a test leaked must fail the next test, not hang the job.
CLEANUP_STATEMENT_SECONDS = 10


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    url = settings.sqlalchemy_url
    _, connect_args = url.get_dialect()().create_connect_args(url)
    database = connect_args.get("database")
    if not isinstance(database, str) or database != "app_test":
        raise RuntimeError("Refusing integration cleanup outside database app_test")
    if parse_url(settings.redis_url).get("db", 0) != 1:
        raise RuntimeError("Refusing integration cleanup outside Redis database 1")
    from app.main import create_app

    application = create_app(settings)
    async with LifespanManager(application):
        await _empty_database(url)
        await _empty_redis(settings.redis_url)
        await _warm_up(application)
        yield application


# Callers must have checked that both destinations are test-only.
async def _empty_database(url: URL) -> None:
    engine = create_async_engine(
        url,
        poolclass=NullPool,
        connect_args={
            "timeout": CLEANUP_CONNECT_SECONDS,
            "server_settings": {"statement_timeout": f"{CLEANUP_STATEMENT_SECONDS}s"},
        },
    )
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "TRUNCATE TABLE assistant_tool_calls, pending_actions, assistant_turns, "
                    "tickets, bookings, devices, memberships, apartments, buildings, "
                    "rag_connector_runs, rag_queries, rag_outbox, rag_chunks, rag_documents, "
                    "ai_outbox, ai_jobs, ai_usage, items, invites, refresh_tokens, email_tokens, "
                    "email_outbox, users CASCADE"
                )
            )
            # Sink registrations outlive truncation: back to the migration's Kafka only.
            await connection.execute(text("DELETE FROM rag_event_sinks WHERE sink <> 'kafka'"))
    finally:
        await engine.dispose()


async def _empty_redis(redis_url: str) -> None:
    redis = Redis.from_url(
        redis_url,
        socket_connect_timeout=CLEANUP_CONNECT_SECONDS,
        socket_timeout=CLEANUP_CONNECT_SECONDS,
    )
    try:
        await redis.flushdb()
    finally:
        await redis.aclose()


# Open the app's whole database pool and one Redis connection before the test. Otherwise a
# test's concurrent requests connect while they run, and on a busy runner a connect can
# exceed the app's 1 s bound (503). A slow connect here fails nothing.
async def _warm_up(application: FastAPI) -> None:
    await _fill_pool(application.state.engine)
    with suppress(RedisError):
        await application.state.redis.ping()


async def _fill_pool(engine: AsyncEngine) -> None:
    async def connect() -> AsyncConnection | None:
        with suppress(OSError, TimeoutError):
            return await engine.connect().start()
        return None

    # All at once and held together: the pool keeps only as many as were ever open at once.
    connections = await asyncio.gather(*(connect() for _ in range(engine.pool.size())))
    for connection in connections:
        if connection is not None:
            await connection.close()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http:
        yield http


@pytest.fixture
def account(client: httpx.AsyncClient) -> Callable[..., Awaitable[dict]]:
    async def create(*, email: str | None = None, password: str = "a-secure-password-123") -> dict:
        address = email or f"test-{uuid4().hex}@example.com"
        registered = await client.post(
            "/api/v1/auth/register", json={"email": address, "password": password}
        )
        assert registered.status_code == 201
        user = registered.json()
        login = await client.post(
            "/api/v1/auth/login", data={"username": address, "password": password}
        )
        assert login.status_code == 200
        token = login.json()["access_token"]
        return {**user, "access_token": token, "headers": {"Authorization": f"Bearer {token}"}}

    return create


@pytest.fixture
def item(client: httpx.AsyncClient) -> Callable[..., Awaitable[dict]]:
    async def create(owner: dict, *, title: str = "Test item", description: str = "before") -> dict:
        response = await client.post(
            "/api/v1/items",
            headers=owner["headers"],
            json={"title": title, "description": description},
        )
        assert response.status_code == 201
        return response.json()

    return create
