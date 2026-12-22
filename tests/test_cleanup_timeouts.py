"""The destructive integration fixture must not run on the app's production timeouts."""

import asyncio
import socket
import time

import conftest
import pytest
from redis.asyncio import Redis
from redis.asyncio.connection import parse_url
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.config import Settings

# Longer than the app's Redis (100 ms) and database (1 s) connect timeouts.
SLOW_LOOKUP_SECONDS = 1.2


@pytest.mark.parametrize("store", ["database", "redis"])
async def test_cleanup_outlasts_a_slow_name_lookup(store: str, settings: Settings, monkeypatch):
    slow_host = {
        "database": settings.sqlalchemy_url.host,
        "redis": parse_url(settings.redis_url)["host"],
    }[store]
    # The app fixture's own guards check the destination before anything is flushed.
    checker = Redis.from_url(settings.redis_url)
    lookup = socket.getaddrinfo

    def slow_lookup(host, *args, **kwargs):
        if host == slow_host:
            time.sleep(SLOW_LOOKUP_SECONDS)
        return lookup(host, *args, **kwargs)

    generator = conftest.app.__wrapped__(settings)
    try:
        # A leftover key, written while lookups are still fast.
        await checker.set("leftover", b"1")
        with monkeypatch.context() as faults:
            faults.setattr(socket, "getaddrinfo", slow_lookup)
            await anext(generator)
        assert not await checker.exists("leftover")
    finally:
        await generator.aclose()
        await checker.aclose()


async def test_cleanup_gives_up_on_a_held_lock(app, settings: Settings, monkeypatch):
    # The app fixture has passed the destination guards before this truncates again.
    monkeypatch.setattr(conftest, "CLEANUP_STATEMENT_SECONDS", 1, raising=False)
    async with app.state.engine.connect() as holder:
        await holder.execute(text("LOCK TABLE items IN ACCESS EXCLUSIVE MODE"))
        with pytest.raises(DBAPIError, match="statement timeout"):
            async with asyncio.timeout(8):
                await conftest._empty_database(settings.sqlalchemy_url)
