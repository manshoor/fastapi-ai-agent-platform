"""Worker and dispatcher failures name a stage and an exception class, and nothing else."""

import asyncio
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from aiokafka import TopicPartition
from sqlalchemy import select

from app.ai import dispatcher, worker
from app.ai.config import AISettings
from app.ai.contracts import RewriteEvent
from app.ai.processing import HandleResult, process_event
from app.ai.provider import ProviderFailure
from app.config import Settings
from app.models import AIOutbox

SECRET = "sk-secret-in-exception-message"


@pytest.fixture
def settings() -> Settings:
    return Settings(ai_enabled=True)


def ai_settings() -> AISettings:
    return AISettings(ai_enabled=True, rag_enabled=False, openai_api_key="test-only")


async def fail(*_args, **_kwargs):
    raise RuntimeError(SECRET)


def assert_logged(caplog, stage: str, error: str = "RuntimeError") -> None:
    assert f"stage={stage} error={error}" in caplog.text
    assert SECRET not in caplog.text
    assert all(record.exc_info is None and record.stack_info is None for record in caplog.records)


@pytest.mark.parametrize(
    ("target", "stage"),
    [
        ("create_producer", "startup"),
        ("recover_jobs", "recover_jobs"),
        ("prune_usage", "prune_usage"),
        ("dispatch_once", "publish"),
    ],
)
async def test_dispatcher_failure_is_logged(app, monkeypatch, caplog, target, stage):
    async def no_producer(_settings):
        return None

    monkeypatch.setattr(dispatcher, "create_producer", no_producer)
    monkeypatch.setattr(dispatcher, "install_stop_signals", lambda _stop: None)
    monkeypatch.setattr(dispatcher, target, fail)
    with pytest.raises(RuntimeError):
        await dispatcher.run_dispatcher(ai_settings())
    assert_logged(caplog, stage)


async def test_worker_startup_failure_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(worker, "create_producer", fail)
    monkeypatch.setattr(worker, "install_stop_signals", lambda _stop: None)
    with pytest.raises(RuntimeError):
        await worker.run_worker(ai_settings())
    assert_logged(caplog, "startup")


@pytest.mark.parametrize("stage", ["record", "commit_offset"])
async def test_worker_record_failure_is_logged(caplog, stage):
    async def handled(**_kwargs):
        return HandleResult.HANDLED

    consumer = SimpleNamespace(
        pause=lambda _tp: None, resume=lambda _tp: None, assignment=lambda: set(), commit=fail
    )
    processor = worker.PartitionProcessor(
        consumer=consumer,
        producer=None,
        session_factory=None,
        settings=ai_settings(),
        provider_factory=None,
        stop=asyncio.Event(),
        handler=fail if stage == "record" else handled,
    )
    with pytest.raises(RuntimeError):
        await processor.process_partition(TopicPartition("topic", 0), [SimpleNamespace(offset=0)])
    assert_logged(caplog, stage)


async def test_provider_failure_is_logged(app, client, account, item, caplog):
    owner = await account()
    created = await item(owner)
    response = await client.post(
        f"/api/v1/items/{created['id']}/ai/rewrite",
        headers={**owner["headers"], "Idempotency-Key": uuid4().hex},
        json={"instruction": "Make it clearer"},
    )
    job_id = UUID(response.json()["id"])
    async with app.state.session_factory() as session:
        row = await session.scalar(select(AIOutbox).where(AIOutbox.job_id == job_id))
    event = RewriteEvent(
        version=1, event_id=row.id, job_id=job_id, attempt=1, created_at=row.created_at
    )

    class Failing:
        async def rewrite(self, *_args):
            raise ProviderFailure("provider_refusal")

        async def aclose(self):
            return None

    await process_event(
        session_factory=app.state.session_factory,
        settings=app.state.ai_settings,
        event=event,
        provider_factory=lambda _: Failing(),
    )
    assert_logged(caplog, "provider", "ProviderFailure")


@pytest.mark.parametrize("module", ["worker", "dispatcher"])
def test_process_stop_reaches_stderr_without_the_message(module):
    # A real interpreter: the entry point's CRITICAL root level must not hide the line.
    code = (
        f"from app.ai import {module} as m\n"
        "async def fail():\n"
        f"    raise RuntimeError('{SECRET}')\n"
        f"m.run_{module} = fail\n"
        "m.main()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert "stage=process error=RuntimeError" in done.stderr
    assert SECRET not in done.stderr and "Traceback" not in done.stderr
