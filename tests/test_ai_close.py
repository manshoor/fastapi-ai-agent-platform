"""A failed Kafka close is one log line: it never hides the first error or prints a traceback."""

import asyncio

import pytest

from app.ai import dispatcher, kafka, worker
from app.ai.config import AISettings
from app.config import Settings

SECRET = "sk-secret-in-exception-message"


@pytest.fixture
def settings() -> Settings:
    return Settings(ai_enabled=True)


def ai_settings() -> AISettings:
    return AISettings(ai_enabled=True, rag_enabled=False, openai_api_key="test-only")


class Producer:
    """A producer that closes cleanly."""

    async def flush(self):
        return None

    async def stop(self):
        return None


class LeakingProducer(Producer):
    """aiokafka 0.15 with the broker down: stop() raises its sender task's cancellation."""

    async def stop(self):
        sender = asyncio.create_task(asyncio.sleep(60))
        sender.cancel()
        await sender


class Consumer:
    def __init__(self, **_kwargs):
        pass

    def subscribe(self, *_args, **_kwargs):
        return None

    async def start(self):
        return None

    async def stop(self):
        return None


class LeakingConsumer(Consumer):
    """The same leak from the consumer's fetcher task."""

    async def stop(self):
        await LeakingProducer().stop()


class BrokenConsumer(Consumer):
    async def stop(self):
        raise RuntimeError(SECRET)


async def publish_fails(**_kwargs):
    raise TimeoutError(SECRET)


async def stop_after_one_tick(*, stop, **_kwargs):
    stop.set()


def failures(caplog) -> list[str]:
    records = [record for record in caplog.records if record.name == "app.ai.failures"]
    assert all(record.exc_info is None and record.stack_info is None for record in records)
    assert SECRET not in caplog.text
    return [record.getMessage().removeprefix("AI failure: ") for record in records]


def fake_dispatcher(monkeypatch, producer, publish) -> None:
    async def create(_settings):
        return producer

    monkeypatch.setattr(dispatcher, "create_producer", create)
    monkeypatch.setattr(dispatcher, "install_stop_signals", lambda _stop: None)
    monkeypatch.setattr(dispatcher, "dispatch_once", publish)


def fake_worker(monkeypatch, producer, consumer, consume) -> None:
    async def create(_settings):
        return producer

    monkeypatch.setattr(worker, "create_producer", create)
    monkeypatch.setattr(worker, "AIOKafkaConsumer", consumer)
    monkeypatch.setattr(worker, "install_stop_signals", lambda _stop: None)
    monkeypatch.setattr(worker, "consume", consume)


async def test_a_leaked_cancellation_is_a_close_error():
    with pytest.raises(kafka.KafkaCloseError):
        await kafka.close_producer(LeakingProducer())


async def test_a_real_cancellation_during_close_stays_a_cancellation():
    closing = asyncio.Event()

    class Slow(Producer):
        async def stop(self):
            closing.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(kafka.close_producer(Slow()))
    await closing.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_dispatcher_keeps_the_first_error_when_close_fails(app, monkeypatch, caplog):
    fake_dispatcher(monkeypatch, LeakingProducer(), publish_fails)
    with pytest.raises(TimeoutError):
        await dispatcher.run_dispatcher(ai_settings())
    assert failures(caplog) == [
        "stage=publish error=TimeoutError",
        "stage=close error=KafkaCloseError",
    ]


async def test_dispatcher_stop_with_a_failed_close_is_an_error(app, monkeypatch, caplog):
    fake_dispatcher(monkeypatch, LeakingProducer(), stop_after_one_tick)
    with pytest.raises(kafka.KafkaCloseError):
        await dispatcher.run_dispatcher(ai_settings())
    assert failures(caplog) == ["stage=close error=KafkaCloseError"]


async def test_dispatcher_stop_and_cancellation_stay_normal(app, monkeypatch, caplog):
    fake_dispatcher(monkeypatch, Producer(), stop_after_one_tick)
    await dispatcher.run_dispatcher(ai_settings())

    publishing = asyncio.Event()

    async def hang(**_kwargs):
        publishing.set()
        await asyncio.sleep(60)

    # A leaked cancellation from the close must not turn a real one into an error.
    fake_dispatcher(monkeypatch, LeakingProducer(), hang)
    task = asyncio.create_task(dispatcher.run_dispatcher(ai_settings()))
    await publishing.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert failures(caplog) == []


@pytest.mark.parametrize(
    ("producer", "consumer", "close_error"),
    [
        (LeakingProducer, Consumer, "KafkaCloseError"),
        (Producer, BrokenConsumer, "RuntimeError"),
        (Producer, LeakingConsumer, "KafkaCloseError"),
    ],
)
async def test_worker_keeps_the_first_error_when_close_fails(
    monkeypatch, caplog, producer, consumer, close_error
):
    async def consume(**_kwargs):
        raise TimeoutError(SECRET)

    fake_worker(monkeypatch, producer(), consumer, consume)
    with pytest.raises(TimeoutError):
        await worker.run_worker(ai_settings())
    assert failures(caplog) == [
        "stage=consume error=TimeoutError",
        f"stage=close error={close_error}",
    ]


@pytest.mark.parametrize(
    ("producer", "consumer"), [(LeakingProducer, Consumer), (Producer, LeakingConsumer)]
)
async def test_worker_stop_with_a_failed_close_is_an_error(monkeypatch, caplog, producer, consumer):
    async def consume(**_kwargs):
        return None

    fake_worker(monkeypatch, producer(), consumer, consume)
    with pytest.raises(kafka.KafkaCloseError):
        await worker.run_worker(ai_settings())
    assert failures(caplog) == ["stage=close error=KafkaCloseError"]
