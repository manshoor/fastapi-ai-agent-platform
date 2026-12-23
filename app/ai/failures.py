"""Name where a worker or dispatcher failed, without anything the exception carries.

Messages and tracebacks can hold SQL, URLs or payloads, so only the class name is logged.
"""

import logging
from collections.abc import Awaitable
from enum import StrEnum

# The entry points keep the root logger at CRITICAL to silence dependencies.
_LOGGER = logging.getLogger("app.ai.failures")
_LOGGER.setLevel(logging.ERROR)


class Stage(StrEnum):
    STARTUP = "startup"
    RECOVER_DOCUMENTS = "recover_documents"
    PUBLISH_DOCUMENTS = "publish_documents"
    RECOVER_JOBS = "recover_jobs"
    PURGE_MEMORIES = "purge_memories"
    PRUNE_USAGE = "prune_usage"
    MAINTAIN_JOBS = "maintain_jobs"
    PUBLISH = "publish"
    CONSUME = "consume"
    RECORD = "record"
    COMMIT_OFFSET = "commit_offset"
    PROVIDER = "provider"
    CLOSE = "close"
    PROCESS = "process"


def log_failure(stage: Stage, error: Exception) -> None:
    _LOGGER.error("AI failure: stage=%s error=%s", stage, type(error).__name__)


async def close_after(failure: Exception | None, closing: Awaitable[None]) -> None:
    """Await a close. Its error is logged, and raised only if nothing failed before it."""
    try:
        await closing
    except Exception as error:
        log_failure(Stage.CLOSE, error)
        if failure is None:
            raise
