"""Set the runner's clock back for a moment, so that a real program records an old time.

Only on a throwaway GitHub runner: never on a developer's machine or a server.

Python 3.12, standard library only.
"""

import os
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from email.utils import parsedate_to_datetime

import reh_host
from reh_host import RehearsalError, sh

# An outside clock to compare with, and how far off we accept.
REFERENCE = "https://github.com"
TOLERANCE_SECONDS = 60


def compare(header: str, now: float) -> None:
    """`header` is an HTTP Date."""
    off = now - parsedate_to_datetime(header).timestamp()
    if abs(off) > TOLERANCE_SECONDS:
        raise RehearsalError(f"the clock is {off:.0f} seconds off")
    print(f"The clock is within {TOLERANCE_SECONDS} seconds of {REFERENCE}")


def check_clock() -> None:
    request = urllib.request.Request(REFERENCE, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        compare(response.headers["Date"], time.time())


@contextmanager
def set_back(seconds: int, run=sh) -> Iterator[None]:
    """The clock `seconds` in the past, with time sync off; both restored however it ends."""
    reh_host.check_runner(dict(os.environ), os.getuid())
    synced = run("timedatectl", "show", "--property=NTP", "--value").strip() == "yes"
    # The monotonic clock does not jump: it says what time it really is.
    wall, steady = time.time(), time.monotonic()
    try:
        if synced:
            run("timedatectl", "set-ntp", "false")
        run("date", "--set", f"@{wall - seconds:.3f}")
        yield
    finally:
        run("date", "--set", f"@{wall + time.monotonic() - steady:.3f}")
        if synced:
            run("timedatectl", "set-ntp", "true")
        check_clock()
