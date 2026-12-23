"""Stop a deploy in the middle of its switch, as a lost SSH session or `kill` would.

Python 3.12, standard library only.
"""

import subprocess
import time
from pathlib import Path

from reh_host import RehearsalError

# The script touches its marker, then stops the edge and starts the app.
SWITCH_DEADLINE = 1200
INTO_SWITCH = 1.0
END_DEADLINE = 1200


def interrupt(command: list[str], marker: Path, number: int, **options) -> tuple[int, str]:
    """Run `command`, send it the signal once `marker` appears. Returns code and output.

    `options` go to Popen.
    """
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    process = subprocess.Popen(command, **pipes, **options)
    deadline = time.monotonic() + SWITCH_DEADLINE
    while not marker.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            output = process.communicate()[0]
            raise RehearsalError(f"the run ended before its switch:\n{output[-2000:]}")
        time.sleep(0.05)
    time.sleep(INTO_SWITCH)
    process.send_signal(number)
    output = process.communicate(timeout=END_DEADLINE)[0]
    return process.returncode, output
