"""Reading back a pushed image waits for a tag the registry does not serve yet. No network."""

import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github" / "scripts"
HELPER = SCRIPTS / "read_pushed.sh"

BODY = '{"schemaVersion":2}'
DIGEST = "sha256:" + hashlib.sha256(BODY.encode()).hexdigest()
UNKNOWN = 'level=fatal msg="reading manifest sha-abc in ghcr.io/o/r: manifest unknown"'
DENIED = 'level=fatal msg="reading manifest sha-abc in ghcr.io/o/r: denied"'
MAX_TOTAL_WAIT = 120

# Fails the first $FAILS calls with $ERROR, then prints $BODY. `sleep` only records.
SKOPEO = """#!/bin/sh
echo call >> "$LOG/calls"
if [ "$(wc -l < "$LOG/calls")" -le "$FAILS" ]; then echo "$ERROR" >&2; exit 1; fi
printf %s "$BODY"
"""
SLEEP = '#!/bin/sh\necho "$1" >> "$LOG/sleeps"\n'


def read_pushed(tmp_path, fails=0, error=UNKNOWN, body=BODY, reads=1, skopeo=SKOPEO):
    """Run the helper `reads` times in one shell. Return the result, calls and waits."""
    for name, text in (("skopeo", skopeo), ("sleep", SLEEP)):
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "LOG": str(tmp_path),
        "FAILS": str(fails),
        "ERROR": error,
        "BODY": body,
    }
    command = 'set -euo pipefail; source "$1"\n'
    command += 'read_pushed "$2" "$3" --raw docker://ghcr.io/o/r:sha-abc\n' * reads
    result = subprocess.run(
        ["bash", "-c", command, "bash", HELPER, tmp_path / "out", DIGEST],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    calls = len((tmp_path / "calls").read_text().splitlines())
    sleeps = tmp_path / "sleeps"
    waits = [int(line) for line in sleeps.read_text().split()] if sleeps.exists() else []
    return result, calls, waits


def test_a_readable_tag_is_read_once(tmp_path):
    result, calls, waits = read_pushed(tmp_path)
    assert (result.returncode, result.stdout, calls, waits) == (0, "", 1, [])


def test_a_late_tag_is_read_again(tmp_path):
    result, calls, waits = read_pushed(tmp_path, fails=2)
    assert (result.returncode, result.stdout, calls, waits) == (0, "", 3, [2, 4])
    assert (tmp_path / "out").read_text() == BODY


def test_a_tag_that_never_appears_fails_in_bounded_time(tmp_path):
    result, calls, waits = read_pushed(tmp_path, fails=1000)
    assert result.returncode != 0
    assert calls == len(waits) + 1
    assert sum(waits) <= MAX_TOTAL_WAIT
    assert "manifest unknown" in result.stderr


def test_every_read_shares_one_waiting_budget(tmp_path):
    # Six failures use 90 seconds on the first read. The second read fails for good.
    late_then_gone = SKOPEO.replace('-le "$FAILS"', "-ne 7")
    result, calls, waits = read_pushed(tmp_path, reads=2, skopeo=late_then_gone)
    assert result.returncode != 0
    assert calls > 7
    assert sum(waits) <= MAX_TOTAL_WAIT


def test_another_error_is_not_retried(tmp_path):
    result, calls, waits = read_pushed(tmp_path, fails=1000, error=DENIED)
    assert (result.returncode != 0, calls, waits) == (True, 1, [])
    assert "denied" in result.stderr


def test_another_digest_is_not_retried(tmp_path):
    result, calls, waits = read_pushed(tmp_path, body='{"schemaVersion":3}')
    assert (result.returncode != 0, calls, waits) == (True, 1, [])


def test_only_the_check_before_the_push_reads_the_registry_directly():
    script = (SCRIPTS / "publish_images.sh").read_text()
    assert script.count("skopeo inspect") == 1
    assert script.index("skopeo inspect") < script.index("skopeo copy --quiet --all")
    assert script.count("read_pushed ") == 2
