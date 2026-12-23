"""Prove that the latest backup restores. A timer runs this weekly.

    sudo python3 scripts/prod_restore_test.py

    latest snapshot --> throwaway database --> the same load as a real restore
                    --> counts and schema revision match the manifest
                    --> nothing unfinished, unsent or live --> restore-test.ok stamped

It runs as its own Compose project (compose.restore-test.yaml) and removes it afterwards.

Standard library only: it runs on the server's own Python.
"""

import argparse
import os
import shutil
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path

backup = run_path(str(Path(__file__).with_name("prod_backup.py")))
deploy = backup["deploy"]
DeployError = deploy["DeployError"]

# Fixed: never an argument or a setting. `down -v` runs under this name only.
PROJECT = "fastapi-restore-test"
STACK = Path(__file__).resolve().parents[1] / "compose.restore-test.yaml"
CLEAN_UP = Path(__file__).with_name("prod_restore.sql")
# What a restore must not leave, then what it must keep.
CHECK = """\
SELECT (SELECT count(*) FROM ai_jobs WHERE status IN ('pending','leased','calling'))
     + (SELECT count(*) FROM ai_outbox WHERE published_at IS NULL)
     + (SELECT count(*) FROM email_outbox WHERE sent_at IS NULL)
     + (SELECT count(*) FROM email_tokens)
     + (SELECT count(*) FROM refresh_tokens)
     + (SELECT count(*) FROM invites WHERE used_at IS NULL AND revoked_at IS NULL),
     (SELECT count(*) FROM users),
     (SELECT count(*) FROM items),
     (SELECT version_num FROM alembic_version)
"""


def _remove(stack) -> None:
    if stack.project == deploy["PROJECT"] or stack.project != PROJECT:
        raise DeployError(f"refusing to remove the project {stack.project}")
    stack._compose(stack.current, "--profile", "ops", "down", "--volumes", "--remove-orphans")


def _check(stack, manifest: dict) -> None:
    query = ["psql", "-U", "app", "-d", "app", "-At", "-c", CHECK]
    answer = stack._compose(stack.current, "exec", "-T", "db", *query).strip()
    expected = [0, manifest["rows"]["users"], manifest["rows"]["items"], manifest["head"]]
    if answer != "|".join(str(value) for value in expected):
        raise DeployError(f"the restored database is wrong: {answer}")


def _test(stack) -> None:
    # Left by a killed run.
    _remove(stack)
    try:
        folder = backup["fetch_snapshot"](stack, stack.current, "latest", "restore-test")
        manifest = backup["read_manifest"](folder)
        # A second cluster beside the live one, and the dump as text.
        needed = 2 * manifest.get("database_bytes", 0) + backup["SPARE_BYTES"]
        if shutil.disk_usage(stack.state).free < needed:
            raise DeployError(
                f"less than {needed // 1024**3} GiB free: the test would fill the disk"
            )
        stack._up(stack.current, "db")
        backup["check_contents"](stack, stack.current, folder, manifest)
        backup["load_dump"](stack, stack.current, folder, manifest, CLEAN_UP.read_text())
        _check(stack, manifest)
    finally:
        try:
            _remove(stack)
        finally:
            # It holds every account, so it goes even when the containers cannot.
            fetched = stack.state / "restore-test"
            if fetched.exists():
                shutil.rmtree(fetched)
    (stack.state / "restore-test.ok").write_text(datetime.now(UTC).isoformat() + "\n")


def _stopped(number: int, frame: object) -> None:
    # systemd's stop or a dropped session. An exception, so that the project and the
    # accounts are still removed.
    # Both: a second one must not cut the clean-up.
    for stop in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(stop, signal.SIG_IGN)
    if number == signal.SIGHUP:
        # The terminal is gone: writing to it would fail the commands still to run.
        gone = os.open(os.devnull, os.O_WRONLY)
        os.dup2(gone, 1)
        os.dup2(gone, 2)
    sys.exit("stopped")


def main(argv: list[str], run=backup["_run"]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--config-dir", type=Path, default=deploy["CONFIG_DIR"])
    args = parser.parse_args(argv)
    before = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGHUP)}
    for number, handler in before.items():
        # `nohup` asks for a hang-up to be ignored.
        if number != signal.SIGHUP or handler != signal.SIG_IGN:
            signal.signal(number, _stopped)
    try:
        stack = backup["open_stack"](args.config_dir, run, PROJECT)
        stack.stack = STACK
        # The prune takes it too: it rewrites the repository that this reads.
        with backup["_waiting_lock"](stack.state / "restore-test.lock"):
            _test(stack)
    except (DeployError, OSError, ValueError, KeyError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
    print("DONE: restore test")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
