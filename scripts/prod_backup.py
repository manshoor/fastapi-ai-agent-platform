"""Back the database up off the server.

    sudo python3 scripts/prod_backup.py init     # once: create the restic repository
    sudo python3 scripts/prod_backup.py run      # a timer runs this nightly
    sudo python3 scripts/prod_backup.py prune    # a timer runs this weekly
    sudo python3 scripts/prod_backup.py list     # the snapshots, for prod_restore.py

run      db --pg_dump--> <state>/backups/nightly/<time>/{app.dump, manifest.json}
             --restic--> repository --listed there?--> local copy removed, backup.ok stamped

         A lock left by a killed restic is removed once it is 30 minutes old.

         An upload that fails keeps the folder; the next run sends it too.
prune    keeps 14 daily and 8 weekly snapshots, then checks the repository.

The repository and its password come from restic.env, which only the restic container reads.

Standard library only: it runs on the server's own Python.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from runpy import run_path

deploy = run_path(str(Path(__file__).with_name("prod_deploy.py")))
DeployError = deploy["DeployError"]

MANIFEST_FORMAT = 1
MANIFEST = "manifest.json"
DUMP = "app.dump"
# The restic snapshots of this stack carry this host name and tag.
HOST = "fastapi-prod"
TAG = "nightly"
# Added once a snapshot is seen to hold the dump and its manifest: restic saves one even when
# it could not read a file. Only these can be restored, count as kept, or free the dump.
COMPLETE_TAG = "complete"
COMPLETE = f"{TAG},{COMPLETE_TAG}"  # both tags
# An unproven snapshot this old is a leftover of a failed or killed upload.
UNPROVEN_DAYS = 14
KEEP_DAILY, KEEP_WEEKLY = 14, 8
# Left free on top of a dump the size of the database.
SPARE_BYTES = 2 * 1024**3
# A deploy holds its lock for minutes; wait rather than skip a night.
LOCK_WAIT_SECONDS = 1800
# For restore-test.lock: a restore test or a restore may hold it for hours.
LONG_WAIT_SECONDS = 3 * 3600
LOCK_POLL_SECONDS = 5
# For a live lock on the repository: a restore, a restore test or a `list` by hand.
RETRY_LOCK_SECONDS = 1800
# Seconds a whole run may take, lock waits included: an hour less than its unit.
BUDGET_SECONDS = {"run": 12 * 3600, "prune": 10 * 3600}

# Rows per table and the schema revision, read from the dump itself: they cannot differ
# from what it holds. One line per row in COPY's text format.
COUNT_ROWS = r"""set -o pipefail
pg_restore --data-only -f - | awk '
/^COPY public\./ { t = $2; sub(/^public\./, "", t); n = 0; inside = 1; next }
inside && $0 == "\\." { print t, n; inside = 0; next }
inside { n++; if (t == "alembic_version") print "head", $0 }
'"""


def _run(command: list[str], output: Path | None = None, stdin: Path | None = None):
    # restic may print the repository address: never into a timer's journal.
    quiet = "restic" in command and not sys.stderr.isatty()
    return deploy["_run"](command, output, stdin, quiet=quiet)


@contextmanager
def _waiting_lock(path: Path, seconds: float = LOCK_WAIT_SECONDS) -> Iterator[int]:
    with open(path, "w") as lock:
        deadline, told = time.monotonic() + deploy["_left"](seconds), False
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise DeployError(f"{path.name} is still held: try again later") from None
                if not told:
                    print(f"waiting for {path.name}", file=sys.stderr, flush=True)
                    told = True
                time.sleep(LOCK_POLL_SECONDS)
        yield lock.fileno()


@contextmanager
def within(seconds: float) -> Iterator[None]:
    """Nothing started here ends later than this, nor later than an outer `within`."""
    until = deploy["_UNTIL"]
    before = list(until)
    until[:] = [min([time.monotonic() + seconds, *before])]
    try:
        yield
    finally:
        until[:] = before


def _stopped(number: int, frame: object) -> None:
    # systemd's stop, Ctrl-C or a dropped session. An exception, so that containers,
    # a half-made dump and fetched accounts are still removed.
    # All: a second one must not cut the clean-up.
    for stop in deploy["STOP_SIGNALS"]:
        signal.signal(stop, signal.SIG_IGN)
    if number == signal.SIGHUP:
        # The terminal is gone: writing to it would fail the commands still to run.
        gone = os.open(os.devnull, os.O_WRONLY)
        os.dup2(gone, 1)
        os.dup2(gone, 2)
    # An exec step is waited for: silence looks like a hang and invites `kill -9`.
    with suppress(OSError):
        os.write(2, b"stopping: finishing the current step first\n")
    sys.exit("stopped")


@contextmanager
def stop_signals() -> Iterator[None]:
    before = {number: signal.getsignal(number) for number in deploy["STOP_SIGNALS"]}
    for number, handler in before.items():
        # `nohup` asks for a hang-up to be ignored.
        if number != signal.SIGHUP or handler != signal.SIG_IGN:
            signal.signal(number, _stopped)
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


@contextmanager
def _no_deploy(state: Path) -> Iterator[None]:
    """The lock of scripts/prod_deploy.py, waited for: no dump during a migration."""
    with _waiting_lock(state / "deploy.lock") as descriptor:
        deploy["_HELD"].append(descriptor)
        try:
            yield
        finally:
            deploy["_HELD"].remove(descriptor)


def open_stack(config: Path, run, project: str, *, fresh: Path | None = None):
    """A deployer that reads the files of the running release.

    With `fresh`, a server with nothing deployed is accepted and reads that release file.
    """
    stack = deploy["_Deployer"](config, run, deploy["_fetch"], project)
    release = deploy["_read_release"](stack.current)
    if not release:
        if fresh is None:
            raise DeployError("nothing is deployed")
        stack.current = fresh
        return stack
    saved = stack.state / "releases" / release.app.commit / "compose.prod.yaml"
    if saved.exists():
        stack.stack = saved
    return stack


def restic(stack, *arguments: str, release: Path | None = None) -> str:
    # The container's mounts must exist: Compose never creates them.
    for name in ("backups", "restore"):
        (stack.state / name).mkdir(mode=deploy["PRIVATE_DIR"], exist_ok=True)
    # Every step: `tag`, `forget` and `check` need the repository to themselves, and the
    # others must not run into one of those.
    retry = ["--retry-lock", f"{int(deploy['_left'](RETRY_LOCK_SECONDS))}s"]
    command = ["--profile", "ops", "run", "--rm", "--no-deps", "-T", "restic"]
    command += [arguments[0], *retry, *arguments[1:]]
    return stack._ok(stack._command(release or stack.current, *command))


def check_restic_env(config: Path) -> None:
    path = config / "restic.env"
    values = deploy["_read_env"](path) if path.exists() else {}
    if not (values.get("RESTIC_REPOSITORY") and values.get("RESTIC_PASSWORD")):
        raise DeployError(f"set RESTIC_REPOSITORY and RESTIC_PASSWORD in {path}")


def count_rows(stack, release: Path, dump: Path) -> tuple[dict[str, int], str]:
    command = stack._command(release, "exec", "-T", "db", "bash", "-c", COUNT_ROWS)
    rows, head = {}, ""
    for line in stack._ok(command, stdin=dump).splitlines():
        name, _, value = line.partition(" ")
        if name == "head":
            head = value
        else:
            rows[name] = int(value)
    if not head:
        raise DeployError("the dump holds no schema revision")
    return rows, head


# The dump becomes a file first: a cut one must never reach psql, which would commit what
# it got. Both files then run in one transaction, so the database is empty or neutralised.
LOAD = r"""set -euo pipefail
umask 077
# Held until this shell and all it started are gone: see await_load.
exec 9>/tmp/load.lock
flock 9
# Left by a shell that was killed: it holds every account.
rm -rf /tmp/restore.*
work=$(mktemp -d /tmp/restore.XXXXXX)
trap 'rm -rf "$work"' EXIT
pg_restore -f "$work/dump.sql"
printf "SELECT set_config('restore.expected', '%s', true);\n" "$2" >"$work/clean.sql"
printf '%s\n' "$1" >>"$work/clean.sql"
if [ -n "${3:-}" ]; then
    printf "COMMENT ON DATABASE app IS '%s';\n" "$3" >>"$work/clean.sql"
fi
# Terse, without context: an error must not print a row of the dump.
psql -X -q -v ON_ERROR_STOP=1 -v VERBOSITY=terse -v SHOW_CONTEXT=never \
    --single-transaction -U app -d app \
    -f "$work/dump.sql" -f "$work/clean.sql" >/dev/null
"""


def load_dump(
    stack, release: Path, folder: Path, manifest: dict, clean_up: str, comment: str = ""
) -> None:
    """Into an empty database: the dump, the manifest's row counts and the clean-up.

    `comment` becomes the database's comment, in the same transaction.
    """
    rows = json.dumps(manifest["rows"])
    # "load" is the script's $0, and marks it as the command without a time limit.
    command = ["exec", "-T", "db", "bash", "-c", LOAD, "load", clean_up, rows, comment]
    try:
        stack._ok(stack._command(release, *command), stdin=folder / DUMP)
    except DeployError:
        # A lost client leaves psql running, which can still commit.
        try:
            await_load(stack, release)
        except DeployError:
            raise DeployError(
                "the load failed and may still be running in the db container: wait for "
                "it to end before anything else"
            ) from None
        raise


def await_load(stack, release: Path) -> None:
    """Return once no load is running in the database container."""
    stack._compose(release, "exec", "-T", "db", "flock", "/tmp/load.lock", "true")


def check_contents(stack, release: Path, folder: Path, manifest: dict) -> None:
    """The dump holds what its manifest says."""
    rows, head = count_rows(stack, release, folder / DUMP)
    if rows != manifest["rows"] or head != manifest["head"]:
        raise DeployError("the dump does not match its manifest")


def empty_folder(folder: Path) -> None:
    for left in folder.iterdir():
        shutil.rmtree(left) if left.is_dir() else left.unlink()


def fetch_snapshot(stack, release: Path, snapshot: str, folder: str = "restore") -> Path:
    """The folder of one backup, restored from the repository into <state>/<folder>.

    The Compose file mounts that folder at /restore.
    """
    target = stack.state / folder
    target.mkdir(mode=deploy["PRIVATE_DIR"], exist_ok=True)
    empty_folder(target)
    check_restic_env(stack.config)
    if snapshot != "latest":
        snapshot = _complete_id(stack, release, snapshot)
    select = ["--tag", COMPLETE, "--host", HOST, "--target", "/restore"]
    restic(stack, "restore", snapshot, *select, release=release)
    found = list(target.rglob(MANIFEST))
    if len(found) != 1:
        raise DeployError("the snapshot does not hold exactly one manifest")
    return found[0].parent


def _complete_id(stack, release: Path, snapshot: str) -> str:
    """The full id of a named snapshot, if it may be restored: restic ignores `--tag` and
    `--host` when it is given an id."""
    listed = restic(stack, "snapshots", "--json", snapshot, release=release)
    found = json.loads(listed.strip().splitlines()[-1]) or []
    if len(found) == 1 and found[0].get("hostname") == HOST:
        if {TAG, COMPLETE_TAG} <= set(found[0].get("tags") or []):
            return found[0]["id"]
    raise DeployError(
        f"{snapshot} is not a complete backup of this server: choose one from `prod_backup.py list`"
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_manifest(folder: Path) -> dict:
    """The manifest of a fetched or pending backup, checked against its dump."""
    try:
        manifest = json.loads((folder / MANIFEST).read_text())
        size, digest = manifest["size"], manifest["sha256"]
        known = manifest["format"] == MANIFEST_FORMAT and manifest["head"] and manifest["rows"]
    except (OSError, ValueError, KeyError, TypeError):
        raise DeployError("the backup has no readable manifest") from None
    if not known:
        raise DeployError("the manifest has an unknown format")
    dump = folder / DUMP
    if not dump.is_file() or dump.stat().st_size != size or _sha256(dump) != digest:
        raise DeployError("the dump does not match its manifest")
    return manifest


def _dump(stack) -> None:
    if not stack._database_runs(stack.current):
        raise DeployError("the database is not running")
    query = ["psql", "-U", "app", "-d", "app", "-At", "-c", "SELECT pg_database_size('app')"]
    size = int(stack._compose(stack.current, "exec", "-T", "db", *query).strip())
    if shutil.disk_usage(stack.state).free < size + SPARE_BYTES:
        raise DeployError("not enough free disk for a dump")

    nightly = stack.state / "backups" / "nightly"
    nightly.mkdir(mode=deploy["PRIVATE_DIR"], parents=True, exist_ok=True)
    folder = nightly / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    folder.mkdir(mode=deploy["PRIVATE_DIR"])
    try:
        partial = folder / (DUMP + ".partial")
        # Private before the first byte: it holds every account.
        partial.touch(mode=deploy["PRIVATE_FILE"])
        command = ["exec", "-T", "db", "pg_dump", "-U", "app", "-Fc", "app"]
        stack._ok(stack._command(stack.current, *command), partial)
        if not partial.stat().st_size:
            raise DeployError("the backup is empty")
        dump = partial.replace(folder / DUMP)

        rows, head = count_rows(stack, stack.current, dump)
        manifest = {
            "format": MANIFEST_FORMAT,
            "created": datetime.now(UTC).isoformat(),
            "commit": deploy["_read_release"](stack.current).app.commit,
            "head": head,
            "size": dump.stat().st_size,
            "database_bytes": size,
            "sha256": _sha256(dump),
            "rows": rows,
        }
        # Written last and renamed: a folder with a manifest is complete.
        scratch = folder / (MANIFEST + ".partial")
        scratch.write_text(json.dumps(manifest) + "\n")
        scratch.replace(folder / MANIFEST)
    except BaseException:
        shutil.rmtree(folder)
        raise


def _stamp(state: Path, created: str) -> None:
    """backup.ok is as old as the newest backup that is off the server."""
    stamp = state / "backup.ok"
    moment = datetime.fromisoformat(created).timestamp()
    if stamp.exists() and stamp.stat().st_mtime >= moment:
        return
    stamp.write_text(created + "\n")
    os.utime(stamp, (moment, moment))


def _summary(output: str) -> str:
    """The id of the snapshot that `restic backup --json` says it saved."""
    for line in reversed(output.strip().splitlines()):
        if (entry := json.loads(line)).get("message_type") == "summary":
            return entry["snapshot_id"]
    raise DeployError("restic reported no snapshot: the dump is kept")


def _check_snapshot(stack, snapshot: str, folder: Path) -> None:
    """Every file of the folder is in the snapshot, whole."""
    listed = restic(stack, "ls", "--json", snapshot).strip().splitlines()
    held = {node["name"]: node["size"] for node in map(json.loads, listed) if "size" in node}
    for file in (folder / DUMP, folder / MANIFEST):
        if held.get(file.name) != file.stat().st_size:
            raise DeployError(f"the snapshot does not hold {file.name}: the dump is kept")


def _unlock(stack) -> None:
    """Drop what a killed restic left. Without `--remove-all` a live lock stays.

    From another container a lock is left over once it is 30 minutes old.
    """
    # The step that needs the lock says what is wrong.
    with suppress(DeployError):
        restic(stack, "unlock")


def _listed(stack, inside: str) -> bool:
    """A complete snapshot of this folder is in the repository."""
    listed = restic(stack, "snapshots", "--json", "--tag", COMPLETE, "--path", inside)
    return bool(json.loads(listed.strip().splitlines()[-1]))


def _drop_folder(stack, folder: Path, created: str) -> None:
    # The manifest first: a folder without one is cleared by the next run.
    (folder / MANIFEST).unlink()
    shutil.rmtree(folder)
    _stamp(stack.state, created)


def _upload_one(stack, folder: Path) -> None:
    inside = f"/backups/nightly/{folder.name}"
    created = json.loads((folder / MANIFEST).read_text())["created"]
    if not (folder / DUMP).exists():
        # A removal that was cut short. Only the repository can say the dump is safe.
        if not _listed(stack, inside):
            raise DeployError(
                "it holds no dump, and no complete snapshot of it exists: move the folder away"
            )
        _drop_folder(stack, folder, created)
        return
    # The dump's own time (restic runs in UTC): kept dumps can go out in any order, and
    # `latest` still means the newest data.
    moment = datetime.fromisoformat(created).strftime("%Y-%m-%d %H:%M:%S")
    upload = ["backup", "--json", "--tag", TAG, "--host", HOST, "--time", moment, inside]
    snapshot = _summary(restic(stack, *upload))
    _check_snapshot(stack, snapshot, folder)
    restic(stack, "tag", "--add", COMPLETE_TAG, snapshot)
    # Removed only once the repository itself lists it.
    if not _listed(stack, inside):
        raise DeployError("the repository does not list the upload: the dump is kept")
    _drop_folder(stack, folder, created)


def _upload(stack) -> None:
    """Every kept folder, newest first. One that fails does not hold up the others."""
    check_restic_env(stack.config)
    failed = []
    nightly = stack.state / "backups" / "nightly"
    folders = sorted(nightly.glob("*"), reverse=True)
    if folders:
        _unlock(stack)
    for folder in folders:
        try:
            _upload_one(stack, folder)
        except (DeployError, OSError, ValueError, KeyError, IndexError) as error:
            failed.append(f"{folder.name}: {error}")
    if failed:
        raise DeployError(f"not uploaded, kept: {'; '.join(failed)}")


def _new_dump(stack) -> str:
    """Why there is no new dump; empty when there is one."""
    try:
        with _no_deploy(stack.state):
            # Left by a killed run.
            for folder in (stack.state / "backups" / "nightly").glob("*"):
                if not (folder / MANIFEST).exists():
                    shutil.rmtree(folder)
            _dump(stack)
    except (DeployError, OSError, ValueError) as error:
        return str(error)
    return ""


def _backup(stack) -> None:
    problem = _new_dump(stack)
    # Without the deploy lock: a slow upload must not hold up a release. Kept dumps go
    # out even when there is no new one.
    _upload(stack)
    if problem:
        # The uploads may have freed the space it needed.
        if problem := _new_dump(stack):
            raise DeployError(problem)
        _upload(stack)


def _forget_unproven(stack) -> None:
    listed = restic(stack, "snapshots", "--json", "--tag", TAG, "--host", HOST)
    before = datetime.now(UTC) - timedelta(days=UNPROVEN_DAYS)
    old = [
        found["id"]
        for found in json.loads(listed.strip().splitlines()[-1]) or []
        if COMPLETE_TAG not in found.get("tags", [])
        and datetime.fromisoformat(found["time"]) < before
    ]
    if old:
        restic(stack, "forget", *old)


def _prune(stack) -> None:
    check_restic_env(stack.config)
    keep = ["--keep-daily", str(KEEP_DAILY), "--keep-weekly", str(KEEP_WEEKLY)]
    _unlock(stack)
    _forget_unproven(stack)
    # Grouped by host only: every night has its own path, so grouping by path keeps all.
    select = ["--tag", COMPLETE, "--host", HOST, "--group-by", "host"]
    restic(stack, "forget", *select, *keep, "--prune")
    restic(stack, "check")
    # Read by prod_status.py: a prune that fails is noticed by the stamp's age.
    (stack.state / "prune.ok").write_text(datetime.now(UTC).isoformat() + "\n")


def main(argv: list[str], run=_run, project: str = deploy["PROJECT"]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--config-dir", type=Path, default=deploy["CONFIG_DIR"])
    parser.add_argument("action", choices=("init", "run", "prune", "list"))
    args = parser.parse_args(argv)
    try:
        with stop_signals(), within(BUDGET_SECONDS.get(args.action, float("inf"))):
            _act(args, run, project)
    except (DeployError, OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"DONE: backup {args.action}")
    return 0


def _act(args: argparse.Namespace, run, project: str) -> None:
    # A restore onto a new server begins with `list`.
    fresh = Path(os.devnull) if args.action in ("init", "list") else None
    stack = open_stack(args.config_dir, run, project, fresh=fresh)
    if args.action == "list":
        check_restic_env(stack.config)
        print(restic(stack, "snapshots", "--tag", COMPLETE, "--host", HOST), end="")
    elif args.action == "init":
        check_restic_env(stack.config)
        restic(stack, "init")
    elif args.action == "run":
        # One run at a time: they share the pending folders and the repository.
        with _waiting_lock(stack.state / "backup.lock"):
            _backup(stack)
    else:
        # Never during a restore test, which reads the repository. A long test makes
        # the prune wait, not the nightly backup.
        with _waiting_lock(stack.state / "restore-test.lock", LONG_WAIT_SECONDS):
            with _waiting_lock(stack.state / "backup.lock"):
                _prune(stack)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
