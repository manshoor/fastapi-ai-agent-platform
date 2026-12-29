"""The nightly backup, with Docker and restic faked."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import time
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
backup = run_path(str(SCRIPTS / "prod_backup.py"))
init = run_path(str(SCRIPTS / "init_prod_env.py"))

COMMIT = "a" * 40
RESTIC = "RESTIC_REPOSITORY=s3:https://s3.example.test/bucket\nRESTIC_PASSWORD=local-fake\n"
COUNTS = "users 2\nitems 3\nhead 0015_ai_usage\nalembic_version 1\n"


class Server:
    def __init__(self, failing: str = "", database: int = 10**8) -> None:
        self.failing = failing
        self.database = database
        self.commands: list[list[str]] = []
        self.listed = True
        # What `restic ls` shows instead of the truth: name -> size, None for not there.
        self.holds: dict[str, int | None] = {}
        self.stored: list[dict] = []
        self.uploaded = Path()

    def __call__(self, command, output=None, stdin=None):
        self.commands.append(command)
        line = " ".join(command)
        if self.failing and self.failing in line:
            return 1, ""
        if output:
            output.write_bytes(b"PGDMP" + b"x" * 20)
        if "pg_database_size" in line:
            return 0, f"{self.database}\n"
        if "pg_restore" in line:
            assert stdin and stdin.read_bytes().startswith(b"PGDMP")
            return 0, COUNTS
        if "restic" in command and "backup" in command[command.index("restic") + 1 :]:
            release = [a for a in command if a.endswith("release.env")][0]
            self.uploaded = Path(release).parent / "backups" / "nightly" / Path(command[-1]).name
            return 0, json.dumps({"message_type": "summary", "snapshot_id": "s1"}) + "\n"
        if "ls" in command:
            sizes = {f.name: f.stat().st_size for f in self.uploaded.iterdir()} | self.holds
            nodes = [
                {"struct_type": "node", "type": "file", "name": n, "size": s}
                for n, s in sizes.items()
                if s is not None
            ]
            return 0, "".join(
                json.dumps(line) + "\n" for line in [{"struct_type": "snapshot"}, *nodes]
            )
        if "snapshots" in command:
            proven = {"id": "s1", "time": "2020-01-01T00:00:00Z", "tags": ["nightly", "complete"]}
            proven["hostname"] = "fastapi-prod"
            found = self.stored or [proven]
            return 0, json.dumps(found if self.listed else []) + "\n"
        if "ps" in command:
            return 0, "id-db\n"
        return 0, ""

    def lines(self) -> list[str]:
        return [" ".join(command) for command in self.commands]

    def index(self, needle: str) -> int:
        found = [i for i, line in enumerate(self.lines()) if needle in line]
        assert found, f"no command with {needle!r}"
        return found[0]

    def ran(self, needle: str) -> bool:
        return any(needle in line for line in self.lines())


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=50 * 1024**3))
    config, state = tmp_path / "config", tmp_path / "state"
    init["initialize"](config, state, "api.example.test")
    (config / "restic.env").write_text(RESTIC)
    pins = [f"{n}_COMMIT={COMMIT}\n{n}_IMAGE=x@sha256:{'b' * 64}\n" for n in ("APP", "POSTGRES")]
    (state / "release.env").write_text(
        "".join(pins) + f"MIGRATE_COMMIT={COMMIT}\nMIGRATE_IMAGE=x\n"
    )
    saved = state / "releases" / COMMIT
    saved.mkdir(parents=True)
    (saved / "compose.prod.yaml").touch()
    return config, state


def act(dirs, server: Server, action: str = "run") -> int:
    return backup["main"](["--config-dir", str(dirs[0]), action], server)


def pending(state: Path) -> list[Path]:
    return sorted((state / "backups" / "nightly").iterdir())


def test_a_backup_is_uploaded_confirmed_and_removed(dirs):
    server = Server()
    assert act(dirs, server) == 0
    assert server.index("pg_dump") < server.index("restic backup") < server.index("snapshots")
    assert pending(dirs[1]) == []
    assert (dirs[1] / "backup.ok").read_text().strip()
    # The running release's files, not the checkout's.
    assert server.ran(str(dirs[1] / "releases" / COMMIT / "compose.prod.yaml"))


@pytest.mark.parametrize("failing", ["restic backup", "restic snapshots"])
def test_a_failed_upload_keeps_the_dump(dirs, failing):
    assert act(dirs, Server(failing=failing)) != 0
    (folder,) = pending(dirs[1])
    assert not (dirs[1] / "backup.ok").exists()
    assert stat.S_IMODE((folder / "app.dump").stat().st_mode) == 0o600

    manifest = json.loads((folder / "manifest.json").read_text())
    dump = (folder / "app.dump").read_bytes()
    assert manifest["sha256"] == hashlib.sha256(dump).hexdigest()
    assert manifest["size"] == len(dump)
    assert manifest["rows"] == {"users": 2, "items": 3, "alembic_version": 1}
    assert manifest["head"] == "0015_ai_usage" and manifest["commit"] == COMMIT
    assert manifest["database_bytes"] == 10**8


def test_an_upload_the_repository_does_not_list_keeps_the_dump(dirs):
    server = Server()
    server.listed = False
    assert act(dirs, server) != 0
    assert len(pending(dirs[1])) == 1


def test_a_kept_dump_is_uploaded_the_next_time(dirs):
    act(dirs, Server(failing="restic backup"))
    server = Server()
    assert act(dirs, server) == 0
    assert len([line for line in server.lines() if "restic backup" in line]) == 2
    assert pending(dirs[1]) == []


def test_disk_space_is_checked_before_the_dump(dirs, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=3 * 1024**3))
    server = Server(database=2 * 1024**3)
    assert act(dirs, server) != 0
    assert not server.ran("pg_dump")


def test_a_failed_dump_leaves_nothing(dirs):
    assert act(dirs, Server(failing="pg_dump")) != 0
    assert pending(dirs[1]) == []


def test_kept_dumps_go_out_when_the_database_cannot_be_dumped(dirs):
    act(dirs, Server(failing="restic backup"))
    server = Server(failing="pg_dump")
    assert act(dirs, server) != 0
    assert server.ran("restic backup") and pending(dirs[1]) == []


def test_one_folder_that_cannot_be_uploaded_does_not_block_the_rest(dirs):
    act(dirs, Server(failing="restic backup"))
    (old,) = pending(dirs[1])

    class Picky(Server):
        def __call__(self, command, output=None, stdin=None):
            if "backup" in command and command[-1].endswith(old.name):
                return 1, ""
            return super().__call__(command, output, stdin)

    assert act(dirs, Picky()) != 0
    assert pending(dirs[1]) == [old]


def test_a_snapshot_has_the_time_of_its_dump(dirs):
    """`latest` and retention follow the data's age, whatever order uploads run in."""
    act(dirs, Server(failing="restic backup"))
    (old,) = pending(dirs[1])
    manifest = json.loads((old / "manifest.json").read_text())
    manifest["created"] = "2020-01-02T03:04:05.123456+00:00"
    (old / "manifest.json").write_text(json.dumps(manifest))
    server = Server()
    assert act(dirs, server) == 0
    uploads = [c for c in server.commands if "backup" in c and c[-1].endswith(old.name)]
    assert uploads[0][uploads[0].index("--time") + 1] == "2020-01-02 03:04:05"


def test_the_stamp_is_the_age_of_the_newest_uploaded_backup(dirs):
    assert act(dirs, Server()) == 0
    newest = (dirs[1] / "backup.ok").stat().st_mtime
    act(dirs, Server(failing="restic backup"))
    (old,) = pending(dirs[1])
    manifest = json.loads((old / "manifest.json").read_text())
    manifest["created"] = "2020-01-01T00:00:00+00:00"
    (old / "manifest.json").write_text(json.dumps(manifest))
    assert act(dirs, Server(failing="pg_dump")) != 0
    assert (dirs[1] / "backup.ok").stat().st_mtime == newest


def test_restic_must_be_set_up(dirs, capsys):
    (dirs[0] / "restic.env").write_text("# RESTIC_REPOSITORY=\n")
    server = Server()
    assert act(dirs, server) != 0
    assert not server.ran("-T restic")
    # The dump is still made: it is better than none.
    assert len(pending(dirs[1])) == 1
    assert "RESTIC_REPOSITORY" in capsys.readouterr().err


def test_snapshots_are_listed_on_a_server_with_nothing_deployed(dirs):
    """A restore onto a new server starts by choosing one."""
    (dirs[1] / "release.env").unlink()
    server = Server()
    assert act(dirs, server, "list") == 0
    assert server.ran("--env-file /dev/null") and server.ran("restic snapshots")
    assert act(dirs, Server(), "run") != 0


def test_the_folders_restic_mounts_are_there(dirs):
    (dirs[1] / "restore").rmdir()
    assert act(dirs, Server(), "prune") == 0
    assert (dirs[1] / "restore").is_dir() and (dirs[1] / "backups").is_dir()


def test_prune_keeps_14_days_and_8_weeks(dirs):
    server = Server()
    assert act(dirs, server, "prune") == 0
    forget = server.lines()[server.index("restic forget")]
    # Grouped by host: by path, the default, every night would be its own group.
    assert "--group-by host" in forget and "--prune" in forget
    assert "--keep-daily 14" in forget and "--keep-weekly 8" in forget
    assert server.ran("restic check")


def test_no_secret_reaches_the_arguments(dirs):
    server = Server()
    act(dirs, server)
    act(dirs, server, "prune")
    for secret in ("local-fake", "s3.example.test"):
        assert not server.ran(secret)


def test_restic_service():
    stack = yaml.safe_load((ROOT / "compose.prod.yaml").read_text())
    restic = stack["services"]["restic"]
    assert restic["profiles"] == ["ops"]
    assert restic["env_file"] == [
        {
            "path": "${PROD_CONFIG_DIR:-/etc/fastapi}/restic.env",
            "format": "raw",
            "required": False,
        }
    ]
    assert restic["cap_drop"] == ["ALL"] and "cap_add" not in restic
    assert restic["networks"] == ["backup"]
    others = [b for n, b in stack["services"].items() if n != "restic"]
    assert all("backup" not in body["networks"] for body in others)


def test_a_prune_that_passed_is_stamped(dirs):
    assert act(dirs, Server(failing="restic check"), "prune") != 0
    assert not (dirs[1] / "prune.ok").exists()
    assert act(dirs, Server(), "prune") == 0
    assert (dirs[1] / "prune.ok").exists()


def test_the_prune_waits_out_a_restore_test(dirs, monkeypatch):
    """Both timers catch up at once after downtime, and the test may run for two hours."""
    waits = {}
    real = backup["main"].__globals__["_waiting_lock"]

    def looking(path, seconds=backup["LOCK_WAIT_SECONDS"]):
        waits[path.name] = seconds
        return real(path, seconds)

    monkeypatch.setitem(backup["main"].__globals__, "_waiting_lock", looking)
    assert act(dirs, Server(), "prune") == 0
    units = Path(__file__).parents[1] / "docker" / "systemd"

    def timeout(name):
        text = (units / f"fastapi-{name}.service").read_text()
        return int(re.search(r"TimeoutStartSec=(\d+)h", text)[1]) * 3600

    held = run_path(str(SCRIPTS / "prod_restore_test.py"))["HELD_SECONDS"]
    assert waits["restore-test.lock"] >= held
    assert timeout("prune") >= waits["restore-test.lock"] + 3 * 3600


def test_a_snapshot_is_tagged_only_once_its_files_are_in_it(dirs):
    server = Server()
    assert act(dirs, server) == 0
    order = ["restic backup", "restic ls", "restic tag", "restic snapshots"]
    positions = [server.index(needle) for needle in order]
    assert server.lines()[server.index("restic tag")].endswith("--add complete s1")
    assert positions == sorted(positions)


@pytest.mark.parametrize(
    "holds", [{"app.dump": None}, {"app.dump": 3}, {"manifest.json": None}], ids=str
)
def test_an_incomplete_snapshot_is_not_tagged_and_the_dump_stays(dirs, holds):
    server = Server()
    server.holds = holds
    assert act(dirs, server) != 0
    assert not server.ran("restic tag") and not (dirs[1] / "backup.ok").exists()
    assert (pending(dirs[1])[0] / "app.dump").exists()


@pytest.mark.parametrize("failing", ["restic ls", "restic tag"])
def test_an_unproven_snapshot_keeps_the_dump(dirs, failing):
    assert act(dirs, Server(failing=failing)) != 0
    assert pending(dirs[1]) and not (dirs[1] / "backup.ok").exists()


def test_only_complete_snapshots_are_listed(dirs):
    server = Server()
    assert act(dirs, server, "list") == 0
    assert "--tag nightly,complete" in server.lines()[server.index("restic snapshots")]


def test_the_prune_counts_complete_snapshots_and_drops_old_unproven_ones(dirs):
    server = Server()
    old, new = "2020-01-01T02:30:00Z", datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    server.stored = [
        {"id": "old-broken", "time": old, "tags": ["nightly"]},
        {"id": "old-good", "time": old, "tags": ["nightly", "complete"]},
        {"id": "new-broken", "time": new, "tags": ["nightly"]},
    ]
    assert act(dirs, server, "prune") == 0
    kept = server.lines()[server.index("--keep-daily")]
    assert "--tag nightly,complete" in kept
    dropped = [c[c.index("forget") + 1 :] for c in server.commands if "forget" in c]
    assert any(ids[-1] == "old-broken" for ids in dropped)
    assert not any("old-good" in ids or "new-broken" in ids for ids in dropped)


def test_a_load_is_one_transaction_that_stops_at_an_error():
    command = backup["LOAD"].replace("\\\n", " ")
    (psql,) = [line for line in command.splitlines() if line.startswith("psql ")]
    assert "--single-transaction" in psql and "ON_ERROR_STOP=1" in psql


def test_a_stale_lock_is_cleared_before_the_upload_and_the_prune(dirs):
    """A killed restic leaves its lock, and `tag`, `forget` and `check` need the repository
    to themselves. `--remove-all` would take a live lock too."""
    for action, first in (("run", "restic backup"), ("prune", "restic forget")):
        server = Server()
        assert act(dirs, server, action) == 0
        assert server.index("restic unlock") < server.index(first)
        assert not server.ran("remove-all")


def test_every_restic_step_waits_for_a_live_lock(dirs):
    server = Server()
    for action in ("run", "prune", "list"):
        assert act(dirs, server, action) == 0
    steps = [line for line in server.lines() if "-T restic " in line]
    assert steps and all("--retry-lock" in line for line in steps)


def test_a_failed_unlock_does_not_stop_the_upload(dirs):
    assert act(dirs, Server(failing="restic unlock")) == 0


@pytest.mark.parametrize("action", ["run", "prune"])
def test_a_run_ends_before_its_unit_does(dirs, monkeypatch, action):
    """Each step gets what is left of the run, not a limit of its own."""
    deploy = backup["deploy"]
    monkeypatch.setitem(deploy["TIME_LIMITS"], "restic", 10**8)
    limits = []

    class Looking(Server):
        def __call__(self, command, output=None, stdin=None):
            if "restic" in command:
                limits.append(int(deploy["_limited"](command)[4]))
            return super().__call__(command, output, stdin)

    assert act(dirs, Looking(), action) == 0
    name = {"run": "backup", "prune": "prune"}[action]
    text = (ROOT / "docker" / "systemd" / f"fastapi-{name}.service").read_text()
    unit = int(re.search(r"TimeoutStartSec=(\d+)h", text)[1]) * 3600
    # An hour for the clean-up.
    assert limits and max(limits) <= unit - 3600
    assert deploy["_UNTIL"] == []


def test_a_lock_wait_is_cut_from_what_is_left(dirs, monkeypatch):
    monkeypatch.setitem(backup["main"].__globals__, "BUDGET_SECONDS", {"run": 0, "prune": 0})
    monkeypatch.setattr(time, "sleep", lambda seconds: pytest.fail("it waited"))
    with open(dirs[1] / "backup.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert act(dirs, Server()) != 0


def test_a_stop_signal_ends_the_run_through_its_clean_up(dirs):
    class Stopped(Server):
        def __call__(self, command, output=None, stdin=None):
            if "pg_dump" in command:
                # The default would end pytest itself.
                assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
                os.kill(os.getpid(), signal.SIGTERM)
            return super().__call__(command, output, stdin)

    with pytest.raises(SystemExit):
        act(dirs, Stopped())
    assert pending(dirs[1]) == []
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


@pytest.mark.parametrize("uploaded", [True, False])
def test_a_folder_that_lost_its_dump_does_not_block_later_nights(dirs, capsys, uploaded):
    """A kill inside the removal of an uploaded folder can leave its manifest behind."""
    act(dirs, Server(failing="restic backup"))
    (old,) = pending(dirs[1])
    (old / "app.dump").unlink()
    capsys.readouterr()

    class Repository(Server):
        def __call__(self, command, output=None, stdin=None):
            # Asked about the broken folder: only the repository knows.
            if "snapshots" in command and command[-1].endswith(old.name) and not uploaded:
                self.commands.append(command)
                return 0, "[]\n"
            return super().__call__(command, output, stdin)

    server = Repository()
    assert (act(dirs, server) == 0) is uploaded
    # No snapshot of a folder with no dump: it would be one more every night.
    assert not any("backup" in c and c[-1].endswith(old.name) for c in server.commands)
    assert pending(dirs[1]) == ([] if uploaded else [old])
    # The new dump goes out either way.
    assert (dirs[1] / "backup.ok").exists()
    assert (old.name in capsys.readouterr().err) is not uploaded


def test_the_manifest_goes_first(dirs, monkeypatch):
    """A folder without one is cleared by the next run."""
    left = []

    def cut(folder, *args, **kwargs):
        left.extend(sorted(path.name for path in Path(folder).iterdir()))
        raise OSError("killed")

    monkeypatch.setattr(shutil, "rmtree", cut)
    assert act(dirs, Server()) != 0
    assert left == ["app.dump"]


def fetch(dirs, server, snapshot):
    stack = backup["open_stack"](dirs[0], server, "fastapi-prod")
    return backup["fetch_snapshot"](stack, stack.current, snapshot)


@pytest.mark.parametrize(
    "tags, hostname",
    [(["nightly"], "fastapi-prod"), (["complete", "nightly"], "another-server"), (None, "")],
)
def test_a_named_snapshot_must_be_complete(dirs, tags, hostname):
    """restic ignores `--tag` and `--host` when it is given an id."""
    server = Server()
    server.stored = [{"id": "f" * 64, "tags": tags, "hostname": hostname}]
    with pytest.raises(backup["DeployError"], match="complete"):
        fetch(dirs, server, "ffff")
    assert not server.ran("restic restore")


def test_the_checked_snapshot_is_the_one_restored(dirs):
    server = Server()
    full = "f" * 64
    server.stored = [{"id": full, "tags": ["nightly", "complete"], "hostname": "fastapi-prod"}]
    with pytest.raises(backup["DeployError"], match="manifest"):  # nothing really arrives
        fetch(dirs, server, "ffff")
    restored = server.commands[server.index("restic restore")]
    assert full in restored and "ffff" not in restored


def test_a_stop_says_that_a_running_step_is_waited_for(capfd):
    """A silent wait looks like a hang, and invites `kill -9`. systemd ends the step with
    the same signal, so the line must not claim that one still runs."""
    with pytest.raises(SystemExit), backup["stop_signals"]():
        os.kill(os.getpid(), signal.SIGTERM)
    assert "a step that has not ended is waited for" in capfd.readouterr().err


def test_a_stop_still_works_when_nothing_can_be_written(monkeypatch):
    def gone(descriptor, data):
        raise OSError("the terminal is gone")

    with pytest.raises(SystemExit), backup["stop_signals"]():
        monkeypatch.setattr(os, "write", gone)
        os.kill(os.getpid(), signal.SIGTERM)
