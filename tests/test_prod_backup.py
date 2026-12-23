"""The nightly backup, with Docker and restic faked."""

import hashlib
import json
import re
import shutil
import stat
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
        if "snapshots" in command:
            return 0, json.dumps([{"id": "s1"}] if self.listed else []) + "\n"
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

    assert waits["restore-test.lock"] >= timeout("restore-test")
    assert timeout("prune") >= waits["restore-test.lock"] + 3 * 3600
