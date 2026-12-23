"""The restore command, with Docker and restic faked."""

import hashlib
import json
import os
import signal
from pathlib import Path
from runpy import run_path

import pytest
from test_prod_deploy import NEW, OLD, Server, dirs, installed, release  # noqa: F401

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
restore = run_path(str(SCRIPTS / "prod_restore.py"))

ROWS = {"users": 2, "items": 3, "alembic_version": 1}
HEAD = "0015_ai_usage"


def make_backup(folder: Path, head: str = HEAD, rows: dict = ROWS) -> Path:
    folder.mkdir(parents=True)
    dump = b"PGDMP-local-fake"
    (folder / "app.dump").write_bytes(dump)
    manifest = {"format": 1, "created": "2026-12-22T00:00:00+00:00", "commit": OLD}
    manifest |= {"head": head, "size": len(dump), "rows": rows}
    manifest["sha256"] = hashlib.sha256(dump).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


class Restoring(Server):
    """An empty database, unless `tables` says otherwise."""

    def __init__(self, state: Path, **options) -> None:
        super().__init__(**options)
        self.state = state
        self.tables = "0"
        self.down = {"db"}
        self.revisions = ["0014_accounts", HEAD]
        self.counted = dict(ROWS)
        # The database's comment: set by the load's transaction.
        self.comment = ""
        self.loads: list[list[str]] = []

    def run(self, command, output=None, stdin=None):
        code, text = super().run(command, output)
        line = " ".join(command)
        if code:
            return code, text
        if " up " in line and line.endswith(" db"):
            self.down = self.down - {"db"}
        if "walk_revisions" in line:
            return 0, "".join(f"{r}\n" for r in self.revisions)
        if "shobj_description" in line:
            return 0, self.comment + "\n"
        if "information_schema" in line:
            return 0, self.tables + "\n"
        if stdin and "psql" in line:
            self.loads.append(command)
            return 0, ""
        if stdin:
            counted = "".join(f"{k} {v}\n" for k, v in self.counted.items())
            return 0, counted + f"head {HEAD}\n"
        if "restic restore" in line:
            make_backup(self.state / "restore" / "backups" / "nightly" / "n1")
        return 0, text

    def __call__(self, command, output=None, stdin=None):
        if command[:3] == ["git", "merge-base", "--is-ancestor"]:
            return self.code(command), ""
        return self.run(command, output, stdin)


def act(dirs, server, *arguments: str) -> int:  # noqa: F811
    config, _ = dirs
    (config / "restic.env").write_text("RESTIC_REPOSITORY=r\nRESTIC_PASSWORD=local-fake\n")
    return restore["main"](["--config-dir", str(config), NEW, *arguments], server, server.fetch)


def jwt(config: Path) -> str:
    lines = (config / "prod.env").read_text().splitlines()
    return next(line for line in lines if line.startswith("JWT_SECRET="))


def test_restore_on_a_new_server(dirs):  # noqa: F811
    config, state = dirs
    server, before = Restoring(state), jwt(config)
    assert act(dirs, server, "latest") == 0
    assert jwt(config) != before and (config / "prod.env").stat().st_mode & 0o777 == 0o600
    order = ["restic restore", "stop edge", "--no-deps db", "information_schema"]
    order += ["pg_restore", "--no-deps migrate", "--force-recreate --no-deps edge"]
    positions = [server.index(needle) for needle in order[:-2]]
    assert positions == sorted(positions)
    assert len(server.loads) == 1
    assert "UPDATE public.ai_jobs" in " ".join(server.loads[0])
    assert release(state)["APP_COMMIT"] == NEW
    # Kept and empty: restic mounts it, and every later backup needs the mount.
    assert list((state / "restore").iterdir()) == []


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda server: setattr(server, "revisions", ["0014_accounts"]), "newer than"),
        (lambda server: setattr(server, "counted", {"users": 9}), "does not match"),
    ],
)
def test_a_backup_that_does_not_fit_is_not_loaded(dirs, capsys, change, problem):  # noqa: F811
    server = Restoring(dirs[1])
    change(server)
    assert act(dirs, server, "latest") != 0
    assert not server.loads and not server.ran("--no-deps migrate alembic")
    assert problem in capsys.readouterr().err


@pytest.mark.parametrize("damage", ["app.dump", "manifest.json"])
def test_a_damaged_or_missing_manifest_touches_nothing(dirs, tmp_path, damage):  # noqa: F811
    folder = make_backup(tmp_path / "kept")
    if damage == "app.dump":
        (folder / damage).write_bytes(b"PGDMP-cut")
    else:
        (folder / damage).unlink()
    server, before = Restoring(dirs[1]), jwt(dirs[0])
    assert act(dirs, server, "--folder", str(folder)) != 0
    assert not server.ran("stop edge") and jwt(dirs[0]) == before


def test_a_database_with_data_is_refused_and_the_site_stays_up(dirs):  # noqa: F811
    installed(dirs)
    server, before = Restoring(dirs[1]), jwt(dirs[0])
    server.tables, server.down = "31", set()
    assert act(dirs, server, "latest") != 0
    assert not server.ran("stop edge") and jwt(dirs[0]) == before and not server.loads


DIGEST = hashlib.sha256(b"PGDMP-local-fake").hexdigest()
LOADED = f"restore:{DIGEST}:2026-12-22T00:00:00+00:00"


def test_the_age_of_the_backup_is_printed(dirs, capsys):  # noqa: F811
    assert act(dirs, Restoring(dirs[1]), "latest") == 0
    assert "made 2026-12-22T00:00:00+00:00" in capsys.readouterr().out


def test_a_load_that_failed_is_loaded_again(dirs, capsys):  # noqa: F811
    server = Restoring(dirs[1], failing="pg_restore")
    assert act(dirs, server, "latest") != 0
    assert "Run again" in capsys.readouterr().err
    again = Restoring(dirs[1])
    assert act(dirs, again, "latest") == 0
    assert len(again.loads) == 1


def test_a_load_that_committed_is_not_loaded_twice(dirs):  # noqa: F811
    assert act(dirs, Restoring(dirs[1], failing="--no-deps topic-init"), "latest") != 0
    again = Restoring(dirs[1])
    again.tables, again.comment = "31", LOADED
    assert act(dirs, again, "latest") == 0
    assert not again.loads


def test_another_backup_is_not_loaded_over_an_unfinished_restore(dirs, capsys):  # noqa: F811
    server = Restoring(dirs[1])
    server.tables, server.comment = "31", "restore:" + "0" * 64 + ":2026-12-20T02:30:00+00:00"
    server.down = set()
    assert act(dirs, server, "latest") != 0
    assert "2026-12-20" in capsys.readouterr().err and not server.ran("stop edge")


def test_the_comment_of_an_old_restore_does_not_skip_a_new_one(dirs):  # noqa: F811
    """Deployed since: the database holds live data, whatever it says."""
    installed(dirs)
    server = Restoring(dirs[1])
    server.tables, server.comment, server.down = "31", LOADED, set()
    assert act(dirs, server, "latest") != 0
    assert not server.ran("stop edge") and not server.loads


def test_the_load_marks_the_database_in_its_own_transaction(dirs):  # noqa: F811
    server = Restoring(dirs[1])
    assert act(dirs, server, "latest") == 0
    assert server.loads[0][-1] == LOADED


def test_a_stopped_database_is_checked_before_anything_changes(dirs):  # noqa: F811
    installed(dirs)
    server, before = Restoring(dirs[1]), jwt(dirs[0])
    server.tables, server.down = "31", {"db"}
    assert act(dirs, server, "latest") != 0
    assert not server.ran("stop edge") and jwt(dirs[0]) == before
    started = next(c for c in server.commands if c[-2:] == ["--no-deps", "db"])
    assert str(dirs[1] / "releases" / OLD / "compose.prod.yaml") in started


def test_a_signal_is_handled_as_in_a_deploy(dirs, capsys):  # noqa: F811
    server = Restoring(dirs[1])
    server.signals = [("--no-deps redis kafka", signal.SIGTERM)]
    assert act(dirs, server, "latest") != 0
    assert "stopped by SIGTERM" in capsys.readouterr().err
    assert not server.ran("--no-deps topic-init")


def test_the_recorded_release_is_kept_aside(dirs):  # noqa: F811
    installed(dirs)
    server = Restoring(dirs[1])
    assert act(dirs, server, "latest") == 0
    assert (dirs[1] / "release.before-restore.env").exists()


@pytest.mark.parametrize("failing", ["restic restore", "pg_restore", "--no-deps topic-init"])
def test_a_failed_restore_leaves_no_fetched_accounts(dirs, failing):  # noqa: F811
    assert act(dirs, Restoring(dirs[1], failing=failing), "latest") != 0
    assert list((dirs[1] / "restore").iterdir()) == []


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGHUP], ids=lambda s: s.name)
@pytest.mark.parametrize("step", ["restic restore", "--no-deps redis kafka"])
def test_a_stopped_restore_leaves_no_fetched_accounts(dirs, monkeypatch, step, stop):  # noqa: F811
    monkeypatch.setattr(os, "dup2", lambda *arguments: None)
    server = Restoring(dirs[1])
    server.signals = [(step, stop)]
    assert act(dirs, server, "latest") != 0
    assert list((dirs[1] / "restore").iterdir()) == []


def test_a_folder_the_operator_gave_is_kept_when_the_restore_fails(dirs):  # noqa: F811
    folder = dirs[1] / "restore" / "mine"
    make_backup(folder)
    server = Restoring(dirs[1], failing="pg_restore")
    assert act(dirs, server, "--folder", str(folder)) != 0
    assert folder.exists()


def test_a_restore_takes_the_test_lock_before_the_deploy_lock(dirs, monkeypatch):  # noqa: F811
    """The prune would forget the snapshot being restored. Every path takes the locks in
    the order restore-test.lock, backup.lock, deploy.lock, so that none can deadlock."""
    taken = []
    waiting, deploying = restore["backup"]["_waiting_lock"], restore["deploy"]["_one_at_a_time"]

    def looking(path, *arguments):
        taken.append(path.name)
        return waiting(path, *arguments)

    def one(state):
        taken.append("deploy.lock")
        return deploying(state)

    monkeypatch.setitem(restore["backup"], "_waiting_lock", looking)
    monkeypatch.setitem(restore["deploy"], "_one_at_a_time", one)
    assert act(dirs, Restoring(dirs[1]), "latest") == 0
    assert taken == ["restore-test.lock", "deploy.lock"]


def test_a_restore_does_nothing_while_the_repository_is_in_use(dirs, monkeypatch, capsys):  # noqa: F811
    import fcntl

    monkeypatch.setitem(restore["backup"], "LONG_WAIT_SECONDS", 0)
    server = Restoring(dirs[1])
    with open(dirs[1] / "restore-test.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert act(dirs, server, "latest") != 0
    assert "restore-test.lock is still held" in capsys.readouterr().err
    assert not server.ran("restic") and not server.ran("stop edge")


WAIT = "exec -T db flock /tmp/load.lock true"


def test_a_load_has_no_time_limit(dirs):  # noqa: F811
    """Only the client would end: psql could still commit after the script said FAIL."""
    server = Restoring(dirs[1])
    assert act(dirs, server, "latest") == 0
    waiting = [c for c in server.commands if " ".join(c).endswith(WAIT)]
    for command in [server.loads[0], waiting[0]]:
        assert restore["deploy"]["_limited"](command) == command


def test_a_load_holds_a_lock_in_the_container_from_its_first_step():
    load = restore["backup"]["LOAD"]
    assert load.index("exec 9>/tmp/load.lock") < load.index("flock 9") < load.index("rm -rf")


def test_a_failed_load_is_reported_only_once_it_has_ended(dirs, capsys):  # noqa: F811
    server = Restoring(dirs[1], failing="--single-transaction")
    assert act(dirs, server, "latest") != 0
    lines = server.lines()
    load = max(i for i, line in enumerate(lines) if "--single-transaction" in line)
    assert any(line.endswith(WAIT) for line in lines[load + 1 :])
    assert "may still be running" not in capsys.readouterr().err


def test_a_load_that_cannot_be_waited_for_is_said_to_run(dirs, capsys):  # noqa: F811
    class Lost(Restoring):
        def run(self, command, output=None, stdin=None):
            code, text = super().run(command, output, stdin)
            line = " ".join(command)
            # The connection goes with the load: the second wait cannot be made.
            gone = any("--single-transaction" in one for one in self.lines())
            return (1, "") if gone and ("flock" in line) else (code, text)

    server = Lost(dirs[1], failing="--single-transaction")
    assert act(dirs, server, "latest") != 0
    assert "may still be running" in capsys.readouterr().err


def test_a_restore_waits_for_an_earlier_load_before_it_looks(dirs):  # noqa: F811
    server = Restoring(dirs[1])
    assert act(dirs, server, "latest") == 0
    assert server.index("flock /tmp/load.lock") < server.index("information_schema")


def test_a_dump_of_the_right_size_and_other_content_is_refused(dirs, tmp_path):  # noqa: F811
    folder = make_backup(tmp_path / "kept")
    dump = folder / "app.dump"
    dump.write_bytes(dump.read_bytes()[:-1] + b"?")
    server = Restoring(dirs[1])
    assert act(dirs, server, "--folder", str(folder)) != 0
    assert not server.ran("stop edge") and not server.loads


def test_latest_is_the_newest_complete_snapshot(dirs):  # noqa: F811
    server = Restoring(dirs[1])
    assert act(dirs, server, "latest") == 0
    assert (
        "--tag nightly,complete --host fastapi-prod"
        in server.lines()[server.index("restic restore")]
    )
