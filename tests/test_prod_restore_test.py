"""The weekly restore test, with Docker and restic faked."""

import json
import os
import signal
from pathlib import Path
from runpy import run_path

import pytest
import yaml
from test_prod_backup import Server, dirs  # noqa: F401
from test_prod_restore import make_backup

ROOT = Path(__file__).resolve().parents[1]
weekly = run_path(str(ROOT / "scripts" / "prod_restore_test.py"))
GOOD = "0|2|3|0015_ai_usage"


class Weekly(Server):
    def __init__(self, state: Path, answer: str = GOOD, **options) -> None:
        super().__init__(**options)
        self.state, self.answer = state, answer

    def __call__(self, command, output=None, stdin=None):
        code, text = self.fake(command, stdin)
        line = " ".join(command)
        if code:
            return code, text
        if "restic restore" in line:
            make_backup(self.state / "restore-test" / "backups" / "nightly" / "n1")
        if "snapshots" in command:
            return 0, "[]\n"
        if "information_schema" not in line and "SELECT version_num" in line:
            return 0, self.answer + "\n"
        return 0, text

    def fake(self, command, stdin):
        self.commands.append(command)
        line = " ".join(command)
        if self.failing and self.failing in line:
            return 1, ""
        if stdin and "psql" not in line:
            return 0, "users 2\nitems 3\nalembic_version 1\nhead 0015_ai_usage\n"
        return 0, ""


def act(dirs, server) -> int:  # noqa: F811
    return weekly["main"](["--config-dir", str(dirs[0])], server)


def test_a_good_backup_is_stamped_and_removed(dirs):  # noqa: F811
    server = Weekly(dirs[1])
    assert act(dirs, server) == 0
    assert (dirs[1] / "restore-test.ok").exists()
    assert not (dirs[1] / "restore-test").exists()
    assert server.index("up --wait --wait-timeout 600 --detach db") < server.index("pg_restore")
    assert "down --volumes" in server.lines()[-1]


@pytest.mark.parametrize("answer", ["1|2|3|0015_ai_usage", "0|1|3|0015_ai_usage"])
def test_a_wrong_database_is_not_stamped(dirs, answer):  # noqa: F811
    server = Weekly(dirs[1], answer)
    assert act(dirs, server) != 0
    assert not (dirs[1] / "restore-test.ok").exists()
    assert "down --volumes" in server.lines()[-1]


@pytest.mark.parametrize("failing", ["up --wait", "pg_restore", "restic restore"])
def test_nothing_is_left_after_a_failure(dirs, failing):  # noqa: F811
    server = Weekly(dirs[1], failing=failing)
    assert act(dirs, server) != 0
    assert not (dirs[1] / "restore-test.ok").exists()
    if failing != "restic restore":
        assert "down --volumes" in server.lines()[-1]


@pytest.mark.parametrize("failing", ["restic restore", "down --volumes"])
def test_the_fetched_accounts_are_removed_after_any_failure(dirs, failing):  # noqa: F811
    class Partly(Weekly):
        """restic writes what it has before it fails; `down` works the first time."""

        downs = 0

        def __call__(self, command, output=None, stdin=None):
            line = " ".join(command)
            if "restic restore" in line:
                make_backup(self.state / "restore-test" / "half")
                if failing == "restic restore":
                    return 1, ""
                return 0, ""
            if "down --volumes" in line:
                self.downs += 1
                if failing == "down --volumes" and self.downs > 1:
                    return 1, ""
            return super().__call__(command, output, stdin)

    assert act(dirs, Partly(dirs[1])) != 0
    assert not (dirs[1] / "restore-test").exists()
    assert not (dirs[1] / "restore-test.ok").exists()


def test_the_restore_test_needs_room_for_the_database_twice(dirs, monkeypatch):  # noqa: F811
    disk = type("Disk", (), {"free": 3 * 1024**3})
    monkeypatch.setattr("shutil.disk_usage", lambda path: disk)

    class Big(Weekly):
        def __call__(self, command, output=None, stdin=None):
            code, text = super().__call__(command, output, stdin)
            if "restic restore" in " ".join(command):
                (found,) = (self.state / "restore-test").rglob("manifest.json")
                manifest = json.loads(found.read_text()) | {"database_bytes": 1024**3}
                found.write_text(json.dumps(manifest))
            return code, text

    server = Big(dirs[1])
    assert act(dirs, server) != 0
    assert not server.ran("up --wait") and not (dirs[1] / "restore-test").exists()


def test_a_stop_from_systemd_still_cleans_up(dirs):  # noqa: F811
    class Stopped(Weekly):
        def __call__(self, command, output=None, stdin=None):
            if "up" in command:
                os.kill(os.getpid(), signal.SIGTERM)
            return super().__call__(command, output, stdin)

    def unhandled(number, frame):
        raise AssertionError("SIGTERM was not handled")

    before = signal.signal(signal.SIGTERM, unhandled)
    try:
        server = Stopped(dirs[1])
        with pytest.raises(SystemExit):
            act(dirs, server)
        assert "down --volumes" in server.lines()[-1]
        assert not (dirs[1] / "restore-test").exists()
        assert signal.getsignal(signal.SIGTERM) == unhandled
    finally:
        signal.signal(signal.SIGTERM, before)


def test_every_command_names_the_test_project(dirs):  # noqa: F811  # noqa: F811
    server = Weekly(dirs[1])
    act(dirs, server)
    for command in server.commands:
        assert command[:4] == ["docker", "compose", "--project-name", "fastapi-restore-test"]
        assert str(ROOT / "compose.restore-test.yaml") in command


def test_the_live_project_is_never_removed():
    for project in ("fastapi-prod", "fastapi-prod-2", "other"):
        stack = type("S", (), {"project": project, "current": None})()
        with pytest.raises(weekly["DeployError"], match="refusing"):
            weekly["_remove"](stack)


def test_the_test_stack_shares_nothing_with_the_live_one():
    live = yaml.safe_load((ROOT / "compose.prod.yaml").read_text())
    test = yaml.safe_load((ROOT / "compose.restore-test.yaml").read_text())
    assert test["name"] == weekly["PROJECT"] != live["name"]
    assert "volumes" not in test and "networks" not in test
    assert test["services"]["db"]["network_mode"] == "none"
    assert test["services"]["db"]["volumes"] == ["/var/lib/postgresql"]
    for name, body in test["services"].items():
        assert "ports" not in body and "container_name" not in body, name
    assert test["services"]["restic"]["image"] == live["services"]["restic"]["image"]


def test_the_prune_waits_for_the_restore_test_and_the_backup_does_not(dirs, monkeypatch):  # noqa: F811
    """After downtime the timers catch up together. A long test must not fail the backup."""
    locks = {}
    real = weekly["backup"]["_waiting_lock"]

    def looking(path, *arguments):
        locks.setdefault(name, []).append(path.name)
        return real(path, *arguments)

    # run_path hands out a copy of a script's globals: both are patched.
    monkeypatch.setitem(weekly["backup"], "_waiting_lock", looking)
    monkeypatch.setitem(weekly["backup"]["main"].__globals__, "_waiting_lock", looking)
    (dirs[0] / "restic.env").write_text("RESTIC_REPOSITORY=r\nRESTIC_PASSWORD=local-fake\n")
    name = "test"
    act(dirs, Weekly(dirs[1]))
    for name in ("prune", "run"):
        weekly["backup"]["main"](["--config-dir", str(dirs[0]), name], Weekly(dirs[1]))
    assert locks["test"] == ["restore-test.lock"]
    assert locks["prune"] == ["restore-test.lock", "backup.lock"]
    assert locks["run"][0] == "backup.lock" and "restore-test.lock" not in locks["run"]


def test_a_hang_up_still_cleans_up(dirs, monkeypatch):  # noqa: F811
    """A dropped SSH session."""
    monkeypatch.setattr(os, "dup2", lambda *arguments: None)

    class Hung(Weekly):
        def __call__(self, command, output=None, stdin=None):
            if "up" in command:
                os.kill(os.getpid(), signal.SIGHUP)
            return super().__call__(command, output, stdin)

    def unhandled(number, frame):
        raise AssertionError("SIGHUP was not handled")

    before = signal.signal(signal.SIGHUP, unhandled)
    try:
        server = Hung(dirs[1])
        with pytest.raises(SystemExit):
            act(dirs, server)
        assert "down --volumes" in server.lines()[-1]
        assert not (dirs[1] / "restore-test").exists()
        assert signal.getsignal(signal.SIGHUP) == unhandled
    finally:
        signal.signal(signal.SIGHUP, before)


def test_a_second_signal_does_not_cut_the_clean_up(dirs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(os, "dup2", lambda *arguments: None)

    sent = []

    class Twice(Weekly):
        def __call__(self, command, output=None, stdin=None):
            if "up" in command:
                sent.append(signal.SIGTERM)
                os.kill(os.getpid(), signal.SIGTERM)
            # The clean-up at the end, not the one that starts a run.
            if "down" in command and sent:
                sent.append(signal.SIGHUP)
                os.kill(os.getpid(), signal.SIGHUP)
            return super().__call__(command, output, stdin)

    def unhandled(number, frame):
        raise AssertionError("not handled")

    before = {n: signal.signal(n, unhandled) for n in (signal.SIGTERM, signal.SIGHUP)}
    try:
        server = Twice(dirs[1])
        with pytest.raises(SystemExit):
            act(dirs, server)
        assert sent == [signal.SIGTERM, signal.SIGHUP]
        # The throwaway database still went.
        assert "down --volumes" in server.lines()[-1]
        assert not (dirs[1] / "restore-test").exists()
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def test_the_restore_test_waits_out_a_long_prune_within_its_unit(dirs, monkeypatch):  # noqa: F811
    waits = {}
    script = weekly["main"].__globals__
    real = script["backup"]["_waiting_lock"]

    def looking(path, seconds=script["backup"]["LOCK_WAIT_SECONDS"]):
        waits[path.name] = seconds
        return real(path, seconds)

    monkeypatch.setitem(script["backup"], "_waiting_lock", looking)
    assert act(dirs, Weekly(dirs[1])) == 0
    assert waits["restore-test.lock"] == script["backup"]["LONG_WAIT_SECONDS"]
    unit = (ROOT / "docker" / "systemd" / "fastapi-restore-test.service").read_text()
    hours = int(unit.split("TimeoutStartSec=")[1].split("h")[0])
    assert waits["restore-test.lock"] + script["HELD_SECONDS"] <= script["BUDGET_SECONDS"]
    assert script["BUDGET_SECONDS"] <= (hours - 1) * 3600


def test_the_test_itself_ends_within_the_time_it_holds_the_lock(dirs, monkeypatch):  # noqa: F811
    """The prune waits that long for it, not for the whole run."""
    script = weekly["main"].__globals__
    deploy = script["deploy"]
    monkeypatch.setitem(deploy["TIME_LIMITS"], "restic", 10**8)
    limits = []

    class Looking(Weekly):
        def __call__(self, command, output=None, stdin=None):
            if "restic" in command:
                limits.append(int(deploy["_limited"](command)[4]))
            return super().__call__(command, output, stdin)

    assert act(dirs, Looking(dirs[1])) == 0
    assert limits and max(limits) <= script["HELD_SECONDS"]
