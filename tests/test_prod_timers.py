"""The systemd timers, and the saved files they run from."""

import shutil
import subprocess
import sys
from configparser import ConfigParser
from pathlib import Path
from runpy import run_path

import pytest
from test_prod_deploy import FLOOR, NEW, OLD, Server, act, dirs, installed  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
UNITS = ROOT / "docker" / "systemd"
CURRENT = "/var/lib/fastapi/current/"
deploy = run_path(str(ROOT / "scripts" / "prod_deploy.py"))

# Unit name -> script, arguments, when (UTC).
TIMERS = {
    "fastapi-backup": ("prod_backup.py", "run", "*-*-* 02:30:00 UTC"),
    "fastapi-prune": ("prod_backup.py", "prune", "Sun *-*-* 04:30:00 UTC"),
    "fastapi-restore-test": ("prod_restore_test.py", "", "Sun *-*-* 03:30:00 UTC"),
    "fastapi-status": ("prod_status.py", "", "*:0/5"),
    "fastapi-certs": ("prod_certs.py", "renew", "*-*-* 05,17:00:00 UTC"),
}


def unit(name: str) -> ConfigParser:
    parser = ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string((UNITS / name).read_text())
    return parser


def test_there_is_a_service_and_a_timer_for_each_job():
    expected = {f"{name}.{kind}" for name in TIMERS for kind in ("service", "timer")}
    assert {path.name for path in UNITS.iterdir()} == expected


@pytest.mark.parametrize("name", sorted(TIMERS))
def test_timer_and_service(name):
    script, argument, when = TIMERS[name]
    timer, service = unit(f"{name}.timer"), unit(f"{name}.service")
    assert timer["Timer"]["OnCalendar"] == when and timer["Timer"]["Persistent"] == "true"
    assert timer["Install"]["WantedBy"] == "timers.target"
    assert service["Service"]["Type"] == "oneshot" and service["Service"]["TimeoutStartSec"]
    command = f"/usr/bin/python3 {CURRENT}scripts/{script} {argument}".strip()
    assert service["Service"]["ExecStart"] == command


@pytest.fixture
def saved(tmp_path):
    """What a deploy keeps of a release, and nothing else of the repository."""
    for name in deploy["RELEASE_FILES"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    return tmp_path


@pytest.mark.parametrize("script", sorted({script for script, _, _ in TIMERS.values()}))
def test_every_timer_script_runs_from_the_saved_files(saved, script):
    command = [sys.executable, "-I", str(saved / "scripts" / script), "--help"]
    done = subprocess.run(command, capture_output=True, text=True, cwd=saved)
    assert done.returncode == 0, done.stderr


def test_the_files_the_scripts_read_while_running_are_saved(saved):
    for name in (
        "compose.restore-test.yaml",
        "scripts/prod_restore.sql",
        "scripts/prod_smoke.py",
        "docker/edge/install-cert.sh",
    ):
        assert (saved / name).is_file(), name


def test_a_release_without_the_timer_scripts_keeps_the_newer_ones(dirs):  # noqa: F811
    """Rolling back to a release older than the timers must not break them."""
    state = dirs[1]
    installed(dirs)

    class Older(Server):
        def run(self, command, output=None):
            code, text = super().run(command, output)
            if command[:2] == ["git", "cat-file"] and command[3].startswith(FLOOR):
                if command[3].endswith(("prod_status.py", "prod_backup.py")):
                    return 128, ""
            return code, text

    assert act(dirs, Older(head=FLOOR), "rollback", FLOOR) == 0
    assert (state / "current").resolve().name == OLD


def test_current_points_at_the_release_that_runs(dirs):  # noqa: F811
    state = dirs[1]
    installed(dirs)
    assert (state / "current").resolve() == (state / "releases" / OLD).resolve()
    assert act(dirs, Server(head=NEW, failing="prod_smoke.py --domain"), "deploy", NEW) != 0
    assert (state / "current").resolve().name == OLD
    assert act(dirs, Server(head=NEW), "deploy", NEW) == 0
    assert (state / "current").resolve().name == NEW
