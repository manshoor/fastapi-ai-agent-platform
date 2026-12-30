"""The status check: database counts, host checks, alerts."""

import json
import logging
import os
import smtplib
from pathlib import Path
from runpy import run_path
from uuid import uuid4

import pytest
from test_email import mail_settings
from test_prod_backup import COMMIT, dirs  # noqa: F401
from test_prod_restore_sql import run, seed

from app.mail import smtp, worker
from app.status import read_status

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
status = run_path(str(SCRIPTS / "prod_status.py"))


async def read(app) -> dict:
    async with app.state.session_factory() as session:
        return await read_status(session)


async def test_an_idle_database_has_no_alert(app):
    assert (await read(app))["alerts"] == {}


async def test_old_work_and_failures_alert(app):
    await seed(app)
    await run(
        app,
        "UPDATE ai_jobs SET created_at = now() - interval '6 minutes'",
        "UPDATE ai_outbox SET available_at = now() - interval '6 minutes'",
        "UPDATE email_outbox SET created_at = now() - interval '16 minutes'",
    )
    found = await read(app)
    assert set(found["alerts"]) == {
        "rewrite-waiting",
        "events-unpublished",
        "mail-waiting",
        "rewrite-unknown",
    }
    assert "SMTP password" in found["alerts"]["mail-waiting"]
    assert found["report"]["rewrites_24h"] == 1
    assert "a@example.com" not in json.dumps(found)


async def test_the_parser_knows_the_line_the_mailer_logs(app, caplog, monkeypatch):
    """A change of the mailer's wording must fail here."""

    def refuse(settings, message):
        raise smtp.RecipientRefused("rcpt", 550)

    monkeypatch.setattr(smtp, "send", refuse)
    user = uuid4()
    await run(
        app,
        "INSERT INTO users (id, email, password_hash) VALUES (:user, 'a@example.com', 'x')",
        "INSERT INTO email_outbox (id, user_id, kind) VALUES (gen_random_uuid(), :user, 'reset')",
        user=user,
    )
    with caplog.at_level(logging.INFO, "app.mail.worker"):
        await worker.deliver_once(app.state.session_factory, mail_settings())
    lines = [record.getMessage() for record in caplog.records]
    assert any(status["REFUSED"] in line for line in lines), lines


NOW = 2_000_000_000.0


class Server:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.alerts: dict = {}
        self.states = {name: "running healthy" for name in status["LONG_RUNNING"]}
        self.log = ""
        self.down: set[str] = set()
        self.oneoffs: list[str] = []

    def __call__(self, command, output=None):
        self.commands.append(command)
        if command[0] == "openssl":
            return (1 if "certificate" in self.down else 0), ""
        for how in ("exec", "run"):
            if how in command and command[-1] == "status":
                if how in self.down:
                    return 1, "Command failed: OSError\n"
                return 0, json.dumps({"alerts": self.alerts}) + "\n"
        if "ps" in command:
            lines = [f"p-{n}-1 {n} {s}\n" for n, s in self.states.items()]
            return 0, "".join(lines + self.oneoffs)
        if "logs" in command:
            return 0, self.log
        return 0, ""


@pytest.fixture
def host(dirs, monkeypatch):  # noqa: F811
    config, state = dirs
    (config / "mail.env").write_text("SMTP_HOST=h\nSMTP_FROM=a@example.test\n")
    (config / "status.env").write_text("ALERT_TO=op@example.test\nPING_URL=https://ping/x\n")
    for stamp in ("backup.ok", "restore-test.ok", "prune.ok"):
        (state / stamp).write_text("x\n")
        os.utime(state / stamp, (NOW, NOW))
    monkeypatch.setattr("time.time", lambda: NOW)
    disk = type("Disk", (), {"free": 50 * 1024**3})
    monkeypatch.setattr("shutil.disk_usage", lambda path: disk)
    return config, state


class Sent(list):
    def __init__(self) -> None:
        super().__init__()
        self.pings = 0
        self.fails = False

    def mail(self, settings, recipient, subject, body):
        if self.fails:
            raise smtplib.SMTPAuthenticationError(535, b"local-fake-secret")
        self.append((recipient, subject, body))

    def ping(self, url):
        self.pings += 1


def act(host, server, sent, *arguments: str, site: dict | None = None) -> int:
    config, _ = host
    argv = ["--config-dir", str(config), *arguments]
    return status["main"](argv, server, lambda domain: site or {}, sent.mail, sent.ping)


def test_a_healthy_server_only_pings(host):
    sent = Sent()
    assert act(host, Server(), sent) == 0
    assert sent == [] and sent.pings == 1


def test_one_mail_when_it_starts_one_a_day_and_one_when_it_clears(host, monkeypatch):
    server, sent = Server(), Sent()
    server.states["worker"] = "restarting"
    assert act(host, server, sent) == 1
    assert act(host, server, sent) == 1
    assert len(sent) == 1 and "container-worker" in sent[0][2] and sent.pings == 0

    monkeypatch.setattr("time.time", lambda: NOW + 86400)
    for stamp in ("backup.ok", "restore-test.ok", "prune.ok"):
        os.utime(host[1] / stamp, (NOW + 86400, NOW + 86400))
    act(host, server, sent)
    server.states["worker"] = "running healthy"
    assert act(host, server, sent) == 0
    assert len(sent) == 3 and "all clear" in sent[2][1]


def test_a_mail_that_fails_is_tried_again_and_shows_no_secret(host, capsys):
    server, sent = Server(), Sent()
    server.down.add("certificate")
    sent.fails = True
    assert act(host, server, sent) == 1
    assert "local-fake-secret" not in "".join(capsys.readouterr())
    sent.fails = False
    act(host, server, sent)
    assert len(sent) == 1 and sent.pings == 0


@pytest.mark.parametrize(
    "break_it, key",
    [
        (lambda s: s.down.add("certificate"), "certificate"),
        (lambda s: s.down.update({"exec", "run"}), "app"),
        (lambda s: s.states.pop("db"), "container-db"),
        (lambda s: s.states.update(edge="running unhealthy"), "container-edge"),
        (lambda s: setattr(s, "log", "WARNING:app.mail.worker:Mail refused kind=reset"), "mail-"),
        (lambda s: s.alerts.update({"mail-waiting": "x"}), "mail-waiting"),
    ],
)
def test_each_problem_is_reported(host, capsys, break_it, key):
    server = Server()
    break_it(server)
    assert act(host, server, Sent(), "--print") == 1
    assert key in capsys.readouterr().out


def test_a_stopped_api_is_checked_with_a_one_off(host):
    server = Server()
    server.down.add("exec")
    assert act(host, server, Sent()) == 0


def test_stale_stamps_and_a_full_disk_are_reported(host, capsys, monkeypatch):
    os.utime(host[1] / "backup.ok", (NOW - 27 * 3600, NOW - 27 * 3600))
    (host[1] / "restore-test.ok").unlink()
    disk = type("Disk", (), {"free": 1024**3})
    monkeypatch.setattr("shutil.disk_usage", lambda path: disk)
    act(host, Server(), Sent(), "--print", site={"site": "the site answers 502"})
    out = capsys.readouterr().out
    for key in ("backup:", "restore-test:", "disk:", "site:"):
        assert key in out


def test_a_one_off_container_raises_no_alert(host):
    server, sent = Server(), Sent()
    server.oneoffs = ["p-api-run-0a1b api exited\n", "p-mailer-run-2c3d mailer exited\n"]
    assert act(host, server, sent) == 0 and not sent


def test_a_prune_that_has_not_passed_for_8_days_is_reported(host, capsys):
    old = NOW - 8 * 86400 - 60
    os.utime(host[1] / "prune.ok", (old, old))
    sent = Sent()
    assert act(host, Server(), sent) != 0 and "prune:" in sent[-1][2] and not sent.pings


def test_a_held_lock_skips_docker_and_clears_nothing(host, capsys):
    import fcntl

    server, sent = Server(), Sent()
    server.states["worker"] = "exited"
    act(host, server, sent)
    with open(host[1] / "deploy.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        busy = Server()
        act(host, busy, sent)
    assert not any(c[0] == "docker" for c in busy.commands)
    assert len(sent) == 1
    assert "skipped" in capsys.readouterr().out


def test_a_lock_held_for_over_an_hour_alerts_and_does_not_ping(host, monkeypatch):
    """A step that hangs with the edge stopped is otherwise silent."""
    import fcntl

    sent = Sent()
    with open(host[1] / "deploy.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert act(host, Server(), sent) == 0 and sent.pings == 1
        monkeypatch.setattr("time.time", lambda: NOW + 3601)
        assert act(host, Server(), sent) != 0
    assert sent.pings == 1 and "lock:" in sent[-1][2]
    # A backup or certificate run holds it too.
    assert "deploy or restore" not in sent[-1][2]
    # Free again: it clears, and a new hold starts from nothing.
    assert act(host, Server(), sent) == 0 and "cleared: lock" in sent[-1][2]
    with open(host[1] / "deploy.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert act(host, Server(), sent) == 0


def test_nothing_deployed_is_a_problem_not_a_crash(host, capsys):
    (host[1] / "release.env").unlink()
    assert act(host, Server(), Sent(), "--print") == 1
    assert "nothing is deployed" in capsys.readouterr().out
    assert COMMIT


class Listing(Server):
    """`compose ps --all` itself fails when a one-off goes while it lists."""

    def __init__(self, fails: int, message: str) -> None:
        super().__init__()
        self.fails, self.message, self.asked = fails, message, 0

    def __call__(self, command, output=None):
        if "ps" in command and "--all" in command:
            self.asked += 1
            if self.asked <= self.fails:
                return 1, self.message
        return super().__call__(command, output)


GONE = "Error response from daemon: No such container: 0a1b2c\n"


def test_a_one_off_that_vanishes_is_no_alert(host):
    server, sent = Listing(2, GONE), Sent()
    assert act(host, server, sent) == 0
    assert server.asked == 3 and sent == []


@pytest.mark.parametrize(
    "fails, message, asked",
    [(1, "Cannot connect to the Docker daemon\n", 1), (10**6, GONE, 5)],
    ids=["another error", "for ever"],
)
def test_a_listing_that_keeps_failing_is_an_alert(host, fails, message, asked):
    server, sent = Listing(fails, message), Sent()
    assert act(host, server, sent) == 1
    assert server.asked == asked and "container-list" in sent[0][2]


def test_only_a_failed_listing_gives_its_error_text(tmp_path, monkeypatch):
    program = tmp_path / "docker"
    program.write_text("#!/bin/sh\necho No such container: x >&2; exit 1\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    listing = status["_run"](["docker", "compose", "ps", "--all"])
    assert listing == (1, "No such container: x\n")
    assert status["_run"](["docker", "compose", "logs", "mailer"]) == (1, "")
