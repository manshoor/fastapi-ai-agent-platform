"""Deploy, rollback and production smoke. Docker, git and gh are faked."""

import ast
import fcntl
import json
import os
import shutil
import signal
import ssl
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

deploy = run_path(str(SCRIPTS / "prod_deploy.py"))
smoke = run_path(str(SCRIPTS / "prod_smoke.py"))
init = run_path(str(SCRIPTS / "init_prod_env.py"))
certs = run_path(str(SCRIPTS / "prod_certs.py"))

# A straight history: FLOOR, then OLD, then NEW. BELOW is before the floor.
BELOW, FLOOR, OLD, NEW = ("0" * 40, "1" * 40, "2" * 40, "3" * 40)
HISTORY = [BELOW, FLOOR, OLD, NEW]
MAIL = "SMTP_HOST=smtp.example.test\nSMTP_FROM=app@example.test\n"
APP_SERVICES = {"api", "worker", "dispatcher", "mailer"}


@pytest.mark.parametrize("name", ["prod_deploy.py", "prod_smoke.py"])
def test_server_scripts_parse_on_the_server_python(name):
    ast.parse((SCRIPTS / name).read_text(), feature_version=(3, 12))


def digest(image: str, commit: str) -> str:
    kind = "b" if image.endswith("-postgres") else "a"
    return "sha256:" + (kind + commit[0]) * 32


class Server:
    """Records every command and answers like a healthy server, except where told."""

    def __init__(self, head: str = NEW, failing: str | None = None) -> None:
        self.head = head
        self.floor = FLOOR
        self.failing = [failing] if isinstance(failing, str) else list(failing or [])
        self.dirty = ""
        self.compose_version = "2.40.0"
        self.gh_version = "gh version 2.68.0 (2025-03-05)"
        self.issuer = "issuer=C=US, O=Let's Encrypt, CN=E7"
        # A container of this service runs another image than the release names.
        self.wrong_service = ""
        self.wrong_image = "example.invalid/other@sha256:" + "f" * 64
        # The image of the database container, when it is not the recorded one.
        self.database_image = ""
        self.restarting: set[str] = set()
        self.crashing: set[str] = set()
        self.restarts = 0
        self.oneoffs: set[str] = set()
        # (a part of a command, the signal that arrives while it runs)
        self.signals: list[tuple[str, signal.Signals]] = []
        # Services that are not running, and those the new file would recreate.
        self.down: set[str] = set()
        self.changed: set[str] = set()
        self.commands: list[list[str]] = []
        # The release file each compose command read, as it was at that moment.
        self.environments: list[str] = []

    def fetch(self, url: str) -> bytes:
        return json.dumps({"attestations": [{"bundle": {"url": url}}]}).encode()

    def run(self, command: list[str], output: Path | None = None) -> tuple[int, str]:
        self.commands.append(command)
        read = self._release_read(command)
        self.environments.append(read or (self.environments[-1] if self.environments else ""))
        line = " ".join(command)
        if self.signals and self.signals[0][0] in line:
            os.kill(os.getpid(), self.signals.pop(0)[1])
        if self.failing and self.failing[0] in line:
            # Each failure happens once: switching back still works unless listed again.
            self.failing.pop(0)
            return 1, ""
        if output:
            output.write_bytes(b"dump")
        return 0, self._answer(command)

    def _release_read(self, command: list[str]) -> str:
        files = [Path(command[i + 1]) for i, arg in enumerate(command) if arg == "--env-file"]
        return "".join(file.read_text() for file in files if file.name.startswith("release"))

    def _answer(self, command: list[str]) -> str:
        line = " ".join(command)
        if command[:2] == ["git", "rev-parse"]:
            return self.head + "\n"
        if command[:2] == ["git", "status"]:
            return self.dirty
        if command[:2] == ["git", "show"]:
            if command[2] == "origin/main:scripts/prod_deploy.py":
                return f'X = 1\nFIRST_RELEASE = "{self.floor}"\n'
            return f"# {command[2]}\n"
        if "imagetools" in command:
            image, commit = command[4].rsplit(":sha-", 1)
            return digest(image, commit) + "\n"
        if command[:2] == ["gh", "--version"]:
            return self.gh_version + "\n"
        if line.startswith("docker version"):
            return "29.1.0\n"
        if command[:2] == ["openssl", "x509"]:
            return self.issuer + "\n"
        if line.startswith("docker compose version"):
            return self.compose_version + "\n"
        if command[:2] == ["docker", "compose"] and "ps" in command:
            if "running" in command:
                return "" if command[-1] in self.down else f"id-{command[-1]}\n"
            # `ps --all` lists the containers of `compose run` too.
            service = command[-1]
            found = f"id-{service} fastapi-prod-{service}-1\n"
            if service in self.oneoffs:
                found += f"run-{service} fastapi-prod-{service}-run-0a1b2c\n"
            return found
        if "config" in command and "--hash" in command:
            return f"{command[-1]} hash-{command[-1]}\n"
        if line.startswith("docker inspect --format {{.Config.Image}} id-db"):
            return (self.database_image or self._pin("POSTGRES_IMAGE")) + "\n"
        if ".State.Status" in line:
            if command[-1].startswith("run-"):
                return "exited 0\n"
            service = command[-1].removeprefix("id-")
            if service in self.restarting:
                return "restarting 3\n"
            if service in self.crashing:
                # One more restart at each look.
                self.restarts += 1
                return f"running {self.restarts}\n"
            return "running 0\n"
        if "config-hash" in line:
            service = command[-1].removeprefix("id-")
            return "older\n" if service in self.changed else f"hash-{service}\n"
        if command[:2] == ["docker", "inspect"] and "{{.Config.Image}}" in line:
            service = command[-1].removeprefix("id-")
            name = "POSTGRES_IMAGE" if service == "db" else "APP_IMAGE"
            image = self.wrong_image if service == self.wrong_service else self._pin(name)
            return f"{image} sha256:{image[-8:]}\n"
        if command[:3] == ["docker", "image", "inspect"]:
            return f"sha256:{command[-1][-8:]}\n"
        return ""

    def _pin(self, name: str) -> str:
        values = [line for line in self.environments[-1].splitlines() if line.startswith(name)]
        return values[-1].partition("=")[2]

    def code(self, command: list[str]) -> int:
        older, newer = command[-2:]
        newer = NEW if newer == "origin/main" else newer
        return 0 if HISTORY.index(older) <= HISTORY.index(newer) else 1

    def __call__(self, command: list[str], output: Path | None = None) -> tuple[int, str]:
        if command[:3] == ["git", "merge-base", "--is-ancestor"]:
            return self.code(command), ""
        return self.run(command, output)

    def lines(self) -> list[str]:
        return [" ".join(command) for command in self.commands]

    def index(self, needle: str) -> int:
        found = [i for i, line in enumerate(self.lines()) if needle in line]
        assert found, f"no command with {needle!r}"
        return found[0]

    def ran(self, needle: str) -> bool:
        return any(needle in line for line in self.lines())


def free_space(monkeypatch, gib: int) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=gib * 1024**3))


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    # The result must not depend on the machine's disk.
    free_space(monkeypatch, 50)
    config, state = tmp_path / "config", tmp_path / "state"
    init["initialize"](config, state, "api.example.test")
    (config / "openai.env").write_text("OPENAI_API_KEY=local-fake\n")
    (config / "mail.env").write_text(MAIL)
    return config, state


def release(state: Path) -> dict[str, str]:
    lines = (state / "release.env").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if not line.startswith("#"))


def act(dirs, server: Server, *arguments: str, floor: str = FLOOR) -> int:
    config, _ = dirs
    server.floor = floor
    return deploy["main"](["--config-dir", str(config), *arguments], server, server.fetch)


def installed(dirs, commit: str = OLD) -> None:
    assert act(dirs, Server(head=commit), "deploy", commit) == 0


def test_no_release_floor_refuses_every_deploy(dirs, capsys):
    server = Server()
    assert act(dirs, server, "deploy", NEW, floor="") != 0
    assert not server.ran("up ")
    assert "first release" in capsys.readouterr().err


def test_the_shipped_script_has_a_floor_or_refuses():
    assert deploy["FIRST_RELEASE"] == "" or len(deploy["FIRST_RELEASE"]) == 40
    # The line that is read from main's copy.
    source = (SCRIPTS / "prod_deploy.py").read_text()
    assert deploy["FLOOR_LINE"].search(source)[1] == deploy["FIRST_RELEASE"]


@pytest.mark.parametrize("command", ["deploy", "rollback"])
def test_a_commit_before_the_floor_is_refused(dirs, command):
    installed(dirs)
    server = Server(head=BELOW)
    assert act(dirs, server, command, BELOW) != 0
    assert not server.ran("imagetools")


@pytest.mark.parametrize("commit", ["main", "333", "g" * 40, NEW + "0"])
def test_only_a_full_commit_is_accepted(dirs, commit):
    server = Server()
    assert act(dirs, server, "deploy", commit) != 0
    assert server.commands == []


def test_first_install(dirs):
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    app = "ghcr.io/manshoor/fastapi-ai-agent-platform"
    saved = release(dirs[1])
    assert saved["APP_IMAGE"] == f"{app}@{digest(app, NEW)}"
    assert saved["MIGRATE_IMAGE"] == saved["APP_IMAGE"]
    assert saved["POSTGRES_IMAGE"] == f"{app}-postgres@{digest(app + '-postgres', NEW)}"
    assert saved["APP_COMMIT"] == saved["MIGRATE_COMMIT"] == saved["POSTGRES_COMMIT"] == NEW


def test_the_order_of_a_deploy(dirs):
    installed(dirs)
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    order = [
        "attestation verify",
        " pull",
        "run --rm --no-deps release-check",
        "pg_dump",
        "run --rm --no-deps migrate",
        "--no-deps api worker dispatcher mailer",
        "-T api python",
        "--force-recreate --no-deps edge",
        "prod_smoke.py --domain",
    ]
    positions = [server.index(needle) for needle in order]
    assert positions == sorted(positions)


def test_signatures_are_bound_to_the_commit_and_the_main_workflow(dirs):
    server = Server()
    act(dirs, server, "deploy", NEW)
    verifications = [line for line in server.lines() if "attestation verify" in line]
    assert len(verifications) == 2  # app and postgres
    for line in verifications:
        assert f"--source-digest {NEW}" in line
        assert "--source-ref refs/heads/main" in line
        assert "--deny-self-hosted-runners" in line
        assert (
            "--signer-workflow manshoor/fastapi-ai-agent-platform/.github/workflows/ci.yml" in line
        )


@pytest.mark.parametrize("failing", ["attestation verify", " pull", "release-check", "pg_dump"])
def test_a_failure_before_the_migration_changes_nothing(dirs, failing):
    installed(dirs)
    before = release(dirs[1])
    server = Server(failing=failing)
    assert act(dirs, server, "deploy", NEW) != 0
    assert release(dirs[1]) == before
    assert not server.ran("no-deps migrate") and not server.ran("no-deps api")


def test_a_refused_image_recreates_nothing(dirs):
    """release-check runs before `up` or `stop`: the running API keeps serving."""
    installed(dirs)
    server = Server(failing="release-check")
    assert act(dirs, server, "deploy", NEW) != 0
    assert server.ran("run --rm --no-deps release-check")
    assert not server.ran(" up ") and not server.ran(" stop ")


def test_a_failed_migration_keeps_the_old_release(dirs):
    installed(dirs)
    before = release(dirs[1])
    server = Server(failing="no-deps migrate")
    assert act(dirs, server, "deploy", NEW) != 0
    assert release(dirs[1]) == before
    assert not server.ran("no-deps api")


@pytest.mark.parametrize("failing", ["no-deps api", "-T api python", "prod_smoke.py --domain"])
def test_a_failure_after_the_migration_switches_the_app_back(dirs, failing):
    installed(dirs)
    server = Server(failing=failing)
    assert act(dirs, server, "deploy", NEW) != 0
    saved = release(dirs[1])
    # The schema moved on; the app did not.
    assert saved["APP_COMMIT"] == OLD and saved["MIGRATE_COMMIT"] == NEW
    last_start = max(i for i, line in enumerate(server.lines()) if "no-deps api" in line)
    assert f"APP_COMMIT={OLD}" in server.environments[last_start]


@pytest.mark.parametrize("failing", ["-T api python", "prod_smoke.py --domain"])
def test_a_failed_first_install_is_taken_off_the_internet(dirs, failing):
    server = Server(failing=failing)
    assert act(dirs, server, "deploy", NEW) != 0
    stop = server.lines()[-1]
    assert " stop " in stop and {"edge", *APP_SERVICES} <= set(stop.split())
    assert not (dirs[1] / "release.env").exists()


@pytest.mark.parametrize("command, commit", [("deploy", NEW), ("rollback", FLOOR)])
def test_the_edge_is_down_until_the_new_app_passes_the_probe(dirs, command, commit):
    installed(dirs)
    server = Server(head=commit)
    assert act(dirs, server, command, commit) == 0
    order = ["stop edge", "no-deps api", "-T api python", "--no-deps edge"]
    positions = [server.index(needle) for needle in order]
    assert positions == sorted(positions)


def test_a_failed_probe_never_starts_the_edge(dirs):
    server = Server(failing="-T api python")
    act(dirs, server, "deploy", NEW)
    assert not server.ran("--no-deps edge")


@pytest.mark.parametrize(
    "failing",
    [["prod_smoke.py --domain", "prod_smoke.py --domain"], ["no-deps api", "-T api python"]],
)
def test_the_site_goes_offline_if_going_back_fails_too(dirs, failing, capsys):
    installed(dirs)
    server = Server(failing=failing)
    assert act(dirs, server, "deploy", NEW) != 0
    stop = server.lines()[-1].split()
    assert "stop" in stop and {"edge", *APP_SERVICES} <= set(stop)
    assert release(dirs[1])["APP_COMMIT"] == OLD
    assert "offline" in capsys.readouterr().err


def test_a_site_that_cannot_be_stopped_is_reported(dirs, capsys):
    server = Server(failing=["prod_smoke.py --domain", "stop edge api"])
    assert act(dirs, server, "deploy", NEW) != 0
    assert "could not stop" in capsys.readouterr().err


def test_postgres_stays_pinned_unless_asked(dirs):
    installed(dirs)
    act(dirs, Server(), "deploy", NEW)
    assert release(dirs[1])["POSTGRES_COMMIT"] == OLD
    act(dirs, Server(), "deploy", NEW, "--postgres")
    assert release(dirs[1])["POSTGRES_COMMIT"] == NEW


@pytest.mark.parametrize("failing", ["no-deps redis kafka", "topic-init", "no-deps migrate"])
def test_a_moved_database_is_recorded_even_if_a_later_step_fails(dirs, failing):
    installed(dirs)
    assert act(dirs, Server(failing=failing), "deploy", NEW, "--postgres") != 0
    saved = release(dirs[1])
    # The database already runs the new image: the next deploy must not move it back.
    assert saved["POSTGRES_COMMIT"] == NEW
    assert saved["APP_COMMIT"] == saved["MIGRATE_COMMIT"] == OLD


def test_low_disk_is_refused(dirs, monkeypatch):
    free_space(monkeypatch, 4)
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")


def test_the_placeholder_certificate_is_refused_before_anything_changes(dirs, capsys):
    server = Server(failing="-checkend")
    server.issuer = "issuer=CN=placeholder"
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")
    assert "prod_certs.py" in capsys.readouterr().err


def test_an_expiring_certificate_is_refused(dirs):
    server = Server(failing="-checkend")
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")


def test_deploying_an_older_commit_is_refused(dirs):
    installed(dirs, NEW)
    server = Server(head=OLD)
    assert act(dirs, server, "deploy", OLD) != 0
    assert not server.ran("imagetools")


def test_rollback_moves_only_the_app(dirs):
    installed(dirs, NEW)
    server = Server(head=OLD)
    assert act(dirs, server, "rollback", OLD) == 0
    saved = release(dirs[1])
    assert saved["APP_COMMIT"] == OLD
    assert saved["MIGRATE_COMMIT"] == saved["POSTGRES_COMMIT"] == NEW
    assert not server.ran("no-deps migrate") and not server.ran("pg_dump")
    # Never without --no-deps: an old image cannot run alembic on a newer schema.
    assert all("--no-deps" in line for line in server.lines() if " up " in line)


def test_rollback_to_an_app_without_the_protections_stops_nothing(dirs):
    installed(dirs, NEW)
    before = release(dirs[1])
    # An older app writes no usage rows and has no daily limit: release-check says so.
    server = Server(head=OLD, failing="release-check")
    assert act(dirs, server, "rollback", OLD) != 0
    checked = server.environments[server.index("run --rm --no-deps release-check")]
    assert f"APP_COMMIT={OLD}" in checked
    assert not server.ran(" stop ") and not server.ran(" up ")
    assert release(dirs[1]) == before


@pytest.mark.parametrize("head, dirty", [(NEW, ""), (OLD, " M compose.prod.yaml\n")])
def test_rollback_needs_a_clean_checkout_of_its_commit(dirs, head, dirty):
    installed(dirs, NEW)
    server = Server(head=head)
    server.dirty = dirty
    assert act(dirs, server, "rollback", OLD) != 0
    assert not server.ran("imagetools") and not server.ran(" stop ")


def stacks_used(server: Server, needle: str) -> list[str]:
    commands = [c for c in server.commands if needle in " ".join(c)]
    return [c[c.index("-f") + 1] for c in commands]


@pytest.mark.parametrize("action, target, running", [("rollback", OLD, NEW), ("deploy", NEW, OLD)])
def test_the_way_back_uses_the_files_of_the_release_it_restores(dirs, action, target, running):
    """Not the checkout's: an older Compose file would drop a newer protection."""
    installed(dirs, running)
    server = Server(head=target, failing="prod_smoke.py --domain")
    assert act(dirs, server, action, target) != 0
    first, back = stacks_used(server, "--no-deps api worker")
    assert first == str(dirs[1] / "releases" / target / "compose.prod.yaml")
    saved = dirs[1] / "releases" / running
    assert back == str(saved / "compose.prod.yaml")
    assert (saved / "compose.prod.yaml").read_text() == f"# {running}:compose.prod.yaml\n"
    conf = saved / "docker" / "edge" / "nginx.prod.conf"
    assert conf.read_text() == f"# {running}:docker/edge/nginx.prod.conf\n"
    # The restored release is judged by its own smoke test.
    smokes = [c[1] for c in server.commands if c[-2:-1] == ["--domain"]]
    assert smokes[-1] == str(saved / "scripts" / "prod_smoke.py")


def test_a_failed_rollback_returns_to_the_newer_app(dirs):
    installed(dirs, NEW)
    assert act(dirs, Server(head=OLD, failing="prod_smoke.py --domain"), "rollback", OLD) != 0
    assert release(dirs[1])["APP_COMMIT"] == NEW


@pytest.mark.parametrize("head, dirty", [(OLD, ""), (NEW, " M compose.prod.yaml\n")])
def test_deploy_needs_a_clean_checkout_of_the_commit(dirs, head, dirty):
    server = Server(head=head)
    server.dirty = dirty
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")


def test_an_old_compose_is_refused(dirs):
    server = Server()
    server.compose_version = "2.29.7"
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")


@pytest.mark.parametrize(
    "version",
    ["gh version 2.45.0 (2025-07-18 Ubuntu 2.45.0-1ubuntu0.3)", "gh version 2.67.9 (x)", ""],
)
@pytest.mark.parametrize("command", ["deploy", "rollback"])
def test_a_gh_that_cannot_verify_is_refused_before_anything_changes(dirs, capsys, command, version):
    """Ubuntu's own gh has no `attestation`; before 2.68 it lacks `--source-digest`."""
    installed(dirs)
    server = Server(head=NEW if command == "deploy" else OLD)
    server.gh_version = version
    assert act(dirs, server, command, NEW if command == "deploy" else OLD) != 0
    for changed in ("imagetools", " pull", " stop ", " up ", "pg_dump"):
        assert not server.ran(changed)
    errors = capsys.readouterr().err
    assert "gh 2.68 or newer" in errors and "docs/production.md" in errors


def test_a_missing_gh_says_what_to_install(dirs, capsys):
    class NoGh(Server):
        def __call__(self, command, output=None):
            if command[0] == "gh":
                raise deploy["DeployError"]("cannot run gh: No such file or directory")
            return super().__call__(command, output)

    assert act(dirs, NoGh(), "deploy", NEW) != 0
    assert "gh 2.68 or newer" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["openai.env", "mail.env"])
def test_unfilled_operator_secrets_are_refused(dirs, name):
    (dirs[0] / name).write_text("# nothing yet\n")
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")


@pytest.mark.parametrize(
    "content, problem",
    [
        ("SMTP_FROM=app@example.test\n", "SMTP_HOST"),
        ("SMTP_HOST=smtp.example.test\n", "SMTP_FROM"),
        (MAIL + "SMTP_USERNAME=app\n", "SMTP_PASSWORD"),
        (MAIL + "SMTP_PASSWORD=local-fake\n", "SMTP_USERNAME"),
        (MAIL + "SMTP_SECURITY=none\n", "SMTP_SECURITY"),
        (MAIL + "EMAIL_LINK_BASE_URL=http://app.example.test\n", "EMAIL_LINK_BASE_URL"),
    ],
)
def test_incomplete_mail_settings_are_refused(dirs, capsys, content, problem):
    (dirs[0] / "mail.env").write_text(content)
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")
    errors = capsys.readouterr().err
    assert problem in errors and "local-fake" not in errors


def test_full_mail_settings_are_accepted(dirs):
    (dirs[0] / "mail.env").write_text(
        MAIL + "SMTP_USERNAME=app\nSMTP_PASSWORD=local-fake\nSMTP_SECURITY=tls\n"
        "EMAIL_LINK_BASE_URL=https://app.example.test\n"
    )
    assert act(dirs, Server(), "deploy", NEW) == 0


@pytest.mark.parametrize("name", ["SMTP_PASWORD", "MAIL_POLL", "SMTP_HOST "])
def test_an_unknown_mail_setting_is_refused(dirs, capsys, name):
    (dirs[0] / "mail.env").write_text(MAIL + f"{name}=local-fake\n")
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")
    errors = capsys.readouterr().err
    assert name.strip() in errors and "local-fake" not in errors


def test_the_certificate_timer_cannot_run_during_a_deploy(dirs):
    installed(dirs)
    seen = []

    class DuringDeploy(Server):
        def run(self, command, output=None):
            if "no-deps migrate" in " ".join(command):
                arguments = ["--config-dir", str(dirs[0]), "renew"]
                seen.append(certs["main"](arguments, lambda step: seen.append(step) or 0))
            return super().run(command, output)

    assert act(dirs, DuringDeploy(), "deploy", NEW) == 0
    # Refused, and it ran no command.
    assert len(seen) == 1 and seen[0] != 0


@pytest.mark.parametrize("action", ["deploy", "rollback"])
def test_no_release_starts_while_the_lock_is_held(dirs, action):
    with open(dirs[1] / "deploy.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        server = Server()
        assert act(dirs, server, action, NEW) != 0
    assert server.commands == []


@pytest.mark.parametrize("script", [deploy, certs], ids=["deploy", "certs"])
def test_docker_sees_only_an_allowed_environment(tmp_path, monkeypatch, script):
    """A shell variable beats --env-file: one image would be checked and another run."""
    for name in ("APP_IMAGE", "COMPOSE_FILE", "COMPOSE_PROJECT_NAME", "PROD_HTTP_PORT"):
        monkeypatch.setenv(name, "from-the-shell")
    monkeypatch.setenv("DOCKER_HOST", "unix:///run/docker.sock")
    docker = tmp_path / "docker"
    docker.write_text(f'#!/bin/sh\nenv > "{tmp_path}/seen"\n')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    script["_run"](["docker", "version"])
    seen = (tmp_path / "seen").read_text()
    assert "from-the-shell" not in seen
    assert "DOCKER_HOST=unix:///run/docker.sock" in seen and "PATH=" in seen


def test_every_compose_command_names_the_project_and_file(dirs):
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    composed = [c for c in server.commands if c[:2] == ["docker", "compose"] and "-f" in c]
    assert composed
    assert all(c[2:4] == ["--project-name", "fastapi-prod"] for c in composed)


@pytest.mark.parametrize("service", ["api", "worker", "dispatcher", "mailer", "db"])
def test_a_container_running_another_image_fails_the_deploy(dirs, capsys, service):
    installed(dirs)
    server = Server()
    server.wrong_service = service
    assert act(dirs, server, "deploy", NEW) != 0
    assert f"{service} does not run the verified image" in capsys.readouterr().err
    # The edge is never opened in front of it, on the way back either.
    assert not server.ran("--force-recreate --no-deps edge")


# After each of these the script has another command to run.
STEPS = ["attestation verify", " pull", "release-check", "pg_dump", "topic-init"]
STEPS += ["no-deps migrate", " stop edge", "no-deps api worker", "-T api python"]
STEPS += ["--force-recreate"]
STOPS = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]


@pytest.fixture
def no_redirect(monkeypatch):
    """After a hang-up the script points its output at a log: not pytest's."""
    monkeypatch.setattr(os, "dup2", lambda *arguments: None)


@pytest.mark.parametrize("stop", STOPS, ids=lambda s: s.name)
@pytest.mark.parametrize("step", STEPS)
def test_a_stopped_deploy_leaves_the_site_up(dirs, capsys, no_redirect, step, stop):
    installed(dirs)
    server = Server()
    server.signals = [(step, stop)]
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert f"stopped by {stop.name}" in errors and f"deploy {NEW}" in errors
    edge = [line for line in server.lines() if line.endswith((" edge",)) and " ps " not in line]
    # Either the edge was never stopped, or it was started again.
    assert not edge or "--force-recreate" in edge[-1]
    assert release(dirs[1])["APP_COMMIT"] == OLD


def test_a_second_signal_does_not_cut_the_way_back(dirs, no_redirect):
    installed(dirs)
    server = Server()
    # The second one arrives while the previous app is being put back.
    server.signals = [("no-deps api worker", signal.SIGINT), ("-T api python", signal.SIGINT)]
    assert act(dirs, server, "deploy", NEW) != 0
    assert (
        "--force-recreate"
        in [line for line in server.lines() if line.endswith(" edge") and " ps " not in line][-1]
    )


def test_a_stopped_first_install_says_what_to_run(dirs, capsys):
    server = Server()
    server.signals = [("-T api python", signal.SIGTERM)]
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert "offline" in errors and f"deploy {NEW}" in errors and "prod_deploy.py" in errors
    assert not server.ran("--force-recreate")


def test_the_signal_handlers_are_put_back(dirs):
    before = [signal.getsignal(stop) for stop in STOPS]
    installed(dirs)
    assert [signal.getsignal(stop) for stop in STOPS] == before


def backups(state: Path) -> list[str]:
    return sorted(path.name for path in (state / "backups").iterdir())


class Cut(Server):
    """Dies half-way through a dump, as a kill or a full disk would end it."""

    def run(self, command, output=None):
        if output:
            output.write_bytes(b"half")
            raise KeyboardInterrupt
        return super().run(command, output)


def test_a_cut_dump_is_never_kept(dirs):
    installed(dirs)
    before = backups(dirs[1])
    with pytest.raises(KeyboardInterrupt):
        act(dirs, Cut(), "deploy", NEW)
    assert backups(dirs[1]) == before


def test_a_dump_left_by_a_kill_is_removed(dirs):
    installed(dirs)
    left = dirs[1] / "backups" / "before-20000101T000000-000000000000.dump.partial"
    left.write_bytes(b"half")
    assert act(dirs, Server(), "deploy", NEW) == 0
    assert not left.exists()


def fake_docker(tmp_path, monkeypatch, body: str) -> None:
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\nimport os, time\n{body}\n")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def test_a_terminal_signal_does_not_reach_the_commands(tmp_path, monkeypatch):
    fake_docker(tmp_path, monkeypatch, "print(os.getsid(0))")
    code, session = deploy["_run"](["docker", "version"])
    assert code == 0 and int(session) != os.getsid(0)


def test_a_command_that_outlives_a_kill_keeps_the_lock(tmp_path, monkeypatch):
    fake_docker(tmp_path, monkeypatch, "os.fork() == 0 and (os.close(1), time.sleep(3))")
    with deploy["_one_at_a_time"](tmp_path):
        assert deploy["_run"](["docker", "version"])[0] == 0
    with open(tmp_path / "deploy.lock") as lock, pytest.raises(BlockingIOError):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_the_dump_is_taken_before_anything_is_started(dirs):
    installed(dirs)
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    first_up = next(i for i, line in enumerate(server.lines()) if " up " in line)
    assert server.index("pg_dump") < first_up


def test_an_upgrade_with_the_database_down_stops(dirs, capsys):
    installed(dirs)
    server = Server()
    server.down = {"db"}
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran(" up ") and not server.ran("pg_dump")
    errors = capsys.readouterr().err
    assert "database is not running" in errors and "--detach --no-deps db" in errors


def test_a_first_install_has_nothing_to_dump(dirs):
    server = Server()
    server.down = {"db"}
    assert act(dirs, server, "deploy", NEW) == 0
    assert not server.ran("pg_dump")


def test_a_repeated_first_install_dumps_the_running_database(dirs):
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    assert server.index("pg_dump") < server.index("--no-deps db")


@pytest.mark.parametrize("service", ["db", "redis", "kafka"])
def test_recreating_a_store_needs_its_own_flag(dirs, capsys, service):
    installed(dirs)
    server = Server()
    server.changed = {service}
    assert act(dirs, server, "deploy", NEW) != 0
    # Said after the dump, with nothing touched.
    assert server.ran("pg_dump") and not server.ran(" up ") and not server.ran(" stop ")
    errors = capsys.readouterr().err
    assert f"recreate {service}" in errors and "--recreate-stores" in errors
    server = Server()
    server.changed = {service}
    assert act(dirs, server, "deploy", NEW, "--recreate-stores") == 0


def test_a_certificate_the_server_does_not_trust_is_refused(dirs, capsys):
    server = Server(failing="openssl verify")
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")
    assert "does not trust" in capsys.readouterr().err
    checked = server.commands[server.index("openssl verify")]
    assert checked[-3] == "-untrusted" and checked[-2] == checked[-1]


@pytest.mark.parametrize(
    "line",
    ["SMTP_FROM=app", "SMTP_FROM=App <app@example.test>", 'SMTP_FROM="app@example.test"']
    + ["SMTP_PORT=smtp", "SMTP_PORT=0", "SMTP_PORT=65536", "SMTP_PORT="],
)
def test_a_mail_value_the_mailer_would_not_take_is_refused(dirs, capsys, line):
    (dirs[0] / "mail.env").write_text(f"{MAIL}{line}\n")
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")
    errors = capsys.readouterr().err
    assert line.partition("=")[0] in errors and "example.test" not in errors


def test_nothing_is_started_from_the_checkout(dirs):
    """A later checkout must not change what a restarted edge serves."""
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    stacks = set(stacks_used(server, "docker compose --project-name"))
    assert stacks == {str(dirs[1] / "releases" / NEW / "compose.prod.yaml")}


def test_rollback_to_the_recorded_app_repairs_a_killed_switch(dirs):
    installed(dirs, NEW)
    server = Server(head=NEW)
    assert act(dirs, server, "rollback", NEW) == 0
    assert server.ran("--force-recreate --no-deps edge")


def test_the_command_to_run_again_keeps_its_flags(dirs, capsys):
    installed(dirs)
    server = Server()
    server.signals = [("release-check", signal.SIGINT)]
    assert act(dirs, server, "deploy", NEW, "--postgres", "--recreate-stores") != 0
    assert f"deploy {NEW} --postgres --recreate-stores" in capsys.readouterr().err


def test_a_hang_up_stays_ignored_under_nohup(dirs):
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        server = Server()
        server.signals = [("release-check", signal.SIGHUP)]
        assert act(dirs, server, "deploy", NEW) == 0
    finally:
        signal.signal(signal.SIGHUP, before)


def test_git_keeps_the_terminal(monkeypatch):
    """A key with a passphrase is asked for on the terminal."""
    seen = {}

    def record(command, **options):
        seen[command[0]] = options.get("start_new_session", False)
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(subprocess, "run", record)
    for name in ("git", "docker"):
        deploy["_run"]([name, "x"])
    assert seen == {"git": False, "docker": True}


def test_the_hint_to_start_the_database_ignores_the_shell(dirs, capsys):
    installed(dirs)
    server = Server()
    server.down = {"db"}
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert (
        "env -i" in errors and "PATH=" in errors and f"releases/{OLD}/compose.prod.yaml" in errors
    )


@pytest.mark.parametrize(
    "line",
    ["SMTP_TIMEOUT_SECONDS=31", "SMTP_TIMEOUT_SECONDS=0", "SMTP_TIMEOUT_SECONDS=ten"]
    + ["MAIL_POLL_SECONDS=61", "MAIL_POLL_SECONDS=nan"]
    + ["SMTP_USERNAME=m\u00fcller\nSMTP_PASSWORD=local-fake"],
)
def test_more_values_the_mailer_would_not_take(dirs, capsys, line):
    (dirs[0] / "mail.env").write_text(f"{MAIL}{line}\n")
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("imagetools")
    errors = capsys.readouterr().err
    assert line.partition("=")[0] in errors and "local-fake" not in errors


MOVED = "ghcr.io/x/postgres@sha256:" + "e" * 64


@pytest.mark.parametrize("command", [("deploy", NEW), ("rollback", FLOOR)])
def test_a_database_that_left_its_pin_is_refused_with_the_site_up(dirs, capsys, command):
    """A `deploy --postgres` that stopped at `up db` leaves this behind."""
    installed(dirs)
    server = Server(head=command[1])
    server.database_image = MOVED
    assert act(dirs, server, *command) != 0
    assert not server.ran("stop edge") and not server.ran("--detach --no-deps db")
    errors = capsys.readouterr().err
    saved = dirs[1] / "releases" / OLD / "compose.prod.yaml"
    assert f"{saved} up --wait --wait-timeout" in errors and "--no-deps db" in errors
    assert "env -i" in errors and "release.env" in errors


def test_the_deploy_that_moved_the_database_can_be_run_again(dirs):
    installed(dirs)
    server = Server()
    server.database_image = f"{deploy['POSTGRES_IMAGE']}@{digest(deploy['POSTGRES_IMAGE'], NEW)}"
    assert act(dirs, server, "deploy", NEW, "--postgres", "--recreate-stores") == 0


def test_a_failed_database_move_prints_the_repair(dirs, capsys):
    installed(dirs)
    server = Server(failing="--detach --no-deps db")
    assert act(dirs, server, "deploy", NEW, "--postgres", "--recreate-stores") != 0
    assert not server.ran("stop edge")
    assert "--no-deps db" in capsys.readouterr().err


class Down(Server):
    """A killed run left the edge stopped."""

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.down = {"edge"}


def killed_switch(dirs) -> Path:
    """What a SIGKILL between `stop edge` and `up edge` leaves."""
    installed(dirs)
    marker = dirs[1] / "edge.stopped"
    marker.touch()
    return marker


def test_a_rerun_opens_the_recorded_release_before_any_check(dirs, monkeypatch):
    marker = killed_switch(dirs)
    # Nothing that needs the network, disk space or the certificate may come first.
    free_space(monkeypatch, 1)
    server = Down()
    assert act(dirs, server, "deploy", NEW) != 0
    assert server.index("--force-recreate --no-deps edge") < server.index("prod_smoke.py --domain")
    assert server.index("--force-recreate --no-deps edge") < server.index("git fetch")
    # The low disk then stops the deploy, with the site already serving.
    assert not server.ran("imagetools") and not marker.exists()


def test_a_rerun_then_goes_on_as_usual(dirs):
    killed_switch(dirs)
    server = Down()
    assert act(dirs, server, "deploy", NEW) == 0
    assert server.index("--force-recreate --no-deps edge") < server.index("git fetch")


def test_a_recorded_release_that_cannot_serve_keeps_the_edge_closed(dirs, monkeypatch):
    marker = killed_switch(dirs)
    free_space(monkeypatch, 1)
    server = Down(failing="-T api python")
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("--force-recreate --no-deps edge") and marker.exists()


def test_a_recovery_that_fails_the_smoke_test_closes_the_edge(dirs, monkeypatch):
    marker = killed_switch(dirs)
    free_space(monkeypatch, 1)
    server = Down(failing="prod_smoke.py --domain")
    assert act(dirs, server, "deploy", NEW) != 0
    edge = [
        line
        for line in server.lines()
        if line.endswith((" edge", " edge api")) and " ps " not in line
    ]
    assert " stop " in edge[-1] and marker.exists()


def test_a_stale_marker_does_not_stop_a_running_site(dirs, monkeypatch):
    killed_switch(dirs)
    free_space(monkeypatch, 1)
    server = Server()
    assert act(dirs, server, "deploy", NEW) != 0
    assert not server.ran("stop edge") and not server.ran(" up ")


def test_an_edge_without_its_app_is_recovered(dirs, monkeypatch):
    """What prod_certs.py leaves: the edge alone."""
    marker = killed_switch(dirs)
    free_space(monkeypatch, 1)
    server = Server()
    server.down = {"api"}
    assert act(dirs, server, "deploy", NEW) != 0
    assert server.ran("--force-recreate --no-deps edge") and not marker.exists()


def test_a_running_site_behind_a_marker_is_reported(dirs, monkeypatch, capsys):
    killed_switch(dirs)
    free_space(monkeypatch, 1)
    assert act(dirs, Server(), "deploy", NEW) != 0
    assert "not checked since" in capsys.readouterr().err


def test_a_database_off_its_pin_is_not_recovered(dirs, capsys):
    killed_switch(dirs)
    server = Down(head=OLD)
    server.database_image = MOVED
    assert act(dirs, server, "rollback", OLD) != 0
    assert not server.ran("stop edge") and not server.ran(" up ")
    assert "Nothing was changed. Repair: sudo env -i" in capsys.readouterr().err


def test_the_last_message_tells_of_a_recovery(dirs, capsys):
    killed_switch(dirs)
    server = Down(head=OLD)
    server.changed = {"redis"}
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert "Nothing was changed" not in errors
    assert "The recorded release was started first" in errors


def test_the_last_message_tells_of_a_failed_recovery(dirs, monkeypatch, capsys):
    killed_switch(dirs)
    free_space(monkeypatch, 1)
    assert act(dirs, Down(failing="-T api python"), "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert "The site is offline" in errors and "Run again: sudo" in errors


def test_a_signal_cannot_leave_a_failed_release_open(dirs, monkeypatch, capsys):
    marker = killed_switch(dirs)
    server = Down(failing="prod_smoke.py --domain")
    touch = Path.touch

    def interrupted(path, *args, **kwargs):
        # The second mark is the one before the edge is closed again.
        if path == marker and server.ran("prod_smoke.py --domain"):
            os.kill(os.getpid(), signal.SIGINT)
        return touch(path, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", interrupted)
    assert act(dirs, server, "deploy", NEW) != 0
    edge = [
        line
        for line in server.lines()
        if line.endswith((" edge", " edge api")) and " ps " not in line
    ]
    assert " stop " in edge[-1] and not server.ran("git fetch")
    assert "stopped by SIGINT" in capsys.readouterr().err


def test_an_edge_that_cannot_be_closed_is_left_to_the_operator(dirs, capsys):
    killed_switch(dirs)
    server = Down(failing=["prod_smoke.py --domain", "stop edge"])
    # The first stop, before the app starts, works: its failure comes after the smoke test.
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    # Both failures: the smoke test's and the stop's.
    assert errors.count("exit 1 at") == 2 and "by hand now: sudo env -i" in errors
    assert "stop edge" in errors and not server.ran("git fetch")


def test_a_lapsed_certificate_has_a_way_out(dirs, capsys):
    marker = killed_switch(dirs)
    server = Down(failing=["prod_smoke.py --domain", "-checkend"])
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert "sudo python3 scripts/prod_certs.py issue --agree-tos" in errors
    assert f"rm {marker}" not in errors and marker.exists()


def docker_stand_in(tmp_path, monkeypatch, script: str) -> None:
    program = tmp_path / "bin" / "docker"
    program.parent.mkdir()
    program.write_text(f"#!/bin/sh\n{script}\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{program.parent}:{os.environ['PATH']}")


@pytest.mark.parametrize(
    "words",
    [
        ["compose", "--profile", "ops", "pull", "--quiet"],
        ["compose", "run", "--rm", "--no-deps", "migrate"],
        ["compose", "exec", "-T", "db", "pg_dump", "-U", "app"],
        ["compose", "stop", "edge"],
        ["compose", "run", "--rm", "--no-deps", "release-check"],
        ["compose", "run", "--rm", "--no-deps", "topic-init"],
        ["compose", "run", "--rm", "--no-deps", "mailer", "python", "-c", "x"],
        ["compose", "exec", "-T", "api", "python", "-c", "x"],
        ["compose", "exec", "-T", "db", "psql", "-c", "x"],
        ["compose", "--profile", "ops", "run", "--rm", "--no-deps", "certbot", "renew"],
    ],
)
def test_long_commands_end_by_themselves(tmp_path, monkeypatch, words):
    # Only the step hangs: the daemon answers the clean-up.
    docker_stand_in(tmp_path, monkeypatch, 'case "$1" in compose) exec sleep 30 ;; esac')
    for name in deploy["TIME_LIMITS"]:
        monkeypatch.setitem(deploy["TIME_LIMITS"], name, 1)
    started = time.monotonic()
    code, _ = deploy["_run"](["docker", *words])
    assert code != 0 and time.monotonic() - started < 15


def test_a_limited_command_keeps_its_output(tmp_path, monkeypatch):
    docker_stand_in(tmp_path, monkeypatch, "echo done")
    target = tmp_path / "out"
    assert deploy["_run"](["docker", "compose", "stop", "edge"], target) == (0, "")
    assert target.read_text() == "done\n"


def test_the_time_limits_suit_a_large_database():
    limits = deploy["TIME_LIMITS"]
    assert limits["pg_dump"] >= 3600 and limits["migrate"] >= 3600
    assert limits["pull"] >= 1800 and limits["stop"] >= 300


def test_the_marker_lasts_while_the_edge_is_stopped_on_purpose(dirs):
    installed(dirs)
    marker = dirs[1] / "edge.stopped"
    assert not marker.exists()
    server = Server(failing=["prod_smoke.py --domain", "-T api python"])
    assert act(dirs, server, "deploy", NEW) != 0
    assert marker.exists()


def test_every_wait_has_a_limit(dirs, capsys):
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    waits = [line for line in server.lines() if " up " in line and "--wait" in line]
    assert waits and all("--wait-timeout 600" in line for line in waits)


def test_saved_files_are_renamed_into_place(dirs, monkeypatch):
    """A cut write must not leave a file that looks complete."""
    written = []
    real = Path.write_text

    def record(path, *arguments, **options):
        written.append(path)
        return real(path, *arguments, **options)

    monkeypatch.setattr(Path, "write_text", record)
    installed(dirs)
    saved = dirs[1] / "releases"
    names = {Path(name).name for name in deploy["RELEASE_FILES"]}
    assert not [path for path in written if saved in path.parents and path.name in names]
    assert (saved / OLD / "compose.prod.yaml").is_file()


class Stopped(Server):
    """Ctrl-C reaches git and openssl too: they fail while the signal is pending."""

    def __init__(self, at: str, **options) -> None:
        super().__init__(**options)
        self.at = at

    def __call__(self, command, output=None):
        if self.at and self.at in " ".join(command):
            self.at = ""
            os.kill(os.getpid(), signal.SIGINT)
            return 1, ""
        return super().__call__(command, output)


@pytest.mark.parametrize(
    "at",
    ["git fetch", "git show origin/main", "merge-base", "git rev-parse", "git show 3"]
    + ["-issuer", "-checkend", "openssl verify"],
)
def test_a_stop_during_git_or_openssl_is_reported_as_a_stop(dirs, capsys, at):
    server = Stopped(at)
    assert act(dirs, server, "deploy", NEW) != 0
    errors = capsys.readouterr().err
    assert "stopped by SIGINT" in errors and "was not changed" in errors


def test_backups_are_private_and_only_the_latest_are_kept(dirs):
    installed(dirs)
    for _ in range(7):
        assert act(dirs, Server(), "deploy", NEW) == 0
    backups = list((dirs[1] / "backups").iterdir())
    assert len(backups) == deploy["KEPT_BACKUPS"]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in backups)


# Production smoke

GOOD = {
    ("http", "GET", "/health/live"): (
        301,
        {"location": "https://api.example.test/health/live"},
        "",
    ),
    ("https", "GET", "/health/ready"): (
        200,
        {"strict-transport-security": "max-age=86400"},
        '{"status":"ok","database":"ok","cache":"ok"}',
    ),
    ("https", "GET", "/api/v1/items"): (401, {}, ""),
    ("https", "POST", "/api/v1/auth/register"): (403, {}, '{"detail":"Invalid invite"}'),
    **{
        ("https", "GET", path): (404, {"x-edge-reply": "1"}, "")
        for path in ("/docs", "/redoc", "/openapi.json", "/api/v1/rag/query",
                     "/api/v1/assistant/messages", "/api/v1/residence/demo")
    },
}  # fmt: skip


def answers(changes: dict):
    table = {**GOOD, **changes}

    def request(scheme: str, method: str, path: str, body: bytes | None = None):
        return table[scheme, method, path]

    return request


def test_a_healthy_site_passes():
    smoke["check"](answers({}), "api.example.test")


def test_open_sign_up_fails_the_smoke():
    opened = {("https", "POST", "/api/v1/auth/register"): (201, {}, '{"id":"x"}')}
    with pytest.raises(smoke["SmokeError"], match="sign-up is open"):
        smoke["check"](answers(opened), "api.example.test")


@pytest.mark.parametrize(
    "key, answer",
    [
        (("http", "GET", "/health/live"), (200, {}, "")),
        (("https", "GET", "/health/ready"), (503, {}, "")),
        (
            ("https", "GET", "/health/ready"),
            (200, {"strict-transport-security": "max-age=86400"}, '{"status":"degraded"}'),
        ),
        (("https", "GET", "/health/ready"), (200, {}, '{"status":"ok"}')),
        (("https", "GET", "/api/v1/items"), (200, {}, "")),
        (("https", "GET", "/docs"), (200, {}, "")),
        (("https", "GET", "/redoc"), (404, {}, "")),
        (("https", "POST", "/api/v1/auth/register"), (403, {}, '{"detail":"Forbidden"}')),
    ],
)
def test_each_wrong_answer_fails_the_smoke(key, answer):
    with pytest.raises(smoke["SmokeError"]):
        smoke["check"](answers({key: answer}), "api.example.test")


class _Ready(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("X-Seen-Host", self.headers["Host"])
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *arguments):
        pass


def test_the_smoke_verifies_the_certificate_for_the_domain(tmp_path):
    key, certificate = tmp_path / "key.pem", tmp_path / "cert.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-nodes", "-days", "1", "-newkey", "rsa:2048"]
        + ["-subj", "/CN=test", "-addext", "subjectAltName=DNS:api.example.test"]
        + ["-keyout", str(key), "-out", str(certificate)],
        check=True,
        capture_output=True,
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Ready)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        request = smoke["requester"]("api.example.test", "127.0.0.1", 80, port, str(certificate))
        status, headers, body = request("https", "GET", "/")
        assert (status, body, headers["x-seen-host"]) == (200, "ok", "api.example.test")
        for domain, ca in (("other.example.test", str(certificate)), ("api.example.test", None)):
            wrong = smoke["requester"](domain, "127.0.0.1", 80, port, ca)
            with pytest.raises(ssl.SSLCertVerificationError):
                wrong("https", "GET", "/")
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("service", ["mailer", "worker", "redis"])
@pytest.mark.parametrize("state", ["restarting", "crashing"])
def test_a_service_that_keeps_restarting_is_not_a_success(dirs, capsys, service, state):
    installed(dirs)
    server = Server()
    getattr(server, state).add(service)
    assert act(dirs, server, "deploy", NEW) != 0
    printed = capsys.readouterr()
    assert f"{service} keeps restarting" in printed.err and "DONE" not in printed.out.split()[-3:]
    # The way back ran, and says that it is no better.
    assert "previous app is running again" in printed.err and server.ran("sleep ")
    assert dict(deploy["_read_env"](dirs[1] / "release.env"))["APP_COMMIT"] == OLD


def test_a_healthy_deploy_looks_twice(dirs):
    server = Server()
    assert act(dirs, server, "deploy", NEW) == 0
    looks = [i for i, line in enumerate(server.lines()) if ".State.Status" in line]
    wait = server.index("sleep ")
    assert looks[0] < wait < looks[-1]
    assert server.index("prod_smoke.py --domain") < looks[0]


@pytest.mark.parametrize("command", [("deploy", NEW), ("rollback", FLOOR)])
def test_mail_settings_the_mailer_refuses_stop_the_run(dirs, capsys, command):
    installed(dirs)
    server = Server(head=command[1], failing="mailer python -c")
    assert act(dirs, server, *command) != 0
    assert "the mailer would not start" in capsys.readouterr().err
    assert not server.ran("stop edge") and not server.ran("pg_dump")


@pytest.mark.parametrize(
    ("sender", "accepted"),
    [("no-reply@example.com", True), ("a@example.test", False), ("a@host.local", False)],
)
def test_the_mail_probe_is_the_mailers_own_check(sender, accepted):
    env = {
        "DATABASE_URL": "postgresql+asyncpg://app:local-fake@db:5432/app",
        "SMTP_HOST": "smtp.example.com",
        "SMTP_FROM": sender,
        "SMTP_PASSWORD": "local-fake-secret",
        "SMTP_USERNAME": "user",
        "PATH": os.environ["PATH"],
    }
    done = subprocess.run(
        [sys.executable, "-c", deploy["MAIL_PROBE"]],
        env=env,
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
    )
    assert (done.returncode == 0) == accepted, done.stderr
    assert "local-fake" not in done.stdout + done.stderr
    assert accepted or "smtp_from" in done.stderr


def test_the_marker_is_written_before_the_edge_stops(dirs):
    """A kill between the two must not leave a stopped edge unmarked."""
    marker = dirs[1] / "edge.stopped"
    seen = []

    class Looking(Server):
        def run(self, command, output=None):
            if "stop edge" in " ".join(command):
                seen.append(marker.exists())
            return super().run(command, output)

    assert act(dirs, Looking(), "deploy", NEW) == 0
    failing = Looking(failing=["prod_smoke.py --domain"])
    assert act(dirs, failing, "deploy", NEW) != 0
    # Before the app starts, on the way back, and on a first install taken offline.
    assert len(seen) >= 3 and all(seen)


def test_an_empty_dump_is_refused(dirs, capsys):
    installed(dirs)
    before = backups(dirs[1])

    class Empty(Server):
        def run(self, command, output=None):
            result = super().run(command, output)
            if output and "pg_dump" in command:
                output.write_bytes(b"")
            return result

    server = Empty()
    assert act(dirs, server, "deploy", NEW) != 0
    assert "the backup is empty" in capsys.readouterr().err
    assert not server.ran("stop edge") and not server.ran("no-deps migrate")
    assert backups(dirs[1]) == before


@pytest.mark.parametrize("command", [("deploy", NEW), ("rollback", FLOOR)])
def test_a_one_off_container_is_not_the_service(dirs, command):
    """A `compose run` left by an operator must not undo a good release."""
    installed(dirs)
    server = Server(head=command[1])
    server.oneoffs = {"api", "mailer", "db"}
    assert act(dirs, server, *command) == 0
    assert not server.ran("run-api sha256") and release(dirs[1])["APP_COMMIT"] == command[1]


def test_a_dump_gets_more_time_than_other_commands_in_a_container():

    def limit(*words):
        return int(deploy["_limited"](["docker", "compose", *words])[4])

    assert limit("exec", "-T", "db", "pg_dump") >= 3600
    assert limit("exec", "-T", "db", "bash", "-c", "count") >= 7200
    assert limit("exec", "-T", "api", "python", "-c", "probe") <= 900


def test_a_restic_step_has_a_limit_that_fits_a_first_upload():
    command = ["docker", "compose", "--profile", "ops", "run", "--rm", "-T", "restic"]
    for words in (["backup", "/backups"], ["restore", "latest"], ["forget", "--prune"]):
        limited = deploy["_limited"]([*command, *words])
        assert 6 * 3600 <= int(limited[4]) <= 24 * 3600


def test_a_one_off_that_vanishes_while_looked_at_is_no_fault(dirs):
    """`compose run --rm` removes its container at any moment."""

    class Vanishing(Server):
        def __call__(self, command, output=None):
            code, text = super().__call__(command, output)
            if command[:2] == ["docker", "inspect"] and any(c.startswith("run-") for c in command):
                return 1, ""
            return code, text

    installed(dirs)
    server = Vanishing(head=NEW)
    server.oneoffs = {"api", "mailer"}
    assert act(dirs, server, "deploy", NEW) == 0


def test_a_run_container_goes_when_its_time_is_up(tmp_path, monkeypatch):
    """Ending the `compose run` client leaves its container running: a migration could
    still commit, and a stuck restic keeps its lock on the repository."""
    log = tmp_path / "docker.log"
    program = tmp_path / "bin" / "docker"
    program.parent.mkdir()
    program.write_text(
        f'#!/bin/sh\necho "$@" >>{log}\n'
        'case "$1" in compose) exec sleep 30 ;; ps) echo left-over ;; esac\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{program.parent}:{os.environ['PATH']}")
    monkeypatch.setitem(deploy["TIME_LIMITS"], "restic", 1)
    code, _ = deploy["_run"](["docker", "compose", "run", "--rm", "restic", "snapshots"])
    assert code == 124
    started, asked, stopped, removed = log.read_text().splitlines()
    mark = started.split("--label ")[1].split()[0]
    assert started.startswith("compose run --label fastapi.limit=")
    assert asked == f"ps --all --quiet --filter label={mark}"
    # Stopped first: restic then removes its lock.
    assert stopped == "stop -t 20 left-over"
    assert removed == "rm --force left-over"


def stuck_run(tmp_path, monkeypatch) -> Path:
    """A docker whose `compose run` never ends. Returns the log of what it was asked."""
    log = tmp_path / "docker.log"
    docker_stand_in(
        tmp_path,
        monkeypatch,
        f'echo "$@" >>{log}\ncase "$1" in compose) exec sleep 30 ;; ps) echo left-over ;; esac',
    )
    return log


def awaited(log: Path, text: str) -> None:
    until = time.monotonic() + 10
    while not (log.exists() and text in log.read_text()):
        assert time.monotonic() < until, f"no {text!r} in the log"
        time.sleep(0.05)


def test_a_stop_signal_removes_the_run_container(tmp_path, monkeypatch):
    """A unit's stop signals every process of the unit, this one included."""
    log = stuck_run(tmp_path, monkeypatch)
    command = deploy["_limited"](["docker", "compose", "run", "--rm", "restic", "backup"])
    limiter = subprocess.Popen(command, start_new_session=True)
    awaited(log, "compose run")
    # Twice: systemd signals the whole unit, and the script passes its own stop on.
    limiter.terminate()
    limiter.terminate()
    assert limiter.wait(20) == 143
    assert "stop -t 20 left-over" in log.read_text()
    assert "rm --force left-over" in log.read_text()


def test_a_script_that_is_stopped_takes_its_run_container_along(tmp_path, monkeypatch):
    """A stop sent to the script alone: the limiter is in a session of its own."""
    log = stuck_run(tmp_path, monkeypatch)

    def stopped(number, frame):
        sys.exit("stopped")

    before = signal.signal(signal.SIGALRM, stopped)
    try:
        signal.alarm(2)
        with pytest.raises(SystemExit):
            deploy["_run"](["docker", "compose", "run", "--rm", "restic", "backup"])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
    assert "rm --force left-over" in log.read_text()


GONE = "Error response from daemon: No such container: 0a1b2c\n"


class Listing(Server):
    """`compose ps --all` itself fails when a one-off goes while it lists."""

    def __init__(self, fails: int, message: str = GONE, **options) -> None:
        super().__init__(**options)
        self.fails, self.message, self.failed = fails, message, 0

    def __call__(self, command, output=None):
        listing = command[:2] == ["docker", "compose"] and "ps" in command and "--all" in command
        if listing and self.failed < self.fails:
            self.failed += 1
            self.commands.append(command)
            return 1, self.message
        return super().__call__(command, output)


def test_a_listing_that_lost_a_one_off_is_asked_again(dirs):
    installed(dirs)
    server = Listing(fails=2, head=NEW)
    assert act(dirs, server, "deploy", NEW) == 0
    assert server.failed == 2
    assert release(dirs[1])["APP_COMMIT"] == NEW


def test_a_listing_is_not_asked_for_ever(dirs):
    installed(dirs)
    server = Listing(fails=10**6, head=NEW)
    assert act(dirs, server, "deploy", NEW) != 0


def test_any_other_listing_error_fails_at_once(dirs):
    installed(dirs)
    server = Listing(fails=1, message="Cannot connect to the Docker daemon\n", head=NEW)
    assert act(dirs, server, "deploy", NEW) != 0


def test_a_failed_listing_says_why(tmp_path, monkeypatch, capfd):
    """The reason is on stderr: it decides whether to ask again."""
    docker_stand_in(tmp_path, monkeypatch, "echo No such container: x >&2; exit 1")
    command = ["docker", "compose", "ps", "--all", "--format", "{{.ID}}", "api"]
    code, text = deploy["_run"](command)
    assert code == 1 and "No such container" in text
    assert "No such container" in capfd.readouterr().err


# Sends the limiter a stop just as its step has started, before it waits for it.
STOP_AT_START = """
import os, signal, subprocess

class Popen(subprocess.Popen):
    sent = False

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        if not Popen.sent:
            Popen.sent = True
            os.kill(os.getpid(), signal.SIGTERM)

subprocess.Popen = Popen
"""


def test_a_stop_as_a_run_step_starts_still_ends_it(tmp_path, monkeypatch):
    log = stuck_run(tmp_path, monkeypatch)
    words = ["run", "--rm", "migrate"]
    command = deploy["_limited"](["docker", "compose", *words])
    command[3] = STOP_AT_START + command[3]
    done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert done.returncode == 143, done.stderr
    assert "rm --force left-over" in log.read_text()


def test_a_stopped_script_waits_for_its_exec_step(tmp_path, monkeypatch):
    """Ending the client does not end what runs in the container: the lock stays held."""
    log = tmp_path / "docker.log"
    docker_stand_in(tmp_path, monkeypatch, f"sleep 3; echo ended >>{log}")

    def stopped(number, frame):
        sys.exit("stopped")

    before = signal.signal(signal.SIGALRM, stopped)
    try:
        signal.alarm(1)
        with pytest.raises(SystemExit):
            deploy["_run"](["docker", "compose", "exec", "-T", "db", "pg_dump"])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
    assert log.read_text() == "ended\n"


def test_an_exec_client_still_ends_at_its_limit(tmp_path, monkeypatch):
    """A handler, not an ignored signal: the client would inherit the latter."""
    docker_stand_in(tmp_path, monkeypatch, "exec sleep 30")
    monkeypatch.setitem(deploy["TIME_LIMITS"], "exec", 1)
    started = time.monotonic()
    code, _ = deploy["_run"](["docker", "compose", "exec", "-T", "db", "true"])
    assert code == 124 and time.monotonic() - started < 8


# Sends a second stop before the limiter runs the line after the one it caught the first on.
STOP_AGAIN = """
import os, signal, sys

def trace(frame, event, argument):
    if event == "line" and frame.f_lineno == {line} and frame.f_code.co_filename == "<string>":
        os.kill(os.getpid(), signal.SIGTERM)
    return trace

sys._getframe().f_trace = trace
sys.settrace(trace)
"""


def test_a_second_stop_as_a_run_step_starts_cannot_leave_it(tmp_path, monkeypatch):
    log = stuck_run(tmp_path, monkeypatch)
    command = deploy["_limited"](["docker", "compose", "run", "--rm", "migrate"])
    # The prelude moves the script down: find the line in the whole of it.
    whole = STOP_AGAIN + STOP_AT_START + command[3]
    line = whole.splitlines().index("    code = 143") + 1
    command[3] = whole.replace("{line}", str(line))
    done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert done.returncode == 143, done.stderr
    assert "rm --force left-over" in log.read_text()


def test_exec_never_picks_a_one_off(dirs):
    """Compose before 2.39.3 gives `exec` a `compose run` container, numbered -1, ahead of
    the service's own, unless a container number is asked for."""

    class OldCompose(Server):
        def __call__(self, command, output=None):
            if "exec" in command and command[command.index("exec") + 1 :][:2] != ["--index", "1"]:
                self.commands.append(command)
                return 1, ""  # "container ... is not running"
            return super().__call__(command, output)

    installed(dirs)
    assert act(dirs, OldCompose(head=NEW), "deploy", NEW) == 0


def test_every_exec_of_the_server_scripts_asks_for_container_one():
    lists = []
    for path in sorted((ROOT / "scripts").glob("prod_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.List):
                words = [getattr(item, "value", None) for item in node.elts]
                if "exec" in words:
                    lists.append((path.name, words[words.index("exec") :][:3]))
    assert lists and all(words == ["exec", "--index", "1"] for _, words in lists), lists


@pytest.mark.parametrize("words", [["pull"], ["run", "--rm", "--no-deps", "migrate"]])
def test_a_step_ended_by_its_limit_says_so(dirs, words):
    """In a timer's journal restic's own output is dropped: "exit 124" says nothing."""
    deployer = deploy["_Deployer"](dirs[0], lambda command, output: (124, ""), None, "p")
    with pytest.raises(deploy["DeployError"], match=r"time limit ended it after \d+ s"):
        deployer._ok(["docker", "compose", *words])
