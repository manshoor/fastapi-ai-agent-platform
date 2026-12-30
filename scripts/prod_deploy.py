"""Deploy a released commit to this server, or move the app back.

    sudo python3 scripts/prod_deploy.py deploy <commit> [--postgres] [--recreate-stores]
    sudo python3 scripts/prod_deploy.py rollback <commit>

deploy    needs a clean checkout of the commit, so the Compose file matches the images.

    check --> verify signatures --> pull --> release-check --> dump --> migrate
          --> stop edge --> start app --> probe sign-up --> start edge --> smoke --> record

          A failure before the migration changes nothing. After it, the previous app is
          started again. If that fails too, or there is none, the site is taken offline.

rollback  needs a clean checkout of its commit too, and moves only the app. The database
          and its schema are never moved back.

<state>/release.env records what runs; `migrate` is pinned apart from the app, so after a
rollback it stays ahead. Nothing is built here and no registry or GitHub login is needed.

Standard library only: it runs on the server's own Python.
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from typing import TextIO

# The first commit allowed to run in production. Older ones lack the launch limits or can fail
# a good deploy. Empty refuses every deploy and rollback.
FIRST_RELEASE = "641d574efc467d6e70480c3801fa9c759a8bfe9c"

ROOT = Path(__file__).resolve().parents[1]
STACK = ROOT / "compose.prod.yaml"
CONFIG_DIR = Path("/etc/fastapi")
REPOSITORY = "manshoor/fastapi-ai-agent-platform"
IMAGE = f"ghcr.io/{REPOSITORY}"
POSTGRES_IMAGE = f"{IMAGE}-postgres"
WORKFLOW = f"{REPOSITORY}/.github/workflows/ci.yml"
ATTESTATIONS = f"https://api.github.com/repos/{REPOSITORY}/attestations/"
APP_SERVICES = ("api", "worker", "dispatcher", "mailer")
# They hold state or connections: recreating one is asked for by name.
STORES = ("db", "redis", "kafka")
COMMIT = re.compile(r"[0-9a-f]{40}")
# Read from main: a rollback runs an older script, whose own value may be older.
FLOOR_LINE = re.compile(r'^FIRST_RELEASE = "([0-9a-f]{40}|)"$', re.MULTILINE)
# What the services of a release need from its commit, to be started again later.
RELEASE_FILES = ("compose.prod.yaml", "docker/edge/nginx.prod.conf", "docker/edge/install-cert.sh")
RELEASE_FILES += ("scripts/prod_smoke.py",)
# Without these a release cannot be started again. The rest is absent from older releases.
SERVING_FILES = RELEASE_FILES
# The timers run these from <state>/current, whatever is checked out.
RELEASE_FILES += ("compose.restore-test.yaml", "scripts/init_prod_env.py", "scripts/prod_certs.py")
RELEASE_FILES += ("scripts/prod_deploy.py", "scripts/prod_backup.py", "scripts/prod_status.py")
RELEASE_FILES += ("scripts/prod_restore_test.py", "scripts/prod_restore.sql")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
ADDRESS = re.compile(r'[^@\s<>,;"]+@[^@\s<>,;"]+\.[^@\s<>,;".]+')
# compose.prod.yaml needs `start_interval` (Engine 25) and raw env files (Compose 2.30).
MIN_ENGINE = (25, 0)
MIN_COMPOSE = (2, 30)
# The first `gh attestation verify` with `--source-ref` and `--source-digest`.
MIN_GH = (2, 68)
GH_NEEDED = (
    "gh 2.68 or newer is needed: install it from GitHub's apt repository, not Ubuntu's "
    "(docs/production.md)"
)
MIN_FREE_BYTES = 5 * 1024**3
KEPT_BACKUPS = 5
# Ctrl-C, `kill` and a dropped SSH session.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# The lock file's descriptor while held, for Docker commands to inherit.
_HELD: list[int] = []
PRIVATE_DIR = 0o700
PRIVATE_FILE = 0o600
PUBLIC_FILE = 0o644
# All of the caller's environment that a Docker command gets.
DOCKER_ENVIRONMENT = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")
DOCKER_ENVIRONMENT += ("DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY")
PROJECT = "fastapi-prod"
# Seconds. A wait left over from a killed run must end, or it holds the lock for ever.
WAIT_SECONDS = 600
# Every exec goes through this. Compose before 2.39.3 otherwise picks a `compose run`
# one-off, numbered -1, ahead of the service's own container.
EXEC = ["exec", "--index", "1", "-T"]
# `compose ps --all` fails with this when a `compose run` container goes while it lists.
VANISHED = "No such container"
LIST_TRIES = 5
# In the state folder while the edge is stopped on purpose. prod_certs.py reads the name.
EDGE_STOPPED = "edge.stopped"
# Between two looks at the containers: long enough for a service that cannot start to show it.
SETTLE_SECONDS = 30
# Seconds, by the word that names the step. Kept by a process of its own, so that a
# command left over from a killed run still ends and frees the lock.
# The first word found wins: a dump and a restore's load are `exec` too. 0 is no limit: a
# limit ends only the client of `exec`, and the load would go on and commit behind the FAIL.
# restic: a large first upload, and yet a run by hand cannot hang for ever.
TIME_LIMITS = {"load": 0, "flock": 0, "restic": 43200}
TIME_LIMITS |= {"pull": 1800, "migrate": 3600, "pg_dump": 3600, "bash": 7200, "stop": 600}
TIME_LIMITS |= {"release-check": 600, "topic-init": 600, "certbot": 900}
TIME_LIMITS |= {"python": 600, "exec": 600}
# A timer's script sets it: no step or lock wait of that run may end later.
_UNTIL: list[float] = []
# What a step gets once that moment has passed: enough to fail on its own.
MIN_STEP_SECONDS = 60
# The limiter's exit status when the time is up.
TIMED_OUT = 124
# At the limit, or at a stop, the client is ended, then killed; a `compose run` container
# is then stopped and removed. All of it fits in the 90 seconds systemd gives a stop.
LIMITER = """
import signal, subprocess, sys, uuid


class Stopped(BaseException):
    pass


def ignore():
    for each in (signal.SIGTERM, signal.SIGINT):
        signal.signal(each, signal.SIG_IGN)


def stop(number, frame):
    # At once: the unit and the script both send one, and the second must not end this.
    ignore()
    raise Stopped


command = sys.argv[2:]
mark = ""
if "run" in command:
    mark = "fastapi.limit=" + uuid.uuid4().hex
    at = command.index("run") + 1
    command[at:at] = ["--label", mark]
# A stop is only noted until the step has started: raising here would leave it running.
# And for good unless it is a `run`: ending the client of an `exec` does not end what runs
# in the container, so it is waited for, and the caller's lock with it. A handler rather
# than SIG_IGN, which the client would inherit.
noted = []
for each in (signal.SIGTERM, signal.SIGINT):
    signal.signal(each, lambda number, frame: noted.append(number))
child = subprocess.Popen(command)
try:
    if mark:
        for each in (signal.SIGTERM, signal.SIGINT):
            signal.signal(each, stop)
        if noted:
            # As in stop(): a second one must not end this.
            ignore()
            raise Stopped
    sys.exit(child.wait(int(sys.argv[1])))
except subprocess.TimeoutExpired:
    print(f"no end after {sys.argv[1]} seconds: stopping it", file=sys.stderr)
    code = 124
except Stopped:
    code = 143
ignore()
child.terminate()
try:
    child.wait(10)
except subprocess.TimeoutExpired:
    child.kill()
# The client's end does not end its container.
if mark:
    ask = [command[0], "ps", "--all", "--quiet", "--filter", "label=" + mark]
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        found = subprocess.run(ask, capture_output=True, text=True, timeout=15)
        if left := found.stdout.split():
            # Stopped first: restic then removes its lock on the repository.
            subprocess.run([command[0], "stop", "-t", "20", *left], timeout=40, **quiet)
            subprocess.run([command[0], "rm", "--force", *left], timeout=15, **quiet)
    except subprocess.TimeoutExpired:
        print("Docker does not answer: its container may still run", file=sys.stderr)
sys.exit(code)
"""

# (command, file for its stdout) -> (exit code, stdout)
_Runner = Callable[..., tuple[int, str]]
_Fetcher = Callable[[str], bytes]

# Runs inside the new api container while the edge is down.
SIGNUP_PROBE = """\
import json, sys, urllib.error, urllib.request, uuid

account = {"email": f"probe-{uuid.uuid4().hex}@example.com", "password": uuid.uuid4().hex}
request = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/auth/register",
    json.dumps(account).encode(),
    {"content-type": "application/json"},
)
try:
    urllib.request.urlopen(request, timeout=10)
except urllib.error.HTTPError as error:
    if error.code == 403 and json.load(error).get("detail") == "Invalid invite":
        sys.exit(0)
    sys.exit(f"sign-up without an invite answered {error.code}")
sys.exit("sign-up is open: an account was made without an invite")
"""


class DeployError(RuntimeError):
    pass


def _failed(command: list[str], code: int, seconds: float) -> DeployError:
    # The limiter's own message is lost where stderr is dropped, as for restic in a timer.
    why = f", its time limit ended it after {seconds:.0f} s," if code == TIMED_OUT else ""
    # Compose commands carry long paths: name the last few words.
    return DeployError(f"exit {code}{why} at: {' '.join(command[-6:])[:120]}")


@dataclass(frozen=True)
class _Pin:
    commit: str
    image: str


@dataclass(frozen=True)
class _Release:
    app: _Pin
    migrate: _Pin
    postgres: _Pin


def _docker_environment() -> dict[str, str]:
    """The shell beats --env-file in Compose, so only these reach Docker."""
    return {name: os.environ[name] for name in DOCKER_ENVIRONMENT if name in os.environ}


def _left(seconds: float) -> float:
    """The seconds, cut to what the run has left."""
    return min(seconds, max(_UNTIL[0] - time.monotonic(), 0)) if _UNTIL else seconds


def _limited(command: list[str]) -> list[str]:
    """The command under its time limit, if its step has one."""
    if command[:2] != ["docker", "compose"]:
        return command
    for word, seconds in TIME_LIMITS.items():
        if word not in command:
            continue
        if _UNTIL:
            seconds = max(int(_left(seconds or float("inf"))), MIN_STEP_SECONDS)
        if not seconds:
            return command
        return [sys.executable, "-I", "-c", LIMITER, str(seconds), *command]
    return command


def _wait(command: list[str], **options) -> tuple[int, str | bytes | None]:
    """subprocess.run, except that an exception asks a limiter to end instead of killing
    it: it then takes its container along."""
    if command[0] != sys.executable:
        done = subprocess.run(command, **options)
        return done.returncode, done.stdout
    with subprocess.Popen(command, **options) as child:
        try:
            out = child.communicate()[0]
        except BaseException:
            child.terminate()
            child.wait()
            raise
    return child.returncode, out


def _run(
    command: list[str],
    output: Path | None = None,
    stdin: Path | None = None,
    quiet: bool = False,
) -> tuple[int, str]:
    """stderr goes to the terminal; stdout is returned, or written to a private file."""
    # git and gh keep the caller's environment: a fetch may need its SSH agent.
    # Own session, so that Ctrl-C or a hang-up cannot kill a step half-way. Not git and gh:
    # they may ask for a passphrase, and nothing has changed yet when they run.
    options = {"cwd": ROOT, "stdin": subprocess.DEVNULL}
    if quiet:
        options["stderr"] = subprocess.DEVNULL
    if command[0] in ("docker", sys.executable):
        options["start_new_session"] = True
    if command[0] == "docker":
        # A command that outlives a killed script keeps the lock until it ends.
        options |= {"env": _docker_environment(), "pass_fds": tuple(_HELD)}
        command = _limited(command)
    try:
        if "ps" in command and "--all" in command:
            # A listing: its caller needs the reason it failed.
            done = subprocess.run(command, capture_output=True, text=True, **options)
            with suppress(OSError):
                sys.stderr.write(done.stderr)
            return done.returncode, done.stderr if done.returncode else done.stdout
        if stdin is not None:
            with open(stdin, "rb") as source:
                code, out = _wait(command, stdout=subprocess.PIPE, **options | {"stdin": source})
            return code, out.decode()
        if output is None:
            return _wait(command, stdout=subprocess.PIPE, text=True, **options)
        handle = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE)
        with os.fdopen(handle, "wb") as file:
            code, _ = _wait(command, stdout=file, **options)
        return code, ""
    except OSError as error:
        raise DeployError(f"cannot run {command[0]}: {error.strerror}") from None


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"Accept": "application/vnd.github+json", "User-Agent": "prod-deploy"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def _read_env(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def _read_release(path: Path) -> _Release | None:
    if not path.exists():
        return None
    values = _read_env(path)
    try:
        pins = {
            name: _Pin(values[f"{name.upper()}_COMMIT"], values[f"{name.upper()}_IMAGE"])
            for name in ("app", "migrate", "postgres")
        }
    except KeyError:
        raise DeployError(f"{path} is incomplete; restore it from your records") from None
    return _Release(**pins)


def _write_release(path: Path, release: _Release) -> None:
    lines = ["# Written by scripts/prod_deploy.py. Do not edit by hand."]
    for name in ("app", "migrate", "postgres"):
        pin: _Pin = getattr(release, name)
        lines += [f"{name.upper()}_COMMIT={pin.commit}", f"{name.upper()}_IMAGE={pin.image}"]
    # Renamed into place: a reader sees the old file or the new one.
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text("\n".join(lines) + "\n")
    scratch.replace(path)


# The mailer's own settings class, so that it cannot accept less than the mailer does. Only
# the names of bad settings are printed: a value may be a password.
MAIL_PROBE = """\
import sys
from pydantic import ValidationError
from app.mail.config import MailSettings

try:
    MailSettings()
except ValidationError as error:
    for found in error.errors():
        name = ".".join(str(part) for part in found["loc"]) or found["msg"]
        print(f"mail.env: the mailer refuses {name}", file=sys.stderr)
    sys.exit(1)
"""


class _Stop:
    """A stop signal becomes a failed step, so that the usual way back runs."""

    def __init__(self, state: Path) -> None:
        self.log = state / "deploy.log"
        self.pending = ""
        self.stopped = ""
        self.holding = False

    def __call__(self, number: int, frame: object) -> None:
        self.pending = signal.Signals(number).name
        if number == signal.SIGHUP:
            # The terminal is gone: writing to it would fail the commands still to run.
            log = os.open(self.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, PRIVATE_FILE)
            os.dup2(log, 1)
            os.dup2(log, 2)
        with suppress(OSError):
            os.write(2, f"{self.pending}: finishing the current step first\n".encode())

    def ignore(self) -> None:
        """From here on the way back runs to its end."""
        for number in STOP_SIGNALS:
            signal.signal(number, signal.SIG_IGN)
        self.stopped, self.pending = self.stopped or self.pending, ""

    @contextmanager
    def held(self) -> Iterator[None]:
        """A stop waits until a step that must not be skipped is done."""
        self.holding = True
        try:
            yield
        finally:
            self.holding = False

    def check(self) -> None:
        if self.pending and not self.holding:
            self.ignore()
            raise DeployError(f"stopped by {self.stopped}")


@contextmanager
def _stop_signals(stop: _Stop) -> Iterator[None]:
    before = [signal.signal(number, stop) for number in STOP_SIGNALS]
    # `nohup` asks for a hang-up to be ignored.
    if before[STOP_SIGNALS.index(signal.SIGHUP)] == signal.SIG_IGN:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        yield
    finally:
        for number, handler in zip(STOP_SIGNALS, before, strict=True):
            signal.signal(number, handler)


class _Deployer:
    def __init__(self, config: Path, run: _Runner, fetch: _Fetcher, project: str) -> None:
        self.run, self.fetch = run, fetch
        self.config, self.project = config, project
        self.stack = STACK
        try:
            env = _read_env(config / "prod.env")
            self.domain, self.state = env["DOMAIN"], Path(env["PROD_STATE_DIR"])
        except (OSError, KeyError):
            raise DeployError("prod.env not found: run scripts/init_prod_env.py first") from None
        self.stop = _Stop(self.state)
        self.switching = False
        # What a rerun did to a stopped edge before its own work, for the last message.
        self.recovery = ""
        self.current = self.state / "release.env"
        self.candidate = self.state / "release.next.env"

    # Commands

    def _ok(self, command: list[str], output: Path | None = None, stdin: Path | None = None) -> str:
        self.stop.check()
        extra = () if stdin is None else (stdin,)
        started = time.monotonic()
        code, text = self.run(command, output, *extra)
        if code:
            self.stop.check()
            raise _failed(command, code, time.monotonic() - started)
        return text

    def _code(self, command: list[str]) -> int:
        """For a command whose failure is an answer: git and openssl."""
        self.stop.check()
        code, _ = self.run(command, None)
        self.stop.check()
        return code

    def _command(self, release: Path, *arguments: str) -> list[str]:
        command = ["docker", "compose", "--project-name", self.project]
        command += ["--env-file", str(self.config / "prod.env"), "--env-file", str(release)]
        return [*command, "-f", str(self.stack), *arguments]

    def _compose(self, release: Path, *arguments: str) -> str:
        return self._ok(self._command(release, *arguments))

    def _containers(self, release: Path, service: str) -> list[str]:
        """The service's own containers: not those of `compose run`."""
        # Told apart by name, as in prod_status.py: a one-off can be gone before a second
        # question about it.
        listed = ["ps", "--all", "--format", "{{.ID}} {{.Name}}", service]
        found = [line.split() for line in self._listing(release, listed).splitlines()]
        return [ident for ident, name in found if f"-{service}-run-" not in name]

    def _listing(self, release: Path, arguments: list[str]) -> str:
        """Asked again only for a container that vanished: any other error is a failure."""
        command = self._command(release, *arguments)
        started = time.monotonic()
        for tried in range(1, LIST_TRIES + 1):
            self.stop.check()
            code, text = self.run(command, None)
            if not code:
                return text
            if VANISHED not in text or tried == LIST_TRIES:
                break
        self.stop.check()
        raise _failed(command, code, time.monotonic() - started)

    def _is_ancestor(self, older: str, newer: str) -> bool:
        return self._code(["git", "merge-base", "--is-ancestor", older, newer]) == 0

    # Checks

    def _check_gh(self) -> None:
        """Images are verified with it, so an old one must fail before any step."""
        try:
            text = self._ok(["gh", "--version"])
        except DeployError as error:
            raise DeployError(f"{error}. {GH_NEEDED}") from None
        found = re.match(r"gh version (\d+)\.(\d+)", text)
        if not found or (int(found[1]), int(found[2])) < MIN_GH:
            raise DeployError(GH_NEEDED)

    def _check_host(self) -> None:
        self._check_gh()
        for name, command, minimum in (
            ("Docker Engine", ["docker", "version", "--format", "{{.Server.Version}}"], MIN_ENGINE),
            ("Docker Compose", ["docker", "compose", "version", "--short"], MIN_COMPOSE),
        ):
            found = re.match(r"v?(\d+)\.(\d+)", self._ok(command).strip())
            if not found or (int(found[1]), int(found[2])) < minimum:
                raise DeployError(f"{name} {minimum[0]}.{minimum[1]} or newer is needed")
        if shutil.disk_usage(self.state).free < MIN_FREE_BYTES:
            raise DeployError("less than 5 GiB free for images and backups")
        for name in ("prod.env", "openai.env", "mail.env"):
            path = self.config / name
            if not path.is_file() or stat.S_IMODE(path.stat().st_mode) != PRIVATE_FILE:
                raise DeployError(f"{path} must exist with mode 600")
        self._check_certificate()
        if not _read_env(self.config / "openai.env").get("OPENAI_API_KEY"):
            raise DeployError("add OPENAI_API_KEY to openai.env")
        self._check_mail()

    def _check_mail(self) -> None:
        """A mailer with bad settings only restarts forever: refuse before deploying."""
        # The names live with the template, next to this script.
        setup = run_path(str(Path(__file__).with_name("init_prod_env.py")))
        if unknown := setup["unknown_mail_names"]((self.config / "mail.env").read_text()):
            raise DeployError(f"mail.env has unknown settings: {', '.join(unknown)}")
        mail = _read_env(self.config / "mail.env")
        for name in ("SMTP_HOST", "SMTP_FROM"):
            if not mail.get(name):
                raise DeployError(f"add {name} to mail.env")
        # The same limits as app/mail/config.py. A value is never repeated: see above.
        if not ADDRESS.fullmatch(mail["SMTP_FROM"]):
            raise DeployError("SMTP_FROM in mail.env must be a plain address, without quotes")
        port = mail.get("SMTP_PORT", "587")
        if not (port.isascii() and port.isdigit() and 1 <= int(port) <= 65535):
            raise DeployError("SMTP_PORT in mail.env must be a number from 1 to 65535")
        for name, default, limit in (
            ("SMTP_TIMEOUT_SECONDS", "10", 30),
            ("MAIL_POLL_SECONDS", "2", 60),
        ):
            try:
                seconds = float(mail.get(name, default))
            except ValueError:
                seconds = 0.0
            # A NaN fails every comparison, so it is refused too.
            if not 0 < seconds <= limit:
                raise DeployError(f"{name} in mail.env must be above 0 and at most {limit}")
        for name in ("SMTP_USERNAME", "SMTP_PASSWORD"):
            if not mail.get(name, "").isascii():
                raise DeployError(f"{name} in mail.env must be ASCII")
        if bool(mail.get("SMTP_USERNAME")) != bool(mail.get("SMTP_PASSWORD")):
            raise DeployError("set both SMTP_USERNAME and SMTP_PASSWORD in mail.env, or neither")
        if mail.get("SMTP_SECURITY", "starttls") not in ("starttls", "tls"):
            raise DeployError("SMTP_SECURITY in mail.env must be starttls or tls")
        link = mail.get("EMAIL_LINK_BASE_URL")
        if link and not link.startswith("https://"):
            raise DeployError("EMAIL_LINK_BASE_URL in mail.env must start with https://")

    def _check_certificate(self) -> None:
        """The smoke test at the end needs a real certificate: find out before changing."""
        certificate = str(self.state / "tls" / "edge.pem")
        issue = "sudo python3 scripts/prod_certs.py issue --agree-tos"
        command = ["openssl", "x509", "-noout", "-in", certificate]
        # The issuer first: the one-day placeholder would also fail the expiry check.
        if "placeholder" in self._ok([*command, "-issuer"]):
            raise DeployError(f"no certificate yet: run {issue}")
        if self._code([*command, "-checkend", "86400"]):
            raise DeployError(f"the certificate ends within a day: run {issue}")
        # Browsers, and the smoke test, refuse a staging or test certificate.
        if self._code(["openssl", "verify", "-untrusted", certificate, certificate]):
            raise DeployError(
                "this server does not trust the certificate (a staging one?): "
                f"run {issue} --replace"
            )

    def _check_commit(self, commit: str) -> None:
        self._ok(["git", "fetch", "--quiet", "origin", "main"])
        found = FLOOR_LINE.search(self._ok(["git", "show", "origin/main:scripts/prod_deploy.py"]))
        if not found or not found[1]:
            raise DeployError("no first release is set on main, so nothing may run yet")
        if not self._is_ancestor(commit, "origin/main"):
            raise DeployError("the commit is not on main")
        if not self._is_ancestor(found[1], commit):
            raise DeployError("the commit is older than the first release allowed to run")

    def _check_checkout(self, commit: str) -> None:
        if self._ok(["git", "rev-parse", "HEAD"]).strip() != commit:
            raise DeployError("check out the commit first: git checkout --detach <commit>")
        if self._ok(["git", "status", "--porcelain", "--untracked-files=no"]).strip():
            raise DeployError("the checkout has local changes")

    # Images

    def _verified(self, image: str, commit: str) -> _Pin:
        """The digest tagged for this commit, proven to be built from it by CI on main."""
        inspect = ["docker", "buildx", "imagetools", "inspect", f"{image}:sha-{commit}"]
        digest = self._ok([*inspect, "--format", "{{.Manifest.Digest}}"]).strip()
        if not DIGEST.fullmatch(digest):
            raise DeployError(f"no digest for {image}:sha-{commit}")
        try:
            records = json.loads(self.fetch(ATTESTATIONS + digest))["attestations"]
            bundles = [record["bundle"] for record in records if record["bundle"]]
        except (OSError, ValueError, KeyError, TypeError):
            raise DeployError(f"cannot read the signed build record of {image}") from None
        if not bundles:
            raise DeployError(f"no signed build record for {image}@{digest}")
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as file:
            file.write("".join(json.dumps(bundle) + "\n" for bundle in bundles))
            file.flush()
            command = ["gh", "attestation", "verify", f"oci://{image}@{digest}"]
            command += ["--repo", REPOSITORY, "--bundle", file.name]
            command += ["--signer-workflow", WORKFLOW, "--source-ref", "refs/heads/main"]
            command += ["--source-digest", commit, "--deny-self-hosted-runners"]
            self._ok(command)
        return _Pin(commit, f"{image}@{digest}")

    def _prepare(self, release: _Release) -> None:
        """Pull the candidate and check the app knows every protective setting."""
        _write_release(self.candidate, release)
        self._compose(self.candidate, "--profile", "ops", "pull", "--quiet")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "release-check")
        probe = ["run", "--rm", "--no-deps", "mailer", "python", "-c", MAIL_PROBE]
        try:
            self._compose(self.candidate, *probe)
        except DeployError:
            # A stop stays a stop.
            if self.stop.stopped:
                raise
            raise DeployError(
                "the mailer would not start with mail.env: nothing is changed"
            ) from None

    # Changes

    def _up(self, release: Path, *arguments: str) -> None:
        # Always --no-deps: an old image cannot run `alembic upgrade` on a newer schema.
        limit = ["--wait", "--wait-timeout", str(WAIT_SECONDS)]
        self._compose(release, "up", *limit, "--detach", *arguments)

    def _database_runs(self, release: Path) -> bool:
        return bool(self._compose(release, "ps", "--status", "running", "--quiet", "db").strip())

    def _would_recreate(self, release: Path) -> list[str]:
        """The stores whose container differs from what this release describes."""
        label = '{{index .Config.Labels "com.docker.compose.config-hash"}}'
        changed = []
        for service in STORES:
            containers = self._containers(release, service)
            if not containers:
                continue
            wanted = self._compose(release, "config", "--hash", service).split()[-1]
            if any(
                self._ok(["docker", "inspect", "--format", label, container]).strip() != wanted
                for container in containers
            ):
                changed.append(service)
        return changed

    def _back_up(self, release: Path, commit: str) -> None:
        folder = self.state / "backups"
        folder.mkdir(mode=PRIVATE_DIR, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        target = folder / f"before-{stamp}-{commit[:12]}.dump"
        command = self._command(release, *EXEC, "db", "pg_dump", "-U", "app", "-Fc", "app")
        # Named only when complete: a cut one is never counted or restored.
        for left in folder.glob("*.partial"):
            left.unlink()
        partial = target.with_name(target.name + ".partial")
        # Private before the first byte: it holds every account.
        partial.touch(mode=PRIVATE_FILE)
        try:
            self._ok(command, partial)
            if not partial.stat().st_size:
                raise DeployError("the backup is empty")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        for old in sorted(folder.glob("before-*.dump"))[:-KEPT_BACKUPS]:
            old.unlink()

    def _check_running(self, release: Path) -> None:
        """What runs must be what was verified: the reference and the content behind it."""
        pins = _read_release(release)
        for service in (*APP_SERVICES, "db"):
            image = pins.postgres.image if service == "db" else pins.app.image
            content = self._ok(["docker", "image", "inspect", "--format", "{{.Id}}", image])
            expected = [image, content.strip()]
            containers = self._containers(release, service)
            inspect = ["docker", "inspect", "--format", "{{.Config.Image}} {{.Image}}"]
            if not containers or any(
                self._ok([*inspect, container]).split() != expected for container in containers
            ):
                raise DeployError(f"{service} does not run the verified image")

    def _states(self, release: Path) -> dict[str, list[str]]:
        inspect = ["docker", "inspect", "--format", "{{.State.Status}} {{.RestartCount}}"]
        return {
            f"{service} {container}": self._ok([*inspect, container]).split()
            for service in ("edge", *APP_SERVICES, *STORES)
            for container in self._containers(release, service)
        }

    def _check_stable(self, release: Path) -> None:
        """`up --wait` is content with a service that starts, dies and starts again."""
        before = self._states(release)
        self._ok(["sleep", str(SETTLE_SECONDS)])
        for name, state in self._states(release).items():
            if state[0] != "running" or state != before.get(name):
                service = name.split()[0]
                raise DeployError(f"{service} keeps restarting: read `docker logs` of it")

    @property
    def marker(self) -> Path:
        return self.state / EDGE_STOPPED

    def _stop(self, release: Path, *services: str) -> None:
        # Written first: a kill between the two must not leave a stopped edge unmarked.
        self.marker.touch()
        self._compose(release, "stop", *services)

    def _serve(self, release: Path) -> None:
        """Behind a stopped edge: start the app and probe sign-up. Then open and test."""
        self._stop(release, "edge")
        self._up(release, "--no-deps", *APP_SERVICES)
        self._check_running(release)
        self._compose(release, *EXEC, "api", "python", "-c", SIGNUP_PROBE)
        # Recreated: a checkout replaces the config file the old container still holds.
        self._up(release, "--force-recreate", "--no-deps", "edge")
        script = self.stack.parent / "scripts" / "prod_smoke.py"
        self._ok([sys.executable, str(script), "--domain", self.domain])
        self.marker.unlink(missing_ok=True)

    def _take_offline(self) -> str:
        """Stop the edge and the app; says what happened."""
        try:
            self._stop(self.candidate, "edge", *APP_SERVICES)
        except DeployError as error:
            return f"could not stop the site ({error}): stop it by hand now"
        return "the site is offline"

    def _files_of(self, commit: str) -> Path:
        """This release's Compose and edge files, kept in the state folder."""
        folder = self.state / "releases" / commit
        for name in RELEASE_FILES:
            show = ["git", "show", f"{commit}:{name}"]
            if name not in SERVING_FILES and self._code(["git", "cat-file", "-e", show[2]]):
                continue
            content = self._ok(show)
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            # Renamed into place: a cut write never looks like a saved file.
            scratch = target.with_name(target.name + ".tmp")
            scratch.write_text(content)
            scratch.chmod(PUBLIC_FILE)
            scratch.replace(target)
        return folder / STACK.name

    def _switch(self) -> None:
        """Serve the candidate; on failure go back to what release.env records."""
        # Fetched before anything is stopped: a failure here must change nothing.
        running = _read_release(self.current)
        candidate = self.stack
        previous = self._files_of(running.app.commit) if running else candidate
        self.switching = True
        try:
            self._serve(self.candidate)
            self._check_stable(self.candidate)
        except DeployError as error:
            self.stop.ignore()
            if not self.current.exists():
                outcome = self._take_offline()
                raise DeployError(f"{error}. Nothing to go back to: {outcome}") from None
            try:
                self.stack = previous
                self._serve(self.current)
            except DeployError as again:
                self.stack = candidate
                outcome = self._take_offline()
                raise DeployError(f"{error}. Going back failed too ({again}): {outcome}") from None
            try:
                self._check_stable(self.current)
            except DeployError as again:
                # The site answers: taking it offline would help nobody.
                raise DeployError(
                    f"{error}. The previous app is running again, but {again}"
                ) from None
            raise DeployError(f"{error}. The previous app is running again") from None
        self.candidate.replace(self.current)
        self._point_current(self.stack.parent)

    def _point_current(self, release: Path) -> None:
        """<state>/current: the saved files of what runs, renamed into place.

        A release older than the timers keeps the link on the newer scripts."""
        if not (release / "scripts" / "prod_status.py").exists():
            return
        scratch = self.state / "current.tmp"
        scratch.unlink(missing_ok=True)
        scratch.symlink_to(release.relative_to(self.state))
        scratch.replace(self.state / "current")

    def _by_hand(self, release: Path, *arguments: str) -> str:
        """A command for the operator's shell, which must not add its own variables."""
        clean = ["sudo", "env", "-i", *(f"{k}={v}" for k, v in _docker_environment().items())]
        return shlex.join([*clean, *self._command(release, *arguments)])

    def _database_repair(self, running: _Release) -> str:
        """Puts the recorded database image back."""
        stack, self.stack = self.stack, self._files_of(running.app.commit)
        wait = ["--wait", "--wait-timeout", str(WAIT_SECONDS)]
        command = self._by_hand(self.current, "up", *wait, "--detach", "--no-deps", "db")
        self.stack = stack
        return command

    def _off_pin(self, running: _Release, *also: str) -> str:
        """The image of a database that is neither on its pin nor on one of `also`."""
        inspect = ["docker", "inspect", "--format", "{{.Config.Image}}"]
        for container in self._containers(self.current, "db"):
            image = self._ok([*inspect, container]).strip()
            if image not in (running.postgres.image, *also):
                return image
        return ""

    def _unchanged(self) -> str:
        return self.recovery or "Nothing was changed"

    def _check_database(self, running: _Release, *also: str) -> None:
        """A database off its pin fails every later check, on the way back too: find it now."""
        if image := self._off_pin(running, *also):
            raise DeployError(
                f"the database runs {image}, not the recorded {running.postgres.image}. "
                f"{self._unchanged()}. Repair: {self._database_repair(running)}"
            )

    def _recover(self) -> None:
        """A killed run left the edge stopped: serve the recorded release before anything
        that needs GitHub, the registry, disk space or the certificate check.

        A running site (edge and app) is left alone, whatever the marker says, and so is a
        database off its pin: the checks that follow report it with nothing stopped.
        """
        running = _read_release(self.current)
        if not self.marker.exists() or not running:
            return
        candidate = self.stack
        try:
            self.stack = self._files_of(running.app.commit)
            up = ["ps", "--status", "running", "--quiet"]
            if all(self._compose(self.current, *up, name).strip() for name in ("edge", "api")):
                _say(
                    "The site is running, but was stopped on purpose earlier: leaving it "
                    "open. The running release was not checked since.",
                    sys.stderr,
                )
                return
            if self._off_pin(running):
                return
            _say("The edge was left stopped: starting the recorded release first.", sys.stdout)
            self._open_recorded()
        finally:
            self.stack = candidate

    def _open_recorded(self) -> None:
        try:
            self._serve(self.current)
        except DeployError as error:
            # It may have opened the edge before failing. No signal may skip the closing.
            with self.stop.held():
                self._close_after(error)
            self.recovery = "The site is offline: the recorded release could not be served"
            _say(f"The recorded release could not be served: {error}", sys.stderr)
            self.stop.check()
            if self.stop.stopped:
                raise
        else:
            self.recovery = "The recorded release was started first; nothing else was changed"

    def _close_after(self, error: DeployError) -> None:
        try:
            self._stop(self.current, "edge")
        except DeployError as second:
            stop = self._by_hand(self.current, "stop", "edge")
            raise DeployError(
                f"the recorded release could not be served ({error}), and the edge could "
                f"not be stopped ({second}): stop the site by hand now: {stop}"
            ) from None

    def deploy(self, commit: str, options: argparse.Namespace) -> None:
        self._recover()
        self._check_commit(commit)
        self._check_checkout(commit)
        self._check_host()
        running = _read_release(self.current)
        self.stack = self._files_of(commit)
        if running and not self._is_ancestor(running.migrate.commit, commit):
            raise DeployError("older than the database schema: use rollback")
        if running and not self._database_runs(self.current):
            self.stack = self._files_of(running.app.commit)
            wait = ["--wait", "--wait-timeout", str(WAIT_SECONDS)]
            start = self._by_hand(self.current, "up", *wait, "--detach", "--no-deps", "db")
            raise DeployError(
                f"the database is not running, so it cannot be dumped. Start: {start}"
            )

        app = self._verified(IMAGE, commit)
        if running and not options.postgres:
            database = running.postgres
        else:
            database = self._verified(POSTGRES_IMAGE, commit)
        if running:
            # The image this run moves to is allowed: running it again is a repair.
            self._check_database(running, database.image)
        release = _Release(app=app, migrate=app, postgres=database)
        self._prepare(release)

        # Dumped from the database that is running, before anything is started. A first
        # install has one only if an earlier attempt was stopped.
        dumped = self.current if running else self.candidate
        if running or self._database_runs(dumped):
            self._back_up(dumped, commit)
        if not options.recreate_stores and (changed := self._would_recreate(self.candidate)):
            raise DeployError(
                f"this release would recreate {', '.join(changed)}, which restarts them. "
                f"{self._unchanged()}. Run again with --recreate-stores"
            )
        try:
            self._up(self.candidate, "--no-deps", "db")
        except DeployError as error:
            if not running or database == running.postgres:
                raise
            repair = self._database_repair(running)
            raise DeployError(f"{error}. Put the recorded database back: {repair}") from None
        if running:
            # The database now runs this image: a later deploy must not move it back.
            running = replace(running, postgres=database)
            _write_release(self.current, running)
        self._up(self.candidate, "--no-deps", "redis", "kafka")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "topic-init")
        self._compose(self.candidate, "run", "--rm", "--no-deps", "migrate")
        if running:
            # The schema has moved, whatever happens to the app.
            _write_release(self.current, replace(release, app=running.app))
        self._switch()

    def rollback(self, commit: str) -> None:
        self._recover()
        self._check_commit(commit)
        self._check_checkout(commit)
        self._check_host()
        running = _read_release(self.current)
        if not running:
            raise DeployError("nothing is deployed")
        # The recorded commit itself: repairs a switch that a kill left half-way.
        if not self._is_ancestor(commit, running.app.commit):
            raise DeployError("rollback goes to the recorded app or an older commit")
        self._check_database(running)
        self.stack = self._files_of(commit)
        self._prepare(replace(running, app=self._verified(IMAGE, commit)))
        self._switch()


@contextmanager
def _one_at_a_time(state: Path) -> Iterator[None]:
    with open(state / "deploy.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DeployError(
                "another deploy or certificate run holds the lock, "
                "or a command of a killed one is still running"
            ) from None
        _HELD.append(lock.fileno())
        try:
            yield
        finally:
            _HELD.remove(lock.fileno())


def _say(line: str, stream: TextIO) -> None:
    # After a hang-up the terminal is gone.
    with suppress(OSError):
        print(line, file=stream, flush=True)


def main(
    argv: list[str],
    run: _Runner = _run,
    fetch: _Fetcher = _fetch,
    project: str = PROJECT,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    actions = parser.add_subparsers(dest="action", required=True)
    deploy = actions.add_parser("deploy")
    deploy.add_argument("commit")
    deploy.add_argument("--postgres", action="store_true", help="also move the database image")
    deploy.add_argument(
        "--recreate-stores",
        action="store_true",
        help="allow db, redis or kafka to be recreated",
    )
    actions.add_parser("rollback").add_argument("commit")
    args = parser.parse_args(argv)
    deployer = None
    try:
        if not COMMIT.fullmatch(args.commit):
            raise DeployError("give the full 40-character commit")
        deployer = _Deployer(args.config_dir, run, fetch, project)
        with _one_at_a_time(deployer.state), _stop_signals(deployer.stop):
            if args.action == "deploy":
                deployer.deploy(args.commit, args)
            else:
                deployer.rollback(args.commit)
    except (DeployError, OSError) as error:
        _say(f"FAIL: {error}", sys.stderr)
        recovery = deployer.recovery if deployer and not deployer.switching else ""
        if recovery:
            _say(f"{recovery}.", sys.stderr)
        elif deployer and deployer.stop.stopped and not deployer.switching:
            _say("The running app was not changed.", sys.stderr)
        offline = "offline" in str(error) + recovery or "by hand now" in str(error)
        if deployer and (deployer.stop.stopped or offline):
            again = f"sudo python3 scripts/prod_deploy.py {shlex.join(argv)}"
            _say(f"Run again: {again}", sys.stderr)
        return 1
    _say(f"DONE: {args.action} {args.commit}", sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
