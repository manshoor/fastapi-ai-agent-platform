"""The runner side of the rehearsal: certificates, the local registry, releases, and the
one fake inside the production scripts.

Images are served as ghcr.io by a registry on this runner, so the scripts resolve, pull
and check digests as on a server. Only the signature check cannot be real for a commit
that was never published: `gh attestation verify` and the download of its records.

Python 3.12, standard library only.
"""

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
WORK = Path("/var/lib/rehearsal")
CERTS = WORK / "certs"
CONFIG_DIR = Path("/etc/fastapi")
STATE_DIR = Path("/var/lib/fastapi")
PROJECT = "fastapi-prod"
DOMAIN = "app.rehearsal.test"
MAIL_HOST = "mail.rehearsal.test"
SENDER = "app@example.com"
SMTP_USER = "rehearsal"

REGISTRY_NAME = "ghcr.io"
REGISTRY_IP = "10.98.0.5"
REGISTRY_SUBNET = "10.98.0.0/24"
REGISTRY_IMAGE = (
    "registry:3.1.1@sha256:325b4b29b041e82803abeb703e201655e4e23ab83264ec1a7c9ddb0a5b14a6e0"
)
REPOSITORY = "manshoor/fastapi-ai-agent-platform"
IMAGE = f"{REGISTRY_NAME}/{REPOSITORY}"
ATTESTATIONS = f"https://api.github.com/repos/{REPOSITORY}/attestations/"
# The tags the `image` job saves.
APP = "fastapi-ai-agent-platform:ci"
POSTGRES = "fastapi-ai-agent-platform-postgres:ci"
# A published main commit: its signature is checked for real.
PUBLISHED = "64879841fa62c5938b0936bd0cdffc7d9c337699"
# As prod_deploy.py itself reads it.
FLOOR = re.compile(r'^FIRST_RELEASE = "([0-9a-f]{40}|)"$', re.MULTILINE)
REPOSITORY_DIR = WORK / "restic-repo"
OVERLAYS = {
    "compose.prod.yaml": WORK / "compose.rehearsal.yaml",
    "compose.restore-test.yaml": WORK / "compose.restore-test.rehearsal.yaml",
}
DAYS = "2"
SERVER_PYTHON = (3, 12)
# Go programs, the Docker daemon among them, keep /etc/hosts for 5 seconds.
HOSTS_CACHE_SECONDS = 6

# Every generated secret, so that nothing printed can hold one.
SECRETS: set[str] = set()


class RehearsalError(RuntimeError):
    pass


class Signature(Enum):
    ACCEPTED = 0
    REFUSED = 1


def check_runner(environment: dict, uid: int) -> None:
    """It edits /etc/hosts and the trust store: only on a throwaway GitHub machine."""
    hosted = environment.get("RUNNER_ENVIRONMENT") == "github-hosted"
    if environment.get("GITHUB_ACTIONS") != "true" or not hosted:
        raise RehearsalError("the rehearsal runs only on a GitHub-hosted runner")
    if uid != 0:
        raise RehearsalError("the rehearsal needs root")


def check_untouched(config: Path) -> None:
    """A machine that already has a server's configuration is never rehearsed on."""
    if config.exists():
        raise RehearsalError(f"{config} exists: this is not a fresh machine")


def set_floor(text: str, commit: str) -> str:
    """prod_deploy.py's text with `commit` as FIRST_RELEASE, whatever main has there."""
    found, count = FLOOR.subn(f'FIRST_RELEASE = "{commit}"', text)
    if count != 1:
        raise RehearsalError("scripts/prod_deploy.py has no FIRST_RELEASE line")
    return found


def check_python(version: tuple) -> None:
    """The server scripts run on the server's own Python, Ubuntu 24.04's."""
    if tuple(version[:2]) != SERVER_PYTHON:
        raise RehearsalError(f"this Python is {version[0]}.{version[1]}, not the server's 3.12")


def secret(value: str) -> str:
    """Remember a secret and ask GitHub to mask it."""
    SECRETS.add(value)
    print(f"::add-mask::{value}", flush=True)
    return value


def new_secret() -> str:
    return secret(secrets.token_hex(24))


def scrub(text: str) -> str:
    for value in sorted(SECRETS, key=len, reverse=True):
        text = text.replace(value, "***")
    return text


def sh(*command: str, stdin: str | None = None, cwd: Path | None = None) -> str:
    """Run a command; on failure name it and show the end of its errors, scrubbed."""
    done = subprocess.run(command, input=stdin, cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        tail = scrub(done.stderr[-2000:])
        raise RehearsalError(f"exit {done.returncode} at: {' '.join(command[:6])}\n{tail}")
    return done.stdout


# The fake inside the production scripts


def fake_fetch(url: str) -> bytes:
    if not url.startswith(ATTESTATIONS):
        raise RehearsalError(f"unexpected address: {url}")
    return json.dumps({"attestations": [{"bundle": {"rehearsal": True}}]}).encode()


def with_overlay(command: list[str]) -> list[str]:
    """The scripts name one Compose file: the rehearsal's goes right after it."""
    if command[:2] != ["docker", "compose"] or "-f" not in command:
        return command
    at = command.index("-f") + 2
    overlay = OVERLAYS.get(Path(command[at - 1]).name)
    if overlay is None:
        return command
    return [*command[:at], "-f", str(overlay), *command[at:]]


def faked_run(real: Callable, signature: Signature, log: list | None = None) -> Callable:
    """The script's own runner, except that `gh attestation verify` is answered here."""

    def run(command: list[str], output: Path | None = None, *rest):
        if command[:3] == ["gh", "attestation", "verify"]:
            return signature.value, ""
        code, said = real(with_overlay(command), output, *rest)
        if log is not None:
            log.append((command, code))
        return code, said

    return run


@contextmanager
def captured_errors() -> Iterator[list[str]]:
    """What commands write to stderr meanwhile; shown, scrubbed, afterwards."""
    found: list[str] = []
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile("w+") as file:
        os.dup2(file.fileno(), 2)
        try:
            yield found
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            file.seek(0)
            found.append(file.read())
            print(scrub(found[0]), end="", file=sys.__stderr__, flush=True)


@contextmanager
def with_token(token: str) -> Iterator[None]:
    """Every urllib request made inside carries the token, the scripts' own ones too.

    GitHub limits requests without one per address, and runners share addresses.
    """
    opener = urllib.request.build_opener()
    opener.addheaders = [("Authorization", f"Bearer {token}")]
    urllib.request.install_opener(opener)
    # For `gh`, which takes it from the environment.
    os.environ["GH_TOKEN"] = token
    try:
        yield
    finally:
        # The next request builds the default again, without the token.
        urllib.request.install_opener(None)
        os.environ.pop("GH_TOKEN", None)


# Certificates and names


def _openssl(*arguments: str) -> None:
    sh("openssl", *arguments)


def _new_key(name: str) -> list[str]:
    key = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"]
    return [*key, "-keyout", str(CERTS / f"{name}.key"), "-subj", f"/CN={name}"]


def web_sockets() -> str:
    """Who holds port 80 or 443 on the runner, in any state."""
    ports = "( sport = :80 or sport = :443 )"
    command = ["ss", "--no-header", "--tcp", "--udp", "--all", "--numeric", "--processes", ports]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip() or "nobody"


def make_authority() -> None:
    """The test CA, and a server certificate for each fake."""
    CERTS.mkdir(parents=True, exist_ok=True)
    WORK.chmod(0o755)
    ca, ca_key = str(WORK / "ca.pem"), str(CERTS / "ca.key")
    constraints = ["-addext", "basicConstraints=critical,CA:TRUE"]
    constraints += ["-addext", "keyUsage=critical,keyCertSign,cRLSign"]
    _openssl("req", "-x509", "-days", DAYS, *_new_key("ca"), "-out", ca, *constraints)

    for name, host in (("registry", REGISTRY_NAME), ("mail", MAIL_HOST), ("pebble", "pebble")):
        request = str(CERTS / f"{name}.csr")
        _openssl("req", "-new", *_new_key(name), "-out", request)
        # Strict clients (the app's Python 3.13) want each of these.
        extensions = CERTS / f"{name}.ext"
        extensions.write_text(
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
            f"extendedKeyUsage=serverAuth\nsubjectAltName=DNS:{host}\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid\n"
        )
        sign = ["x509", "-req", "-days", DAYS, "-in", request, "-CA", ca, "-CAkey", ca_key]
        sign += ["-CAcreateserial", "-extfile", str(extensions)]
        _openssl(*sign, "-out", str(CERTS / f"{name}.pem"))

    # Throwaway keys that containers of other users must read.
    for path in [*CERTS.iterdir(), WORK / "ca.pem"]:
        path.chmod(0o644)


def trust(certificate: Path, name: str) -> None:
    shutil.copy(certificate, f"/usr/local/share/ca-certificates/{name}.crt")
    sh("update-ca-certificates")


def add_host(address: str, name: str) -> None:
    with open("/etc/hosts", "a") as hosts:
        hosts.write(f"{address} {name}\n")


def remove_host(name: str) -> None:
    path = Path("/etc/hosts")
    lines = [line for line in path.read_text().splitlines() if name not in line.split()[1:]]
    path.write_text("\n".join(lines) + "\n")


def prepare_files() -> None:
    """What the overlay mounts."""
    make_authority()
    for overlay in OVERLAYS.values():
        shutil.copy(FOLDER / overlay.name, overlay)
    REPOSITORY_DIR.mkdir(mode=0o700, exist_ok=True)
    password = new_secret()
    (CERTS / "smtp-auth").write_text(f"{SMTP_USER}:{password}\n")
    (CERTS / "smtp-auth").chmod(0o644)
    (WORK / "smtp-password").write_text(password)
    (WORK / "smtp-password").chmod(0o600)
    pebble = {"listenAddress": "0.0.0.0:14000", "managementListenAddress": "0.0.0.0:15000"}
    pebble |= {"certificate": "/certs/pebble.pem", "privateKey": "/certs/pebble.key"}
    pebble |= {"httpPort": 80, "tlsPort": 443}
    (CERTS / "pebble.json").write_text(json.dumps({"pebble": pebble}))
    (CERTS / "pebble.json").chmod(0o644)


def pull_fakes() -> None:
    """Before ghcr.io points here: afterwards it has only the release images."""
    text = (FOLDER / "compose.rehearsal.yaml").read_text()
    for reference in re.findall(r"image: (\S+@sha256:[0-9a-f]{64})", text):
        sh("docker", "pull", "--quiet", reference)


def start_registry() -> None:
    trust(WORK / "ca.pem", "rehearsal")
    docker_trust = Path("/etc/docker/certs.d") / REGISTRY_NAME
    docker_trust.mkdir(parents=True, exist_ok=True)
    shutil.copy(WORK / "ca.pem", docker_trust / "ca.crt")

    sh("docker", "network", "create", "--subnet", REGISTRY_SUBNET, "rehearsal-registry")
    run = ["docker", "run", "--detach", "--name", "rehearsal-registry"]
    run += ["--network", "rehearsal-registry", "--ip", REGISTRY_IP]
    run += ["--volume", f"{CERTS}:/certs:ro", "--env", "REGISTRY_HTTP_ADDR=:443"]
    run += ["--env", "REGISTRY_HTTP_TLS_CERTIFICATE=/certs/registry.pem"]
    run += ["--env", "REGISTRY_HTTP_TLS_KEY=/certs/registry.key"]
    sh(*run, REGISTRY_IMAGE)
    add_host(REGISTRY_IP, REGISTRY_NAME)
    retry = ["--retry", "20", "--retry-delay", "1", "--retry-all-errors"]
    sh("curl", "--fail", "--silent", "--show-error", *retry, f"https://{REGISTRY_NAME}/v2/")
    # curl reads the file anew. A push right away could still go to the real ghcr.io.
    time.sleep(HOSTS_CACHE_SECONDS)


# Releases: commits in a throwaway repository, and their images


class Releases:
    """A clone whose local `origin` has a `main` with the releases to deploy.

        first - upgrade - open_signup - bad_migration - next - main (sets FIRST_RELEASE)

    The release commits are empty, so every script in them is the code under test.
    """

    NAMES = ("first", "upgrade", "open_signup", "bad_migration", "next")

    def __init__(self, checkout: Path) -> None:
        self.work = WORK / "checkout"
        origin = WORK / "origin.git"
        # Root reads a checkout that the runner's user owns.
        sh("git", "config", "--global", "--add", "safe.directory", "*")
        sh("git", "clone", "--quiet", "--bare", str(checkout), str(origin))
        sh("git", "clone", "--quiet", str(origin), str(self.work))

        self.commits = {name: self._commit(name) for name in self.NAMES}
        self._set_floor(self.commits["first"])
        sh("git", "push", "--quiet", "--force", "origin", "HEAD:refs/heads/main", cwd=self.work)

    def _commit(self, message: str) -> str:
        identity = ["-c", "user.name=rehearsal", "-c", "user.email=rehearsal@example.com"]
        options = ["commit", "--quiet", "--allow-empty", "--all", "--message", message]
        sh("git", *identity, *options, cwd=self.work)
        return sh("git", "rev-parse", "HEAD", cwd=self.work).strip()

    def _set_floor(self, commit: str) -> None:
        script = self.work / "scripts" / "prod_deploy.py"
        script.write_text(set_floor(script.read_text(), commit))
        self._commit("set the first release")

    def checkout(self, name: str) -> str:
        commit = self.commits[name]
        sh("git", "checkout", "--quiet", "--force", "--detach", commit, cwd=self.work)
        return commit


def _head_revision() -> str:
    return sh("docker", "run", "--rm", "--network", "none", APP, "alembic", "heads").split()[0]


def _build(tag: str, base: str, steps: list[str], files: dict[str, str]) -> None:
    """A thin image on top of a tested one. It exists on this runner only."""
    context = WORK / "build" / tag.partition(":")[2]
    context.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (context / name).write_text(content)
    (context / "Dockerfile").write_text("\n".join([f"FROM {base}", *steps]) + "\n")
    sh("docker", "build", "--quiet", "--tag", tag, str(context))


def _migration(name: str) -> dict[str, str]:
    source = (FOLDER / "migrations" / name).read_text()
    return {name: source.replace("@HEAD@", _head_revision())}


def build_releases() -> dict[str, str]:
    """The image of each release by its name."""
    images = {"first": APP}
    images["upgrade"] = "rehearsal-app:upgrade"
    images["open_signup"] = "rehearsal-app:open-signup"
    images["bad_migration"] = "rehearsal-app:bad-migration"
    # A good release after the bad ones: the upgrade's code and schema.
    images["next"] = images["upgrade"]

    added, failing = "9001_rehearsal.py", "9002_rehearsal_fail.py"
    copy = "COPY {} /app/migrations/versions/"
    _build(images["upgrade"], APP, [copy.format(added)], _migration(added))
    # Healthy, but sign-up is open: the deploy's probe must send it back.
    server = "uvicorn app.main:app --host 0.0.0.0 --port 8000"
    command = ["sh", "-c", f"AUTH_REGISTRATION_MODE=open exec {server}"]
    opened = [f"CMD {json.dumps(command)}"]
    _build(images["open_signup"], images["upgrade"], opened, {})
    _build(images["bad_migration"], images["upgrade"], [copy.format(failing)], _migration(failing))
    return images


def publish(releases: Releases, images: dict[str, str]) -> None:
    for name, image in images.items():
        commit = releases.commits[name]
        for source, target in ((image, IMAGE), (POSTGRES, f"{IMAGE}-postgres")):
            sh("docker", "tag", source, f"{target}:sha-{commit}")
            sh("docker", "push", "--quiet", f"{target}:sha-{commit}")


def host_environment() -> dict:
    """Without the job's token: nothing below needs it."""
    return {name: value for name, value in os.environ.items() if name != "GH_TOKEN"}
