"""Get and renew the production certificate with certbot, then reload the edge.

    sudo python3 scripts/prod_certs.py check --agree-tos   # staging dry run, saves nothing
    sudo python3 scripts/prod_certs.py issue --agree-tos --email you@example.com
    sudo python3 scripts/prod_certs.py renew               # a timer runs this

    certbot --challenge file--> acme folder <--port 80-- Let's Encrypt
    install-cert.sh --> tls folder --nginx -t, reload--> edge

Installing is its own step, not a certbot hook: certbot reports success when a hook fails.

Standard library only: it runs on the server's own Python.
"""

import argparse
import fcntl
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from runpy import run_path

# For the time limits: one table for every script.
deploy = run_path(str(Path(__file__).with_name("prod_deploy.py")))

ROOT = Path(__file__).resolve().parents[1]
STACK = ROOT / "compose.prod.yaml"
CONFIG_DIR = Path("/etc/fastapi")
CERT_NAME = "edge"
LINEAGE = f"/etc/letsencrypt/live/{CERT_NAME}"
INSTALL = "/hooks/install-cert.sh"
# All of the caller's environment that a Docker command gets.
DOCKER_ENVIRONMENT = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")
DOCKER_ENVIRONMENT += ("DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY")
PROJECT = "fastapi-prod"
# As in prod_deploy.py.
EDGE_STOPPED = "edge.stopped"
WAIT_SECONDS = 600
APP_SERVICES = ("api", "worker", "dispatcher", "mailer")

Runner = Callable[[list[str]], int]


def _docker_environment() -> dict[str, str]:
    """The shell beats --env-file in Compose, so only these reach Docker."""
    return {name: os.environ[name] for name in DOCKER_ENVIRONMENT if name in os.environ}


def _run(command: list[str]) -> int:
    command = deploy["_limited"](command)
    return subprocess.run(command, check=False, env=_docker_environment()).returncode


def _read_env(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def _stack(state: Path) -> Path:
    """The Compose file of the running release, saved by prod_deploy.py; else the checkout's."""
    release = state / "release.env"
    if release.exists() and (commit := _read_env(release).get("APP_COMMIT")):
        saved = state / "releases" / commit / STACK.name
        if saved.exists():
            return saved
    return STACK


def _compose(config: Path, state: Path, overlays: list[Path], project: str) -> list[str]:
    command = ["docker", "compose", "--project-name", project]
    command += ["--env-file", str(config / "prod.env")]
    # Written by the first deploy; the certificate can be issued before it.
    release = state / "release.env"
    if release.exists():
        command += ["--env-file", str(release)]
    for file in [_stack(state), *overlays]:
        command += ["-f", str(file)]
    return command


def _request(args: argparse.Namespace, domain: str) -> list[str]:
    """The certbot arguments for this action."""
    if args.action == "renew":
        return ["renew", "--cert-name", CERT_NAME, "--no-random-sleep-on-renew"]
    request = ["certonly", "--non-interactive", "--webroot", "-w", "/var/www/acme"]
    request += ["--cert-name", CERT_NAME, "-d", domain, "--agree-tos", "--no-eff-email"]
    request += ["--email", args.email] if args.email else ["--register-unsafely-without-email"]
    if args.server:
        request += ["--server", args.server]
    if args.action == "check":
        return [*request, "--dry-run"]
    # --replace: certbot keeps a certificate that is not due, a staging one included.
    return [*request, "--force-renewal" if args.replace else "--keep-until-expiring"]


@contextmanager
def _lock(state: Path) -> Iterator[bool]:
    """The lock of scripts/prod_deploy.py. Yields False while someone else holds it."""
    with open(state / "deploy.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def _certificate(args: argparse.Namespace, compose: list[str], domain: str, run: Runner) -> int:
    nginx = [*compose, *deploy["EXEC"], "edge", "nginx"]
    one_off = [*compose, "--profile", "ops", "run", "--rm", "--no-deps"]
    # The edge serves the challenge files. A timer must not start one that a deploy or the
    # operator stopped; check and issue are run by hand, before the first deploy too.
    if args.action != "renew":
        wait = ["--wait", "--wait-timeout", str(WAIT_SECONDS)]
        steps = [[*compose, "up", *wait, "--detach", "--no-deps", "edge"]]
    elif run([*compose, *deploy["EXEC"], "edge", "true"]):
        print("the edge is not running: nothing renewed. Start it, or run issue.")
        return 0
    else:
        steps = []
    steps.append([*one_off, "certbot", *_request(args, domain)])
    # A dry run installs nothing. Otherwise check the config before reloading it.
    if args.action != "check":
        install = [*one_off, "--entrypoint", "sh", "-e", f"RENEWED_LINEAGE={LINEAGE}"]
        steps += [[*install, "certbot", INSTALL], [*nginx, "-t"], [*nginx, "-s", "reload"]]

    for step in steps:
        if code := run(step):
            print(f"FAIL: exit {code} at: {' '.join(step[len(compose) :])}", file=sys.stderr)
            return code
    return 0


def main(argv: list[str], run: Runner = _run, project: str = PROJECT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("action", choices=("check", "issue", "renew"))
    parser.add_argument("--agree-tos", action="store_true", help="accept Let's Encrypt's terms")
    parser.add_argument("--email", help="contact address for the certificate account")
    parser.add_argument("--replace", action="store_true", help="issue even if not due")
    parser.add_argument("--server", help="another ACME directory, for the rehearsal")
    parser.add_argument("--overlay", type=Path, action="append", default=[])
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    args = parser.parse_args(argv)
    if args.action != "renew" and not args.agree_tos:
        parser.error("read Let's Encrypt's subscriber agreement, then pass --agree-tos")
    try:
        env = _read_env(args.config_dir / "prod.env")
        domain, state = env["DOMAIN"], Path(env["PROD_STATE_DIR"])
    except (OSError, KeyError):
        parser.error("prod.env not found or incomplete: run scripts/init_prod_env.py first")

    compose = _compose(args.config_dir, state, args.overlay, project)
    stopped = state / EDGE_STOPPED
    with _lock(state) as held:
        if not held:
            print("FAIL: another deploy or certificate run holds the lock", file=sys.stderr)
            return 1
        # check and issue start the edge; renew never does. A deploy that left it stopped
        # did not check the app behind it: then the edge starts alone and answers 502.
        running = [*compose, *deploy["EXEC"], "edge", "true"]
        if args.action != "renew" and stopped.exists() and run(running):
            if code := run([*compose, "stop", *APP_SERVICES]):
                print(f"FAIL: exit {code}: the app could not be stopped", file=sys.stderr)
                return code
            print(
                "A deploy left the edge stopped, so the app is kept stopped and the site "
                "answers 502 until the deploy or rollback is run again."
            )
        return _certificate(args, compose, domain, run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
