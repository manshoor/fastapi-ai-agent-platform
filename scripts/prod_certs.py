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
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STACK = ROOT / "compose.prod.yaml"
CONFIG_DIR = Path("/etc/fastapi")
CERT_NAME = "edge"
LINEAGE = f"/etc/letsencrypt/live/{CERT_NAME}"
INSTALL = "/hooks/install-cert.sh"

Runner = Callable[[list[str]], int]


def _run(command: list[str]) -> int:
    return subprocess.run(command, check=False).returncode


def _read_env(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def _compose(config: Path, state: Path, overlays: list[Path]) -> list[str]:
    command = ["docker", "compose", "--env-file", str(config / "prod.env")]
    # Written by the first deploy; the certificate can be issued before it.
    release = state / "release.env"
    if release.exists():
        command += ["--env-file", str(release)]
    for file in [STACK, *overlays]:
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
    return [*request, "--keep-until-expiring"]


def main(argv: list[str], run: Runner = _run) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("action", choices=("check", "issue", "renew"))
    parser.add_argument("--agree-tos", action="store_true", help="accept Let's Encrypt's terms")
    parser.add_argument("--email", help="contact address for the certificate account")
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

    compose = _compose(args.config_dir, state, args.overlay)
    one_off = [*compose, "--profile", "ops", "run", "--rm", "--no-deps"]
    # The edge serves the challenge files, so it must be running.
    steps = [
        [*compose, "up", "--wait", "--detach", "--no-deps", "edge"],
        [*one_off, "certbot", *_request(args, domain)],
    ]
    # A dry run installs nothing. Otherwise check the config before reloading it.
    if args.action != "check":
        nginx = [*compose, "exec", "-T", "edge", "nginx"]
        install = [*one_off, "--entrypoint", "sh", "-e", f"RENEWED_LINEAGE={LINEAGE}"]
        steps += [[*install, "certbot", INSTALL], [*nginx, "-t"], [*nginx, "-s", "reload"]]

    for step in steps:
        if code := run(step):
            print(f"FAIL: exit {code} at: {' '.join(step[len(compose) :])}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
