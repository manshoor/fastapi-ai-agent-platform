"""Check the server and mail the operator. A timer runs this every five minutes.

    sudo python3 scripts/prod_status.py            # check, mail what is new, ping
    sudo python3 scripts/prod_status.py --print    # check and print only

    application   python -m app.admin status, inside the api image
    containers    every long-running service runs and is not unhealthy
    mail          refused recipients in the mailer's log of the last 24 hours
    site          /health/ready through the edge, certificate checked
    host          certificate days, last backup, prune and restore test, free disk

One mail when a problem starts, one a day while it lasts, one when it clears. It is sent
with the SMTP settings of mail.env to ALERT_TO in status.env. After a run with no problem,
PING_URL of status.env is called, for an outside monitor that notices silence.

While a deploy or restore holds the lock the Docker checks are skipped.

Standard library only: it runs on the server's own Python.
"""

import argparse
import fcntl
import json
import shutil
import smtplib
import ssl
import subprocess
import sys
import time
import urllib.request
from email.message import EmailMessage
from pathlib import Path
from runpy import run_path

backup = run_path(str(Path(__file__).with_name("prod_backup.py")))
deploy = backup["deploy"]
DeployError = deploy["DeployError"]
smoke = run_path(str(Path(__file__).with_name("prod_smoke.py")))

LONG_RUNNING = ("edge", "api", "db", "redis", "kafka", "dispatcher", "worker", "mailer")
# The line app/mail/worker.py logs; tests/test_prod_status.py drives the mailer to it.
REFUSED = "Mail refused kind="
COMMAND_SECONDS = 60
NETWORK_SECONDS = 15
CERTIFICATE_DAYS = 21
BACKUP_HOURS = 26
RESTORE_TEST_DAYS = 8
PRUNE_DAYS = 8
MIN_FREE_BYTES = 10 * 1024**3
REPEAT_SECONDS = 86400
# Longer than any deploy or restore should hold the lock.
LOCK_SECONDS = 3600
# Problems only these Docker checks can see: kept as they were while the checks are skipped.
DOCKER_KEYS = ("app", "container-", "mail-", "rewrite", "events-")


def _run(command: list[str], output: Path | None = None) -> tuple[int, str]:
    """A command that hangs is a failed check, not a stuck timer."""
    # A failed listing returns why: only one reason is worth asking again.
    listing = "ps" in command and "--all" in command
    try:
        done = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if listing else subprocess.DEVNULL,
            text=True,
            timeout=COMMAND_SECONDS,
            env=deploy["_docker_environment"]() if command[0] == "docker" else None,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 124, ""
    return done.returncode, done.stderr if listing and done.returncode else done.stdout


def _lock_held(state: Path) -> bool:
    with open(state / "deploy.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def _compose(stack, *arguments: str) -> tuple[int, str]:
    return stack.run(stack._command(stack.current, *arguments), None)


def _application(stack) -> dict[str, str]:
    module = ["python", "-m", "app.admin", "status"]
    # A one-off container only when the api cannot be entered.
    for how in (["exec", "-T"], ["run", "--rm", "--no-deps", "-T"]):
        _, text = _compose(stack, *how, "api", *module)
        try:
            return dict(json.loads(text.strip().splitlines()[-1])["alerts"])
        except (ValueError, KeyError, IndexError, TypeError):
            continue
    return {"app": "cannot check the application: the database or the API is down"}


def _containers(stack) -> dict[str, str]:
    listed = ["ps", "--all", "--format", "{{.Name}} {{.Service}} {{.State}} {{.Health}}"]
    try:
        # A one-off that goes during the listing fails it: asked again, as in a deploy.
        text = stack._listing(stack.current, listed)
    except DeployError:
        return {"container-list": "cannot list the containers: is Docker running?"}
    found = {}
    for line in text.splitlines():
        name, service, state, health = [*line.split(), "", "", ""][:4]
        # `--all` lists the containers of `compose run` too.
        if f"-{service}-run-" not in name:
            found[service] = (state, health)
    return {
        f"container-{service}": f"{service} is {' '.join(found.get(service, ('missing',))).strip()}"
        for service in LONG_RUNNING
        if found.get(service, ("", ""))[0] != "running" or found[service][1] == "unhealthy"
    }


def _refused_mail(stack) -> dict[str, str]:
    code, text = _compose(stack, "logs", "--since", "24h", "--no-log-prefix", "mailer")
    if code:
        return {"mail-log": "cannot read the mailer's log"}
    count = sum(REFUSED in line for line in text.splitlines())
    return {"mail-refused": f"the server refused {count} recipients in 24 h"} if count else {}


def _docker_checks(config: Path, run, project: str) -> dict[str, str]:
    try:
        stack = backup["open_stack"](config, run, project)
    except DeployError as error:
        return {"app": str(error)}
    return _containers(stack) | _application(stack) | _refused_mail(stack)


def _site(domain: str) -> dict[str, str]:
    try:
        request = smoke["requester"](domain, "127.0.0.1", 80, 443)
        status = request("https", "GET", "/health/ready")[0]
    except OSError as error:
        return {"site": f"the site does not answer ({type(error).__name__})"}
    return {} if status == 200 else {"site": f"the site answers {status}"}


def _age_problem(path: Path, limit: float, key: str, text: str, now: float) -> dict[str, str]:
    """The stamp files are rewritten only on success: their age is what matters."""
    if path.exists() and now - path.stat().st_mtime <= limit:
        return {}
    return {key: text}


def _host_checks(state: Path, run, now: float) -> dict[str, str]:
    problems = {}
    certificate = str(state / "tls" / "edge.pem")
    seconds = str(CERTIFICATE_DAYS * 86400)
    if run(["openssl", "x509", "-noout", "-in", certificate, "-checkend", seconds], None)[0]:
        problems["certificate"] = f"the certificate ends within {CERTIFICATE_DAYS} days"
    problems |= _age_problem(
        state / "backup.ok",
        BACKUP_HOURS * 3600,
        "backup",
        f"no backup was uploaded in {BACKUP_HOURS} hours",
        now,
    )
    problems |= _age_problem(
        state / "restore-test.ok",
        RESTORE_TEST_DAYS * 86400,
        "restore-test",
        f"no restore test passed in {RESTORE_TEST_DAYS} days",
        now,
    )
    problems |= _age_problem(
        state / "prune.ok",
        PRUNE_DAYS * 86400,
        "prune",
        f"no prune of the backups passed in {PRUNE_DAYS} days",
        now,
    )
    free = shutil.disk_usage(state).free
    if free < MIN_FREE_BYTES:
        problems["disk"] = f"only {free // 1024**3} GiB of disk are free"
    return problems


def _send(mail: dict[str, str], recipient: str, subject: str, body: str) -> None:
    message = EmailMessage()
    message["From"], message["To"], message["Subject"] = mail["SMTP_FROM"], recipient, subject
    message.set_content(body)
    context = ssl.create_default_context()
    port = int(mail.get("SMTP_PORT") or 587)
    if mail.get("SMTP_SECURITY") == "tls":
        server = smtplib.SMTP_SSL(mail["SMTP_HOST"], port, timeout=NETWORK_SECONDS, context=context)
    else:
        server = smtplib.SMTP(mail["SMTP_HOST"], port, timeout=NETWORK_SECONDS)
    with server:
        if mail.get("SMTP_SECURITY") != "tls":
            server.starttls(context=context)
        if mail.get("SMTP_USERNAME"):
            server.login(mail["SMTP_USERNAME"], mail["SMTP_PASSWORD"])
        server.send_message(message)


def _ping(url: str) -> None:
    # urllib, not curl: the address is a secret of its own and must not be in a process list.
    with urllib.request.urlopen(url, timeout=NETWORK_SECONDS):
        pass


def _report(config: Path, state: Path, domain: str, problems: dict, now: float, send) -> bool:
    """Mail what started, what still lasts after a day and what cleared."""
    memory = state / "alerts.json"
    try:
        sent = dict(json.loads(memory.read_text()))
    except (OSError, ValueError):
        sent = {}
    due = [key for key in problems if now - sent.get(key, 0) >= REPEAT_SECONDS]
    cleared = [key for key in sent if key not in problems]
    if not due and not cleared:
        return True

    lines = [f"{key}: {text}" for key, text in problems.items()]
    lines += [f"cleared: {key}" for key in cleared]
    settings = deploy["_read_env"](config / "status.env")
    if recipient := settings.get("ALERT_TO"):
        mail = deploy["_read_env"](config / "mail.env")
        subject = f"{domain}: {len(problems)} problems" if problems else f"{domain}: all clear"
        try:
            send(mail, recipient, subject, "\n".join(lines) + "\n")
        except (OSError, smtplib.SMTPException, KeyError, ValueError) as error:
            # Remembered as unsent, so the next run tries again.
            print(f"FAIL: cannot send the alert ({type(error).__name__})", file=sys.stderr)
            return False
    kept = {key: (now if key in due else sent[key]) for key in problems}
    memory.write_text(json.dumps(kept) + "\n")
    return True


def _long_held(state: Path, held: bool, now: float) -> dict[str, str]:
    """Timed from the first run that found it held: a hung step raises nothing else."""
    since = state / "lock.since"
    if not held:
        since.unlink(missing_ok=True)
        return {}
    if not since.exists():
        since.write_text(f"{now}\n")
    if now - float(since.read_text()) <= LOCK_SECONDS:
        return {}
    return {"lock": "deploy.lock is held for over an hour: a step may be stuck"}


def check(config: Path, run, site, project: str, now: float) -> tuple[dict[str, str], bool]:
    """The problems, and whether the Docker checks were skipped."""
    env = deploy["_read_env"](config / "prod.env")
    domain, state = env["DOMAIN"], Path(env["PROD_STATE_DIR"])
    skipped = _lock_held(state)
    problems = {}
    steps = [("host", lambda: _host_checks(state, run, now))]
    steps += [("lock", lambda: _long_held(state, skipped, now))]
    if not skipped:
        steps += [("docker", lambda: _docker_checks(config, run, project))]
        steps += [("site", lambda: site(domain))]
    for name, step in steps:
        try:
            problems |= step()
        except Exception as error:
            # One broken check must not silence the others. The class only: no values.
            problems[f"check-{name}"] = f"the {name} check failed: {type(error).__name__}"
    return problems, skipped


def main(
    argv: list[str],
    run=_run,
    site=_site,
    send=_send,
    ping=_ping,
    project: str = deploy["PROJECT"],
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--config-dir", type=Path, default=deploy["CONFIG_DIR"])
    parser.add_argument("--print", action="store_true", dest="only_print")
    args = parser.parse_args(argv)
    now = time.time()
    try:
        env = deploy["_read_env"](args.config_dir / "prod.env")
        domain, state = env["DOMAIN"], Path(env["PROD_STATE_DIR"])
        problems, skipped = check(args.config_dir, run, site, project, now)
    except (OSError, KeyError):
        print("FAIL: prod.env not found or incomplete", file=sys.stderr)
        return 1

    for key, text in problems.items():
        print(f"{key}: {text}")
    if skipped:
        print("a deploy or restore holds the lock: the Docker and site checks were skipped")
    if args.only_print:
        return 1 if problems else 0

    if skipped:
        # What was wrong before is not cleared just because it was not looked at.
        try:
            before = json.loads((state / "alerts.json").read_text())
        except (OSError, ValueError):
            before = {}
        for key in before:
            if key == "site" or key.startswith(DOCKER_KEYS):
                problems.setdefault(key, "not checked during a deploy")
    try:
        delivered = _report(args.config_dir, state, domain, problems, now, send)
    except OSError as error:
        print(f"FAIL: cannot report ({type(error).__name__})", file=sys.stderr)
        return 1
    if problems or not delivered:
        return 1

    settings = deploy["_read_env"](args.config_dir / "status.env")
    if url := settings.get("PING_URL"):
        try:
            ping(url)
        except (OSError, ValueError):
            print("FAIL: the ping did not go through", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
