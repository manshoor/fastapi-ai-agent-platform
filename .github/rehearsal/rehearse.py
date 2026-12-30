"""Rehearse the production stack on a throwaway GitHub runner.

    sudo -H /usr/bin/python3 .github/rehearsal/rehearse.py release|data|faults

The server scripts run as on a server: /etc/fastapi, /var/lib/fastapi, ports 80 and 443,
real Docker, git and Compose, images pulled by digest. See SUMMARY for what is faked.

Python 3.12, standard library only.
"""

import fcntl
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import redirect_stderr
from datetime import datetime
from pathlib import Path
from runpy import run_path

import reh_checks
import reh_clock
import reh_config
import reh_flow
import reh_host
import reh_load
import reh_relay
import reh_signal
from reh_host import (
    CERTS,
    CONFIG_DIR,
    DOMAIN,
    MAIL_HOST,
    OVERLAYS,
    PROJECT,
    STATE_DIR,
    WORK,
    RehearsalError,
    Signature,
    sh,
)

CHECKOUT = Path(__file__).resolve().parents[2]
OVERLAY = OVERLAYS["compose.prod.yaml"]
RELEASE_FILE = STATE_DIR / "release.env"
ACME = "https://pebble:14000/dir"
UNSIGNED = "cannot read the signed build record"
REAL_TRIES = 3
LOCK_SECONDS = 900
# Under the job's 30 minutes, with room for the steps before and the logs after.
DEADLINE_SECONDS = 25 * 60
# No commit of this repository.
WRONG_COMMIT = "f" * 40
ROWS_SECONDS = 60
# 3 of 8 deploys failed beside two loops with the fault present, so 8 miss it 2 times in 100.
ONE_OFF_LOOPS = 2
DEPLOYS_BESIDE_ONE_OFFS = 8
# What prod_backup.py says about a snapshot it will not restore.
NOT_COMPLETE = "is not a complete backup of this server"
# restic calls a lock stale after 30 minutes.
STALE_SECONDS = 30 * 60
LOCK_AGE_SECONDS = STALE_SECONDS + 5 * 60
LOCK_WAIT_SECONDS = 120
LOAD_SAMPLE_SECONDS = 2
RETRY_SECONDS = 10

SUMMARY = """\
## Production rehearsal: what is faked and what it does not prove

Faked:
- The releases are commits of a throwaway repository, served as ghcr.io by a registry on
  the runner. Their signature check (`gh attestation verify` and the download of its
  records) is answered by the rehearsal. Nothing else inside the server scripts is.
- OpenAI is the provider simulator, mail goes to Mailpit, certificates come from Pebble
  (a test Let's Encrypt), all under a test CA.
- The "new" releases are thin images on the tested one: an extra migration, an extra
  failing migration, and a broken start command.

Checked for real: the signature of one published `main` image, and that the unchanged
deploy command refuses an unpublished commit.

Not proven, check on go-live: signatures of this commit's images, pulls from GHCR, Let's
Encrypt, DNS, the provider's firewall, IPv6, a reboot, real mail delivery, load.
"""


def compose(stack: Path | None = None) -> list[str]:
    """The Compose command for the running stack, or for this checkout before a deploy."""
    command = ["docker", "compose", "--project-name", PROJECT]
    command += ["--env-file", str(CONFIG_DIR / "prod.env")]
    if RELEASE_FILE.exists():
        command += ["--env-file", str(RELEASE_FILE)]
    current = STATE_DIR / "current" / "compose.prod.yaml"
    stack = stack or (current if current.exists() else WORK / "checkout" / "compose.prod.yaml")
    return [*command, "-f", str(stack), "-f", str(OVERLAY)]


def summarize(text: str) -> None:
    print(text, flush=True)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as summary:
            summary.write(text + "\n")


def step(name: str) -> None:
    print(f"\n=== {name}", flush=True)


# Setting the server up


def check_real_signature(token: str) -> None:
    """The unchanged verification of a published image, before ghcr.io is redirected:
    it passes for its commit and refuses another."""
    script = run_path(str(CHECKOUT / "scripts" / "prod_deploy.py"))
    with tempfile.TemporaryDirectory() as folder:
        settings = f"DOMAIN={DOMAIN}\nPROD_STATE_DIR={folder}\n"
        Path(folder, "prod.env").write_text(settings)
        parts = (script["_run"], script["_fetch"], PROJECT)
        deployer = script["_Deployer"](Path(folder), *parts)
        # The script's own download and `gh` call; only the request gets the token.
        with reh_host.with_token(token):
            for attempt in range(1, REAL_TRIES + 1):
                try:
                    pin = deployer._verified(script["IMAGE"], reh_host.PUBLISHED)
                    break
                except script["DeployError"] as error:
                    if attempt == REAL_TRIES:
                        raise RehearsalError(f"the real signature check failed: {error}") from None
                    time.sleep(RETRY_SECONDS)
            print(f"Verified for real: {pin.image}")
            check_wrong_commit(script, Path(folder))


def check_wrong_commit(script: dict, config: Path) -> None:
    """The published image under another commit's tag, as if retagged: `gh` refuses."""

    def run(command: list[str], *rest):
        if command[:4] == ["docker", "buildx", "imagetools", "inspect"]:
            command = [part.replace(WRONG_COMMIT, reh_host.PUBLISHED) for part in command]
        return script["_run"](command, *rest)

    deployer = script["_Deployer"](config, run, script["_fetch"], PROJECT)
    with reh_host.captured_errors() as said:
        try:
            deployer._verified(script["IMAGE"], WRONG_COMMIT)
            raise RehearsalError("an image was accepted for a commit it was not built from")
        except script["DeployError"]:
            pass
    # `gh`'s own words: any other failure of the command would not prove the check.
    if f"expected SourceRepositoryDigest to be {WRONG_COMMIT}" not in said[0]:
        raise RehearsalError("the other commit was not refused by the signature check")
    print("Refused for real: the same image under another commit")


def set_up_server(releases: reh_host.Releases) -> None:
    releases.checkout("first")
    init = str(releases.work / "scripts" / "init_prod_env.py")
    sh(sys.executable, init, "--domain", DOMAIN)
    for line in (CONFIG_DIR / "prod.env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name in ("POSTGRES_PASSWORD", "JWT_SECRET"):
            reh_host.secret(value)

    with (CONFIG_DIR / "openai.env").open("a") as file:
        file.write("OPENAI_API_KEY=local-simulator-only-not-a-real-key\n")
    password = (WORK / "smtp-password").read_text()
    with (CONFIG_DIR / "mail.env").open("a") as file:
        file.write(
            f"SMTP_HOST={MAIL_HOST}\nSMTP_FROM={reh_host.SENDER}\nSMTP_PORT=587\n"
            f"SMTP_SECURITY=starttls\nSMTP_USERNAME={reh_host.SMTP_USER}\n"
            f"SMTP_PASSWORD={password}\n"
        )


def use_relay() -> None:
    """This runner held 443 before we began: publish the edge on the test client's address."""
    with (CONFIG_DIR / "prod.env").open("a") as file:
        file.write(f"PROD_HTTPS_PORT={reh_checks.GATEWAY}:443\n")
    reh_relay.start(("127.0.0.1", 443), (reh_checks.GATEWAY, 443))


def check_overlay(stack: Path) -> None:
    """The merged configuration differs from production only in the listed places."""
    command = ["docker", "compose", "--project-name", PROJECT]
    command += ["--env-file", str(CONFIG_DIR / "prod.env"), "--profile", "ops", "-f", str(stack)]
    show = ["config", "--format", "json"]
    # Held in memory: both outputs contain the secrets.
    base = json.loads(sh(*command, *show))
    merged = json.loads(sh(*command, "-f", str(OVERLAYS[stack.name]), *show))
    if found := reh_config.forbidden(base, merged):
        raise RehearsalError(f"the overlay changes more than it may: {', '.join(found)}")


def start_fakes() -> None:
    sh(*compose(), "up", "--detach", "--wait", "simulator", "mail", "pebble")
    reh_host.add_host("127.0.0.1", DOMAIN)
    reh_host.add_host("127.0.0.1", MAIL_HOST)

    # Pebble makes a new root on every start: the runner must trust it, as it would
    # trust Let's Encrypt's.
    inspect = ["docker", "inspect", "--format"]
    inspect += ["{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"]
    address = sh(*inspect, f"{PROJECT}-pebble-1").strip()
    fetch = ["curl", "--fail", "--silent", "--show-error", "--retry", "20", "--retry-delay", "1"]
    fetch += ["--retry-all-errors", "--cacert", str(WORK / "ca.pem")]
    fetch += ["--resolve", f"pebble:15000:{address}", "https://pebble:15000/roots/0"]
    root = CERTS / "pebble-root.pem"
    root.write_text(sh(*fetch))
    reh_host.trust(root, "pebble-root")


def issue_certificate(releases: reh_host.Releases) -> None:
    script = str(releases.work / "scripts" / "prod_certs.py")
    arguments = ["issue", "--agree-tos", "--email", "ops@example.com"]
    arguments += ["--server", ACME, "--overlay", str(OVERLAY)]
    command = [sys.executable, script, *arguments]
    done = subprocess.run(command, env=reh_host.host_environment())
    if done.returncode:
        raise RehearsalError(f"prod_certs.py issue answered {done.returncode}")


# Deploys


def deploy(releases: reh_host.Releases, name: str, **options) -> tuple[int, str]:
    """Run the release's own prod_deploy.py. `options`: action, signature, log."""
    commit = releases.checkout(name)
    script = run_path(str(releases.work / "scripts" / "prod_deploy.py"))
    signature = options.get("signature", Signature.ACCEPTED)
    run = reh_host.faked_run(script["_run"], signature, options.get("log"))
    arguments = [options.get("action", "deploy"), commit]
    errors = io.StringIO()
    with reh_host.captured_errors() as commands, redirect_stderr(errors):
        code = script["main"](arguments, run, reh_host.fake_fetch, PROJECT)
    print(reh_host.scrub(errors.getvalue()), end="", flush=True)
    # The script's own words, then what its commands wrote.
    return code, errors.getvalue() + commands[0]


def must_deploy(releases: reh_host.Releases, name: str, action: str = "deploy") -> None:
    code, _ = deploy(releases, name, action=action)
    if code:
        raise RehearsalError(f"{action} of the {name} release failed")


def recorded(name: str) -> str:
    """The commit release.env records for the app or the migrations."""
    for line in RELEASE_FILE.read_text().splitlines():
        if line.startswith(f"{name}_COMMIT="):
            return line.partition("=")[2]
    raise RehearsalError(f"release.env records no {name} commit")


def query(statement: str) -> str:
    command = ["exec", "-T", "db", "psql", "-U", "app", "-d", "app", "-At", "-c", statement]
    return sh(*compose(), *command).strip()


def schema() -> str:
    return query("SELECT version_num FROM alembic_version")


def check_refusals(releases: reh_host.Releases) -> None:
    """An unpublished commit changes nothing: by the real command, and with a signature
    that does not verify."""
    commit = releases.checkout("first")
    script = str(releases.work / "scripts" / "prod_deploy.py")
    # The real command, unchanged. GitHub's records are unreachable, so it cannot be
    # answered by anyone.
    reh_host.add_host("127.0.0.1", "api.github.com")
    try:
        done = subprocess.run(
            [sys.executable, script, "deploy", commit],
            capture_output=True,
            text=True,
            env=reh_host.host_environment(),
        )
    finally:
        reh_host.remove_host("api.github.com")
    if done.returncode == 0 or UNSIGNED not in done.stderr:
        print(reh_host.scrub(done.stderr[-2000:]))
        raise RehearsalError("the unchanged command did not refuse an unsigned commit")

    code, _ = deploy(releases, "first", signature=Signature.REFUSED)
    if not code:
        raise RehearsalError("a signature that does not verify was accepted")
    if RELEASE_FILE.exists() or sh(*compose(), "ps", "--all", "--quiet", "api").strip():
        raise RehearsalError("a refused deploy changed the server")


def new_invite() -> str:
    command = ["exec", "-T", "api", "python", "-m", "app.admin", "invite", "create"]
    for line in sh(*compose(), *command).splitlines():
        if line.startswith("code: "):
            return reh_host.secret(line.removeprefix("code: "))
    raise RehearsalError("no invite code was created")


def server_script(folder: Path, name: str, *arguments: str) -> tuple[int, str]:
    """One of the other server scripts, from `folder`: its own main, with the same fake."""
    script = run_path(str(folder / "scripts" / name))
    real = script.get("_run") or script["backup"]["_run"]
    parts = {"run": reh_host.faked_run(real, Signature.ACCEPTED)}
    if name == "prod_restore.py":
        parts |= {"fetch": reh_host.fake_fetch, "project": PROJECT}
    errors = io.StringIO()
    with redirect_stderr(errors):
        code = script["main"](list(arguments), **parts)
    print(reh_host.scrub(errors.getvalue()), end="", flush=True)
    return code, errors.getvalue()


def must_run(folder: Path, name: str, *arguments: str) -> None:
    code, _ = server_script(folder, name, *arguments)
    if code:
        raise RehearsalError(f"{name} {' '.join(arguments)} failed")


def table_rows() -> dict[str, int]:
    """Rows per table of the live database."""
    count = "query_to_xml(format('SELECT count(*) AS c FROM public.%I', table_name),"
    statement = (
        f"SELECT table_name, (xpath('/row/c/text()', {count} false, true, '')))[1]"
        " FROM information_schema.tables"
        " WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
    )
    lines = query(statement).splitlines()
    return {name: int(rows) for name, _, rows in (line.partition("|") for line in lines)}


def contents(table: str) -> str:
    """A digest of every value in a table."""
    return query(f"SELECT md5(string_agg(t::text, ',' ORDER BY id)) FROM public.{table} t")


def set_up_backups() -> None:
    password = reh_host.new_secret()
    with (CONFIG_DIR / "restic.env").open("a") as file:
        file.write(f"RESTIC_REPOSITORY=/rehearsal/repo\nRESTIC_PASSWORD={password}\n")


def check_backup_mount() -> None:
    """restic reads the dumps and cannot change them, with no capability."""
    script = "grep CapEff /proc/self/status; touch /backups/probe 2>&1 || true"
    command = ["--profile", "ops", "run", "--rm", "--no-deps", "-T"]
    output = sh(*compose(), *command, "--entrypoint", "sh", "restic", "-c", script)
    print(output, end="")
    if "0000000000000000" not in output or "Read-only file system" not in output:
        raise RehearsalError("/backups is writable, or restic holds capabilities")


def backup_fails(current: Path, why: str) -> None:
    """A run that fails at the upload: the newest dump stays and nothing is stamped."""
    stamp = STATE_DIR / "backup.ok"
    before = stamp.read_text() if stamp.exists() else ""
    code, errors = server_script(current, "prod_backup.py", "run")
    if not code or "not uploaded, kept" not in errors:
        raise RehearsalError(f"the upload did not fail: {why}")
    if not list((STATE_DIR / "backups" / "nightly").glob("*")):
        raise RehearsalError(f"a failed upload removed its dump: {why}")
    if (stamp.read_text() if stamp.exists() else "") != before:
        raise RehearsalError(f"a failed upload was stamped as done: {why}")


def half_snapshot(current: Path) -> None:
    """The newest snapshot lacks its dump, as after a failed upload: it is never restored."""
    nightly = STATE_DIR / "backups" / "nightly"
    repository = reh_host.REPOSITORY_DIR / "snapshots"
    complete = (STATE_DIR / "backup.ok").read_text().strip()

    repository.chmod(0o500)
    backup_fails(current, "the repository takes no snapshot")
    repository.chmod(0o700)
    (folder,) = nightly.glob("*")
    # With the database down there is no newer dump: only this one is sent, without the
    # file restic cannot read.
    (folder / "app.dump").chmod(0)
    sh(*compose(), "stop", "db")
    backup_fails(current, "restic cannot read the dump")
    sh(*compose(), "start", "db")
    reh_flow.wait_until_ready()

    script = run_path(str(current / "scripts" / "prod_backup.py"))
    run = reh_host.faked_run(script["_run"], Signature.ACCEPTED)
    stack = script["open_stack"](CONFIG_DIR, run, PROJECT)
    listed = script["restic"](stack, "snapshots", "--json")
    snapshots = json.loads(listed.strip().splitlines()[-1])
    newest = max(snapshots, key=lambda found: found["time"])
    if "complete" in newest.get("tags", []) or not newest["paths"][0].endswith(folder.name):
        raise RehearsalError("the newest snapshot is not the unfinished one")

    def fetched(snapshot: str) -> str:
        target = script["fetch_snapshot"](stack, stack.current, snapshot)
        return script["read_manifest"](target)["created"]

    if fetched("latest") != complete:
        raise RehearsalError("`latest` is not the last complete backup")
    must_run(current, "prod_restore_test.py")
    # Named outright, restic ignores the tag: the script has to check it itself.
    try:
        fetched(newest["id"])
    except script["DeployError"] as error:
        if NOT_COMPLETE not in str(error):
            raise RehearsalError(f"the unfinished snapshot: {error}") from None
    else:
        raise RehearsalError("the unfinished snapshot would be restored")
    script["empty_folder"](stack.state / "restore")

    (folder / "app.dump").chmod(0o600)
    must_run(current, "prod_backup.py", "run")
    if list(nightly.glob("*")) or (STATE_DIR / "backup.ok").read_text().strip() == complete:
        raise RehearsalError("the kept dump was not sent once it could be read")


def old_lock(current: Path) -> None:
    """A killed restic leaves a lock. Once it is old, the next backup must get through.

    restic writes the lock itself, while the runner's clock is set back; nothing edits it.
    """
    step("a killed restic leaves a lock behind; the next backup still completes")
    locks = reh_host.REPOSITORY_DIR / "locks"
    if list(locks.iterdir()):
        raise RehearsalError("the repository is locked before the case begins")

    name = "rehearsal-locked-restic"
    command = [*compose(), "--profile", "ops", "run", "--rm", "--no-deps", "-T"]
    command += ["--name", name, "restic", "backup", "--stdin"]
    with reh_clock.set_back(LOCK_AGE_SECONDS):
        # It waits for input that never comes, holding its lock.
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as held:
            deadline = time.monotonic() + LOCK_WAIT_SECONDS
            while not list(locks.iterdir()):
                if held.poll() is not None or time.monotonic() > deadline:
                    held.kill()
                    raise RehearsalError("restic never locked the repository")
                time.sleep(0.5)
            time.sleep(1)
            sh("docker", "kill", "--signal", "KILL", name)
    if len(list(locks.iterdir())) != 1:
        raise RehearsalError("the killed restic did not leave exactly one lock")
    check_lock_is_old(locks)

    stamp = STATE_DIR / "backup.ok"
    before = stamp.read_text()
    must_run(current, "prod_backup.py", "run")
    if stamp.read_text() == before:
        raise RehearsalError("the backup did not stamp backup.ok")
    if list((STATE_DIR / "backups" / "nightly").glob("*")):
        raise RehearsalError("the dump was not sent")
    newest = max(all_snapshots(current), key=lambda found: found["time"])
    if "complete" not in newest.get("tags", []):
        raise RehearsalError("the new snapshot is not tagged complete")


def check_lock_is_old(locks: Path) -> None:
    """By what restic reads from it, and by what restic does with it, on a copy."""
    restic = [*compose(), "--profile", "ops", "run", "--rm", "--no-deps", "-T"]
    (lock,) = locks.iterdir()
    read = json.loads(sh(*restic, "restic", "cat", "lock", lock.name, "--no-lock"))
    age = time.time() - datetime.fromisoformat(read["time"]).timestamp()
    print(f"restic reads a lock {age / 60:.0f} minutes old, from host {read['hostname']}")
    if age < STALE_SECONDS:
        raise RehearsalError("the lock is not old")

    # `unlock` removes only locks that restic calls stale.
    copy = reh_host.WORK / "restic-probe"
    shutil.copytree(reh_host.REPOSITORY_DIR, copy)
    probe = ["--volume", f"{copy}:/probe", "--env", "RESTIC_REPOSITORY=/probe", "restic"]
    print(sh(*restic, *probe, "unlock"), end="")
    stale = not list((copy / "locks").iterdir())
    shutil.rmtree(copy)
    if not stale:
        raise RehearsalError("restic does not treat the lock as stale")


def all_snapshots(current: Path) -> list[dict]:
    script = run_path(str(current / "scripts" / "prod_backup.py"))
    run = reh_host.faked_run(script["_run"], Signature.ACCEPTED)
    stack = script["open_stack"](CONFIG_DIR, run, PROJECT)
    listed = script["restic"](stack, "snapshots", "--json", "--no-lock")
    return json.loads(listed.strip().splitlines()[-1])


def drop_the_tag(current: Path) -> str:
    """A snapshot with every file and no `complete` tag; returns its id."""
    newest = max(all_snapshots(current), key=lambda found: found["time"])
    command = ["--profile", "ops", "run", "--rm", "--no-deps", "-T", "restic"]
    sh(*compose(), *command, "tag", "--remove", "complete", newest["id"])
    untagged = max(all_snapshots(current), key=lambda found: found["time"])
    if "complete" in untagged.get("tags", []) or untagged["paths"] != newest["paths"]:
        raise RehearsalError("the tag was not removed")
    return untagged["id"]


def check_units(releases: reh_host.Releases) -> None:
    """systemd accepts the units, and what they start is where they say."""
    units = sorted((releases.work / "docker" / "systemd").glob("fastapi-*"))
    installed = [shutil.copy(unit, "/etc/systemd/system/") for unit in units]
    sh("systemctl", "daemon-reload")
    command = ["systemd-analyze", "verify", *installed]
    done = subprocess.run(command, capture_output=True, text=True)
    complaints = [line for line in done.stderr.splitlines() if "fastapi-" in line]
    if done.returncode or complaints:
        raise RehearsalError("systemd does not accept the units:\n" + "\n".join(complaints))

    for unit in units:
        for line in unit.read_text().splitlines():
            if line.startswith("ExecStart=") and not Path(line.split()[1]).is_file():
                raise RehearsalError(f"{unit.name} starts a file that does not exist")
    print(f"systemd accepts {len(units)} units")


def interrupted(releases: reh_host.Releases, name: str, action: str, number: int) -> tuple:
    """The release's deploy or rollback, signalled in the middle of its switch."""
    commit = releases.checkout(name)
    child = str(Path(__file__).with_name("reh_child.py"))
    command = [sys.executable, child, action, commit]
    marker = STATE_DIR / "edge.stopped"
    options = {"env": reh_host.host_environment()}
    code, output = reh_signal.interrupt(command, marker, number, **options)
    print(reh_host.scrub(output), end="", flush=True)
    return code, output


def wait_for_lock() -> None:
    """A killed script's last command keeps the deploy lock until it ends."""
    with open(STATE_DIR / "deploy.lock", "w") as lock:
        deadline = time.monotonic() + LOCK_SECONDS
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise RehearsalError("the deploy lock was never freed") from None
                time.sleep(1)


def stop_signals(releases: reh_host.Releases, account: reh_flow.Account) -> None:
    """A switch that is stopped goes back; one that is killed is repaired by a rerun."""
    step("SIGTERM during a switch, then the same command again")
    first, upcoming = releases.commits["first"], releases.commits["next"]
    code, output = interrupted(releases, "next", "deploy", signal.SIGTERM)
    back = "stopped by SIGTERM" in output and "The previous app is running again" in output
    if code != 1 or not back or recorded("APP") != first:
        raise RehearsalError("a stopped deploy did not go back")
    reh_flow.check_data(account)
    must_deploy(releases, "next")
    if recorded("APP") != upcoming:
        raise RehearsalError("the second run did not switch")
    reh_flow.check_data(account)

    step("a rollback killed during its switch, then run again")
    code, _ = interrupted(releases, "first", "rollback", signal.SIGKILL)
    if code != -signal.SIGKILL or not (STATE_DIR / "edge.stopped").exists():
        raise RehearsalError("the rollback was not killed in the middle of its switch")
    wait_for_lock()
    must_deploy(releases, "first", action="rollback")
    if recorded("APP") != first or (STATE_DIR / "edge.stopped").exists():
        raise RehearsalError("the second rollback did not finish")
    reh_flow.check_data(account)


def light_load() -> reh_checks.Usage:
    """20 users for a minute; returns what the stack used meanwhile."""
    command = ["exec", "-T", "api", "sh", "-c"]
    command += [f"for _ in $(seq {reh_load.USERS}); do python -m app.admin invite create; done"]
    lines = sh(*compose(), *command).splitlines()
    invites = [line.removeprefix("code: ") for line in lines if line.startswith("code: ")]
    for invite in invites:
        reh_host.secret(invite)

    for number in range(reh_load.USERS):
        address = f"{reh_load.address(number)}/24"
        add = ["addr", "add", address, "dev", "veth-client"]
        sh("ip", "-n", reh_checks.NAMESPACE, *add)

    script = str(Path(__file__).with_name("reh_load.py"))
    child = ["ip", "netns", "exec", reh_checks.NAMESPACE, sys.executable, script]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True}
    with subprocess.Popen(child, **pipes) as users:
        users.stdin.write(json.dumps(invites) + "\n")
        users.stdin.flush()
        if users.stdout.readline().strip() != "registered":
            raise RehearsalError("the load's users could not register")
        # Verified in the database: 20 mail round trips would add nothing here.
        query(
            "UPDATE users SET email_verified_at = now()"
            f" WHERE email LIKE '{reh_load.EMAIL_PREFIX}%'"
        )
        usage = reh_checks.Usage(LOAD_SAMPLE_SECONDS)
        usage.start()
        users.stdin.write("go\n")
        users.stdin.flush()
        output = users.stdout.read()
    usage.peaks()
    if users.returncode:
        raise RehearsalError("the light load stopped")
    result = json.loads(output.strip().splitlines()[-1])
    print(f"Load: {result}")
    reh_load.check(result)
    return usage


# Scenarios


def release(releases: reh_host.Releases) -> None:
    """Fresh install and user flow, upgrade, two failing releases, rollback, exposure."""
    step("an unpublished commit is refused")
    check_refusals(releases)

    usage = reh_checks.Usage()
    usage.start()
    step("fresh install")
    must_deploy(releases, "first")
    first_schema = schema()
    reh_checks.check_stores(compose())
    step("user flow")
    account = reh_flow.journey(new_invite())

    step("upgrade with a migration")
    must_deploy(releases, "upgrade")
    upgraded = schema()
    if upgraded == first_schema or recorded("APP") != releases.commits["upgrade"]:
        raise RehearsalError("the upgrade did not migrate and switch")
    reh_flow.check_data(account)

    step("a release that opens sign-up goes back by itself")
    log: list = []
    code, errors = deploy(releases, "open_signup", log=log)
    said = ("sign-up is open", "The previous app is running again")
    if not code or not all(words in errors for words in said):
        raise RehearsalError("the open release did not go back for the expected reason")
    script = run_path(str(releases.work / "scripts" / "prod_deploy.py"))
    reh_checks.check_stopped_at_probe(log, script["SIGNUP_PROBE"])
    if recorded("APP") != releases.commits["upgrade"]:
        raise RehearsalError("release.env left the old app")
    reh_flow.check_data(account)

    step("a release whose migration fails changes nothing")
    before = RELEASE_FILE.read_text()
    log = []
    code, errors = deploy(releases, "bad_migration", log=log)
    if not code or "division by zero" not in errors or "migrate" not in errors:
        raise RehearsalError("the failing migration did not fail for the expected reason")
    if RELEASE_FILE.read_text() != before:
        raise RehearsalError("the failing migration changed release.env")
    reh_checks.check_site_untouched(log)
    half = query("SELECT to_regclass('public.rehearsal_half') IS NULL")
    if schema() != upgraded or half != "t":
        raise RehearsalError("the failing migration left something behind")
    reh_flow.check_data(account)

    step("rollback")
    must_deploy(releases, "first", action="rollback")
    if recorded("APP") != releases.commits["first"] or schema() != upgraded:
        raise RehearsalError("rollback did not move only the app")
    reh_flow.check_data(account)

    stop_signals(releases, account)
    before_load = usage.peaks()

    step("light load: 20 users for a minute")
    loaded = light_load()

    step("ports, client addresses and outbound access")
    reh_checks.check_ports()
    reh_checks.check_client_address(compose())
    reh_checks.check_outbound(compose())

    ids = sh(*compose(), "ps", "--quiet", *reh_checks.SERVICES).split()
    images = sh("docker", "inspect", "--format", "{{.Image}}", *ids).split()
    limits = reh_checks.memory_limits(ids)
    summarize(reh_checks.sizing(before_load, loaded.peaks(), limits))
    disk = max(usage.disk, loaded.disk)
    summarize(reh_checks.disk_use(disk, sorted(set(images))))


# Changed on purpose by scripts/prod_restore.sql, or by the newer release's migration.
EMPTIED = ("refresh_tokens", "email_tokens")
MOVED = ("alembic_version", "rehearsal_added")


def data(releases: reh_host.Releases) -> None:
    """Backup, restore test, systemd units, and a restore into an empty database."""
    step("fresh install and data")
    must_deploy(releases, "first")
    account = reh_flow.journey(new_invite())
    current = STATE_DIR / "current"

    # Rows the restore must empty have to be in the dumps, or emptying proves nothing.
    reh_flow.login(account)
    reh_flow.call("POST", "/api/v1/auth/password/forgot", 202, body={"email": account.email})
    deadline = time.monotonic() + ROWS_SECONDS
    while not all(table_rows()[table] for table in EMPTIED):
        if time.monotonic() > deadline:
            raise RehearsalError(f"no rows in {', '.join(EMPTIED)} to back up")
        time.sleep(2)

    step("a failed upload keeps the dump; the next run sends it")
    set_up_backups()
    must_run(current, "prod_backup.py", "init")
    before = table_rows()
    kept = {table: contents(table) for table in ("users", "items")}
    nightly = STATE_DIR / "backups" / "nightly"
    # restic can upload data but not the snapshot. Root without capabilities obeys modes.
    snapshots = reh_host.REPOSITORY_DIR / "snapshots"
    snapshots.chmod(0o500)
    backup_fails(current, "the repository takes no snapshot")
    snapshots.chmod(0o700)
    if len(list(nightly.glob("*"))) != 1:
        raise RehearsalError("a failed upload did not keep its dump")
    must_run(current, "prod_backup.py", "run")
    if not (STATE_DIR / "backup.ok").is_file():
        raise RehearsalError("the backup left no backup.ok")
    if list(nightly.glob("*")):
        raise RehearsalError("an uploaded dump was left on the server")
    check_backup_mount()

    step("an unfinished snapshot is never restored")
    half_snapshot(current)
    must_run(current, "prod_backup.py", "prune")

    step("restore test")
    must_run(current, "prod_restore_test.py")
    if not (STATE_DIR / "restore-test.ok").is_file():
        raise RehearsalError("the restore test left no restore-test.ok")
    label = "label=com.docker.compose.project=fastapi-restore-test"
    if sh("docker", "ps", "--all", "--quiet", "--filter", label).strip():
        raise RehearsalError("the restore test left containers behind")

    step("systemd units")
    check_units(releases)

    step("a restore never overwrites data")
    commit = releases.checkout("upgrade")
    code, errors = server_script(releases.work, "prod_restore.py", commit, "latest")
    if not code or "the database is not empty" not in errors:
        raise RehearsalError("a restore over live data was not refused")
    reh_flow.check_data(account)

    untagged = drop_the_tag(current)

    step("restore into an empty database, with a newer release")
    token = reh_flow.login(account)
    sh(*compose(), "rm", "--stop", "--force", "db")
    sh("docker", "volume", "rm", f"{PROJECT}_postgres_data")
    # Named by id, a snapshot without the tag is refused, though it holds every file.
    code, errors = server_script(releases.work, "prod_restore.py", commit, untagged)
    if (
        not code
        or NOT_COMPLETE not in errors
        or (RELEASE_FILE.exists() and recorded("APP") == commit)
    ):
        raise RehearsalError("a snapshot without the `complete` tag was restored by id")
    must_run(releases.work, "prod_restore.py", commit, "latest")

    after = table_rows()
    wrong = [
        name
        for name, rows in before.items()
        if name not in MOVED and after.get(name) != (0 if name in EMPTIED else rows)
    ]
    if wrong:
        raise RehearsalError(f"restored row counts differ: {', '.join(wrong)}")
    if any(contents(table) != digest for table, digest in kept.items()):
        raise RehearsalError("restored users or items differ")
    if recorded("APP") != commit:
        raise RehearsalError("the restore did not record its release")
    # Logins from before the restore are over.
    reh_flow.call("GET", "/api/v1/items", 401, token=token)
    reh_flow.check_data(account)
    print(f"Rows compared in {len(before)} tables")

    # Last: it moves the clock.
    old_lock(current)


OPERATOR = "ops@example.com"
APP = ("edge", "api", "dispatcher", "worker", "mailer")
DOWN_MAIL_SECONDS = 15


def stop_and_start(account: reh_flow.Account) -> None:
    """Each dependency stops and comes back; nothing is lost."""
    step("PostgreSQL stops and starts")
    sh(*compose(), "stop", "db")
    reh_flow.call("GET", "/health/ready", 503)
    sh(*compose(), "start", "db")
    reh_flow.wait_until_ready()
    reh_flow.check_data(account)

    step("Redis stops and starts")
    sh(*compose(), "stop", "redis")
    if reh_flow.call("GET", "/health/ready", 200)["status"] != "degraded":
        raise RehearsalError("without Redis the site does not say it is degraded")
    reh_flow.check_data(account)
    sh(*compose(), "start", "redis")
    reh_flow.wait_until_ready()

    step("Kafka stops; a rewrite accepted meanwhile finishes after it starts")
    token = reh_flow.login(account)
    sh(*compose(), "stop", "kafka")
    waiting = reh_flow.submit_rewrite(token, account.item)
    sh(*compose(), "start", "kafka")
    reh_flow.finish_rewrite(token, waiting)

    step("the mail server stops; mail asked for meanwhile arrives after it starts")
    sh(*compose(), "stop", "mail")
    body = {"email": account.email}
    reh_flow.call("POST", "/api/v1/auth/password/forgot", 202, body=body)
    time.sleep(DOWN_MAIL_SECONDS)
    sh(*compose(), "start", "mail")
    reh_flow.read_code(account.email, reh_flow.RESET_MAIL)


def check_alerts() -> None:
    """A stopped container reaches the operator by mail, and so does its return."""
    with (CONFIG_DIR / "status.env").open("a") as file:
        file.write(f"ALERT_TO={OPERATOR}\n")
    current = STATE_DIR / "current"

    sh(*compose(), "stop", "worker")
    code, _ = server_script(current, "prod_status.py")
    if not code:
        raise RehearsalError("the status check saw no problem with a stopped worker")
    reh_flow.wait_for_mail(OPERATOR, "container-worker:")

    sh(*compose(), "start", "worker")
    sh(*compose(), "up", "--detach", "--wait", "--no-deps", "worker")
    server_script(current, "prod_status.py")
    reh_flow.wait_for_mail(OPERATOR, "cleared: container-worker")


def deploys_beside_one_offs(releases: reh_host.Releases) -> None:
    """An operator's `compose run` beside a deploy must not be taken for the service.

    On the runner's own Compose, `exec` can pick such a one-off container.
    """
    command = [*compose(), "run", "--rm", "--no-deps", "-T", "api", "true"]
    stop, ran = threading.Event(), []

    def loop() -> None:
        while not stop.is_set():
            if not subprocess.run(command, capture_output=True).returncode:
                ran.append(None)

    threads = [threading.Thread(target=loop) for _ in range(ONE_OFF_LOOPS)]
    for thread in threads:
        thread.start()
    try:
        codes = [deploy(releases, "first")[0] for _ in range(DEPLOYS_BESIDE_ONE_OFFS)]
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    print(f"Deploy exit codes {codes} beside {len(ran)} one-off containers")
    reh_checks.check_beside_one_offs(codes, len(ran))


def faults(releases: reh_host.Releases) -> None:
    """Dependencies stop and start, data survives `down` and `up`, and alerts arrive."""
    step("fresh install and data")
    must_deploy(releases, "first")
    account = reh_flow.journey(new_invite())
    stop_and_start(account)

    step("down and up keep the data")
    sh(*compose(), "down")
    up = ["up", "--detach", "--wait", "--wait-timeout", "600"]
    sh(*compose(), *up, *APP, "simulator", "mail")
    reh_flow.wait_until_ready()
    token = reh_flow.login(account)
    reh_flow.check_data(account)
    reh_flow.finish_rewrite(token, reh_flow.submit_rewrite(token, account.item))

    step("a status alert reaches the operator")
    check_alerts()

    # Last: a failure here leaves the other checks reported.
    step("deploys beside one-off containers")
    deploys_beside_one_offs(releases)
    reh_flow.check_data(account)


SCENARIOS = {"release": release, "data": data, "faults": faults}


def show_logs() -> None:
    """For a failure. Services log no addresses, codes or passwords; scrubbed anyway."""
    if not (CONFIG_DIR / "prod.env").exists() or not OVERLAY.exists():
        return
    command = [*compose(), "logs", "--no-color", "--tail", "60"]
    done = subprocess.run(command, capture_output=True, text=True)
    print(reh_host.scrub(done.stdout[-60000:]))


def out_of_time(number: int, frame: object) -> None:
    """Before the job's own limit kills the step, and with it the service logs."""
    raise RehearsalError(f"not done after {DEADLINE_SECONDS // 60} minutes")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in SCENARIOS:
        print(f"usage: rehearse.py {{{','.join(SCENARIOS)}}}", file=sys.stderr)
        return 2
    client = None
    # Kept out of the environment: only the real signature check gets it.
    token = os.environ.pop("GH_TOKEN", "")
    signal.signal(signal.SIGALRM, out_of_time)
    signal.alarm(DEADLINE_SECONDS)
    try:
        reh_host.check_runner(dict(os.environ), os.getuid())
        reh_host.check_untouched(CONFIG_DIR)
        reh_host.check_python(sys.version_info)
        print(f"Server scripts run as root by {sys.executable} {sys.version.split()[0]}")
        # prod_deploy.py refuses an old one itself; this only says which it was.
        print(sh("gh", "--version").splitlines()[0])
        print(sh("docker", "compose", "version").strip())
        # Decided before the rehearsal starts anything, and the summary's first line.
        path = reh_relay.https_path(reh_host.web_sockets())
        summarize(f"**{path.value}**")
        step("certificates")
        reh_host.prepare_files()

        # Once per run, before ghcr.io is redirected.
        if argv[0] == "release":
            step("a published signature")
            check_real_signature(token)

        client = reh_checks.make_client()

        step("releases, their images and a local ghcr.io")
        reh_host.pull_fakes()
        images = reh_host.build_releases()
        reh_host.start_registry()
        releases = reh_host.Releases(CHECKOUT)
        reh_host.publish(releases, images)

        step("server setup and certificate")
        print(f"Ports 80 and 443 before the edge starts: {reh_host.web_sockets()}")
        set_up_server(releases)
        for name in OVERLAYS:
            check_overlay(releases.work / name)
        start_fakes()
        if path is reh_relay.HttpsPath.RELAY:
            use_relay()
        issue_certificate(releases)

        SCENARIOS[argv[0]](releases)
    except Exception as error:
        # The logs must still print.
        signal.alarm(0)
        print(f"REHEARSAL FAIL: {reh_host.scrub(str(error))}", file=sys.stderr, flush=True)
        show_logs()
        print(f"Ports 80 and 443 now:\n{reh_host.web_sockets()}")
        if not isinstance(error, RehearsalError):
            raise
        return 1
    finally:
        signal.alarm(0)
        if client:
            client.terminate()
        summarize(SUMMARY)
    shutil.rmtree(WORK / "build", ignore_errors=True)
    print(f"REHEARSAL PASS: {argv[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
