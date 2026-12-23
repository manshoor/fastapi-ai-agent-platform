"""Create the production config and state folders on the server. Never overwrites a file.

    sudo python3 scripts/init_prod_env.py --domain api.example.com

config (/etc/fastapi, 0700)   prod.env generated secrets; openai.env and mail.env are
                              left for the operator to fill in. All 0600.
state (/var/lib/fastapi)      certificate folders, the edge's server name and a one-day
                              self-signed certificate, so nginx can start before
                              scripts/prod_certs.py gets a real one.

Standard library only: it runs on the server's own Python.
"""

import argparse
import os
import re
import secrets
import stat
import subprocess
import tempfile
from pathlib import Path

CONFIG_DIR = Path("/etc/fastapi")
STATE_DIR = Path("/var/lib/fastapi")
PRIVATE_DIR = 0o700
PUBLIC_DIR = 0o755
PRIVATE_FILE = 0o600
PUBLIC_FILE = 0o644
SECRET_FILES = ("prod.env", "openai.env", "mail.env", "restic.env", "status.env")
PROD_ENV_KEYS = ("DOMAIN", "PROD_CONFIG_DIR", "PROD_STATE_DIR", "POSTGRES_PASSWORD", "JWT_SECRET")
LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
DOMAIN = re.compile(rf"({LABEL}\.)+[a-z]{{2,63}}")
# State folders and their modes. nginx's unprivileged worker reads acme and edge.
STATE_DIRS = {
    "tls": PRIVATE_DIR,
    "letsencrypt": PRIVATE_DIR,
    "acme": PUBLIC_DIR,
    "edge": PUBLIC_DIR,
    "backups": PRIVATE_DIR,
    "restore": PRIVATE_DIR,
}
OPENAI_TEMPLATE = """\
# Read only by the worker, exactly as typed: no quotes. Add the line:
# OPENAI_API_KEY=<the key made for this app>
"""
MAIL_TEMPLATE = """\
# Read only by the mailer, exactly as typed: no quotes. Remove the `# ` of each line you
# set. Required: SMTP_HOST and SMTP_FROM.
# SMTP_HOST=
# SMTP_FROM=
# SMTP_PORT=587
# SMTP_SECURITY=starttls (or tls)
# Both or neither:
# SMTP_USERNAME=
# SMTP_PASSWORD=
# How long the mail server may take to answer, at most 30. One that confirms more slowly
# delivers mails whose codes never work: leave it at 30.
SMTP_TIMEOUT_SECONDS=30
# Optional:
# EMAIL_LINK_BASE_URL= (an https:// address of your client)
# MAIL_POLL_SECONDS=2
"""


RESTIC_TEMPLATE = """\
# Read only by restic, exactly as typed: no quotes. Keep a copy of the password somewhere
# else: without it the backups cannot be read.
# RESTIC_REPOSITORY=s3:https://<endpoint>/<bucket>
# RESTIC_PASSWORD=
# AWS_ACCESS_KEY_ID=
# AWS_SECRET_ACCESS_KEY=
"""


STATUS_TEMPLATE = """\
# Read only by scripts/prod_status.py, exactly as typed: no quotes.
# Who gets alert mail. Without it, problems are only in the journal.
# ALERT_TO=
# Optional: called after every run without a problem. An outside service that expects it
# notices when the server, the timer or SMTP is down.
# PING_URL=
"""


def _make_dir(path: Path, mode: int) -> None:
    """Create the folder with this exact mode, or check that an existing one has it."""
    try:
        path.mkdir(mode=mode, parents=True)
    except FileExistsError:
        metadata = path.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != mode
        ):
            raise ValueError(
                f"{path} must be a folder (not a link) of the current user with mode {mode:o}"
            ) from None
        return
    # mkdir is subject to the umask.
    path.chmod(mode)


def _write_new(path: Path, content: str, mode: int = PRIVATE_FILE) -> None:
    """Write a file that does not exist yet; an existing one is left as it is."""
    try:
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError:
        return
    with os.fdopen(handle, "w") as file:
        os.fchmod(file.fileno(), mode)
        file.write(content)


def _placeholder_cert(tls: Path, domain: str) -> None:
    """A one-day self-signed certificate and its key in one file, unless there is one."""
    target = tls / "edge.pem"
    if target.exists():
        return
    with tempfile.TemporaryDirectory(dir=tls) as scratch:
        certificate, key = Path(scratch, "certificate.pem"), Path(scratch, "key.pem")
        command = ["openssl", "req", "-x509", "-nodes", "-days", "1"]
        command += ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1"]
        command += ["-subj", "/CN=placeholder", "-addext", f"subjectAltName=DNS:{domain}"]
        command += ["-keyout", str(key), "-out", str(certificate)]
        subprocess.run(command, check=True, capture_output=True)
        combined = Path(scratch, "edge.pem")
        combined.touch(mode=PRIVATE_FILE)
        combined.write_bytes(certificate.read_bytes() + key.read_bytes())
        combined.replace(target)


def _read_env(path: Path) -> dict[str, str]:
    """KEY=value lines of a file this script wrote."""
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def unknown_mail_names(text: str) -> list[str]:
    """SMTP_* and MAIL_* lines the mailer would ignore without a word.

    Returns the setting's name, or the line number where the line is not NAME=value: the
    rest of such a line may be a password, so it is never repeated.
    """
    known = set(re.findall(r"^(?:# )?([A-Z_]+)=", MAIL_TEMPLATE, re.MULTILINE))
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.lstrip().startswith(("SMTP_", "MAIL_")):
            continue
        name, equals, _ = line.partition("=")
        if not equals or not re.fullmatch(r"[A-Z0-9_]+", name.strip()):
            found.append(f"line {number}")
        elif name not in known:
            found.append(name.strip())
    return found


def _check_existing(config: Path, domain: str) -> None:
    """Refuse what an earlier run or a hand edit left unsafe, before writing anything."""
    for name in SECRET_FILES:
        path = config / name
        if path.exists() and (mode := stat.S_IMODE(path.stat().st_mode)) != PRIVATE_FILE:
            raise ValueError(f"{path} has mode {mode:o}, must be 600")

    path = config / "prod.env"
    if not path.exists():
        return
    saved = _read_env(path)
    if missing := [key for key in PROD_ENV_KEYS if not saved.get(key)]:
        raise ValueError(
            f"{path} has no {', '.join(missing)}: put the old values back. "
            "Remove it only if nothing was ever deployed: new secrets do not open an old database."
        )
    if saved["DOMAIN"] != domain:
        raise ValueError(
            f"{path} is for {saved['DOMAIN']}, not {domain}: this script does not change domains."
        )


def initialize(config: Path, state: Path, domain: str) -> None:
    # Checked before anything is created: it goes into the nginx config.
    if not DOMAIN.fullmatch(domain):
        raise ValueError("the domain must be a full lowercase host name, such as api.example.com")

    _make_dir(config, PRIVATE_DIR)
    _check_existing(config, domain)
    env = [
        "# Written by scripts/init_prod_env.py. Secrets: never copy them off the server.",
        f"DOMAIN={domain}",
        f"PROD_CONFIG_DIR={config.absolute()}",
        f"PROD_STATE_DIR={state.absolute()}",
        f"POSTGRES_PASSWORD={secrets.token_hex(24)}",
        f"JWT_SECRET={secrets.token_hex(32)}",
    ]
    _write_new(config / "prod.env", "\n".join(env) + "\n")
    _write_new(config / "openai.env", OPENAI_TEMPLATE)
    _write_new(config / "mail.env", MAIL_TEMPLATE)
    _write_new(config / "restic.env", RESTIC_TEMPLATE)
    _write_new(config / "status.env", STATUS_TEMPLATE)

    # An existing prod.env wins over --state-dir.
    saved = _read_env(config / "prod.env")
    domain, state = saved["DOMAIN"], Path(saved["PROD_STATE_DIR"])
    _make_dir(state, PUBLIC_DIR)
    for name, mode in STATE_DIRS.items():
        _make_dir(state / name, mode)
    _write_new(state / "edge" / "server_name.conf", f"server_name {domain};\n", PUBLIC_FILE)
    _placeholder_cert(state / "tls", domain)

    if unknown := unknown_mail_names((config / "mail.env").read_text()):
        raise ValueError(f"mail.env has unknown settings: {', '.join(unknown)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    args = parser.parse_args()
    try:
        initialize(args.config_dir, args.state_dir, args.domain)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(
        f"Ready: {args.config_dir} and {args.state_dir}. Existing config files were left unchanged."
    )
    print(f"Now add the OpenAI key to {args.config_dir}/openai.env and SMTP to mail.env.")


if __name__ == "__main__":
    main()
