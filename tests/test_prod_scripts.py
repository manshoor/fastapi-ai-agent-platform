"""Server setup and certificate scripts. No containers or network."""

import ast
import fcntl
import os
import stat
import subprocess
from pathlib import Path
from runpy import run_path

import pytest

from app.ai.config import AISettings
from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
# Scripts that run on the server, where Python is the system's: 3.12 on Ubuntu 24.04.
SERVER_SCRIPTS = ("init_prod_env.py", "prod_certs.py")

init = run_path(str(SCRIPTS / "init_prod_env.py"))
certs = run_path(str(SCRIPTS / "prod_certs.py"))

DOMAIN = "api.example.test"


def initialize(tmp_path: Path, domain: str = DOMAIN) -> tuple[Path, Path]:
    config, state = tmp_path / "config", tmp_path / "state"
    init["initialize"](config, state, domain)
    return config, state


def values(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.mark.parametrize("name", SERVER_SCRIPTS)
def test_server_scripts_parse_on_the_server_python(name):
    ast.parse((SCRIPTS / name).read_text(), feature_version=(3, 12))


def test_secrets_are_private_and_accepted_by_the_app(tmp_path, monkeypatch):
    # A set DATABASE_URL would replace the generated password under test.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config, _ = initialize(tmp_path)
    assert mode(config) == 0o700
    for name in ("prod.env", "openai.env", "mail.env"):
        assert mode(config / name) == 0o600, name
    env = values(config / "prod.env")
    assert env["DOMAIN"] == DOMAIN
    assert env["PROD_CONFIG_DIR"] == str(config)
    settings = dict(
        db_host="db",
        db_port=5432,
        db_name="app",
        db_user="app",
        db_password=env["POSTGRES_PASSWORD"],
    )
    Settings(redis_url="redis://redis:6379/0", jwt_secret=env["JWT_SECRET"], **settings)
    AISettings(**settings)
    # The user types these on the server.
    assert values(config / "openai.env") == {}
    # The one live line: a slower confirmation than this delivers codes that never work.
    assert values(config / "mail.env") == {"SMTP_TIMEOUT_SECONDS": "30"}
    template = (config / "mail.env").read_text()
    for name in (
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_SECURITY",
        "SMTP_USERNAME",
        "SMTP_PASSWORD",
        "SMTP_FROM",
        "EMAIL_LINK_BASE_URL",
        "MAIL_POLL_SECONDS",
    ):
        assert f"# {name}=" in template, name


def test_a_second_run_changes_nothing(tmp_path):
    config, state = initialize(tmp_path)
    (config / "openai.env").write_text("OPENAI_API_KEY=typed-by-the-user\n")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    initialize(tmp_path)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def files(folder: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_another_domain_is_refused(tmp_path):
    initialize(tmp_path)
    before = files(tmp_path)
    with pytest.raises(ValueError, match=f"{DOMAIN}.*other.example.test"):
        initialize(tmp_path, "other.example.test")
    assert files(tmp_path) == before


@pytest.mark.parametrize("name", ["prod.env", "openai.env", "mail.env"])
@pytest.mark.parametrize("bits", [0o644, 0o640, 0o400])
def test_a_secret_file_with_another_mode_is_refused(tmp_path, name, bits):
    config, _ = initialize(tmp_path)
    (config / name).chmod(bits)
    with pytest.raises(ValueError, match=f"{name} has mode {bits:o}"):
        initialize(tmp_path)
    assert mode(config / name) == bits


@pytest.mark.parametrize("text", ["", "# only a comment\n", "DOMAIN=api.example.test\n"])
def test_an_empty_or_cut_prod_env_is_named(tmp_path, text):
    config = tmp_path / "config"
    config.mkdir(mode=0o700)
    (config / "prod.env").touch(mode=0o600)
    (config / "prod.env").write_text(text)
    with pytest.raises(ValueError, match="prod.env has no"):
        initialize(tmp_path)
    assert (config / "prod.env").read_text() == text
    assert not (tmp_path / "state").exists()


def test_the_edge_can_start_before_a_certificate_is_issued(tmp_path):
    _, state = initialize(tmp_path)
    assert (state / "edge" / "server_name.conf").read_text() == f"server_name {DOMAIN};\n"
    assert mode(state / "tls" / "edge.pem") == 0o600
    subprocess.run(
        ["openssl", "x509", "-noout", "-checkend", "3600", "-in", state / "tls" / "edge.pem"],
        check=True,
        capture_output=True,
    )
    # nginx's unprivileged worker reads the challenge folder.
    assert mode(state / "acme") == 0o755
    assert mode(state / "letsencrypt") == 0o700


def public_keys(pem: Path) -> tuple[bytes, bytes]:
    """The public key the certificate names, and the one of the private key."""
    certificate = ["openssl", "x509", "-noout", "-pubkey", "-in", pem]
    key = ["openssl", "pkey", "-pubout", "-in", pem]
    return tuple(
        subprocess.run(command, check=True, capture_output=True).stdout
        for command in (certificate, key)
    )


def test_the_placeholder_is_one_file_with_its_own_key(tmp_path):
    """One file, renamed into place: there is never half a pair."""
    _, state = initialize(tmp_path)
    assert [path.name for path in (state / "tls").iterdir()] == ["edge.pem"]
    certificate, key = public_keys(state / "tls" / "edge.pem")
    assert certificate == key


def test_a_rerun_refuses_an_unknown_mail_setting(tmp_path):
    config, _ = initialize(tmp_path)
    (config / "mail.env").write_text("SMTP_HOST=mail.example.test\nSMTP_PASWORD=local-fake\n")
    with pytest.raises(ValueError, match="SMTP_PASWORD") as refused:
        initialize(tmp_path)
    assert "local-fake" not in str(refused.value)
    (config / "mail.env").write_text("SSL_CERT_FILE=/etc/ssl/test.pem\nMAIL_POLL_SECONDS=2\n")
    initialize(tmp_path)


@pytest.mark.parametrize(
    "line",
    [
        "SMTP_PASSWORD local-fake",
        "SMTP_PASSWORD: local-fake",
        "SMTP_PASSWORD local-fake=",
        "SMTP_PASSWORD",
    ],
)
def test_a_malformed_mail_line_is_refused_without_its_value(tmp_path, line):
    config, _ = initialize(tmp_path)
    (config / "mail.env").write_text(f"# comment\n{line}\n")
    with pytest.raises(ValueError, match="line 2") as refused:
        initialize(tmp_path)
    assert "local-fake" not in str(refused.value)


@pytest.mark.parametrize(
    "domain",
    ["", "localhost", "a.test; return 200", "a test.com", "-a.test", "a..test", "a.test\n"],
)
def test_a_bad_domain_creates_nothing(tmp_path, domain):
    with pytest.raises(ValueError):
        initialize(tmp_path, domain)
    assert list(tmp_path.iterdir()) == []


def test_an_open_config_folder_is_refused(tmp_path):
    (tmp_path / "config").mkdir(mode=0o755)
    os.chmod(tmp_path / "config", 0o755)
    with pytest.raises(ValueError):
        initialize(tmp_path)
    assert list((tmp_path / "config").iterdir()) == []


def test_a_linked_config_folder_is_refused(tmp_path):
    (tmp_path / "elsewhere").mkdir(mode=0o700)
    (tmp_path / "config").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError):
        initialize(tmp_path)
    assert list((tmp_path / "elsewhere").iterdir()) == []


class Recorder:
    def __init__(self, failing: str | None = None) -> None:
        self.commands: list[list[str]] = []
        self.failing = failing

    def __call__(self, command: list[str]) -> int:
        self.commands.append(command)
        return int(self.failing is not None and self.failing in command)


def run(tmp_path: Path, *arguments: str, failing: str | None = None) -> tuple[int, list]:
    config = tmp_path / "config"
    if not config.exists():
        initialize(tmp_path)
    recorder = Recorder(failing)
    code = certs["main"](["--config-dir", str(config), *arguments], recorder)
    return code, recorder.commands


def starts(commands: list) -> list:
    return [command for command in commands if "up" in command]


def test_check_is_a_dry_run(tmp_path):
    code, commands = run(tmp_path, "check", "--agree-tos")
    assert code == 0
    (start, request) = commands
    assert start[-7:-5] == ["up", "--wait"] and start[-3:] == ["--detach", "--no-deps", "edge"]
    assert "--dry-run" in request
    assert request[request.index("-d") + 1] == DOMAIN


def test_issue_needs_the_operator_to_accept_the_terms(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, "issue")


def test_issue_installs_the_certificate_and_reloads_after_a_check(tmp_path):
    code, commands = run(tmp_path, "issue", "--agree-tos", "--email", "me@example.test")
    assert code == 0
    start, request, install, test, reload = commands
    assert start[-1] == "edge" and "up" in start
    assert "--agree-tos" in request
    # certbot ignores a failing hook, so installing is its own step with its own exit code.
    assert "--deploy-hook" not in request
    assert request[request.index("--email") + 1] == "me@example.test"
    assert install[-2:] == ["certbot", "/hooks/install-cert.sh"]
    assert "RENEWED_LINEAGE=/etc/letsencrypt/live/edge" in install
    assert test[-3:] == ["edge", "nginx", "-t"]
    assert reload[-4:] == ["edge", "nginx", "-s", "reload"]


def test_a_renewal_never_starts_the_edge(tmp_path):
    code, commands = run(tmp_path, "renew")
    assert code == 0
    assert starts(commands) == []
    assert commands[0][-6:] == ["exec", "--index", "1", "-T", "edge", "true"]
    assert commands[-1][-4:] == ["edge", "nginx", "-s", "reload"]


def test_a_stopped_edge_stays_stopped(tmp_path, capsys):
    """Nothing could answer the challenge, so certbot does not run either."""
    code, commands = run(tmp_path, "renew", failing="true")
    assert code == 0
    assert len(commands) == 1
    assert "not running" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("failing", "steps"), [("certbot", 2), ("/hooks/install-cert.sh", 3), ("-t", 4)]
)
def test_a_failed_step_stops_before_the_reload(tmp_path, failing, steps):
    code, commands = run(tmp_path, "renew", failing=failing)
    assert code != 0
    assert len(commands) == steps
    assert not any("reload" in command for command in commands)


def test_certificate_commands_name_the_project(tmp_path):
    _, commands = run(tmp_path, "renew")
    assert all(c[2:4] == ["--project-name", "fastapi-prod"] for c in commands)


@pytest.mark.parametrize("action", [["check", "--agree-tos"], ["issue", "--agree-tos"], ["renew"]])
def test_nothing_runs_while_a_deploy_holds_the_lock(tmp_path, capsys, action):
    _, state = initialize(tmp_path)
    with open(state / "deploy.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        code, commands = run(tmp_path, *action)
    assert code != 0 and commands == []
    assert "another" in capsys.readouterr().err


def test_certificates_use_the_files_of_the_running_release(tmp_path):
    """Not the checkout's: `issue` must not recreate the edge with another config."""
    _, state = initialize(tmp_path)
    (state / "release.env").write_text(f"APP_COMMIT={'a' * 40}\n")
    saved = state / "releases" / ("a" * 40)
    saved.mkdir(parents=True)
    (saved / "compose.prod.yaml").touch()
    _, commands = run(tmp_path, "issue", "--agree-tos")
    assert commands[0][commands[0].index("-f") + 1] == str(saved / "compose.prod.yaml")


def test_issue_can_replace_a_certificate_that_is_not_due(tmp_path):
    _, commands = run(tmp_path, "issue", "--agree-tos", "--replace")
    assert "--force-renewal" in commands[1] and "--keep-until-expiring" not in commands[1]


APP_STOP = ["stop", "api", "worker", "dispatcher", "mailer"]


@pytest.mark.parametrize("action", ["check", "issue"])
def test_certificates_open_a_stopped_edge_only_without_the_app(tmp_path, capsys, action):
    """The app behind it was not checked. The edge alone answers the challenge."""
    _, state = initialize(tmp_path)
    (state / "edge.stopped").touch()
    # `exec edge true` fails: the edge is not running.
    code, commands = run(tmp_path, action, "--agree-tos", failing="true")
    assert code == 0
    assert commands[1][-5:] == APP_STOP and "up" in commands[2]
    assert (state / "edge.stopped").exists()
    assert "kept stopped" in capsys.readouterr().out


def test_certificates_leave_the_app_of_a_running_edge_alone(tmp_path):
    _, state = initialize(tmp_path)
    (state / "edge.stopped").touch()
    code, commands = run(tmp_path, "issue", "--agree-tos")
    assert code == 0 and not any("stop" in command for command in commands)


def test_certificates_do_not_open_the_edge_if_the_app_cannot_be_stopped(tmp_path):
    _, state = initialize(tmp_path)
    (state / "edge.stopped").touch()

    class Stuck(Recorder):
        def __call__(self, command):
            return super().__call__(command) or int("stop" in command)

    recorder = Stuck("true")
    arguments = ["--config-dir", str(tmp_path / "config"), "issue", "--agree-tos"]
    assert certs["main"](arguments, recorder) != 0
    assert not starts(recorder.commands)


def test_the_certificate_edge_start_has_a_limit(tmp_path):
    _, commands = run(tmp_path, "issue", "--agree-tos")
    assert "--wait-timeout" in commands[0]


def test_compose_reads_the_release_file_once_it_exists(tmp_path):
    _, state = initialize(tmp_path)
    _, commands = run(tmp_path, "renew")
    assert str(state / "release.env") not in commands[0]
    (state / "release.env").write_text("APP_IMAGE=x\n")
    _, commands = run(tmp_path, "renew")
    assert str(state / "release.env") in commands[0]


def pair(folder: Path, name: str) -> None:
    folder.mkdir()
    command = ["openssl", "req", "-x509", "-nodes", "-days", "1", "-subj", f"/CN={name}"]
    command += ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1"]
    command += ["-keyout", folder / "privkey.pem", "-out", folder / "fullchain.pem"]
    subprocess.run(command, check=True, capture_output=True)


def install(lineage: Path, target: Path, path: Path | None = None) -> int:
    env = {**os.environ, "RENEWED_LINEAGE": str(lineage), "TLS_DIR": str(target)}
    if path:
        env["PATH"] = f"{path}{os.pathsep}{env['PATH']}"
    command = ["sh", ROOT / "docker" / "edge" / "install-cert.sh"]
    return subprocess.run(command, env=env, capture_output=True, check=False).returncode


def installed_and_new(tmp_path: Path) -> tuple[Path, Path]:
    lineage, target = tmp_path / "lineage", tmp_path / "tls"
    pair(lineage, "new")
    pair(tmp_path / "before", "old")
    target.mkdir()
    old = tmp_path / "before"
    (target / "edge.pem").write_bytes(
        (old / "fullchain.pem").read_bytes() + (old / "privkey.pem").read_bytes()
    )
    return lineage, target


def test_certbot_hook_installs_one_file(tmp_path):
    lineage, target = installed_and_new(tmp_path)
    assert install(lineage, target) == 0
    combined = (lineage / "fullchain.pem").read_bytes() + (lineage / "privkey.pem").read_bytes()
    assert files(target) == {target / "edge.pem": combined}
    assert mode(target / "edge.pem") == 0o600


@pytest.mark.parametrize("broken", ["another key", "not a key", "not a certificate", "no key"])
def test_a_bad_pair_is_refused_and_the_old_one_kept(tmp_path, broken):
    lineage, target = installed_and_new(tmp_path)
    if broken == "another key":
        pair(tmp_path / "third", "third")
        (tmp_path / "third" / "privkey.pem").replace(lineage / "privkey.pem")
    elif broken == "not a key":
        (lineage / "privkey.pem").write_text("cut\n")
    elif broken == "not a certificate":
        (lineage / "fullchain.pem").write_text("cut\n")
    else:
        (lineage / "privkey.pem").unlink()
    before = files(target)
    assert install(lineage, target) != 0
    assert files(target) == before


@pytest.mark.parametrize("tool", ["cat", "mv"])
def test_an_install_whose_step_fails_keeps_the_old_one(tmp_path, tool):
    """cat fails after writing everything: only `set -e` stops the rename."""
    lineage, target = installed_and_new(tmp_path)
    shim = tmp_path / "shim"
    shim.mkdir()
    body = '/bin/cat "$@"\nexit 1\n' if tool == "cat" else "exit 1\n"
    (shim / tool).write_text(f"#!/bin/sh\n{body}")
    (shim / tool).chmod(0o755)
    before = files(target)
    assert install(lineage, target, shim) != 0
    assert files(target) == before


def test_a_certificate_command_ends_by_itself(tmp_path, monkeypatch):
    program = tmp_path / "bin" / "docker"
    program.parent.mkdir()
    program.write_text('#!/bin/sh\ncase "$1" in compose) exec sleep 30 ;; esac\n')
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{program.parent}:{os.environ['PATH']}")
    for name in certs["deploy"]["TIME_LIMITS"]:
        monkeypatch.setitem(certs["deploy"]["TIME_LIMITS"], name, 1)
    for words in (["run", "certbot", "renew"], ["exec", "-T", "edge", "nginx", "-t"]):
        assert certs["_run"](["docker", "compose", *words]) != 0


@pytest.mark.parametrize("tool", ["cat", "openssl", "mv"])
def test_a_killed_install_keeps_the_old_one_and_can_be_repeated(tmp_path, tool):
    lineage, target = installed_and_new(tmp_path)
    shim = tmp_path / "shim"
    shim.mkdir()
    # Kills the script itself, so that no trap of it runs.
    (shim / tool).write_text("#!/bin/sh\nkill -9 $PPID\n")
    (shim / tool).chmod(0o755)
    before = (target / "edge.pem").read_bytes()
    assert install(lineage, target, shim) != 0
    assert (target / "edge.pem").read_bytes() == before
    assert install(lineage, target) == 0
    assert list(files(target)) == [target / "edge.pem"]


def test_the_written_mail_env_names_only_known_settings(tmp_path):
    setup = run_path(str(SCRIPTS / "init_prod_env.py"))
    assert setup["unknown_mail_names"](setup["MAIL_TEMPLATE"]) == []
