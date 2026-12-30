"""Production Compose file and edge config. No connections."""

import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
import yaml

from app.schemas import ItemPage, ItemResponse

ROOT = Path(__file__).resolve().parents[1]
STACK = ROOT / "compose.prod.yaml"
EDGE = ROOT / "docker" / "edge" / "nginx.prod.conf"

LONG_RUNNING = {"edge", "api", "db", "redis", "kafka", "dispatcher", "worker", "mailer"}
ONE_SHOT = {"migrate", "topic-init", "certbot", "release-check", "restic"}
# Settings an image must know, or it would silently run without that protection.
GUARDS = {
    "auth_registration_mode",
    "auth_email_verification_required",
    "item_owner_limit",
    "ai_owner_daily_limit",
    "ai_global_daily_limit",
}
# Only these may reach the internet; everything else sits on internal networks.
ONLINE = {"edge", "worker", "mailer", "certbot", "restic"}
SERVER_MIB = 6 * 1024
PINNED = re.compile(r"[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}")
RELEASE = re.compile(r"\$\{(APP|MIGRATE|POSTGRES)_IMAGE:-release\.invalid/[a-z]+:unset\}")


def stack() -> dict:
    return yaml.safe_load(STACK.read_text())


def services() -> dict:
    return stack()["services"]


def environment(name: str) -> dict:
    return services()[name].get("environment", {})


def mib(limit: str) -> int:
    number, unit = int(limit[:-1]), limit[-1]
    return number * 1024 if unit == "g" else number


def test_standalone_project_with_the_launch_services():
    assert stack()["name"] == "fastapi-prod"
    assert set(services()) == LONG_RUNNING | ONE_SHOT


def test_only_the_edge_publishes_ports():
    published = {name: body["ports"] for name, body in services().items() if "ports" in body}
    assert published == {"edge": ["${PROD_HTTP_PORT:-80}:80", "${PROD_HTTPS_PORT:-443}:443"]}
    for body in services().values():
        assert "network_mode" not in body and not body.get("privileged")


def test_only_named_services_reach_the_internet():
    networks = stack()["networks"]
    online = {
        name
        for name, body in services().items()
        if any(not (networks[net] or {}).get("internal") for net in body["networks"])
    }
    assert online == ONLINE


def test_the_edge_reaches_only_the_api():
    edge = set(services()["edge"]["networks"])
    shared = {name for name, body in services().items() if edge & set(body["networks"])}
    assert shared == {"edge", "api"}


@pytest.mark.parametrize("name", sorted(LONG_RUNNING | ONE_SHOT))
def test_every_service_is_limited_and_rotates_logs(name):
    body = services()[name]
    assert body["restart"] == ("unless-stopped" if name in LONG_RUNNING else "no")
    assert body["mem_limit"]
    assert body["logging"]["options"] == {"max-size": "10m", "max-file": "5"}
    assert "build" not in body
    assert PINNED.fullmatch(body["image"]) or RELEASE.fullmatch(body["image"]), body["image"]


def test_long_running_limits_fit_the_server():
    assert sum(mib(services()[name]["mem_limit"]) for name in LONG_RUNNING) <= SERVER_MIB


def test_database_connections_fit_the_server():
    pools = [
        int(env["DB_POOL_SIZE"])
        for name in services()
        if "DB_POOL_SIZE" in (env := environment(name))
    ]
    # PostgreSQL allows 100: at least 20 stay outside the pools (migrations, backups, admin).
    assert len(pools) == 4 and sum(pools) <= 80


def test_migrations_keep_their_own_image_pin():
    assert "MIGRATE_IMAGE" in services()["migrate"]["image"]
    for name in ("api", "dispatcher", "worker", "mailer", "release-check"):
        assert "APP_IMAGE" in services()[name]["image"]


def test_launch_settings():
    expected = {
        "AI_ENABLED": "true",
        "RAG_ENABLED": "false",
        "ASSISTANT_ENABLED": "false",
        "AUTH_REGISTRATION_MODE": "invite",
        "AUTH_EMAIL_VERIFICATION_REQUIRED": "true",
        "AUTH_HASH_QUEUE_TIMEOUT_SECONDS": "1",
        "ITEM_OWNER_LIMIT": "1000",
        "AI_OWNER_DAILY_LIMIT": "20",
        "AI_GLOBAL_DAILY_LIMIT": "500",
        "AI_QUEUE_TIMEOUT_SECONDS": "900",
    }
    for name in ("api", "dispatcher", "worker", "mailer"):
        assert expected.items() <= environment(name).items(), name


def test_no_empty_or_unneeded_settings():
    for name, body in services().items():
        for key, value in body.get("environment", {}).items():
            assert value not in (None, ""), (name, key)
            # An empty or stray RAG_* value alone can stop the dispatcher.
            assert not key.startswith("RAG_") or key == "RAG_ENABLED", (name, key)
            assert not key.startswith("OTEL_"), (name, key)


def test_openai_key_reaches_only_the_worker():
    files = {name: body["env_file"] for name, body in services().items() if "env_file" in body}
    # restic.env is checked with the restic service, in test_prod_backup.py.
    assert set(files) == {"worker", "mailer", "restic"}
    for name, filename in (("worker", "openai.env"), ("mailer", "mail.env")):
        (entry,) = files[name]
        # raw: a typed value with `$` or `#` is taken as it is.
        assert entry == {
            "path": f"${{PROD_CONFIG_DIR:-/etc/fastapi}}/{filename}",
            "format": "raw",
        }
    for name in services():
        assert "OPENAI_API_KEY" not in environment(name), name
    assert environment("worker")["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
    assert "tests/support" not in STACK.read_text()


@pytest.mark.parametrize(
    "name",
    ["api", "dispatcher", "worker", "mailer", "migrate", "release-check"]
    + ["db", "redis", "kafka", "topic-init"],
)
def test_app_containers_hold_no_privileges(name):
    body = services()[name]
    assert body["cap_drop"] == ["ALL"]
    assert body["security_opt"] == ["no-new-privileges:true"]


def test_stores_start_as_their_own_user():
    """With no capability, an entrypoint that starts as root cannot step down."""
    assert services()["db"]["user"] == "postgres"
    assert services()["redis"]["user"] == "redis"


def test_the_edge_adds_back_only_what_nginx_needs():
    body = services()["edge"]
    assert body["cap_drop"] == ["ALL"] and body["read_only"]
    assert body["security_opt"] == ["no-new-privileges:true"]
    assert sorted(body["cap_add"]) == ["CHOWN", "DAC_OVERRIDE", "SETGID", "SETUID"]


def test_secrets_have_no_fixed_values():
    for name in services():
        for key in ("DB_PASSWORD", "POSTGRES_PASSWORD", "JWT_SECRET"):
            value = environment(name).get(key)
            assert value is None or value.startswith("${"), (name, key)


def run_release_check(monkeypatch, fields: set[str]) -> None:
    """Run the check's program against settings classes that have these fields."""
    program = services()["release-check"]["command"][-1]
    for module, name in (("app.config", "Settings"), ("app.ai.config", "AISettings")):
        fake = ModuleType(module)
        setattr(fake, name, SimpleNamespace(model_fields=dict.fromkeys(fields)))
        monkeypatch.setitem(sys.modules, module, fake)
    exec(compile(program, "release-check", "exec"), {})


def test_an_image_with_every_guard_passes(monkeypatch):
    run_release_check(monkeypatch, GUARDS)


@pytest.mark.parametrize("missing", sorted(GUARDS))
def test_an_image_without_a_guard_is_refused(monkeypatch, missing):
    with pytest.raises(SystemExit, match=missing):
        run_release_check(monkeypatch, GUARDS - {missing})


@pytest.mark.parametrize("name", ["api", "worker"])
def test_the_guarded_services_wait_for_the_check(name):
    waits = services()[name]["depends_on"]["release-check"]
    assert waits == {"condition": "service_completed_successfully"}


def test_every_guard_is_set_in_the_stack():
    assert {guard.upper() for guard in GUARDS} <= set(environment("api"))


def largest_response() -> int:
    """A full page of items at the field limits, every character escaped to six bytes."""
    now = datetime.now(UTC)
    worst = "\x01"
    item = ItemResponse(
        id=uuid4(), title=worst * 200, description=worst * 5000, created_at=now, updated_at=now
    )
    page = ItemPage(items=[item] * 100, next_cursor="x" * 512)
    return len(page.model_dump_json().encode())


def directive(name: str) -> int:
    (value,) = re.findall(rf"^\s*{name} (\d+)m?;", EDGE.read_text(), re.MULTILINE)
    return int(value)


def test_slow_clients_cannot_fill_the_edge_temp_space():
    body = services()["edge"]
    assert not any(mount.startswith("/var/cache/nginx") for mount in body["tmpfs"])
    (cache,) = [m for m in body["volumes"] if m["target"] == "/var/cache/nginx"]
    assert cache["type"] == "volume" and cache["source"] in stack()["volumes"]
    per_response = directive("proxy_max_temp_file_size") * 1024**2
    # nginx takes even the largest response off the API, which holds less memory for it.
    assert per_response >= largest_response() > 3_000_000
    # One request per connection (no HTTP/2), and this caps the requests of all clients.
    assert "http2" not in EDGE.read_text()
    assert "limit_conn_zone $server_name zone=total:" in EDGE.read_text()
    deploy_keeps_free = 5 * 1024**3
    assert directive("limit_conn total") * per_response <= deploy_keeps_free // 2


def server_blocks() -> list[str]:
    text = EDGE.read_text()
    return re.split(r"^    server \{$", text, flags=re.MULTILINE)[1:]


def https_block() -> str:
    (block,) = [b for b in server_blocks() if "server_name.conf" in b and "listen 443 ssl" in b]
    return block


@pytest.mark.parametrize(
    "path",
    [
        "/docs",
        "/redoc",
        "/openapi.json",
        "/api/v1/rag",
        "/api/v1/assistant",
        "/api/v1/residence",
    ],
)
def test_edge_hides_what_is_not_launched(path):
    block = https_block()
    assert f"location ^~ {path} {{\n            return 404" in block


def test_edge_sends_hsts_and_redirects_plain_http():
    assert 'add_header Strict-Transport-Security "max-age=86400" always;' in https_block()
    (plain,) = [b for b in server_blocks() if "listen 80;" in b and "server_name.conf" in b]
    assert "location ^~ /.well-known/acme-challenge/" in plain
    assert "return 301 https://$host$request_uri;" in plain
    assert "proxy_pass" not in plain


def test_edge_closes_unknown_names():
    text = EDGE.read_text()
    assert "listen 80 default_server;" in text and "return 444;" in text
    assert "listen 443 ssl default_server;" in text and "ssl_reject_handshake on;" in text


def test_refresh_and_logout_have_their_own_rate():
    block = https_block()
    for path in ("/api/v1/auth/refresh", "/api/v1/auth/logout"):
        assert f"location {path} {{\n            limit_req zone=session " in block
    assert "location /api/v1/auth/ {\n            limit_req zone=auth " in block


def test_edge_logs_no_query_strings_or_headers():
    (log_format,) = re.findall(r"log_format edge (.*?);", EDGE.read_text(), re.DOTALL)
    assert "$request_uri" not in log_format and "$http_" not in log_format
    assert '"$request ' not in log_format and "$args" not in log_format


def test_a_migration_cannot_be_left_half_applied():
    """A deploy that fails or is killed in `migrate` leaves the schema as it was. That holds
    while all pending revisions run in one transaction and none leaves it."""
    migrations = Path(__file__).parents[1] / "migrations"
    environment = (migrations / "env.py").read_text()
    assert "with context.begin_transaction():" in environment
    assert "transaction_per_migration" not in environment
    for revision in (migrations / "versions").glob("*.py"):
        text = revision.read_text()
        for escape in ("autocommit_block", "CONCURRENTLY", "postgresql_concurrently", "COMMIT"):
            assert escape not in text, f"{revision.name}: {escape}"


@pytest.mark.parametrize("name", ["compose.prod.yaml", "compose.restore-test.yaml"])
def test_the_database_is_healthy_only_when_it_listens_on_tcp(name):
    """While it initialises, PostgreSQL runs a temporary server on its socket only."""
    stack = yaml.safe_load((Path(__file__).parents[1] / name).read_text())
    assert "-h 127.0.0.1" in stack["services"]["db"]["healthcheck"]["test"][-1]


def test_a_stopped_mailer_can_finish_a_slow_send():
    """It finishes the mail in hand: a slow confirmation, then a slow goodbye. A killed
    one sends again, and the new code voids the one already delivered."""
    setup = run_path(str(Path(__file__).parents[1] / "scripts" / "init_prod_env.py"))
    line = re.search(r"^SMTP_TIMEOUT_SECONDS=(\d+)$", setup["MAIL_TEMPLATE"], re.MULTILINE)
    grace = int(services()["mailer"]["stop_grace_period"].removesuffix("s"))
    assert grace >= 3 * int(line[1])
