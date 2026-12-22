"""Email verification, password reset, the mail outbox and the SMTP driver."""

import asyncio
import datetime
import hashlib
import ipaddress
import logging
import re
import smtplib
import socket
import ssl
import threading
from collections.abc import Callable
from contextlib import contextmanager
from uuid import uuid4

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from fastapi import FastAPI
from sqlalchemy import event, text

from app.config import Settings
from app.mail import smtp, worker
from app.mail.config import MailSettings

PASSWORD = "a-secure-password-123"
NEW_PASSWORD = "another-password-456"
ACCEPTED = {"detail": "If the account exists, an email is on its way"}
INVALID_CODE = {"detail": "Invalid or expired code"}


@pytest.fixture
def settings() -> Settings:
    return Settings(ai_enabled=True, auth_email_verification_required=True)


def mail_settings(**overrides) -> MailSettings:
    values = {"smtp_host": "mail.invalid", "smtp_from": "noreply@example.com"}
    return MailSettings(**{**values, **overrides})


@pytest.fixture
def outbox(monkeypatch: pytest.MonkeyPatch) -> list:
    """Messages the mailer handed to the SMTP driver."""
    sent: list = []
    monkeypatch.setattr(smtp, "send", lambda settings, message: sent.append(message))
    return sent


async def deliver(app: FastAPI, settings: MailSettings | None = None) -> int:
    count = 0
    while await worker.deliver_once(app.state.session_factory, settings or mail_settings()):
        count += 1
    return count


def code_in(message) -> str:
    return re.search(r"^Code: (\S+)$", message.get_content(), re.MULTILINE).group(1)


async def query(app: FastAPI, statement: str, **params) -> list:
    async with app.state.session_factory() as session:
        result = await session.execute(text(statement), params)
        rows = result.all() if result.returns_rows else []
        await session.commit()
    return rows


async def login(client: httpx.AsyncClient, email: str, password: str = PASSWORD):
    return await client.post("/api/v1/auth/login", data={"username": email, "password": password})


async def forgot(client: httpx.AsyncClient, email: str):
    return await client.post("/api/v1/auth/password/forgot", json={"email": email})


async def resend(client: httpx.AsyncClient, email: str):
    return await client.post("/api/v1/auth/email/resend", json={"email": email})


async def reset(client: httpx.AsyncClient, code: str, password: str = NEW_PASSWORD):
    return await client.post(
        "/api/v1/auth/password/reset", json={"code": code, "new_password": password}
    )


async def verify(client: httpx.AsyncClient, owner: dict, code: str):
    return await client.post(
        "/api/v1/auth/email/verify", headers=owner["headers"], json={"code": code}
    )


async def reset_code(app, client, outbox: list, email: str) -> str:
    assert (await forgot(client, email)).status_code == 202
    await deliver(app)
    return code_in(outbox[-1])


async def rewrite(client: httpx.AsyncClient, owner: dict, created: dict):
    return await client.post(
        f"/api/v1/items/{created['id']}/ai/rewrite",
        headers={**owner["headers"], "Idempotency-Key": uuid4().hex},
        json={"instruction": "Shorten"},
    )


# Verification


async def test_registration_queues_a_verification_mail_only_when_required(app, account):
    await account()
    app.state.settings.auth_email_verification_required = False
    await account()

    assert [row.kind for row in await query(app, "SELECT kind FROM email_outbox")] == ["verify"]


async def test_rewrites_need_a_verified_email(app, client, account, item, outbox):
    owner = await account()
    created = await item(owner)

    refused = await rewrite(client, owner, created)
    assert refused.status_code == 403
    assert refused.json() == {"detail": "Email not verified"}

    assert await deliver(app) == 1
    assert outbox[0]["To"] == owner["email"]
    assert (await verify(client, owner, code_in(outbox[0]))).status_code == 204
    assert (await rewrite(client, owner, created)).status_code == 202


async def test_a_code_is_stored_only_as_a_hash_and_works_once(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    code = code_in(outbox[0])

    stored = await query(app, "SELECT code_hash FROM email_tokens")
    assert [row.code_hash for row in stored] == [hashlib.sha256(code.encode()).hexdigest()]
    assert code not in str(await query(app, "SELECT * FROM email_outbox"))

    assert (await verify(client, owner, code)).status_code == 204
    again = await verify(client, owner, code)
    assert again.status_code == 400
    assert again.json() == INVALID_CODE


async def test_expired_unknown_and_wrong_kind_codes_are_refused(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    verify_code = code_in(outbox[0])
    assert (await reset(client, verify_code)).status_code == 400
    assert (await verify(client, owner, "unknown-code")).status_code == 400

    await query(app, "UPDATE email_tokens SET expires_at = clock_timestamp() - interval '1 second'")
    assert (await verify(client, owner, verify_code)).status_code == 400
    assert (await login(client, owner["email"])).status_code == 200


async def test_verification_needs_sign_in(app, client, account, outbox):
    await account()
    await deliver(app)

    refused = await client.post("/api/v1/auth/email/verify", json={"code": code_in(outbox[0])})

    assert refused.status_code == 401
    rows = await query(app, "SELECT used_at FROM email_tokens")
    assert [row.used_at for row in rows] == [None]


async def test_another_accounts_code_is_refused_and_not_spent(app, client, account, outbox):
    owner, other = await account(), await account()
    await deliver(app)
    code = next(code_in(m) for m in outbox if m["To"] == owner["email"])

    foreign = await verify(client, other, code)
    unknown = await verify(client, other, "unknown-code")

    assert (foreign.status_code, foreign.content) == (unknown.status_code, unknown.content)
    assert foreign.status_code == 400 and foreign.json() == INVALID_CODE
    rows = await query(app, "SELECT email_verified_at FROM users")
    assert [row.email_verified_at for row in rows] == [None, None]
    assert (await verify(client, owner, code)).status_code == 204


async def test_the_mail_says_to_sign_in_first(app, account, outbox):
    await account()
    await deliver(app)

    assert "Sign in, then use this code to verify" in outbox[0].get_content()


async def test_rewrites_need_no_verification_when_the_setting_is_off(app, client, account, item):
    app.state.settings.auth_email_verification_required = False
    owner = await account()

    assert (await rewrite(client, owner, await item(owner))).status_code == 202


# Forgot and resend


async def statements_before_response(app: FastAPI, path: str, email: str):
    executed: list[str] = []
    seen: list[int] = []

    def record(connection, cursor, statement, *args) -> None:
        executed.append(statement)

    async def observed(scope, receive, send) -> None:
        async def watch(message) -> None:
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                seen.append(len(executed))
            await send(message)

        await app(scope, receive, watch)

    engine = app.state.engine.sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        transport = httpx.ASGITransport(app=observed)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.post(path, json={"email": email})
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return response, seen[0]


@pytest.mark.parametrize("path", ["/api/v1/auth/password/forgot", "/api/v1/auth/email/resend"])
async def test_known_and_unknown_emails_get_the_same_answer_with_no_database_work(
    app, account, path
):
    owner = await account()

    for email in (owner["email"], "nobody@example.com"):
        response, statements = await statements_before_response(app, path, email)
        assert (response.status_code, response.json(), statements) == (202, ACCEPTED, 0)


async def test_resend_queues_nothing_for_unknown_or_verified_accounts(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    await verify(client, owner, code_in(outbox[0]))

    for email in (owner["email"], "nobody@example.com"):
        assert (await resend(client, email)).status_code == 202

    assert await deliver(app) == 0


async def test_an_account_gets_at_most_three_mails_an_hour(app, client, account):
    owner = await account()

    await asyncio.gather(*(forgot(client, owner["email"]) for _ in range(4)))
    for _ in range(3):
        await forgot(client, owner["email"])

    rows = await query(app, "SELECT count(*) AS total FROM email_outbox")
    assert rows[0].total == 3


async def test_a_failed_lookup_still_answers_202_and_logs_no_address(
    app, client, account, monkeypatch, caplog
):
    owner = await account()

    def broken():
        raise OSError(f"cannot reach the database for {owner['email']}")

    monkeypatch.setattr(app.state, "session_factory", broken)
    response = await forgot(client, owner["email"])

    assert response.status_code == 202
    assert owner["email"] not in caplog.text


# Reset


async def test_reset_changes_the_password_and_ends_every_login(app, client, account, outbox):
    owner = await account()
    refresh_token = (await login(client, owner["email"])).json()["refresh_token"]
    await deliver(app)
    app.state.settings.auth_password_failure_limit = 1
    assert (await login(client, owner["email"], "incorrect-password-123")).status_code == 401
    first = await reset_code(app, client, outbox, owner["email"])
    second = await reset_code(app, client, outbox, owner["email"])

    assert (await reset(client, first)).status_code == 400
    assert (await reset(client, second)).status_code == 204

    refreshed = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert refreshed.status_code == 401
    assert (await login(client, owner["email"], NEW_PASSWORD)).status_code == 200
    rows = await query(app, "SELECT email_verified_at FROM users")
    assert rows[0].email_verified_at is not None


async def test_parallel_reset_with_one_code_has_exactly_one_winner(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    code = await reset_code(app, client, outbox, owner["email"])

    responses = await asyncio.gather(*(reset(client, code) for _ in range(2)))

    assert sorted(response.status_code for response in responses) == [204, 400]


async def test_password_change_voids_an_outstanding_reset_code(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    code = await reset_code(app, client, outbox, owner["email"])
    changed = await client.post(
        "/api/v1/auth/password",
        headers=owner["headers"],
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
    )

    assert changed.status_code == 204
    assert (await reset(client, code)).status_code == 400


async def test_login_verified_before_a_reset_issues_nothing(
    app, client, account, outbox, monkeypatch
):
    owner = await account()
    await deliver(app)
    code = await reset_code(app, client, outbox, owner["email"])
    paused, release = asyncio.Event(), asyncio.Event()
    check = app.state.passwords.verify

    async def paused_verify(password: str, password_hash: str) -> bool:
        matched = await check(password, password_hash)
        paused.set()
        await release.wait()
        return matched

    monkeypatch.setattr(app.state.passwords, "verify", paused_verify)
    logging_in = asyncio.create_task(login(client, owner["email"]))
    await asyncio.wait_for(paused.wait(), timeout=5)
    try:
        assert (await reset(client, code)).status_code == 204
    finally:
        release.set()

    assert (await logging_in).status_code == 401


# Mailer


async def test_a_failed_send_backs_off_and_stops_after_five_attempts(
    app, account, monkeypatch, caplog
):
    owner = await account()
    attempted: list = []

    def refuse(settings, message) -> None:
        attempted.append(message)
        raise smtplib.SMTPRecipientsRefused({owner["email"]: (550, b"no")})

    monkeypatch.setattr(smtp, "send", refuse)
    with caplog.at_level(logging.INFO, logger="app.mail"):
        for attempt in range(7):
            await worker.deliver_once(app.state.session_factory, mail_settings())
            row = (
                await query(
                    app,
                    "SELECT sent_at, lease_token, attempts, "
                    "available_at > clock_timestamp() AS later FROM email_outbox",
                )
            )[0]
            assert row.sent_at is None and row.lease_token is None
            # Each real attempt pushes the next one into the future.
            assert row.later or attempt >= 5
            await query(app, "UPDATE email_outbox SET available_at = clock_timestamp()")

    assert len(attempted) == 5 and row.attempts == 5
    # Only the newest code still works.
    live = await query(app, "SELECT code_hash FROM email_tokens WHERE used_at IS NULL")
    assert [r.code_hash for r in live] == [
        hashlib.sha256(code_in(attempted[-1]).encode()).hexdigest()
    ]
    assert "SMTPRecipientsRefused" in caplog.text
    assert owner["email"] not in caplog.text
    assert code_in(attempted[-1]) not in caplog.text


async def test_two_mailers_send_one_mail_once(app, account, outbox):
    await account()

    results = await asyncio.gather(
        *(worker.deliver_once(app.state.session_factory, mail_settings()) for _ in range(2))
    )

    assert sorted(results) == [False, True] and len(outbox) == 1


async def test_a_link_carries_the_code_only_when_a_base_url_is_set(app, account, outbox):
    await account()
    await deliver(app, mail_settings(email_link_base_url="https://app.example.com/"))
    await account()
    await deliver(app)

    code = code_in(outbox[0])
    assert f"https://app.example.com/verify-email#code={code}" in outbox[0].get_content()
    assert "https://" not in outbox[1].get_content()


async def test_purge_removes_only_old_rows(app, client, account):
    owner = await account()
    await login(client, owner["email"])
    await query(
        app,
        "UPDATE refresh_tokens SET expires_at = clock_timestamp() - interval '1 second' "
        "WHERE id = (SELECT id FROM refresh_tokens LIMIT 1)",
    )
    await account()
    await query(
        app,
        "UPDATE email_outbox SET created_at = clock_timestamp() - interval '8 days' "
        "WHERE user_id = :user",
        user=owner["id"],
    )

    await worker.purge(app.state.session_factory)

    assert len(await query(app, "SELECT id FROM refresh_tokens")) == 2
    assert len(await query(app, "SELECT id FROM email_outbox")) == 1


# SMTP driver and settings


@pytest.mark.parametrize(
    "overrides",
    [
        {"smtp_username": "user"},
        {"smtp_password": "secret"},
        {"email_link_base_url": "http://app.example.com"},
        {"smtp_from": "not-an-address"},
        {"smtp_security": "none"},
    ],
)
def test_unsafe_mail_settings_are_refused(overrides):
    with pytest.raises(ValueError):
        mail_settings(**overrides)


def test_empty_optional_mail_settings_mean_unset():
    loaded = mail_settings(smtp_username="", smtp_password="", email_link_base_url="")

    assert loaded.smtp_username is None and loaded.email_link_base_url is None


def write_certificate(directory) -> tuple[str, str]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = directory / "cert.pem", directory / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(cert_path), str(key_path)


@contextmanager
def fake_smtp(context: ssl.SSLContext | None, commands: list[str]):
    """One SMTP session. With no context it offers no STARTTLS."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        connection, _ = listener.accept()
        stream = connection.makefile("rwb")

        def reply(line: str) -> None:
            stream.write(f"{line}\r\n".encode())
            stream.flush()

        reply("220 fake")
        encrypted = False
        while line := stream.readline().decode().rstrip():
            verb = line.split()[0].upper()
            commands.append(f"{verb} tls={encrypted}")
            if verb == "EHLO":
                offer = "STARTTLS" if context and not encrypted else "AUTH PLAIN"
                reply("250-fake")
                reply(f"250 {offer}")
            elif verb == "STARTTLS":
                reply("220 go")
                try:
                    connection = context.wrap_socket(connection, server_side=True)
                except (ssl.SSLError, OSError):
                    return
                stream = connection.makefile("rwb")
                encrypted = True
            elif verb == "DATA":
                reply("354 send")
                while stream.readline() not in (b".\r\n", b""):
                    pass
                reply("250 ok")
            elif verb == "AUTH":
                reply("235 ok")
            elif verb == "QUIT":
                reply("221 bye")
                return
            else:
                reply("250 ok")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        thread.join(timeout=5)
        listener.close()


def send_to(port: int) -> None:
    settings = mail_settings(
        smtp_host="127.0.0.1", smtp_port=port, smtp_username="user", smtp_password="secret"
    )
    smtp.send(settings, smtp.compose(settings, "to@example.com", "Subject", "Body\n"))


def server_context(cert: str, key: str) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def exercise(context: ssl.SSLContext | None, expected: Callable | None) -> list[str]:
    commands: list[str] = []
    with fake_smtp(context, commands) as port:
        if expected is None:
            send_to(port)
        else:
            with pytest.raises(expected):
                send_to(port)
    return commands


def test_smtp_logs_in_and_sends_only_inside_tls(tmp_path, monkeypatch):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)

    commands = exercise(server_context(cert, key), None)

    assert "AUTH tls=True" in commands and "DATA tls=True" in commands
    assert not any(command in commands for command in ("AUTH tls=False", "MAIL tls=False"))


def test_smtp_sends_nothing_without_starttls_or_a_trusted_certificate(tmp_path):
    cert, key = write_certificate(tmp_path)

    plain = exercise(None, smtplib.SMTPNotSupportedError)
    untrusted = exercise(server_context(cert, key), ssl.SSLCertVerificationError)

    for commands in (plain, untrusted):
        assert not any(c.startswith(("AUTH", "MAIL", "DATA")) for c in commands)
