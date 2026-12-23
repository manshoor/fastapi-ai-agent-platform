"""Email verification, password reset, the mail outbox and the SMTP driver."""

import asyncio
import contextlib
import datetime
import hashlib
import ipaddress
import logging
import os
import re
import smtplib
import socket
import ssl
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from fastapi import FastAPI
from pydantic import BaseModel, model_validator
from sqlalchemy import event, text

from app.config import Settings
from app.mail import router, smtp, worker
from app.mail.codes import EmailKind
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
    while await once(app, settings) is not worker.Delivery.IDLE:
        count += 1
    return count


async def once(app: FastAPI, settings: MailSettings | None = None):
    return await worker.deliver_once(app.state.session_factory, settings or mail_settings())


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


async def change_password(client: httpx.AsyncClient, owner: dict):
    return await client.post(
        "/api/v1/auth/password",
        headers=owner["headers"],
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
    )


async def test_a_password_change_settles_waiting_reset_mail(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    await forgot(client, owner["email"])

    assert (await change_password(client, owner)).status_code == 204

    assert await deliver(app) == 0 and len(outbox) == 1
    rows = await outbox_rows(app)
    assert len(rows) == 2 and all(row.sent_at is not None for row in rows)


async def test_a_reset_settles_waiting_reset_mail(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    code = await reset_code(app, client, outbox, owner["email"])
    await forgot(client, owner["email"])

    assert (await reset(client, code)).status_code == 204

    assert await deliver(app) == 0 and len(outbox) == 2


async def test_a_password_change_keeps_waiting_verification_mail(app, client, account, outbox):
    owner = await account()

    assert (await change_password(client, owner)).status_code == 204

    assert await deliver(app) == 1 and len(outbox) == 1


async def test_reset_mail_claimed_before_a_password_change_is_not_sent(
    app, client, account, outbox, monkeypatch, caplog
):
    owner = await account()
    await deliver(app)
    await forgot(client, owner["email"])
    prepare = worker._prepare

    async def changed_first(session_factory, claim):
        assert (await change_password(client, owner)).status_code == 204
        return await prepare(session_factory, claim)

    monkeypatch.setattr(worker, "_prepare", changed_first)
    with caplog.at_level(logging.INFO, logger="app.mail"):
        assert await once(app) is worker.Delivery.HANDLED

    assert len(outbox) == 1
    assert "Mail skipped kind=reset" in caplog.text


async def test_mail_no_longer_needed_is_logged_as_skipped(app, account, outbox, caplog):
    await account()
    await query(app, "UPDATE users SET email_verified_at = clock_timestamp()")

    with caplog.at_level(logging.INFO, logger="app.mail"):
        assert await deliver(app) == 1

    assert outbox == []
    assert "Mail skipped kind=verify" in caplog.text and "Mail sent" not in caplog.text
    (row,) = await outbox_rows(app)
    assert row.sent_at is not None


async def usable_codes(app: FastAPI) -> list:
    rows = await query(
        app,
        "SELECT code_hash FROM email_tokens "
        "WHERE used_at IS NULL AND expires_at > clock_timestamp()",
    )
    return [row.code_hash for row in rows]


async def test_a_failed_send_keeps_the_code_the_user_holds(
    app, client, account, outbox, monkeypatch
):
    owner = await account()
    await deliver(app)
    held = await reset_code(app, client, outbox, owner["email"])

    with monkeypatch.context() as broken:
        attempted = failing_with(broken, smtp.ServerUnavailable("TimeoutError"))
        await forgot(client, owner["email"])
        assert await once(app) is worker.Delivery.SERVER_DOWN

    assert (await reset(client, code_in(attempted[0]))).status_code == 400
    assert (await reset(client, held)).status_code == 204


async def test_an_accepted_mail_leaves_one_usable_code(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    await reset_code(app, client, outbox, owner["email"])
    newest = await reset_code(app, client, outbox, owner["email"])

    hashes_live = await usable_codes(app)

    # The verification code and the newest reset code.
    assert len(hashes_live) == 2
    assert hashlib.sha256(newest.encode()).hexdigest() in hashes_live


async def test_a_password_change_during_a_send_voids_that_mails_code(
    app, client, account, outbox, monkeypatch
):
    owner = await account()
    await deliver(app)
    await forgot(client, owner["email"])
    activate = worker._activate

    async def changed_first(*args):
        assert (await change_password(client, owner)).status_code == 204
        await activate(*args)

    monkeypatch.setattr(worker, "_activate", changed_first)
    assert await once(app) is worker.Delivery.HANDLED

    assert (await reset(client, code_in(outbox[-1]))).status_code == 400


@pytest.mark.parametrize("failure", [None, ValueError("later")])
async def test_a_mailer_that_lost_its_lease_settles_nothing(
    app, account, outbox, monkeypatch, failure
):
    await account()
    if failure is not None:
        failing_with(monkeypatch, failure)
    prepare = worker._prepare

    async def taken_over(session_factory, claim):
        mail = await prepare(session_factory, claim)
        await query(app, "UPDATE email_outbox SET lease_token = :lease", lease=uuid4())
        return mail

    monkeypatch.setattr(worker, "_prepare", taken_over)
    await once(app)

    (row,) = await outbox_rows(app)
    assert row.sent_at is None and row.lease_token is not None
    assert row.wait <= 0


async def test_only_the_newest_of_two_waiting_mails_is_sent(app, client, account, outbox):
    owner = await account()
    await deliver(app)
    await forgot(client, owner["email"])
    await forgot(client, owner["email"])

    assert await deliver(app) == 2

    assert len(outbox) == 2
    assert all(row.sent_at is not None for row in await outbox_rows(app))
    assert (await reset(client, code_in(outbox[-1]))).status_code == 204


async def test_a_reset_during_a_send_voids_that_mails_code(
    app, client, account, outbox, monkeypatch
):
    owner = await account()
    await deliver(app)
    held = await reset_code(app, client, outbox, owner["email"])
    await forgot(client, owner["email"])
    activate = worker._activate

    async def reset_first(*args):
        assert (await reset(client, held)).status_code == 204
        await activate(*args)

    monkeypatch.setattr(worker, "_activate", reset_first)
    assert await once(app) is worker.Delivery.HANDLED

    assert (await reset(client, code_in(outbox[-1]))).status_code == 400


def waiting_state(slots: int) -> SimpleNamespace:
    """App state for a mail request, with no database behind it."""

    class Factory:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    return SimpleNamespace(
        mail_requests=asyncio.Semaphore(slots), mail_dropped=0, session_factory=Factory
    )


async def test_a_mail_request_waits_for_a_slot(monkeypatch):
    queued: list = []

    async def queue(session, email, kind):
        queued.append(email)

    monkeypatch.setattr(router, "_queue_for", queue)
    state = waiting_state(slots=0)
    waiting = asyncio.create_task(router._request_mail(state, "a@example.com", EmailKind.RESET))
    await asyncio.sleep(0.05)
    assert queued == [] and not waiting.done()

    state.mail_requests.release()
    await asyncio.wait_for(waiting, timeout=1)

    assert queued == ["a@example.com"] and state.mail_dropped == 0


async def test_a_mail_request_dropped_after_the_wait_is_counted(monkeypatch, caplog):
    monkeypatch.setattr(router, "REQUEST_WAIT_SECONDS", 0.01, raising=False)
    state = waiting_state(slots=0)

    for _ in range(2):
        await router._request_mail(state, "a@example.com", EmailKind.RESET)

    assert state.mail_dropped == 2
    assert "Mail request dropped: busy count=2" in caplog.text
    assert "a@example.com" not in caplog.text


def failing_with(monkeypatch, error: Exception) -> list:
    attempted: list = []

    def fail(settings, message) -> None:
        attempted.append(message)
        raise error

    monkeypatch.setattr(smtp, "send", fail)
    return attempted


async def outbox_rows(app: FastAPI) -> list:
    return await query(
        app,
        "SELECT sent_at, lease_token, attempts, "
        "extract(epoch FROM available_at - clock_timestamp()) AS wait FROM email_outbox",
    )


async def make_due(app: FastAPI) -> None:
    await query(app, "UPDATE email_outbox SET available_at = clock_timestamp()")


async def age_outbox(app: FastAPI, interval: str) -> None:
    await query(
        app, f"UPDATE email_outbox SET created_at = clock_timestamp() - interval '{interval}'"
    )


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (smtp.ServerUnavailable("SMTPAuthenticationError"), "SERVER_DOWN"),
        (smtplib.SMTPRecipientsRefused({"a@example.com": (451, b"later")}), "HANDLED"),
        (ValueError("cannot build a@example.com"), "HANDLED"),
    ],
)
async def test_a_temporary_failure_is_retried_for_a_day_at_most_15_minutes_apart(
    app, account, monkeypatch, caplog, error, outcome
):
    owner = await account()
    attempted = failing_with(monkeypatch, error)
    waits = []
    with caplog.at_level(logging.INFO, logger="app.mail"):
        for _ in range(9):
            assert await once(app) is worker.Delivery[outcome]
            (row,) = await outbox_rows(app)
            assert row.sent_at is None and row.lease_token is None
            waits.append(round(float(row.wait)))
            await make_due(app)

    assert len(attempted) == 9
    assert waits == [30, 60, 120, 240, 480, 900, 900, 900, 900]
    # No mail was accepted, so no code from one works.
    assert await usable_codes(app) == []
    assert type(error).__name__ in caplog.text or "SMTPAuthenticationError" in caplog.text
    assert owner["email"] not in caplog.text and "a@example.com" not in caplog.text
    assert code_in(attempted[-1]) not in caplog.text


@pytest.mark.parametrize(
    ("kind", "young", "old"),
    [
        ("verify", "23 hours", "25 hours"),
        ("reset", "59 minutes", "61 minutes"),
    ],
)
async def test_mail_too_old_to_matter_is_dropped(app, account, outbox, kind, young, old):
    await account()
    await query(app, "UPDATE email_outbox SET kind = :kind", kind=kind)
    await age_outbox(app, young)
    assert await deliver(app) == 1 and len(outbox) == 1

    await query(app, "UPDATE email_outbox SET sent_at = NULL")
    await age_outbox(app, old)

    assert await deliver(app) == 1 and len(outbox) == 1
    assert await outbox_rows(app) == []


async def test_a_refused_recipient_fails_at_once_and_counts_towards_the_hour(
    app, client, account, monkeypatch, caplog
):
    owner = await account()
    refusal = smtp.RecipientRefused("SMTPRecipientsRefused", code=550)
    attempted = failing_with(monkeypatch, refusal)

    with caplog.at_level(logging.INFO, logger="app.mail"):
        for _ in range(5):
            await deliver(app)
            await forgot(client, owner["email"])

    # One verify and two resets; refused mail is kept, settled and never retried.
    assert len(attempted) == 3
    rows = await outbox_rows(app)
    assert len(rows) == 3 and all(row.sent_at is not None for row in rows)
    messages = [r.getMessage() for r in caplog.records if r.name.startswith("app.mail")]
    assert (
        messages == ["Mail refused kind=verify code=550"] + ["Mail refused kind=reset code=550"] * 2
    )


async def test_a_reply_refused_elsewhere_is_retried_and_logged_with_its_step(
    app, account, monkeypatch, caplog
):
    await account()
    refusal = smtp.ReplyRefused("SMTPDataError", smtp.SmtpStep.DATA, 554)
    failing_with(monkeypatch, refusal)

    with caplog.at_level(logging.INFO, logger="app.mail"):
        assert await once(app) is worker.Delivery.HANDLED

    (row,) = await outbox_rows(app)
    assert row.sent_at is None and round(float(row.wait)) == 30
    assert "exception=SMTPDataError attempt=1 step=data code=554" in caplog.text


async def test_a_retry_is_settled_unsent_when_a_newer_mail_exists(
    app, client, account, outbox, monkeypatch
):
    owner = await account()
    await deliver(app)

    # The first reset mail fails, and a second one is sent while it waits.
    with monkeypatch.context() as broken:
        failing_with(broken, ValueError("later"))
        await forgot(client, owner["email"])
        assert await once(app) is worker.Delivery.HANDLED
    code = await reset_code(app, client, outbox, owner["email"])
    sent = len(outbox)

    await make_due(app)

    assert await deliver(app) == 1 and len(outbox) == sent
    assert all(row.sent_at is not None for row in await outbox_rows(app))
    assert (await reset(client, code)).status_code == 204


async def test_a_retry_is_sent_when_the_newer_mail_is_of_another_kind_or_account(
    app, client, account, outbox, monkeypatch
):
    owner = await account()
    with monkeypatch.context() as broken:
        failing_with(broken, ValueError("later"))
        assert await once(app) is worker.Delivery.HANDLED
    await forgot(client, owner["email"])
    other = await account()
    await deliver(app)

    await make_due(app)
    await deliver(app)

    assert [m["To"] for m in outbox] == [owner["email"], other["email"], owner["email"]]
    assert outbox[-1]["Subject"] == "Verify your email"


async def test_one_broken_mail_does_not_block_the_others(app, account, monkeypatch):
    first, second = await account(), await account()
    sent: list = []

    def send(settings, message) -> None:
        if message["To"] == first["email"]:
            raise UnicodeEncodeError("ascii", "x", 0, 1, "broken")
        sent.append(message["To"])

    monkeypatch.setattr(smtp, "send", send)

    assert await deliver(app) == 2
    assert sent == [second["email"]]


async def test_purge_skips_rows_another_transaction_holds(app, account):
    await account()
    await age_outbox(app, "8 days")
    async with app.state.session_factory() as holder:
        await holder.execute(text("SELECT id FROM email_outbox FOR UPDATE"))
        await asyncio.wait_for(worker.purge(app.state.session_factory), timeout=1)
        await holder.rollback()

    assert len(await outbox_rows(app)) == 1


async def test_two_mailers_send_one_mail_once(app, account, outbox):
    await account()

    results = await asyncio.gather(once(app), once(app))

    assert sorted(results) == [worker.Delivery.HANDLED, worker.Delivery.IDLE]
    assert len(outbox) == 1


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


@pytest.mark.parametrize("name", ["SMTP_USERNAME", "SMTP_PASSWORD"])
def test_non_ascii_sign_in_is_refused_by_name(monkeypatch, name):
    values = {"SMTP_HOST": "mail.invalid", "SMTP_FROM": "noreply@example.com"}
    values |= {"SMTP_USERNAME": "user", "SMTP_PASSWORD": "secret", name: "sécret-value"}

    message = start_failure(monkeypatch, values)

    assert "SMTP_USERNAME and SMTP_PASSWORD must be ASCII" in message
    assert "cret" not in message


def test_a_settings_error_names_settings_and_never_values(monkeypatch):
    values = {"SMTP_FROM": "private-value", "SMTP_PORT": "not-a-port-secret"}

    message = start_failure(monkeypatch, values)

    assert all(name in message for name in ("SMTP_HOST", "SMTP_FROM", "SMTP_PORT"))
    assert "private-value" not in message and "not-a-port-secret" not in message


def test_a_bad_database_url_prints_no_part_of_it(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://app:hunter2secret/db")

    message = start_failure(monkeypatch, {"SMTP_HOST": "x", "SMTP_FROM": "a@example.com"})

    assert message == "Mailer settings: DATABASE_URL must be a valid SQLAlchemy URL"


def test_an_underlying_errors_text_is_never_printed(monkeypatch):
    class Broken(BaseModel):
        @model_validator(mode="after")
        def fail(self):
            raise ValueError("invalid literal: 'hunter2secret'")

    monkeypatch.setattr(worker, "MailSettings", Broken)

    message = start_failure(monkeypatch, {})

    assert message == "Mailer settings: a combination of settings is invalid"


def start_failure(monkeypatch, values: dict) -> str:
    for name in [n for n in os.environ if n.startswith("SMTP_")]:
        monkeypatch.delenv(name)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as stopped:
        worker.main()
    return str(stopped.value)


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


# A reply sent one byte at a time: each byte is in time, the whole is not.
DRIP = "drip"
DRIP_SECONDS = 0.2


@contextmanager
def fake_smtp(
    context: ssl.SSLContext | None,
    commands: list[str],
    replies: dict | None = None,
    implicit_tls: bool = False,
    delay: float = 0,
):
    """One SMTP session. With no context it offers no STARTTLS."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        connection, _ = listener.accept()
        if implicit_tls:
            connection = context.wrap_socket(connection, server_side=True)
        stream = connection.makefile("rwb")

        def reply(line: str) -> None:
            time.sleep(delay)
            stream.write(f"{line}\r\n".encode())
            stream.flush()

        def drip() -> None:
            with contextlib.suppress(OSError):
                for byte in b"250 " + b"x" * 40 + b"\r\n":
                    stream.write(bytes([byte]))
                    stream.flush()
                    time.sleep(DRIP_SECONDS)

        if replies and replies.get("GREETING") == DRIP:
            drip()
            return
        reply("220 fake")
        encrypted = implicit_tls
        while line := stream.readline().decode().rstrip():
            verb = line.split()[0].upper()
            commands.append(f"{verb} tls={encrypted}")
            if replies and replies.get(verb) == DRIP:
                drip()
                return
            elif replies and verb in replies:
                reply(replies[verb])
            elif verb == "EHLO":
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
                # What the server says about the message itself.
                reply((replies or {}).get("BODY", "250 ok"))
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


def exercise(
    context: ssl.SSLContext | None, expected: Callable | None, replies: dict | None = None
) -> list[str]:
    commands: list[str] = []
    with fake_smtp(context, commands, replies) as port:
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

    plain = exercise(None, smtp.ServerUnavailable)
    untrusted = exercise(server_context(cert, key), smtp.ServerUnavailable)

    for commands in (plain, untrusted):
        assert not any(c.startswith(("AUTH", "MAIL", "DATA")) for c in commands)


@pytest.mark.parametrize(
    ("replies", "expected", "step", "code"),
    [
        ({"RCPT": "550 no such user"}, "RecipientRefused", "rcpt", 550),
        ({"DATA": "554 rejected"}, "ReplyRefused", "data", 554),
        ({"RCPT": "451 later"}, "SMTPRecipientsRefused", None, None),
        ({"DATA": "451 later"}, "SMTPDataError", None, None),
        ({"AUTH": "535 bad password"}, "ServerUnavailable", "auth", 535),
        ({"MAIL": "550 sender refused"}, "ServerUnavailable", "mail", 550),
        ({"QUIT": "500 odd"}, None, None, None),
    ],
)
def test_the_driver_tells_refusals_from_outages(
    tmp_path, monkeypatch, replies, expected, step, code
):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    error_type = expected and (getattr(smtp, expected, None) or getattr(smtplib, expected))
    commands: list[str] = []

    with fake_smtp(server_context(cert, key), commands, replies) as port:
        if error_type is None:
            send_to(port)
            return
        with pytest.raises(error_type) as raised:
            send_to(port)

    if step is not None:
        assert (raised.value.step, raised.value.code) == (step, code)


@pytest.mark.parametrize(
    ("security", "replies"),
    [
        ("starttls", {"GREETING": DRIP}),
        ("starttls", {"RCPT": DRIP}),
        ("tls", {"MAIL": DRIP}),
    ],
)
def test_a_dripping_server_cannot_outlast_the_send_deadline(
    tmp_path, monkeypatch, security, replies
):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    implicit = security == "tls"

    with fake_smtp(server_context(cert, key), [], replies, implicit_tls=implicit) as port:
        settings = mail_settings(
            smtp_host="127.0.0.1",
            smtp_port=port,
            smtp_security=security,
            smtp_timeout_seconds=1,
        )
        message = smtp.compose(settings, "to@example.com", "Subject", "Body\n")
        started = time.monotonic()
        with pytest.raises(smtp.ServerUnavailable, match="TimeoutError"):
            smtp.send(settings, message)

    assert time.monotonic() - started < smtp.send_budget(settings) + 1.5


def test_a_sign_in_failure_names_the_error_class_and_not_the_server_text(tmp_path, monkeypatch):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    replies = {"AUTH": "535 no account for someone@example.com"}

    with fake_smtp(server_context(cert, key), [], replies) as port:
        with pytest.raises(smtp.ServerUnavailable) as raised:
            send_to(port)

    # The mailer logs this string.
    assert str(raised.value) == "SMTPAuthenticationError"


def send_quickly_to(port: int) -> None:
    """With a one second step timeout, so a test can pass the whole send's budget."""
    settings = mail_settings(smtp_host="127.0.0.1", smtp_port=port, smtp_timeout_seconds=1)
    smtp.send(settings, smtp.compose(settings, "to@example.com", "Subject", "Body\n"))


def test_a_slow_server_with_every_step_in_time_gets_the_mail(tmp_path, monkeypatch):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)
    commands: list[str] = []

    with fake_smtp(server_context(cert, key), commands, delay=0.3) as port:
        started = time.monotonic()
        send_quickly_to(port)

    # Longer in all than one step's timeout.
    assert time.monotonic() - started > 1.5
    assert "DATA tls=True" in commands


def test_an_accepted_mail_is_sent_whatever_happens_after(tmp_path, monkeypatch):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)

    with fake_smtp(server_context(cert, key), [], {"QUIT": DRIP}) as port:
        send_quickly_to(port)


@pytest.mark.parametrize(
    ("replies", "expected", "code"),
    [
        ({"RCPT": "550 no such user"}, "RecipientRefused", 550),
        ({"BODY": "554 rejected"}, "ReplyRefused", 554),
        ({"MAIL": "550 sender refused"}, "ServerUnavailable", 550),
    ],
)
def test_a_refusal_stays_a_refusal_when_the_deadline_passes_after_it(
    tmp_path, monkeypatch, replies, expected, code
):
    cert, key = write_certificate(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", cert)

    # smtplib sends RSET after a refusal and waits for the answer.
    with fake_smtp(server_context(cert, key), [], {**replies, "RSET": DRIP}) as port:
        with pytest.raises(getattr(smtp, expected)) as raised:
            send_quickly_to(port)

    assert raised.value.code == code


def test_the_whole_send_ends_well_before_the_lease_does():
    limits = MailSettings.model_fields["smtp_timeout_seconds"].metadata
    longest_step = next(limit.le for limit in limits if hasattr(limit, "le"))
    budget = smtp.send_budget(mail_settings(smtp_timeout_seconds=longest_step))

    # More than one step, and a third of the lease is left to prepare and settle.
    assert longest_step < budget <= worker.LEASE.total_seconds() * 2 / 3
