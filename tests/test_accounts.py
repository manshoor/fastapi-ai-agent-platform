"""Refresh tokens, invites, password change, account deletion and the item limit."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
from fastapi import FastAPI
from sqlalchemy import delete, func, select, text, update

from app.config import Settings
from app.models import AIJob, Item, User
from tests.support.busy import timed_out

AccountFactory = Callable[..., Awaitable[dict]]
PASSWORD = "a-secure-password-123"
NEW_PASSWORD = "another-password-456"
WRONG_PASSWORD = "incorrect-password-123"
REJECTED = {"detail": "Invalid authentication credentials"}


@pytest.fixture
def settings() -> Settings:
    return Settings(ai_enabled=True)


async def login(client: httpx.AsyncClient, email: str, password: str = PASSWORD):
    return await client.post("/api/v1/auth/login", data={"username": email, "password": password})


async def tokens_for(client: httpx.AsyncClient, email: str) -> dict:
    response = await login(client, email)
    assert response.status_code == 200
    return response.json()


async def refresh(client: httpx.AsyncClient, token: str):
    return await client.post("/api/v1/auth/refresh", json={"refresh_token": token})


async def change_password(client: httpx.AsyncClient, owner: dict, current: str = PASSWORD):
    return await client.post(
        "/api/v1/auth/password",
        headers=owner["headers"],
        json={"current_password": current, "new_password": NEW_PASSWORD},
    )


async def delete_account(client: httpx.AsyncClient, owner: dict, password: str = PASSWORD):
    return await client.request(
        "DELETE", "/api/v1/auth/me", headers=owner["headers"], json={"password": password}
    )


async def logout_all(client: httpx.AsyncClient, owner: dict):
    return await client.post("/api/v1/auth/logout-all", headers=owner["headers"])


async def rows(app: FastAPI, table: str) -> int:
    async with app.state.session_factory() as session:
        return await session.scalar(text(f"SELECT count(*) FROM {table}"))


async def remove_user(app: FastAPI, user_id: str) -> None:
    async with app.state.session_factory() as session:
        await session.execute(delete(User).where(User.id == UUID(user_id)))
        await session.commit()


async def wait_for_blocked(app: FastAPI) -> None:
    """Return once some backend waits for a database lock."""
    async with asyncio.timeout(5):
        while True:
            async with app.state.engine.connect() as connection:
                waiting = await connection.scalar(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                    )
                )
            if waiting:
                return
            await asyncio.sleep(0.01)


@asynccontextmanager
async def uncommitted_delete(app: FastAPI, user_id: str):
    """Delete the user in a transaction that commits when the block ends."""
    async with app.state.session_factory() as session:
        await session.execute(delete(User).where(User.id == UUID(user_id)))
        yield
        await session.commit()


# Refresh tokens


def parts(token: str) -> tuple[str, str]:
    family, _, secret = token.partition(".")
    return family, secret


async def logins(app: FastAPI) -> list:
    async with app.state.session_factory() as session:
        statement = text("SELECT id, token_hash, expires_at FROM refresh_tokens")
        return list((await session.execute(statement)).all())


async def logout(client: httpx.AsyncClient, token: str):
    return await client.post("/api/v1/auth/logout", json={"refresh_token": token})


async def only_login(client: httpx.AsyncClient, app: FastAPI, account) -> tuple[dict, dict]:
    """An account with exactly one login, and that login's tokens."""
    owner = await account()
    assert (await logout_all(client, owner)).status_code == 204
    return owner, await tokens_for(client, owner["email"])


async def test_the_token_names_its_login_and_only_a_hash_is_stored(app, client, account, caplog):
    owner, issued = await only_login(client, app, account)
    family, secret = parts(issued["refresh_token"])

    assert set(issued) == {"access_token", "token_type", "expires_in", "refresh_token"}
    assert UUID(hex=family).version == 4 and UUID(hex=family).hex == family
    (row,) = await logins(app)
    assert row.id == UUID(hex=family)
    assert row.token_hash == hashlib.sha256(secret.encode()).hexdigest()
    claims = jwt.decode(issued["access_token"], options={"verify_signature": False})
    assert family not in str(claims) and str(row.id) not in str(claims)
    refused = await refresh(client, f"{family}.{'A' * 43}")
    assert family not in refused.text
    assert family not in caplog.text and secret not in caplog.text


async def test_many_refreshes_keep_one_row_and_its_expiry(app, client, account):
    _, issued = await only_login(client, app, account)
    (first_row,) = await logins(app)
    token = issued["refresh_token"]

    for _ in range(20):
        response = await refresh(client, token)
        assert response.status_code == 200
        assert response.json()["refresh_token"] != token
        token = response.json()["refresh_token"]

    (last_row,) = await logins(app)
    assert (last_row.id, last_row.expires_at) == (first_row.id, first_row.expires_at)
    headers = {"Authorization": f"Bearer {response.json()['access_token']}"}
    assert (await client.get("/api/v1/items", headers=headers)).status_code == 200


async def test_an_old_token_still_ends_the_login_after_many_rotations(app, client, account):
    _, issued = await only_login(client, app, account)
    token = issued["refresh_token"]
    for _ in range(10):
        token = (await refresh(client, token)).json()["refresh_token"]

    reused = await refresh(client, issued["refresh_token"])

    assert reused.status_code == 401 and reused.json() == REJECTED
    assert (await refresh(client, token)).status_code == 401
    assert await logins(app) == []


async def test_reusing_a_refresh_token_revokes_its_family_only(app, client, account):
    owner = await account()
    first = await tokens_for(client, owner["email"])
    other = await tokens_for(client, owner["email"])
    child = (await refresh(client, first["refresh_token"])).json()

    reused = await refresh(client, first["refresh_token"])

    assert reused.status_code == 401
    assert (await refresh(client, child["refresh_token"])).status_code == 401
    assert (await refresh(client, other["refresh_token"])).status_code == 200


async def test_parallel_refresh_has_exactly_one_winner(app, client, account):
    owner = await account()
    issued = await tokens_for(client, owner["email"])

    responses = await asyncio.gather(*(refresh(client, issued["refresh_token"]) for _ in range(5)))

    assert sorted(response.status_code for response in responses) == [200, 401, 401, 401, 401]
    # The losers presented a spent secret, which is reuse: the winner's login ends too.
    winner = next(response for response in responses if response.status_code == 200)
    assert (await refresh(client, winner.json()["refresh_token"])).status_code == 401


async def test_unknown_and_expired_refresh_tokens_are_rejected(app, client, account):
    owner = await account()
    issued = await tokens_for(client, owner["email"])
    async with app.state.session_factory() as session:
        await session.execute(
            text("UPDATE refresh_tokens SET expires_at = clock_timestamp() - interval '1 second'")
        )
        await session.commit()

    for token in (issued["refresh_token"], "unknown-token"):
        response = await refresh(client, token)
        assert response.status_code == 401
        assert response.json() == REJECTED


async def test_logout_revokes_the_family_and_always_answers_204(client, account):
    owner = await account()
    issued = await tokens_for(client, owner["email"])

    for token in (issued["refresh_token"], issued["refresh_token"], "unknown-token"):
        response = await client.post("/api/v1/auth/logout", json={"refresh_token": token})
        assert response.status_code == 204

    assert (await refresh(client, issued["refresh_token"])).status_code == 401


async def test_logout_all_revokes_every_family(client, account):
    owner = await account()
    issued = [await tokens_for(client, owner["email"]) for _ in range(2)]

    assert (await logout_all(client, owner)).status_code == 204

    for tokens in issued:
        assert (await refresh(client, tokens["refresh_token"])).status_code == 401


async def test_logout_with_a_wrong_secret_ends_that_login_only(app, client, account):
    _, issued = await only_login(client, app, account)
    family, _ = parts(issued["refresh_token"])

    assert (await logout(client, f"{family}.{'A' * 43}")).status_code == 204

    assert (await refresh(client, issued["refresh_token"])).status_code == 401
    assert await logins(app) == []


@pytest.mark.parametrize(
    "token",
    [
        "x",
        "a.b",
        "0" * 32,
        "0" * 32 + ".",
        "." + "A" * 43,
        "0" * 32 + "." + "A" * 42,
        "F" * 32 + "." + "A" * 43,
        "0" * 32 + "." + "A" * 43 + ".more",
        "0" * 32 + "." + "A" * 42 + "\\ud800",
        "\\ud800",
    ],
)
async def test_a_malformed_token_is_401_on_refresh_and_204_on_logout(app, client, account, token):
    await only_login(client, app, account)
    # Raw JSON, so escapes such as a lone surrogate reach the parser unchanged.
    body = '{"refresh_token": "' + token + '"}'
    headers = {"Content-Type": "application/json"}

    refreshed = await client.post("/api/v1/auth/refresh", content=body, headers=headers)
    signed_out = await client.post("/api/v1/auth/logout", content=body, headers=headers)

    # The schema may refuse the text itself with 422; it is never a 500.
    assert refreshed.status_code in (401, 422) and signed_out.status_code in (204, 422)
    if "ud800" not in token:
        assert (refreshed.status_code, signed_out.status_code) == (401, 204)
        assert refreshed.json() == REJECTED
    assert len(await logins(app)) == 1


async def test_the_51st_login_removes_the_oldest_and_is_accepted(app, client, account, monkeypatch):
    async def matches(password: str, password_hash: str) -> bool:
        return True

    owner, oldest = await only_login(client, app, account)
    monkeypatch.setattr(app.state.passwords, "verify", matches)
    for _ in range(49):
        newest = await tokens_for(client, owner["email"])
    assert len(await logins(app)) == 50

    newest = await tokens_for(client, owner["email"])

    assert len(await logins(app)) == 50
    assert (await refresh(client, newest["refresh_token"])).status_code == 200
    assert (await refresh(client, oldest["refresh_token"])).status_code == 401


async def test_parallel_logins_never_pass_the_login_limit(app, client, account, monkeypatch):
    from app import tokens

    async def matches(password: str, password_hash: str) -> bool:
        return True

    owner, _ = await only_login(client, app, account)
    monkeypatch.setattr(app.state.passwords, "verify", matches)
    monkeypatch.setattr(tokens, "MAX_LIVE_LOGINS", 3)

    responses = await asyncio.gather(*(login(client, owner["email"]) for _ in range(8)))

    # The rule is the limit, not the runner's speed: any login may time out, none may pass it.
    assert len(await logins(app)) <= 3
    assert all(response.status_code == 200 or timed_out(response) for response in responses)
    assert any(response.status_code == 200 for response in responses)
    assert (await login(client, owner["email"])).status_code == 200
    assert len(await logins(app)) <= 3


# Password change and account deletion


async def test_password_change_revokes_refresh_tokens(client, account):
    owner = await account()
    issued = await tokens_for(client, owner["email"])

    assert (await change_password(client, owner)).status_code == 204

    assert (await refresh(client, issued["refresh_token"])).status_code == 401
    assert (await login(client, owner["email"])).status_code == 401
    assert (await login(client, owner["email"], NEW_PASSWORD)).status_code == 200


@pytest.mark.parametrize("operation", [change_password, delete_account])
async def test_wrong_password_is_refused_and_throttled(app, client, account, operation):
    owner = await account()
    app.state.settings.auth_password_failure_limit = 2

    statuses = [(await operation(client, owner, WRONG_PASSWORD)).status_code for _ in range(3)]

    assert statuses == [403, 403, 429]
    assert await rows(app, "users") == 1


async def test_delete_removes_the_account_and_its_data(app, client, account, item):
    owner, other = await account(), await account()
    await item(owner)
    await item(other)
    issued = await tokens_for(client, owner["email"])

    assert (await delete_account(client, owner)).status_code == 204

    assert (await login(client, owner["email"])).status_code == 401
    assert (await refresh(client, issued["refresh_token"])).status_code == 401
    assert (await rows(app, "users"), await rows(app, "items")) == (1, 1)


async def test_delete_finishes_for_an_account_at_the_item_limit(app, client, account):
    owner = await account()
    async with app.state.session_factory() as session:
        await session.execute(
            text(
                "INSERT INTO items (id, owner_id, title, description) "
                "SELECT gen_random_uuid(), :owner, 'title', repeat('x', 5000) "
                "FROM generate_series(1, 10000)"
            ),
            {"owner": owner["id"]},
        )
        await session.commit()

    assert (await delete_account(client, owner)).status_code == 204
    assert (await rows(app, "users"), await rows(app, "items")) == (0, 0)


# A valid token of a deleted user


async def test_deleted_user_gets_401_on_every_write(app, client, account, item):
    owner = await account()
    created = await item(owner)
    await remove_user(app, owner["id"])
    path = f"/api/v1/items/{created['id']}"
    headers = owner["headers"]

    responses = [
        await client.post("/api/v1/items", headers=headers, json={"title": "late"}),
        await client.patch(path, headers=headers, json={"title": "late"}),
        await client.delete(path, headers=headers),
        await client.post(
            f"{path}/ai/rewrite",
            headers={**headers, "Idempotency-Key": uuid4().hex},
            json={"instruction": "Shorten"},
        ),
        await logout_all(client, owner),
        await change_password(client, owner),
        await delete_account(client, owner),
    ]

    assert [response.status_code for response in responses] == [401] * 7
    assert all(response.json() == REJECTED for response in responses)


async def test_user_deleted_during_item_create_gets_401(app, client, account):
    owner = await account()
    async with uncommitted_delete(app, owner["id"]):
        pending = asyncio.create_task(
            client.post("/api/v1/items", headers=owner["headers"], json={"title": "race"})
        )
        await wait_for_blocked(app)

    assert (await pending).status_code == 401


async def test_user_deleted_during_ai_submit_gets_401(app, client, account, item):
    owner = await account()
    created = await item(owner)
    # The submit still sees the item, then its job insert waits on the deleted user row.
    async with uncommitted_delete(app, owner["id"]):
        pending = asyncio.create_task(
            client.post(
                f"/api/v1/items/{created['id']}/ai/rewrite",
                headers={**owner["headers"], "Idempotency-Key": uuid4().hex},
                json={"instruction": "Shorten"},
            )
        )
        await wait_for_blocked(app)

    response = await pending
    assert response.status_code == 401
    assert response.json() == REJECTED
    assert await rows(app, AIJob.__tablename__) == 0


# Races, held at a real boundary


@pytest.mark.parametrize("revoke", [logout_all, change_password, delete_account])
async def test_a_revocation_waits_for_a_refresh_in_flight(
    app, client, account, monkeypatch, revoke
):
    from app import tokens

    owner = await account()
    issued = await tokens_for(client, owner["email"])
    paused, release = asyncio.Event(), asyncio.Event()
    replace = tokens._replace_secret

    async def paused_replace(*args, **kwargs):
        value = await replace(*args, **kwargs)
        paused.set()
        await release.wait()
        return value

    monkeypatch.setattr(tokens, "_replace_secret", paused_replace)
    rotating = asyncio.create_task(refresh(client, issued["refresh_token"]))
    await asyncio.wait_for(paused.wait(), timeout=5)
    revoking = asyncio.create_task(revoke(client, owner))
    try:
        await wait_for_blocked(app)
    finally:
        release.set()

    child = await rotating
    assert child.status_code == 200
    assert (await revoking).status_code == 204
    monkeypatch.setattr(tokens, "_replace_secret", replace)
    assert (await refresh(client, child.json()["refresh_token"])).status_code == 401


@pytest.mark.parametrize("revoke", [change_password, delete_account])
async def test_login_verified_before_a_revocation_issues_nothing(
    app, client, account, monkeypatch, revoke
):
    owner = await account()
    paused, release = asyncio.Event(), asyncio.Event()
    verify = app.state.passwords.verify

    async def paused_verify(password: str, password_hash: str) -> bool:
        matched = await verify(password, password_hash)
        # Hold only the first caller: the login.
        if not paused.is_set():
            paused.set()
            await release.wait()
        return matched

    monkeypatch.setattr(app.state.passwords, "verify", paused_verify)
    logging_in = asyncio.create_task(login(client, owner["email"]))
    await asyncio.wait_for(paused.wait(), timeout=5)
    try:
        assert (await revoke(client, owner)).status_code == 204
    finally:
        release.set()

    assert (await logging_in).status_code == 401
    async with app.state.session_factory() as session:
        live = await session.scalar(text("SELECT count(*) FROM refresh_tokens"))
    # The account fixture's own login is gone too.
    assert live == 0


# Item limit


async def test_parallel_creates_never_pass_the_item_limit(app, client, account):
    owner, other = await account(), await account()
    app.state.settings.item_owner_limit = 3

    responses = await asyncio.gather(
        *(
            client.post("/api/v1/items", headers=owner["headers"], json={"title": "one"})
            for _ in range(8)
        )
    )

    async def stored() -> int:
        async with app.state.session_factory() as session:
            return await session.scalar(
                select(func.count()).select_from(Item).where(Item.owner_id == UUID(owner["id"]))
            )

    def refused(response) -> bool:
        return response.status_code == 409 and response.json() == {"detail": "Item limit reached"}

    # Any create may time out on a busy runner; none may pass the limit.
    assert await stored() <= 3
    assert all(r.status_code == 201 or refused(r) or timed_out(r) for r in responses)
    assert any(response.status_code == 201 for response in responses)
    another = await client.post("/api/v1/items", headers=owner["headers"], json={"title": "one"})
    assert another.status_code == 201 or refused(another)
    assert await stored() <= 3
    accepted = await client.post(
        "/api/v1/items", headers=other["headers"], json={"title": "unaffected"}
    )
    assert accepted.status_code == 201


async def test_the_item_limit_admits_exactly_that_many(app, client, account):
    owner = await account()
    app.state.settings.item_owner_limit = 3

    async def create():
        return await client.post("/api/v1/items", headers=owner["headers"], json={"title": "one"})

    accepted = [await create() for _ in range(3)]
    assert [response.status_code for response in accepted] == [201] * 3
    refused = await create()
    assert (refused.status_code, refused.json()) == (409, {"detail": "Item limit reached"})

    # Deleting one frees one place.
    path = f"/api/v1/items/{accepted[0].json()['id']}"
    assert (await client.delete(path, headers=owner["headers"])).status_code == 204
    assert (await create()).status_code == 201
    assert (await create()).status_code == 409


# Invites


async def make_invite(app: FastAPI, *, email: str | None = None, days: int = 7) -> str:
    from app.invites import create_invite

    async with app.state.session_factory() as session:
        created = await create_invite(session, email=email, lifetime=timedelta(days=days))
        await session.commit()
    return created.code


def invite_only(app: FastAPI) -> None:
    from app.config import RegistrationMode

    app.state.settings.auth_registration_mode = RegistrationMode.INVITE


async def register(client: httpx.AsyncClient, email: str, code: str | None = None):
    payload = {"email": email, "password": PASSWORD}
    if code is not None:
        payload["invite_code"] = code
    return await client.post("/api/v1/auth/register", json=payload)


async def test_invite_mode_refuses_without_revealing_accounts(app, client, account):
    owner = await account()
    invite_only(app)

    answers = [
        await register(client, email, code)
        for email in (owner["email"], "new@example.com")
        for code in (None, "not-an-invite")
    ]

    assert {response.status_code for response in answers} == {403}
    assert len({response.content for response in answers}) == 1
    assert await rows(app, "users") == 1


async def test_an_invite_works_once_and_is_stored_as_a_hash(app, client):
    invite_only(app)
    code = await make_invite(app)

    assert (await register(client, "first@example.com", code)).status_code == 201
    assert (await register(client, "second@example.com", code)).status_code == 403

    async with app.state.session_factory() as session:
        stored = (
            await session.execute(text("SELECT code_hash, used_by, used_at FROM invites"))
        ).one()
    assert stored.code_hash == hashlib.sha256(code.encode()).hexdigest()
    assert stored.used_by is not None and stored.used_at is not None


async def test_parallel_invite_use_has_exactly_one_winner(app, client):
    invite_only(app)
    code = await make_invite(app)

    responses = await asyncio.gather(
        *(register(client, f"racer{n}@example.com", code) for n in range(2))
    )

    assert sorted(response.status_code for response in responses) == [201, 403]
    assert await rows(app, "users") == 1


async def test_bound_expired_and_revoked_invites_are_refused(app, client):
    invite_only(app)
    bound = await make_invite(app, email="guest@example.com")
    expired = await make_invite(app)
    revoked = await make_invite(app)
    async with app.state.session_factory() as session:
        for code, column in ((expired, "expires_at"), (revoked, "revoked_at")):
            await session.execute(
                text(
                    f"UPDATE invites SET {column} = clock_timestamp() - interval '1 second' "
                    "WHERE code_hash = :hash"
                ),
                {"hash": hashlib.sha256(code.encode()).hexdigest()},
            )
        await session.commit()

    for code in (bound, expired, revoked):
        assert (await register(client, "other@example.com", code)).status_code == 403
    assert (await register(client, " Guest@Example.com ", bound)).status_code == 201


async def test_a_duplicate_email_does_not_consume_the_invite(app, client, account):
    owner = await account()
    invite_only(app)
    code = await make_invite(app)

    assert (await register(client, owner["email"], code)).status_code == 409
    assert (await register(client, "new@example.com", code)).status_code == 201


async def test_deleting_the_invited_account_does_not_free_the_invite(app, client):
    invite_only(app)
    code = await make_invite(app)
    user_id = (await register(client, "gone@example.com", code)).json()["id"]
    await remove_user(app, user_id)

    assert (await register(client, "again@example.com", code)).status_code == 403


async def test_deleting_an_account_removes_its_address_from_invites(app, client):
    invite_only(app)
    email = "leaving@example.com"
    used = await make_invite(app, email=email)
    spare = await make_invite(app, email=email)
    unrelated = await make_invite(app, email="staying@example.com")
    assert (await register(client, email, used)).status_code == 201
    token = (await login(client, email)).json()["access_token"]
    owner = {"headers": {"Authorization": f"Bearer {token}"}}

    assert (await delete_account(client, owner)).status_code == 204

    async with app.state.session_factory() as session:
        statement = text("SELECT email, used_at, revoked_at FROM invites ORDER BY created_at")
        rows_ = (await session.execute(statement)).all()
    assert [row.email for row in rows_] == [None, None, "staying@example.com"]
    # An unbound spare would work for any address, so it is revoked too.
    assert rows_[1].revoked_at is not None and rows_[2].revoked_at is None
    assert (await register(client, "anyone@example.com", spare)).status_code == 403
    assert (await register(client, "staying@example.com", unrelated)).status_code == 201


async def test_an_invite_code_with_a_lone_surrogate_is_not_a_500(app, client):
    invite_only(app)
    body = (
        '{"email": "a@example.com", "password": "a-secure-password-123", "invite_code": "x\\ud800"}'
    )

    response = await client.post(
        "/api/v1/auth/register", content=body, headers={"Content-Type": "application/json"}
    )

    assert response.status_code in (403, 422)


async def test_admin_creates_lists_and_revokes_invites(app, client, capsys):
    from app import admin

    invite_only(app)
    arguments = ["invite", "create", "--email", "Guest@Example.com", "--days", "2"]
    assert await asyncio.to_thread(admin.main, arguments) == 0
    created = dict(line.split(": ", 1) for line in capsys.readouterr().out.splitlines())
    assert await asyncio.to_thread(admin.main, ["invite", "list"]) == 0
    listed = capsys.readouterr().out
    assert created["id"] in listed and "guest@example.com" in listed and "open" in listed
    assert created["code"] not in listed

    assert await asyncio.to_thread(admin.main, ["invite", "revoke", created["id"]]) == 0
    assert await asyncio.to_thread(admin.main, ["invite", "revoke", created["id"]]) == 1
    capsys.readouterr()
    assert (await register(client, "guest@example.com", created["code"])).status_code == 403


async def test_secret_fields_are_never_echoed(client):
    secret = "private-marker-do-not-reflect"
    for path, field in (
        ("refresh", "refresh_token"),
        ("logout", "refresh_token"),
        ("register", "invite_code"),
    ):
        response = await client.post(f"/api/v1/auth/{path}", json={field: {"x": secret}})
        assert response.status_code == 422
        assert secret not in response.text


async def test_email_verified_column_starts_empty(app, account):
    await account()
    async with app.state.session_factory() as session:
        await session.execute(update(User).values(email=User.email))
        assert await session.scalar(select(User.email_verified_at)) is None
        await session.rollback()
