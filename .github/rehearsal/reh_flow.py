"""A user of the deployed site: HTTPS to the domain, codes read from the fake mail server.

Python 3.12, standard library only. No response body is ever printed.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from uuid import uuid4

from reh_host import DOMAIN, RehearsalError, secret

MAILPIT = "http://127.0.0.1:8025/api/v1"
VERIFY_MAIL = "verify your email address"
RESET_MAIL = "set a new password"
OK, CREATED, ACCEPTED, NO_CONTENT, TOO_MANY = 200, 201, 202, 204, 429
# The edge allows 10 sign-in requests a minute from one address.
PACE_SECONDS, PACE_TRIES = 7, 12
DEADLINE_SECONDS = 120


@dataclass
class Account:
    email: str
    password: str
    item: str
    title: str


def _send(request: urllib.request.Request) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def call(method: str, path: str, expect: int, **options) -> dict:
    """One request to the site. `options`: body (JSON), form, token, headers."""
    headers = dict(options.get("headers", {}))
    data = None
    if "body" in options:
        data = json.dumps(options["body"]).encode()
        headers["Content-Type"] = "application/json"
    if "form" in options:
        data = urllib.parse.urlencode(options["form"]).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    if "token" in options:
        headers["Authorization"] = f"Bearer {options['token']}"

    url = f"https://{DOMAIN}{path}"
    for _ in range(PACE_TRIES):
        request = urllib.request.Request(url, data, headers, method=method)
        status, content = _send(request)
        if status != TOO_MANY:
            break
        time.sleep(PACE_SECONDS)
    if status != expect:
        # Item and job ids are not secrets; codes and tokens are never in a path.
        raise RehearsalError(f"{method} {path} answered {status}, not {expect}")
    return json.loads(content) if content else {}


def _mailpit(path: str) -> dict:
    with urllib.request.urlopen(MAILPIT + path, timeout=10) as response:
        return json.loads(response.read())


def wait_for_mail(address: str, phrase: str) -> str:
    """The text of the newest mail to this address that says `phrase`."""
    query = urllib.parse.urlencode({"query": f"to:{address}"})
    deadline = time.monotonic() + DEADLINE_SECONDS
    while time.monotonic() < deadline:
        # A server that was just started again may still drop the connection.
        with suppress(OSError):
            for message in _mailpit(f"/search?{query}")["messages"]:
                text = _mailpit(f"/message/{message['ID']}")["Text"]
                if phrase in text:
                    return text
        time.sleep(1)
    raise RehearsalError(f"no mail arrived that says: {phrase}")


def read_code(address: str, phrase: str) -> str:
    found = re.search(r"Code: (\S+)", wait_for_mail(address, phrase))
    if not found:
        raise RehearsalError(f"the mail that says `{phrase}` holds no code")
    return secret(found[1])


def wait_until_ready() -> None:
    """The API answers with its database and cache."""
    deadline = time.monotonic() + DEADLINE_SECONDS
    status, content = 0, b""
    while time.monotonic() < deadline:
        with suppress(OSError):
            status, content = _send(urllib.request.Request(f"https://{DOMAIN}/health/ready"))
            if status == OK and json.loads(content)["status"] == "ok":
                return
        time.sleep(1)
    raise RehearsalError(f"the site did not recover: {status}")


def login(account: Account) -> str:
    form = {"username": account.email, "password": account.password}
    return secret(call("POST", "/api/v1/auth/login", OK, form=form)["access_token"])


def submit_rewrite(token: str, item: str) -> str:
    """Where to ask for the result."""
    return call(
        "POST",
        f"/api/v1/items/{item}/ai/rewrite",
        ACCEPTED,
        token=token,
        headers={"Idempotency-Key": uuid4().hex},
        body={"instruction": "Make the wording clearer without adding facts."},
    )["status_url"]


def finish_rewrite(token: str, status_url: str) -> None:
    deadline = time.monotonic() + DEADLINE_SECONDS
    while time.monotonic() < deadline:
        job = call("GET", status_url, OK, token=token)
        if job["status"] == "succeeded":
            return
        if job["status"] in ("failed", "needs_reconciliation"):
            raise RehearsalError(f"the rewrite ended as {job['status']}")
        time.sleep(1)
    raise RehearsalError("the rewrite did not finish")


def journey(invite: str) -> Account:
    """Register with the invite, verify, use items, one rewrite, reset the password."""
    email = f"user-{uuid4().hex}@example.com"
    account = Account(email, secret(uuid4().hex), item="", title="Rehearsal item")
    registration = {"email": email, "password": account.password, "invite_code": invite}
    call("POST", "/api/v1/auth/register", CREATED, body=registration)
    token = login(account)
    code = {"code": read_code(email, VERIFY_MAIL)}
    call("POST", "/api/v1/auth/email/verify", NO_CONTENT, token=token, body=code)

    content = {"title": account.title, "description": "Kept across every release."}
    account.item = call("POST", "/api/v1/items", CREATED, token=token, body=content)["id"]
    path = f"/api/v1/items/{account.item}"
    call("GET", "/api/v1/items", OK, token=token)
    account.title = "Rehearsal item, edited"
    call("PATCH", path, OK, token=token, body={"title": account.title})
    spare = call("POST", "/api/v1/items", CREATED, token=token, body=content)["id"]
    call("DELETE", f"/api/v1/items/{spare}", NO_CONTENT, token=token)
    finish_rewrite(token, submit_rewrite(token, account.item))

    call("POST", "/api/v1/auth/password/forgot", ACCEPTED, body={"email": email})
    account.password = secret(uuid4().hex)
    reset = {"code": read_code(email, RESET_MAIL), "new_password": account.password}
    call("POST", "/api/v1/auth/password/reset", NO_CONTENT, body=reset)
    check_data(account)
    return account


def check_data(account: Account) -> None:
    """The user still signs in and their item is as they left it."""
    token = login(account)
    item = call("GET", f"/api/v1/items/{account.item}", OK, token=token)
    if item["title"] != account.title:
        raise RehearsalError("the item's title changed")
