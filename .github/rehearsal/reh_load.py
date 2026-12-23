"""Light load for the sizing figure: 20 users for about a minute, each from its own
address in the client namespace, so the edge limits them as 20 people.

    ip netns exec client /usr/bin/python3 reh_load.py   (started by the rehearsal)

stdin: a line of JSON with the invites, later "go". stdout: "registered", then the result
as JSON. No address, code, password or token is printed.

Python 3.12, standard library only.
"""

import http.client
import json
import random
import secrets
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from uuid import uuid4

from reh_host import DOMAIN, RehearsalError

USERS = 20
LOAD_SECONDS = 60
THINK_SECONDS = (2, 5)
# The edge address the client namespace reaches, and the users' own addresses.
EDGE = ("10.99.0.1", 443)
FIRST_ADDRESS = 10
EMAIL_PREFIX = "load-"
# Registrations start this far apart: two password hashes run at once.
STAGGER_SECONDS = 0.5
BUSY = (429, 503)
BUSY_TRIES, BUSY_WAIT = 20, 2
MOST_FAILED = 0.05
# Detail, list, edit: the shares of the project's load test.
WEIGHTS = (70, 20, 10)


def address(number: int) -> str:
    return f"10.99.0.{FIRST_ADDRESS + number}"


def check(result: dict) -> None:
    """The figure means nothing unless the users were really served."""
    served = result["users"] == USERS and result["requests"] and result["rewrites"]
    if not served or result["failed"] > result["requests"] * MOST_FAILED:
        raise RehearsalError(f"the light load was not served: {result}")


class _User:
    def __init__(self, number: int, context: ssl.SSLContext) -> None:
        self.source, self.context = (address(number), 0), context
        self.email = f"{EMAIL_PREFIX}{uuid4().hex}@example.com"
        self.password = secrets.token_hex(16)
        self.token = self.item = ""
        self.requests = self.failed = self.rewrites = 0

    def send(self, method: str, path: str, **options) -> tuple[int, dict]:
        """`options`: body (JSON), form, headers."""
        headers = {"Host": DOMAIN, **options.get("headers", {})}
        data = None
        if "body" in options:
            data = json.dumps(options["body"]).encode()
            headers["Content-Type"] = "application/json"
        if "form" in options:
            data = urllib.parse.urlencode(options["form"]).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        connection = http.client.HTTPConnection(DOMAIN, EDGE[1], timeout=30)
        try:
            plain = socket.create_connection(EDGE, timeout=30, source_address=self.source)
            connection.sock = self.context.wrap_socket(plain, server_hostname=DOMAIN)
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            content = response.read()
            return response.status, json.loads(content) if content else {}
        except (OSError, ValueError, http.client.HTTPException):
            return 0, {}
        finally:
            connection.close()

    def patient(self, expect: int, method: str, path: str, **options) -> dict:
        """For joining: a busy answer is asked again."""
        for _ in range(BUSY_TRIES):
            status, body = self.send(method, path, **options)
            if status not in BUSY:
                break
            time.sleep(BUSY_WAIT)
        if status != expect:
            raise RehearsalError(f"{method} {path} answered {status}, not {expect}")
        return body

    def count(self, expect: int, method: str, path: str, **options) -> dict:
        status, body = self.send(method, path, **options)
        self.requests += 1
        self.failed += status != expect
        return body

    def register(self, invite: str) -> None:
        body = {"email": self.email, "password": self.password, "invite_code": invite}
        self.patient(201, "POST", "/api/v1/auth/register", body=body)

    def work(self, until: float) -> None:
        form = {"username": self.email, "password": self.password}
        self.token = self.patient(200, "POST", "/api/v1/auth/login", form=form)["access_token"]
        content = {"title": "Load item", "description": "One of twenty."}
        self.item = self.count(201, "POST", "/api/v1/items", body=content)["id"]
        path = f"/api/v1/items/{self.item}"

        rewrite = self.patient(
            202,
            "POST",
            f"{path}/ai/rewrite",
            headers={"Idempotency-Key": uuid4().hex},
            body={"instruction": "Make the wording clearer."},
        )
        done = False
        while time.monotonic() < until:
            time.sleep(random.uniform(*THINK_SECONDS))
            if not done:
                job = self.count(200, "GET", rewrite["status_url"])
                done = job.get("status") == "succeeded"
                self.rewrites += done
            (action,) = random.choices(("detail", "list", "edit"), WEIGHTS)
            if action == "detail":
                self.count(200, "GET", path)
            elif action == "list":
                self.count(200, "GET", "/api/v1/items")
            else:
                self.count(200, "PATCH", path, body={"title": f"Load item {self.requests}"})


def _together(tasks: list) -> list[Exception]:
    failures: list[Exception] = []

    def guarded(task) -> None:
        try:
            task()
        except Exception as error:
            failures.append(error)

    threads = [threading.Thread(target=guarded, args=(task,)) for task in tasks]
    for thread in threads:
        thread.start()
        time.sleep(STAGGER_SECONDS)
    for thread in threads:
        thread.join()
    return failures


def main() -> int:
    invites = json.loads(sys.stdin.readline())
    context = ssl.create_default_context()
    users = [_User(number, context) for number in range(USERS)]
    pairs = zip(users, invites, strict=True)
    if failures := _together([lambda u=u, i=i: u.register(i) for u, i in pairs]):
        print(f"cannot register: {failures[0]}", file=sys.stderr)
        return 1
    print("registered", flush=True)
    sys.stdin.readline()

    until = time.monotonic() + LOAD_SECONDS
    failures = _together([lambda u=u: u.work(until) for u in users])
    for failure in failures[:3]:
        print(f"a user stopped: {failure}", file=sys.stderr)
    result = {"users": USERS - len(failures)}
    for name in ("requests", "failed", "rewrites"):
        result[name] = sum(getattr(user, name) for user in users)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
