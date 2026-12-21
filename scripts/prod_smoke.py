"""Check the live site after a deploy. Costs nothing and creates no account.

    python3 scripts/prod_smoke.py --domain api.example.com

Connects to --address (this machine by default) and verifies the certificate for the
domain. It asks for: the HTTPS redirect, HSTS, a ready API with database and cache, a 401
without a token, 404 on everything not launched, and a refused sign-up without an invite.
A response body is never printed.

Standard library only: it runs on the server's own Python.
"""

import argparse
import http.client
import json
import socket
import ssl
import sys
import time
from collections.abc import Callable
from uuid import uuid4

TIMEOUT_SECONDS = 10
READY_SECONDS = 30
REGISTER = "/api/v1/auth/register"
NOT_LAUNCHED = (
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/v1/rag/query",
    "/api/v1/assistant/messages",
    "/api/v1/residence/demo",
)

# (scheme, method, path, body) -> (status, lowercased headers, text)
_Request = Callable[..., tuple[int, dict, str]]


class SmokeError(RuntimeError):
    pass


def requester(
    domain: str, address: str, http_port: int, https_port: int, cafile: str | None = None
) -> _Request:
    """Requests for `domain` sent to `address`, with the certificate checked for `domain`."""
    context = ssl.create_default_context(cafile=cafile)

    def request(scheme: str, method: str, path: str, body: bytes | None = None):
        port = https_port if scheme == "https" else http_port
        connection = http.client.HTTPConnection(domain, port, timeout=TIMEOUT_SECONDS)
        connection.sock = socket.create_connection((address, port), timeout=TIMEOUT_SECONDS)
        try:
            if scheme == "https":
                connection.sock = context.wrap_socket(connection.sock, server_hostname=domain)
            headers = {"Host": domain}
            if body:
                headers["Content-Type"] = "application/json"
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            found = {name.lower(): value for name, value in response.getheaders()}
            return response.status, found, response.read().decode(errors="replace")
        finally:
            connection.close()

    return request


def _expect(ok: bool, what: str) -> None:
    if not ok:
        raise SmokeError(what)


def _field(text: str, name: str) -> object:
    try:
        return json.loads(text).get(name)
    except (ValueError, AttributeError):
        return None


def check(request: _Request, domain: str) -> None:
    status, headers, _ = request("http", "GET", "/health/live")
    redirected = headers.get("location") == f"https://{domain}/health/live"
    _expect(status == 301 and redirected, "plain HTTP does not redirect to HTTPS")

    status, headers, text = request("https", "GET", "/health/ready")
    ready = status == 200 and _field(text, "status") == "ok"
    _expect(ready, "the API is not ready with its database and cache")
    _expect("strict-transport-security" in headers, "HSTS is missing")

    status, _, _ = request("https", "GET", "/api/v1/items")
    _expect(status == 401, f"items without a token answered {status}, not 401")

    for path in NOT_LAUNCHED:
        status, headers, _ = request("https", "GET", path)
        hidden = status == 404 and headers.get("x-edge-reply") == "1"
        _expect(hidden, f"{path} is not blocked by the edge")

    # Last: if sign-up is open this creates an account, so everything else is checked first.
    account = {"email": f"smoke-{uuid4().hex}@example.com", "password": uuid4().hex}
    status, _, text = request("https", "POST", REGISTER, json.dumps(account).encode())
    _expect(status not in (200, 201), "sign-up is open: an account was made without an invite")
    refused = status == 403 and _field(text, "detail") == "Invalid invite"
    _expect(refused, f"sign-up without an invite answered {status}, not 403 Invalid invite")


def _wait_until_ready(request: _Request) -> None:
    """The edge finds a recreated API within seconds."""
    deadline = time.monotonic() + READY_SECONDS
    while time.monotonic() < deadline:
        try:
            if request("https", "GET", "/health/ready")[0] == 200:
                return
        except ssl.SSLCertVerificationError:
            raise
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--address", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=80)
    parser.add_argument("--https-port", type=int, default=443)
    parser.add_argument("--cafile", help="trust this CA instead of the system's (rehearsal)")
    args = parser.parse_args()
    try:
        request = requester(args.domain, args.address, args.http_port, args.https_port, args.cafile)
        _wait_until_ready(request)
        check(request, args.domain)
    except (SmokeError, OSError, http.client.HTTPException) as error:
        print(f"SMOKE FAIL: {error}", file=sys.stderr)
        return 1
    print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
