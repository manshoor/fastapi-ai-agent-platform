"""The one 503 a parallel test may get: a database wait ran out on a busy runner."""

import httpx


def timed_out(response: httpx.Response) -> bool:
    """Exactly the transient database 503. Such a request wrote nothing."""
    answer = (response.status_code, response.headers.get("retry-after"))
    return answer == (503, "1") and response.json() == {"detail": "Service temporarily unavailable"}
