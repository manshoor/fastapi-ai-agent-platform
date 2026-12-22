"""Fail when a locked runtime package has a known vulnerability.

The input is `uv export --no-dev` output. Each name and version goes to the public OSV
database (https://osv.dev); nothing else leaves the machine. An entry in
`.github/audit-ignore.toml` hides one finding until its review date.

Exit 0: nothing open. Exit 1: a finding. Exit 2: the audit could not run, such as during
an OSV outage. CI fails on 1 and 2 alike, so an outage blocks publishing until a re-run.
"""

import http.client
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

OSV_URL = "https://api.osv.dev/v1/querybatch"
IGNORE_FILE = Path(__file__).resolve().parents[1] / ".github" / "audit-ignore.toml"
ATTEMPTS = 4
TIMEOUT_SECONDS = 30
BACKOFF_SECONDS = 5
# Longer would let an entry hide a finding for good.
MAX_REVIEW_AHEAD = timedelta(days=90)
TOO_MANY_REQUESTS = 429
SERVER_ERRORS = 500
EXIT_CLEAN, EXIT_FOUND, EXIT_UNKNOWN = 0, 1, 2
ENTRY_KEYS = {"id", "package", "reason", "review_by"}
PIN = re.compile(r"(?P<name>[A-Za-z0-9._-]+)(\[[\w,.-]+\])?==(?P<version>[\w.+!-]+)( ;.*)?")

Package = tuple[str, str]
Finding = tuple[str, str, str]
Post = Callable[[dict], object]


class AuditError(Exception):
    """The audit cannot give an answer."""


@dataclass(frozen=True)
class Ignore:
    id: str
    package: str
    reason: str
    review_by: date


def parse_requirements(text: str) -> list[Package]:
    packages = []
    for line in text.splitlines():
        # Comments, including uv's indented "# via" notes.
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = PIN.fullmatch(line.strip())
        if not match:
            raise AuditError(f"not a pinned package: {line!r}")
        packages.append((match["name"].lower(), match["version"]))
    if not packages:
        raise AuditError("no packages to audit")
    return packages


def load_ignores(document: dict) -> list[Ignore]:
    if set(document) - {"ignore"}:
        raise AuditError("the ignore file holds only [[ignore]] entries")
    ignores = []
    seen = set()
    for entry in document.get("ignore", []):
        if set(entry) != ENTRY_KEYS:
            raise AuditError(f"an entry needs exactly {sorted(ENTRY_KEYS)}: {entry}")
        texts = [entry["id"], entry["package"], entry["reason"]]
        if not all(isinstance(value, str) and value.strip() for value in texts):
            raise AuditError(f"id, package and reason are text: {entry}")
        if type(entry["review_by"]) is not date:
            raise AuditError(f"review_by is a date such as 2027-01-31: {entry}")
        key = (entry["id"], entry["package"])
        if key in seen:
            raise AuditError(f"listed twice: {key}")
        seen.add(key)
        ignores.append(Ignore(**entry))
    return ignores


def check_review_dates(ignores: list[Ignore], today: date) -> None:
    for entry in ignores:
        if entry.review_by - today > MAX_REVIEW_AHEAD:
            limit = MAX_REVIEW_AHEAD.days
            raise AuditError(f"review_by is more than {limit} days ahead: {entry.id}")


def open_findings(found: list[Finding], ignores: list[Ignore], today: date) -> list[Finding]:
    # An entry past its review date hides nothing.
    hidden = {(entry.package, entry.id) for entry in ignores if today <= entry.review_by}
    return [finding for finding in found if (finding[0], finding[2]) not in hidden]


def check_answer(answer: object, count: int) -> None:
    """Raise ValueError unless the answer holds a well-formed result for each query."""
    results = answer.get("results") if isinstance(answer, dict) else None
    if not isinstance(results, list) or len(results) != count:
        raise ValueError("OSV answered for a different number of packages")
    for result in results:
        vulns = result.get("vulns", []) if isinstance(result, dict) else None
        if not isinstance(vulns, list) or not all(
            isinstance(found, dict) and isinstance(found.get("id"), str) for found in vulns
        ):
            raise ValueError("OSV answered with a malformed result")


def post_query(
    body: dict,
    open_url: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> object:
    request = urllib.request.Request(
        OSV_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with open_url(request, timeout=TIMEOUT_SECONDS) as response:
                answer = json.load(response)
            check_answer(answer, len(body["queries"]))
            return answer
        except urllib.error.HTTPError as error:
            # A request the service refuses will be refused again.
            if error.code != TOO_MANY_REQUESTS and error.code < SERVER_ERRORS:
                raise AuditError(f"OSV refused the query: HTTP {error.code}") from None
            failure = f"HTTP {error.code}"
        except (OSError, ValueError, http.client.HTTPException) as error:
            failure = type(error).__name__
        if attempt < ATTEMPTS:
            sleep(BACKOFF_SECONDS * attempt)
    raise AuditError(f"OSV did not answer {ATTEMPTS} times: {failure}")


def find_vulnerabilities(packages: list[Package], post: Post) -> list[Finding]:
    found = []
    pending = [(package, None) for package in packages]
    while pending:
        queries = []
        for (name, version), token in pending:
            query = {"package": {"name": name, "ecosystem": "PyPI"}, "version": version}
            queries.append(query | ({"page_token": token} if token else {}))

        answer = post({"queries": queries})
        try:
            check_answer(answer, len(queries))
        except ValueError as error:
            raise AuditError(str(error)) from None
        results = answer["results"]

        # Ask again only for packages with another page.
        unfinished = []
        for (package, _), result in zip(pending, results, strict=True):
            found += [(*package, vulnerability["id"]) for vulnerability in result.get("vulns", [])]
            if result.get("next_page_token"):
                unfinished.append((package, result["next_page_token"]))
        pending = unfinished
    return found


def run(requirements: Path, ignore_file: Path, today: date, post: Post = post_query) -> int:
    try:
        packages = parse_requirements(requirements.read_text())
        ignores = load_ignores(tomllib.loads(ignore_file.read_text()))
        check_review_dates(ignores, today)
        found = find_vulnerabilities(packages, post)
    except (AuditError, OSError, tomllib.TOMLDecodeError) as error:
        print(f"audit did not run: {error}", file=sys.stderr)
        return EXIT_UNKNOWN

    failing = open_findings(found, ignores, today)
    for name, version, vulnerability in found:
        state = "OPEN" if (name, version, vulnerability) in failing else "ignored"
        print(f"{state:7} {name} {version} https://osv.dev/vulnerability/{vulnerability}")
    # An entry that matches nothing is safe to delete.
    for entry in ignores:
        if not any((name, vid) == (entry.package, entry.id) for name, _, vid in found):
            print(f"unused  {entry.package} {entry.id}")
    print(f"{len(packages)} packages, {len(found)} findings, {len(failing)} open")
    return EXIT_FOUND if failing else EXIT_CLEAN


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        print("usage: audit_dependencies.py <requirements.txt>", file=sys.stderr)
        return EXIT_UNKNOWN
    return run(Path(arguments[0]), IGNORE_FILE, datetime.now(UTC).date())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
