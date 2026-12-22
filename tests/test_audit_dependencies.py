"""Dependency audit: parsing, ignore entries, review dates and outages. No network."""

import http.client
import importlib.util
import io
import sys
import tomllib
import urllib.error
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "audit_dependencies", ROOT / "scripts" / "audit_dependencies.py"
)
assert _SPEC is not None and _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = script
_SPEC.loader.exec_module(script)

TODAY = date(2026, 12, 22)
ORJSON = ("orjson", "3.13.0")
ENTRY = """
[[ignore]]
id = "PYSEC-1"
package = "orjson"
reason = "not reached"
review_by = 2027-01-22
"""


def entries(text: str = ENTRY) -> list:
    return script.load_ignores(tomllib.loads(text))


def test_every_exported_pin_is_read():
    text = (
        "# generated\n"
        "orjson==3.13.0\n"
        "    # via langsmith\n"
        "colorama==0.4.6 ; sys_platform == 'win32'\n"
        "uvicorn[standard]==0.40.0\n"
    )
    assert script.parse_requirements(text) == [
        ORJSON,
        ("colorama", "0.4.6"),
        ("uvicorn", "0.40.0"),
    ]


@pytest.mark.parametrize(
    "text",
    ["", "# nothing\n", "orjson>=3\n", "-e .\n", "name @ https://example.com/x.whl\n"],
    ids=["empty", "comments", "range", "editable", "url"],
)
def test_a_line_that_is_not_a_pin_fails(text):
    # A skipped line would be an unaudited package.
    with pytest.raises(script.AuditError):
        script.parse_requirements(text)


@pytest.mark.parametrize(
    "text",
    [
        ENTRY.replace('reason = "not reached"\n', ""),
        ENTRY.replace('"not reached"', '"  "'),
        ENTRY.replace("review_by = 2027-01-22\n", ""),
        ENTRY.replace("2027-01-22", '"2027-01-22"'),
        ENTRY.replace('package = "orjson"\n', ""),
        ENTRY + 'until = "x"\n',
        ENTRY + ENTRY,
        "[[ignored]]\n",
    ],
    ids=[
        "no-reason",
        "blank-reason",
        "no-date",
        "text-date",
        "no-package",
        "unknown-key",
        "repeated",
        "unknown-table",
    ],
)
def test_a_bad_ignore_entry_fails(text):
    with pytest.raises(script.AuditError):
        entries(text)


def test_a_finding_fails_unless_it_is_ignored_and_in_date():
    found = [("orjson", "3.13.0", "PYSEC-1")]
    assert script.open_findings(found, [], TODAY) == found
    assert script.open_findings(found, entries(), TODAY) == []
    # The review date itself still counts; the next day does not.
    assert script.open_findings(found, entries(), date(2027, 1, 22)) == []
    assert script.open_findings(found, entries(), date(2027, 1, 23)) == found


def test_an_ignore_covers_only_its_package_and_id():
    found = [("other", "1.0", "PYSEC-1"), ("orjson", "3.13.0", "PYSEC-2")]
    assert script.open_findings(found, entries(), TODAY) == found


@pytest.mark.parametrize(("days", "code"), [(90, 0), (91, 2)], ids=["limit", "too-far"])
def test_a_review_date_is_at_most_90_days_ahead(tmp_path, days, code):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("orjson==3.13.0\n")
    ignores = tmp_path / "ignore.toml"
    ignores.write_text(ENTRY.replace("2027-01-22", str(TODAY + timedelta(days=days))))
    assert script.run(requirements, ignores, TODAY, lambda body: {"results": [{}]}) == code


class CutOff(io.BytesIO):
    def read(self, *args):
        raise http.client.IncompleteRead(b"{")


BROKEN_ANSWERS = {
    "cut-off-body": lambda: CutOff(),
    "cut-off-json": lambda: io.BytesIO(b'{"results": [{"vu'),
    "null-vulns": lambda: io.BytesIO(b'{"results": [{"vulns": null}]}'),
    "null-results": lambda: io.BytesIO(b'{"results": null}'),
    "null-result": lambda: io.BytesIO(b'{"results": [null]}'),
    "no-id": lambda: io.BytesIO(b'{"results": [{"vulns": [{}]}]}'),
    "short": lambda: io.BytesIO(b'{"results": []}'),
}
ONE_QUERY = {"queries": [{}]}


@pytest.mark.parametrize("broken", BROKEN_ANSWERS.values(), ids=BROKEN_ANSWERS)
def test_a_broken_answer_is_retried_like_an_outage(broken):
    calls = []

    def open_url(request, timeout):
        calls.append(request)
        return broken()

    with pytest.raises(script.AuditError):
        script.post_query(ONE_QUERY, open_url, sleep=lambda seconds: None)
    assert len(calls) == script.ATTEMPTS


def test_every_page_of_findings_is_read():
    seen = []

    def post(body):
        seen.append(body["queries"])
        if len(seen) == 1:
            return {"results": [{"vulns": [{"id": "A"}], "next_page_token": "t"}, {}]}
        return {"results": [{"vulns": [{"id": "B"}]}]}

    found = script.find_vulnerabilities([ORJSON, ("lxml", "6.1.3")], post)
    assert found == [("orjson", "3.13.0", "A"), ("orjson", "3.13.0", "B")]
    # Only the unfinished query is asked again.
    assert [query["package"]["name"] for query in seen[1]] == ["orjson"]
    assert seen[1][0]["page_token"] == "t"


@pytest.mark.parametrize("answer", [{}, {"results": []}, []], ids=["none", "short", "list"])
def test_an_incomplete_answer_fails(answer):
    with pytest.raises(script.AuditError):
        script.find_vulnerabilities([ORJSON], lambda body: answer)


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", None, None)


@pytest.mark.parametrize(
    "error",
    [urllib.error.URLError("down"), TimeoutError(), _http_error(503), _http_error(429)],
    ids=["unreachable", "timeout", "server", "limited"],
)
def test_an_outage_is_retried_then_fails(error):
    calls = []

    def open_url(request, timeout):
        calls.append(timeout)
        raise error

    with pytest.raises(script.AuditError):
        script.post_query({}, open_url, sleep=lambda seconds: None)
    assert len(calls) == script.ATTEMPTS


def test_a_short_outage_recovers():
    replies = [urllib.error.URLError("down"), io.BytesIO(b'{"results": []}')]

    def open_url(request, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    answer = script.post_query({"queries": []}, open_url, sleep=lambda seconds: None)
    assert answer == {"results": []}


def test_a_refused_request_is_not_retried():
    calls = []

    def open_url(request, timeout):
        calls.append(request)
        raise _http_error(400)

    with pytest.raises(script.AuditError):
        script.post_query({}, open_url, sleep=lambda seconds: None)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("post", "code"),
    [
        (lambda body: {"results": [{}]}, 0),
        (lambda body: {"results": [{"vulns": [{"id": "PYSEC-9"}]}]}, 1),
    ],
    ids=["clean", "found"],
)
def test_the_exit_code_says_what_was_found(tmp_path, post, code):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("orjson==3.13.0\n")
    ignores = tmp_path / "ignore.toml"
    ignores.write_text(ENTRY)
    assert script.run(requirements, ignores, TODAY, post) == code


def test_an_outage_exits_apart_from_a_finding(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("orjson==3.13.0\n")
    ignores = tmp_path / "ignore.toml"
    ignores.write_text("")

    def post(body):
        raise script.AuditError("down")

    assert script.run(requirements, ignores, TODAY, post) == 2


def test_the_committed_ignore_entries_are_complete():
    loaded = script.load_ignores(tomllib.loads(script.IGNORE_FILE.read_text()))
    # Expiry is checked by the audit job, on its own clock: a test must not turn red by date.
    assert loaded
    assert {entry.package for entry in loaded} == {"orjson"}
