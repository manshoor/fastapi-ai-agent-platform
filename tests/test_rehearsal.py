"""The production rehearsal (.github/rehearsal). Nothing is started and nothing connects."""

import ast
import os
import re
import signal
import socket
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / ".github" / "rehearsal"
sys.path.insert(0, str(FOLDER))

import reh_checks  # noqa: E402
import reh_clock  # noqa: E402
import reh_config  # noqa: E402
import reh_flow  # noqa: E402
import reh_host  # noqa: E402
import reh_load  # noqa: E402
import reh_relay  # noqa: E402
import reh_signal  # noqa: E402

PINNED = re.compile(r"[\w./-]+:[\w.-]+@sha256:[0-9a-f]{64}")
RUNNER = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted"}
ADDED = {"simulator", "mail", "pebble"}


def overlay() -> dict:
    return yaml.safe_load((FOLDER / "compose.rehearsal.yaml").read_text())


@pytest.mark.parametrize("path", sorted(FOLDER.rglob("*.py")), ids=lambda path: path.name)
def test_the_rehearsal_parses_on_the_runner_python(path):
    ast.parse(path.read_text(), feature_version=(3, 12))


@pytest.mark.parametrize("missing", sorted(RUNNER))
def test_it_runs_only_on_a_hosted_runner(missing):
    environment = {name: value for name, value in RUNNER.items() if name != missing}
    with pytest.raises(reh_host.RehearsalError):
        reh_host.check_runner(environment, uid=0)


def test_it_needs_root_and_accepts_a_hosted_runner():
    with pytest.raises(reh_host.RehearsalError):
        reh_host.check_runner(RUNNER, uid=1000)
    reh_host.check_runner(RUNNER, uid=0)


class Recorder:
    def __init__(self) -> None:
        self.commands = []

    def __call__(self, command, output=None, *rest):
        self.commands.append(command)
        return 0, "real"


VERIFY = ["gh", "attestation", "verify", "oci://x@sha256:0"]


def test_only_the_signature_check_is_faked():
    real = Recorder()
    run = reh_host.faked_run(real, reh_host.Signature.ACCEPTED)
    assert run(VERIFY) == (0, "")
    others = [["gh", "auth", "status"], ["git", "fetch"], ["openssl", "verify", "x"]]
    others += [["docker", "buildx", "imagetools", "inspect", "x"]]
    for command in others:
        assert run(command) == (0, "real")
    assert real.commands == others


def test_a_refused_signature_fails():
    run = reh_host.faked_run(Recorder(), reh_host.Signature.REFUSED)
    assert run(VERIFY)[0] != 0


def test_the_overlay_follows_the_production_file():
    command = ["docker", "compose", "--env-file", "a", "-f", "/x/compose.prod.yaml", "up", "-f"]
    expected = command[:6] + ["-f", str(reh_host.WORK / "compose.rehearsal.yaml")] + command[6:]
    assert reh_host.with_overlay(command) == expected
    assert reh_host.with_overlay(["docker", "version"]) == ["docker", "version"]


def test_only_the_attestation_address_is_answered():
    assert b"attestations" in reh_host.fake_fetch(reh_host.ATTESTATIONS + "sha256:0")
    with pytest.raises(reh_host.RehearsalError):
        reh_host.fake_fetch("https://api.github.com/repos/other/thing")


def test_the_restore_test_overlay_only_mounts_the_repository():
    file = FOLDER / "compose.restore-test.rehearsal.yaml"
    services = yaml.safe_load(file.read_text())["services"]
    assert set(services) == {"restic"} and set(services["restic"]) == {"volumes"}
    command = ["docker", "compose", "-f", "/x/compose.restore-test.yaml", "up"]
    assert reh_host.with_overlay(command)[4:6] == ["-f", str(reh_host.WORK / file.name)]


def test_the_overlay_adds_three_fakes_and_changes_four_settings():
    services = overlay()["services"]
    assert set(overlay()) == {"services"}
    assert set(services) == ADDED | {"certbot", "worker", "mailer", "restic"}
    assert set(services["restic"]) == {"volumes"}
    assert set(services["worker"]) == {"environment"}
    assert set(services["worker"]["environment"]) == {"OPENAI_BASE_URL"}
    assert set(services["mailer"]) == set(services["certbot"]) == {"environment", "volumes"}
    assert set(services["mailer"]["environment"]) == {"SSL_CERT_FILE"}
    assert set(services["certbot"]["environment"]) == {"REQUESTS_CA_BUNDLE"}


@pytest.mark.parametrize("name", sorted(ADDED - {"simulator"}))
def test_the_fake_servers_are_pinned_by_digest(name):
    assert PINNED.fullmatch(overlay()["services"][name]["image"])


BASE = {
    "name": "p",
    "services": {
        "api": {"mem_limit": "1", "networks": {"data": None}, "environment": {"A": "1"}},
        "worker": {"networks": {"egress": None}, "environment": {"OPENAI_BASE_URL": "real"}},
        "mailer": {"environment": {}, "volumes": []},
        "edge": {"ports": [{"published": "443"}]},
    },
    "networks": {"data": {"internal": True}},
}
CA = {"type": "bind", "target": "/rehearsal/ca.pem"}


def merged(change) -> dict:
    copy = yaml.safe_load(yaml.safe_dump(BASE))
    change(copy)
    return copy


def test_the_listed_differences_are_accepted():
    def change(config):
        config["services"]["worker"]["environment"]["OPENAI_BASE_URL"] = "fake"
        config["services"]["mailer"]["environment"]["SSL_CERT_FILE"] = "/rehearsal/ca.pem"
        config["services"]["mailer"]["volumes"] = [CA]
        config["services"]["mail"] = {"image": "x"}

    assert reh_config.forbidden(BASE, merged(change)) == []


@pytest.mark.parametrize(
    ("change", "key"),
    [
        (lambda c: c["networks"]["data"].update(internal=False), "networks.data.internal"),
        (lambda c: c["services"]["api"].update(mem_limit="2"), "services.api.mem_limit"),
        (lambda c: c["services"]["edge"].update(ports=[]), "services.edge.ports"),
        (
            lambda c: c["services"]["api"]["environment"].update(A="0"),
            "services.api.environment.A",
        ),
        (
            lambda c: c["services"]["worker"]["networks"].update(extra=None),
            "services.worker.networks.extra",
        ),
        (lambda c: c["services"].pop("api"), "services.api"),
        (lambda c: c["services"].update(other={}), "services.other"),
        (
            lambda c: c["services"]["mailer"].update(volumes=[{"target": "/app/x"}]),
            "services.mailer.volumes",
        ),
    ],
)
def test_any_other_difference_is_named(change, key):
    assert reh_config.forbidden(BASE, merged(change)) == [key]


def test_a_secret_value_is_never_named():
    changed = merged(lambda c: c["services"]["api"]["environment"].update(A="s3cret"))
    assert "s3cret" not in str(reh_config.forbidden(BASE, changed))


# The extra migrations never reach a published image


def test_no_rehearsal_migration_is_among_the_real_ones():
    for path in (ROOT / "migrations" / "versions").glob("*.py"):
        assert "rehearsal" not in path.read_text().lower(), path.name


def test_published_stages_copy_nothing_from_the_rehearsal():
    text = (ROOT / "Dockerfile").read_text()
    published = text.partition("FROM runtime AS test")[0]
    copies = [line for line in published.splitlines() if line.startswith(("COPY", "ADD"))]
    assert copies and not [line for line in copies if ".github" in line or " . " in line]


# Reading Docker's output


def test_published_ports_are_read_per_service():
    listing = (
        "edge\t0.0.0.0:80->80/tcp, [::]:80->80/tcp, 0.0.0.0:443->443/tcp\n"
        "api\t8000/tcp\nworker\t\nmail\t127.0.0.1:587->587/tcp, 25/tcp\n"
    )
    assert reh_checks.published_ports(listing) == {"edge": {80, 443}}


@pytest.mark.parametrize(
    ("text", "size"),
    [("512B / 1GiB", 512), ("2KiB / 1GiB", 2048), ("1.5MiB / 1GiB", 1572864)],
)
def test_memory_use_is_read_in_bytes(text, size):
    assert reh_checks.used_bytes(text) == size


def test_a_mail_server_that_is_still_starting_is_asked_again(monkeypatch):
    answers = [ConnectionResetError(), {"messages": [{"ID": "1"}]}, {"Text": "Code: abc"}]

    def mailpit(path):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(reh_flow, "_mailpit", mailpit)
    monkeypatch.setattr(reh_flow.time, "sleep", lambda seconds: None)
    assert reh_flow.wait_for_mail("a@example.com", "Code") == "Code: abc"


def test_the_token_is_sent_only_inside_the_block():
    urllib = reh_host.urllib
    with reh_host.with_token("t0ken"):
        assert urllib.request._opener.addheaders == [("Authorization", "Bearer t0ken")]
    assert urllib.request._opener is None


def test_the_scripts_must_run_on_the_server_python():
    with pytest.raises(reh_host.RehearsalError):
        reh_host.check_python((3, 13, 1))
    reh_host.check_python((3, 12, 3))


# A script that marks its switch, then answers a stop signal or dies of it.
SWITCHING = """
import pathlib, signal, sys, time
signal.signal(signal.SIGTERM, lambda *a: (print("stopping", flush=True), sys.exit(1)))
pathlib.Path(sys.argv[1]).touch()
time.sleep(30)
"""


@pytest.mark.parametrize(
    ("number", "code", "said"),
    [(signal.SIGTERM, 1, "stopping"), (signal.SIGKILL, -signal.SIGKILL, "")],
)
def test_a_signal_is_sent_once_the_switch_has_begun(tmp_path, number, code, said):
    marker = tmp_path / "edge.stopped"
    command = [sys.executable, "-c", SWITCHING, str(marker)]
    found, output = reh_signal.interrupt(command, marker, number)
    assert found == code and said in output


def test_a_run_that_ends_before_its_switch_is_a_failure(tmp_path):
    command = [sys.executable, "-c", "print('done')"]
    with pytest.raises(reh_host.RehearsalError):
        reh_signal.interrupt(command, tmp_path / "never", signal.SIGTERM)


@pytest.mark.parametrize(
    ("listing", "taken"),
    [
        ("nobody", False),
        ('tcp LISTEN 0 4096 127.0.0.2:443 0.0.0.0:* users:(("outbound-proxy",pid=1,fd=4))', True),
        ("tcp TIME-WAIT 0 0 10.0.0.1:443 10.0.0.2:5000", False),
    ],
)
def test_a_runner_that_holds_the_https_port_is_recognised(listing, taken):
    assert reh_relay.holds_https(listing) is taken


def test_the_relay_passes_both_directions_through():
    with socket.create_server(("127.0.0.1", 0)) as server:
        relay = reh_relay.start(("127.0.0.1", 0), server.getsockname())
        with socket.create_connection(relay, timeout=5) as client:
            upstream, _ = server.accept()
            with upstream:
                client.sendall(b"ping")
                assert upstream.recv(4) == b"ping"
                upstream.sendall(b"pong")
            assert client.recv(4) == b"pong"
            assert client.recv(4) == b""


def test_the_summary_names_the_https_path():
    free = reh_relay.https_path("nobody")
    held = reh_relay.https_path("tcp LISTEN 0 1 127.0.0.2:443 0.0.0.0:*")
    assert free is reh_relay.HttpsPath.EVERY_ADDRESS and held is reh_relay.HttpsPath.RELAY
    assert "443 on every address" in free.value and "relay" in held.value


def test_the_load_fails_when_requests_fail():
    good = {"users": 20, "requests": 400, "failed": 0, "rewrites": 20}
    reh_load.check(good)
    for wrong in ({"users": 19}, {"failed": 21}, {"rewrites": 0}, {"requests": 0}):
        with pytest.raises(reh_host.RehearsalError):
            reh_load.check(good | wrong)


def test_the_sizing_table_shows_both_periods_and_their_limits():
    mib = 1024**2
    peaks = reh_checks.Peaks({"api": 144 * mib}, 941 * mib)
    load = reh_checks.Peaks({"api": 300 * mib}, 900 * mib)
    table = reh_checks.sizing(peaks, load, {"api": 768 * mib})
    assert "whole rehearsal before the load" in table
    assert "| api | 144 | 300 | 768 |" in table
    assert "| all at once | 941 | 900 |  |" in table
    assert "| sum of the limits |  |  | 768 |" in table
    assert "one-shot" in table and "sample" in table and "941 MiB" in table


@pytest.mark.parametrize("current", ["", "a" * 40], ids=["empty", "set"])
def test_the_first_release_is_replaced_whether_main_has_one_or_not(current):
    text = f'before = 1\nFIRST_RELEASE = "{current}"\nafter = 2\n'
    found = reh_host.set_floor(text, "b" * 40)
    assert found == f'before = 1\nFIRST_RELEASE = "{"b" * 40}"\nafter = 2\n'


def test_a_script_without_the_floor_line_is_not_guessed_at():
    with pytest.raises(reh_host.RehearsalError):
        reh_host.set_floor("FIRST_RELEASE = None\n", "b" * 40)


def test_it_refuses_a_machine_that_already_has_a_server_configuration(tmp_path):
    reh_host.check_untouched(tmp_path / "fastapi")
    (tmp_path / "fastapi").mkdir()
    with pytest.raises(reh_host.RehearsalError):
        reh_host.check_untouched(tmp_path / "fastapi")


PROBE = "the sign-up probe"


def _switch_log(*, opened_early: bool) -> list:
    up, probe = ["compose", "up", "--no-deps"], ["compose", "exec", "python", "-c", PROBE]
    back = [(["compose", "stop", "edge"], 0), ([*up, "api"], 0), (probe, 0), ([*up, "edge"], 0)]
    opened = [([*up, "edge"], 0)] if opened_early else []
    return [(["compose", "stop", "edge"], 0), ([*up, "api"], 0), (probe, 1), *opened, *back]


def test_a_release_stopped_by_the_probe_never_reached_the_edge():
    reh_checks.check_stopped_at_probe(_switch_log(opened_early=False), PROBE)
    for log in (_switch_log(opened_early=True), [], _switch_log(opened_early=False)[:3]):
        with pytest.raises(reh_host.RehearsalError):
            reh_checks.check_stopped_at_probe(log, PROBE)


def test_a_failed_migration_must_not_touch_the_site():
    migrate = (["compose", "run", "--rm", "--no-deps", "migrate"], 1)
    reh_checks.check_site_untouched([migrate])
    for command in (["compose", "stop", "edge"], ["compose", "up", "--no-deps", "api"]):
        with pytest.raises(reh_host.RehearsalError):
            reh_checks.check_site_untouched([migrate, (command, 0)])


def test_what_commands_write_to_stderr_is_captured():
    with reh_host.captured_errors() as found:
        os.system("echo from-a-command 1>&2")
    assert "from-a-command" in found[0]


def _clock_calls(monkeypatch, fail: bool) -> list:
    calls = []

    def run(*command: str) -> str:
        calls.append(command)
        return "yes\n" if command[1] == "show" else ""

    monkeypatch.setattr(reh_clock, "check_clock", lambda: calls.append(("checked",)))
    with pytest.raises(ZeroDivisionError) if fail else nullcontext():
        with reh_clock.set_back(2100, run):
            calls.append(("inside",))
            if fail:
                1 / 0  # noqa: B018
    return calls


@pytest.mark.parametrize("fail", [False, True])
def test_the_clock_and_time_sync_come_back_however_the_case_ends(monkeypatch, fail):
    monkeypatch.setattr(reh_clock.reh_host, "check_runner", lambda *a: None)
    calls = _clock_calls(monkeypatch, fail)
    after = calls[calls.index(("inside",)) + 1 :]
    assert [c[0] for c in after] == ["date", "timedatectl", "checked"]
    assert after[1] == ("timedatectl", "set-ntp", "true")
    before = float(calls[calls.index(("inside",)) - 1][2].lstrip("@"))
    assert float(after[0][2].lstrip("@")) - before == pytest.approx(2100, abs=5)


@pytest.mark.parametrize(
    "environment",
    [{}, {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "self-hosted"}],
)
def test_the_clock_is_never_touched_off_the_runner(monkeypatch, environment):
    monkeypatch.setattr(os, "environ", environment)
    monkeypatch.setattr(os, "getuid", lambda: 0)
    calls = []
    with pytest.raises(reh_host.RehearsalError):
        with reh_clock.set_back(2100, lambda *c: calls.append(c)):
            pass
    assert calls == []


def test_a_wrong_clock_is_noticed():
    now = datetime(2026, 12, 23, 10, 0, tzinfo=UTC).timestamp()
    reh_clock.compare("Wed, 23 Dec 2026 10:00:20 GMT", now)
    with pytest.raises(reh_host.RehearsalError):
        reh_clock.compare("Wed, 23 Dec 2026 10:35:00 GMT", now)


@pytest.mark.parametrize(
    ("codes", "one_offs"),
    [([0, 0, 1], 40), ([0, 0, 0], 0)],
    ids=["a-deploy-failed", "no-one-off-ran"],
)
def test_deploys_beside_one_offs_must_all_pass_beside_real_ones(codes, one_offs):
    reh_checks.check_beside_one_offs([0, 0, 0], 40)
    with pytest.raises(reh_host.RehearsalError):
        reh_checks.check_beside_one_offs(codes, one_offs)
