"""What the deployed stack exposes, who it sees, who reaches out, and what it uses.

Python 3.12, standard library only.
"""

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import NamedTuple

from reh_host import DOMAIN, PROJECT, STATE_DIR, RehearsalError, sh

SERVICES = ("edge", "api", "db", "redis", "kafka", "dispatcher", "worker", "mailer")
PUBLISHED = {"edge": {80, 443}}
# Services of the overlay: not part of the production stack.
FAKES = ("simulator", "mail", "pebble")
# A second machine, as far as the edge and the containers can tell.
NAMESPACE = "client"
GATEWAY, OUTSIDE, OUTSIDE_PORT = "10.99.0.1", "10.99.0.2", 9999
SPOOFED = "203.0.113.9"
REACHES_OUT = ("worker", "mailer")
STAYS_IN = ("api", "dispatcher", "db", "redis", "kafka")
# A port each service that stays in can reach: its own, or the database's.
NEIGHBOURS = {
    "api": ("db", 5432),
    "dispatcher": ("db", 5432),
    "db": ("db", 5432),
    "redis": ("redis", 6379),
    "kafka": ("kafka", 9092),
}
BLOCKED = ("/api/v1/rag/query", "/api/v1/assistant/messages", "/api/v1/residence/demo")
SAMPLE_SECONDS = 5
# Where each store keeps data on disk. Redis keeps none, by design.
STORES = {"db": "/var/lib/postgresql", "redis": None, "kafka": "/var/lib/kafka/data"}
UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}


def published_ports(listing: str) -> dict[str, set[int]]:
    """Host ports per production service, from `docker ps` lines `service<TAB>ports`."""
    found = {}
    for line in listing.splitlines():
        service, _, ports = line.partition("\t")
        hosts = {int(port) for port in re.findall(r":(\d+)->", ports)}
        if hosts and service not in FAKES:
            found[service] = hosts
    return found


def used_bytes(usage: str) -> float:
    """`12.5MiB / 128MiB` -> the first figure in bytes."""
    number, unit = re.match(r"([\d.]+)([A-Za-z]+)", usage).groups()
    return float(number) * UNITS[unit]


def check_ports() -> None:
    label = f"label=com.docker.compose.project={PROJECT}"
    line = '{{.Label "com.docker.compose.service"}}\t{{.Ports}}'
    found = published_ports(sh("docker", "ps", "--filter", label, "--format", line))
    if found != PUBLISHED:
        raise RehearsalError(f"published ports: {found}, expected only the edge's 80 and 443")


def check_stores(compose: list[str]) -> None:
    """Each store started first time, without root or capabilities, on a disk volume."""
    for service, path in STORES.items():
        inside = [*compose, "exec", "-T", service]
        status = sh(*inside, "cat", "/proc/1/status")
        user = int(re.search(r"^Uid:\s+(\d+)", status, re.MULTILINE)[1])
        bounding = int(re.search(r"^CapBnd:\s+([0-9a-f]+)", status, re.MULTILINE)[1], 16)
        if not user or bounding:
            raise RehearsalError(f"{service} runs as root or holds capabilities")

        container = sh(*compose, "ps", "--quiet", service).strip()
        show = "{{.RestartCount}};{{range .Mounts}}{{.Type}} {{.Destination}};{{end}}"
        restarts, *mounts = sh("docker", "inspect", "--format", show, container).split(";")
        if restarts != "0":
            raise RehearsalError(f"{service} restarted on its first start")
        if path and f"volume {path}" not in mounts:
            raise RehearsalError(f"{service} keeps no volume at {path}")
        if path and sh(*inside, "stat", "-f", "-c", "%T", path).strip() == "tmpfs":
            raise RehearsalError(f"{service} keeps its data in memory")
        print(f"{service}: uid {user}, no capabilities, data on {path or 'no disk'}")


def _in_client(*command: str) -> str:
    return sh("ip", "netns", "exec", NAMESPACE, *command)


def make_client() -> subprocess.Popen:
    """A network namespace with its own address, and a server in it that stands for the
    internet."""
    sh("ip", "netns", "add", NAMESPACE)
    sh("ip", "link", "add", "veth-host", "type", "veth", "peer", "name", "veth-client")
    sh("ip", "link", "set", "veth-client", "netns", NAMESPACE)
    sh("ip", "addr", "add", f"{GATEWAY}/24", "dev", "veth-host")
    sh("ip", "link", "set", "veth-host", "up")
    _in_client("ip", "addr", "add", f"{OUTSIDE}/24", "dev", "veth-client")
    _in_client("ip", "link", "set", "veth-client", "up")
    _in_client("ip", "link", "set", "lo", "up")
    _in_client("ip", "route", "add", "default", "via", GATEWAY)

    server = ["ip", "netns", "exec", NAMESPACE, "/usr/bin/python3", "-m", "http.server"]
    server += [str(OUTSIDE_PORT), "--bind", OUTSIDE, "--directory", "/var/tmp"]
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    process = subprocess.Popen(server, **quiet)
    time.sleep(1)
    return process


def _from_client(method: str, path: str, *extra: str) -> int:
    command = ["curl", "--silent", "--output", "/dev/null", "--write-out", "%{http_code}"]
    command += ["--resolve", f"{DOMAIN}:443:{GATEWAY}", "--request", method, *extra]
    return int(_in_client(*command, f"https://{DOMAIN}{path}"))


def check_client_address(compose: list[str]) -> None:
    """The edge logs and limits by the caller's real address, whatever it claims."""
    forged = ["--header", f"X-Forwarded-For: {SPOOFED}"]
    _from_client("GET", "/api/v1/items", *forged)
    logs = sh(*compose, "logs", "--no-log-prefix", "--since", "1m", "edge")
    if f"{OUTSIDE} " not in logs or SPOOFED in logs:
        raise RehearsalError("the edge did not record the caller's own address")

    for path in BLOCKED:
        if (status := _from_client("GET", path)) != 404:
            raise RehearsalError(f"{path} answered {status}, not 404")

    # A new claimed address each time must not buy a new allowance.
    statuses = [
        _from_client("POST", "/api/v1/auth/login", "--header", f"X-Forwarded-For: 203.0.113.{n}")
        for n in range(30)
    ]
    if 429 not in statuses:
        raise RehearsalError("thirty sign-ins from one address were never limited")


def _connects(compose: list[str], service: str, target: tuple[str, int]) -> bool:
    host, port = target
    if service in ("db", "redis", "kafka"):
        probe = ["timeout", "3", "bash", "-c", f"</dev/tcp/{host}/{port}"]
    else:
        code = f"import socket; socket.create_connection(('{host}', {port}), 3)"
        probe = ["python", "-c", code]
    command = [*compose, "exec", "-T", service, *probe]
    return subprocess.run(command, capture_output=True).returncode == 0


def check_outbound(compose: list[str]) -> None:
    """Only worker and mailer leave the server, on the networks production gives them."""
    for service in (*REACHES_OUT, *STAYS_IN):
        # `exec` must work at all, or "cannot connect" proves nothing.
        sh(*compose, "exec", "-T", service, "true")
        # The same probe to a neighbour must work, or a broken probe passes as blocked.
        if service in STAYS_IN and not _connects(compose, service, NEIGHBOURS[service]):
            raise RehearsalError(f"the probe does not work in {service}")
        if _connects(compose, service, (OUTSIDE, OUTSIDE_PORT)) != (service in REACHES_OUT):
            state = "cannot" if service in REACHES_OUT else "can"
            raise RehearsalError(f"{service} {state} connect to the outside")


def check_stopped_at_probe(log: list, probe: str) -> None:
    """The new release failed the sign-up probe, and only the old one reached the edge.

    `log` holds (command, exit code) of a switch that went back.
    """
    probes = [(at, code) for at, (command, code) in enumerate(log) if command[-1] == probe]
    opened = [
        at for at, (command, _) in enumerate(log) if "up" in command and command[-1] == "edge"
    ]
    failed_then_passed = [bool(code) for _, code in probes] == [True, False]
    if not failed_then_passed or len(opened) != 1 or opened[0] < probes[1][0]:
        raise RehearsalError("the probe did not stop the new release before the edge opened")


def check_site_untouched(log: list) -> None:
    """Nothing that serves was stopped or started."""
    for command, _ in log:
        if {"stop", "up"} & set(command) and {"edge", "api"} & set(command):
            raise RehearsalError(f"the site was touched: {' '.join(command[-4:])}")


def check_beside_one_offs(codes: list[int], one_offs: int) -> None:
    """`codes` are the deploys' exit codes; `one_offs` counts the containers that ran."""
    if not one_offs:
        raise RehearsalError("no one-off container ran beside the deploys: nothing is proven")
    if failed := sum(map(bool, codes)):
        raise RehearsalError(
            f"{failed} of {len(codes)} deploys failed beside {one_offs} one-off containers"
        )


class Peaks(NamedTuple):
    memory: dict[str, float]
    total: float  # all services at once


class Usage:
    """Samples memory and disk of the production stack; keeps the peaks."""

    def __init__(self, seconds: float = SAMPLE_SECONDS) -> None:
        self.seconds = seconds
        self.memory: dict[str, float] = {}
        self.total = 0.0
        self.disk = 0
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _sample(self) -> None:
        command = ["docker", "stats", "--no-stream", "--format", "{{json .}}"]
        output = subprocess.run(command, capture_output=True, text=True).stdout
        total = 0.0
        for line in output.splitlines():
            entry = json.loads(line)
            name = entry["Name"].removeprefix(f"{PROJECT}-").rpartition("-")[0]
            if name not in SERVICES:
                continue
            used = used_bytes(entry["MemUsage"])
            self.memory[name] = max(self.memory.get(name, 0), used)
            total += used
        self.total = max(self.total, total)

        folders = [*Path("/var/lib/docker/volumes").glob(f"{PROJECT}_*"), STATE_DIR]
        sizes = subprocess.run(["du", "-skx", *folders], capture_output=True, text=True).stdout
        used = sum(int(line.split()[0]) for line in sizes.splitlines()) * 1024
        self.disk = max(self.disk, used)

    def _watch(self) -> None:
        while not self._done.wait(self.seconds):
            try:
                self._sample()
            except (OSError, ValueError, KeyError):
                continue

    def peaks(self) -> Peaks:
        """Stop sampling, after one last sample."""
        self._done.set()
        self._thread.join()
        self._sample()
        return Peaks(dict(self.memory), self.total)


def memory_limits(containers: list[str]) -> dict[str, float]:
    """The configured limit of each running service."""
    show = '{{index .Config.Labels "com.docker.compose.service"}} {{.HostConfig.Memory}}'
    lines = sh("docker", "inspect", "--format", show, *containers).splitlines()
    return {name: float(limit) for name, limit in (line.split() for line in lines)}


def sizing(before: Peaks, load: Peaks, limits: dict[str, float]) -> str:
    """A table in Markdown: what to size the server by."""
    mib = UNITS["MiB"]

    def cell(values: dict, name: str) -> str:
        return f"{values[name] / mib:.0f}" if name in values else "-"

    lines = ["### Memory of the production stack (MiB)", ""]
    lines += ["| Service | peak, whole rehearsal before the load | peak, 20 users | limit |"]
    lines += ["|---|---:|---:|---:|"]
    lines += [
        f"| {name} | {cell(before.memory, name)} | {cell(load.memory, name)} |"
        f" {cell(limits, name)} |"
        for name in sorted(limits)
    ]
    lines += [f"| all at once | {before.total / mib:.0f} | {load.total / mib:.0f} |  |"]
    lines += [f"| sum of the limits |  |  | {sum(limits.values()) / mib:.0f} |", ""]
    largest = max(before.total, load.total) / mib
    lines += [f"- Size by the larger figure, {largest:.0f} MiB, not by the load's."]
    lines += ["- The columns cover different periods: do not compare them."]
    lines += ["- Peaks are samples of `docker stats`: short spikes can be missed."]
    lines += ["- The limits leave out the one-shot containers: migrate, restic, certbot."]
    return "\n".join(lines) + "\n"


def disk_use(disk: int, images: list[str]) -> str:
    size = ["docker", "image", "inspect", "--format", "{{.Size}}", *images]
    stored = sum(int(line) for line in sh(*size).split())
    lines = [f"- Volumes and state folder, peak: {disk / UNITS['MiB']:.0f} MiB"]
    lines += [f"- The stack's images: {stored / UNITS['MiB']:.0f} MiB"]
    lines += ["- 20 users for one minute is no capacity test. Kafka's data grows with use."]
    return "\n".join(lines) + "\n"
