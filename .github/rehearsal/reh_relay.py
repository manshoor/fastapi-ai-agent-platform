"""For a runner that already holds port 443.

Some GitHub runners run their own proxy on 127.0.0.2:443, so Docker cannot publish 443
on every address. The proxy is left alone. The edge is published on the test client's
address instead, and this relay carries 127.0.0.1:443, where the server scripts connect,
to it. TLS passes through unread.

Python 3.12, standard library only.
"""

import socket
import threading
from contextlib import suppress

HTTPS = 443
CHUNK = 65536


def holds_https(listing: str) -> bool:
    """True when `ss` output shows somebody listening on 443."""
    lines = (line.split() for line in listing.splitlines())
    return any(
        len(f) > 4 and f[1] == "LISTEN" and f[4].rpartition(":")[2] == str(HTTPS) for f in lines
    )


def _pass_on(source: socket.socket, target: socket.socket) -> None:
    with suppress(OSError):
        while data := source.recv(CHUNK):
            target.sendall(data)
    # Say that nothing more comes; the other direction may still be talking.
    with suppress(OSError):
        target.shutdown(socket.SHUT_WR)


def _serve(client: socket.socket, target: tuple[str, int]) -> None:
    with client, suppress(OSError), socket.create_connection(target, timeout=10) as upstream:
        upstream.settimeout(None)
        back = threading.Thread(target=_pass_on, args=(upstream, client), daemon=True)
        back.start()
        _pass_on(client, upstream)
        back.join()


def _accept(server: socket.socket, target: tuple[str, int]) -> None:
    while True:
        client, _ = server.accept()
        threading.Thread(target=_serve, args=(client, target), daemon=True).start()


def start(listen: tuple[str, int], target: tuple[str, int]) -> tuple[str, int]:
    """Relay until the process ends. Returns the address listened on."""
    server = socket.create_server(listen)
    threading.Thread(target=_accept, args=(server, target), daemon=True).start()
    return server.getsockname()
