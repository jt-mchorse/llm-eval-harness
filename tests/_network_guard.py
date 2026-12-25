"""Suite-wide guard: no test may open a connection that leaves this machine (#494).

The comment tests stand in for the network either with a loopback server or by
replacing `request.urlopen`. The second kind only holds while the code under
test keeps calling that exact name: a first attempt at #492 sent writes through
its own opener, went around the replacement in `test_comment_bad_repo.py`, and
the suite sent six real POSTs to api.github.com (token `dummy`, all answered
401). Nothing in the run said so except three failures that looked like
ordinary assertion errors.

With this fixture active, connecting a socket to anything but a loopback
address, or resolving a host name other than `localhost`, fails the test that
did it. The refusal is `pytest.fail`, whose exception is not an `Exception`:
`comment._do_request` turns an `OSError` into the `RuntimeError` many tests
expect, so an `OSError` here could be read as a pass. Each refusal is also
recorded and checked at teardown, for a connection attempted on another thread
or under a bare `except`.

What it does not cover: a child process (the CLI subprocess tests start a new
interpreter), and a datagram sent with `sendto` on an unconnected socket.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from typing import Any

import pytest

_LOCAL_NAMES = frozenset({"localhost", "localhost."})


def is_loopback_host(host: object) -> bool:
    """True for `localhost` and for a loopback IP literal (`127.0.0.0/8`, `::1`)."""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    if host.lower() in _LOCAL_NAMES:
        return True
    try:
        address = ipaddress.ip_address(host.partition("%")[0])  # drop an IPv6 zone id
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return bool((mapped or address).is_loopback)


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.partition("%")[0])
    except ValueError:
        return False
    return True


class NetworkGuard:
    """What the fixture yields: the refusals recorded during this test."""

    def __init__(self) -> None:
        self.refused: list[str] = []

    def refuse(self, what: str) -> None:
        self.refused.append(what)
        pytest.fail(
            f"network guard (#494): {what} was refused. Tests must stay on loopback: "
            "use a 127.0.0.1 server or a fake.",
            pytrace=True,
        )


@pytest.fixture(autouse=True)
def no_outbound_network() -> Iterator[NetworkGuard]:
    # Patched by hand, not through the `monkeypatch` fixture: an autouse
    # fixture that requests `monkeypatch` sets it up before a test's own
    # fixtures, so the test's patches would outlive those fixtures' teardown
    # (the umask fixture in test_atomic_write_mode.py restores through a name
    # its test replaces).
    guard = NetworkGuard()
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def check(sock: socket.socket, address: Any) -> None:
        # Only IP sockets can leave the machine; a unix socket's address is a path.
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        host = address[0] if isinstance(address, tuple) and address else address
        if not is_loopback_host(host):
            guard.refuse(f"a connection to {address!r}")

    def connect(self: socket.socket, address: Any) -> None:
        check(self, address)
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        check(self, address)
        return real_connect_ex(self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        # A name other than localhost is a DNS query, which already leaves the
        # machine. An IP literal is not looked up; `connect` judges it.
        name = host.decode("ascii", "replace") if isinstance(host, bytes) else host
        if name and not is_loopback_host(name) and not _is_ip_literal(str(name)):
            guard.refuse(f"a lookup of the host name {name!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = getaddrinfo
    try:
        yield guard
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = real_connect_ex  # type: ignore[method-assign]
        socket.getaddrinfo = real_getaddrinfo
    if guard.refused:
        pytest.fail(
            "network guard (#494): this test tried to reach the network: "
            + "; ".join(guard.refused)
        )
