"""The suite cannot reach the network, whatever the code under test calls (#494).

`tests/_network_guard.py` refuses a connection to anything but loopback and a
lookup of any host name but `localhost`. These tests try both and expect the
refusal, and check that what the suite relies on (a 127.0.0.1 server, a unix
socket) still works.

Nothing here leaves the machine: every refused call is stopped before the
real `connect` or `getaddrinfo` runs. 192.0.2.1 is TEST-NET-1 (RFC 5737), which
is not routable in any case.
"""

from __future__ import annotations

import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib import request

import pytest

from tests import _network_guard
from tests._network_guard import NetworkGuard, is_loopback_host

pytest_plugins = ["pytester"]

Refused = pytest.fail.Exception


@pytest.mark.parametrize(
    "address",
    [
        pytest.param(("192.0.2.1", 9), id="ipv4"),
        pytest.param(("140.82.112.6", 443), id="ipv4-public"),
        pytest.param(("0.0.0.0", 9), id="unspecified"),
        pytest.param(("example.invalid", 80), id="host-name"),
    ],
)
def test_connecting_off_loopback_is_refused(
    address: tuple[str, int], no_outbound_network: NetworkGuard
) -> None:
    with socket.socket() as sock, pytest.raises(Refused, match="network guard"):
        sock.connect(address)
    assert no_outbound_network.refused == [f"a connection to {address!r}"]
    no_outbound_network.refused.clear()  # expected here; teardown would fail on it


def test_connecting_off_loopback_over_ipv6_is_refused(no_outbound_network: NetworkGuard) -> None:
    if not socket.has_ipv6:
        pytest.skip("no IPv6 support in this interpreter")
    try:
        sock = socket.socket(socket.AF_INET6)
    except OSError:
        pytest.skip("this host cannot create an IPv6 socket")
    with sock, pytest.raises(Refused, match="network guard"):
        sock.connect(("2001:db8::1", 9))
    no_outbound_network.refused.clear()


def test_connect_ex_is_refused_too(no_outbound_network: NetworkGuard) -> None:
    with socket.socket() as sock, pytest.raises(Refused, match="network guard"):
        sock.connect_ex(("192.0.2.1", 9))
    no_outbound_network.refused.clear()


def test_a_host_name_is_refused_before_it_is_looked_up(
    no_outbound_network: NetworkGuard,
) -> None:
    with pytest.raises(Refused, match="a lookup of the host name 'api.github.com'"):
        socket.create_connection(("api.github.com", 443), timeout=1)
    with pytest.raises(Refused, match="a lookup of the host name"):
        socket.getaddrinfo("example.invalid", 80)
    assert len(no_outbound_network.refused) == 2
    no_outbound_network.refused.clear()


def test_an_opener_that_is_not_request_urlopen_is_refused(
    no_outbound_network: NetworkGuard,
) -> None:
    # The shape of the incident: code that stops calling `request.urlopen`
    # goes around a test's replacement of it. The refusal is not an OSError,
    # so urllib does not wrap it in the URLError the callers handle.
    req = request.Request("http://api.github.com/", headers={"Authorization": "Bearer dummy"})
    with pytest.raises(Refused, match="network guard"):
        request.build_opener().open(req, timeout=1)
    assert no_outbound_network.refused == ["a lookup of the host name 'api.github.com'"]
    no_outbound_network.refused.clear()


def test_a_loopback_server_is_still_reachable(no_outbound_network: NetworkGuard) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with request.urlopen(f"http://127.0.0.1:{httpd.server_port}/", timeout=5) as resp:
            assert resp.read() == b"ok"
        with socket.create_connection(("127.0.0.1", httpd.server_port), timeout=5):
            pass
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert no_outbound_network.refused == []


def test_localhost_may_be_looked_up(no_outbound_network: NetworkGuard) -> None:
    assert socket.getaddrinfo("localhost", 80, type=socket.SOCK_STREAM)
    assert socket.getaddrinfo(None, 80, type=socket.SOCK_STREAM)
    assert no_outbound_network.refused == []


@pytest.mark.skipif(sys.platform == "win32", reason="unix sockets")
def test_a_unix_socket_is_not_the_network(no_outbound_network: NetworkGuard) -> None:
    ours, peer = socket.socketpair()
    with ours, peer:
        ours.sendall(b"x")
        assert peer.recv(1) == b"x"
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    with client, pytest.raises(FileNotFoundError):  # no such path: the real connect ran
        client.connect("/nonexistent/eval-harness-network-guard.sock")
    assert no_outbound_network.refused == []


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.8.9.10", True),
        ("::1", True),
        ("::ffff:127.0.0.1", True),
        ("localhost", True),
        ("LOCALHOST", True),
        (b"127.0.0.1", True),
        ("api.github.com", False),
        ("localhost.example.com", False),
        ("127.0.0.1.example.com", False),
        ("192.0.2.1", False),
        ("0.0.0.0", False),
        ("::", False),
        ("2001:db8::1", False),
        ("::ffff:192.0.2.1", False),
        ("", False),
        (None, False),
    ],
)
def test_is_loopback_host(host: object, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_a_swallowed_refusal_still_fails_the_test_at_teardown(pytester: pytest.Pytester) -> None:
    # A bare `except` around the call, or a connection made on another thread,
    # hides the exception. The fixture reports the attempt when the test ends.
    pytester.makeconftest(Path(_network_guard.__file__).read_text(encoding="utf-8"))
    pytester.makepyfile(
        """
        import socket

        def test_swallows():
            try:
                socket.create_connection(("api.github.com", 443), timeout=1)
            except BaseException:
                pass

        def test_stays_local():
            assert socket.getaddrinfo("localhost", 80)
        """
    )
    result = pytester.runpytest("-q", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*this test tried to reach the network*api.github.com*"])
