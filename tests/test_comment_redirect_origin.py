"""The token is not sent to another origin, and a write is never re-sent (#494).

`comment._do_request` used urllib's default redirect handling, which re-sends
every header to wherever a `Location` points. Measured before the fix, with
server A redirecting and server B on another port:

    GET   -> any of five, Location on B   B received a GET with the token
    POST  -> 301/302/303, any Location    the target received a body-less GET with the token
    POST  -> 307/308, PATCH -> any        nothing sent on (urllib's own refusal)

Now a redirect is followed only for a GET to the scheme, host and port the
request was sent to. Every other redirect is a `RuntimeError` naming the
status and the Location, and nothing is sent to the new location.

Two loopback servers record every request with its `Authorization` header.
"Another host" is `localhost` against `127.0.0.1`: a different name for the
same machine, which is a different origin all the same. Nothing here leaves
the machine, and `tests/_network_guard.py` would fail the test if it tried.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from eval_harness import comment
from eval_harness.comment import STICKY_MARKER

TOKEN = "SECRETSECRETSECRET"
BODY = f"{STICKY_MARKER}\nreport"
CODES = [301, 302, 303, 307, 308]
CROSS_ORIGIN = ["other-port", "other-host", "other-scheme", "user-info"]
Sent = tuple[str, str, str | None, int]  # method, path, Authorization, body bytes


class _Server:
    """Answers `/old...` with `redirect` when one is set; otherwise serves JSON."""

    def __init__(self) -> None:
        self.requests: list[Sent] = []
        self.redirect: tuple[int, str] | None = None
        self.redirect_paths: dict[str, tuple[int, str]] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                sent = self.rfile.read(length) if length else b""
                outer.requests.append(
                    (self.command, self.path, self.headers.get("Authorization"), len(sent))
                )
                redirect = outer.redirect_paths.get(self.path)
                if redirect is None and self.path.startswith("/old"):
                    redirect = outer.redirect
                if redirect is not None:
                    self.send_response(redirect[0])
                    self.send_header("Location", redirect[1])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload: object = [{"id": 9, "body": BODY}] if self.command == "GET" else {"id": 9}
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _handle  # noqa: N815
            do_POST = _handle  # noqa: N815
            do_PATCH = _handle  # noqa: N815

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_port
        self.base = f"http://127.0.0.1:{self.port}"
        # A short poll so `shutdown()` returns at once; the default is half a second.
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def servers() -> Iterator[tuple[_Server, _Server]]:
    a, b = _Server(), _Server()
    yield a, b
    a.close()
    b.close()


def _location(target: str, a: _Server, b: _Server) -> str:
    return {
        "same-origin": f"{a.base}/new",
        "relative": "/new",
        "other-port": f"http://127.0.0.1:{b.port}/new",
        "other-host": f"http://localhost:{b.port}/new",
        "other-scheme": f"https://127.0.0.1:{a.port}/new",
        # Reads like A at a glance; the host is what follows the "@".
        "user-info": f"http://127.0.0.1:{a.port}@localhost:{b.port}/new",
    }[target]


def _send(method: str, a: _Server) -> object:
    body = None if method == "GET" else {"body": BODY}
    return comment._do_request(method, f"{a.base}/old", TOKEN, body)


@pytest.mark.parametrize("target", CROSS_ORIGIN)
@pytest.mark.parametrize("code", CODES)
def test_a_get_redirected_to_another_origin_is_refused_and_the_token_stays(
    code: int, target: str, servers: tuple[_Server, _Server]
) -> None:
    a, b = servers
    location = _location(target, a, b)
    a.redirect = (code, location)
    with pytest.raises(RuntimeError) as excinfo:
        _send("GET", a)
    message = str(excinfo.value)
    assert message.startswith(
        f"GitHub API GET {a.base}/old -> {code}: a redirect to {location}, which was not followed"
    )
    assert "different scheme, host or port" in message
    assert TOKEN not in message
    assert "\n" not in message
    # A received the one GET. Nothing was sent anywhere after it.
    assert a.requests == [("GET", "/old", f"Bearer {TOKEN}", 0)]
    assert b.requests == []


@pytest.mark.parametrize("target", ["same-origin", "relative"])
@pytest.mark.parametrize("code", CODES)
def test_a_get_redirected_within_its_origin_is_followed(
    code: int, target: str, servers: tuple[_Server, _Server]
) -> None:
    # Control: green before the fix as well. GitHub redirects a renamed
    # repository's listing within api.github.com, and that still works.
    a, b = servers
    a.redirect = (code, _location(target, a, b))
    assert _send("GET", a) == [{"id": 9, "body": BODY}]
    assert a.requests == [
        ("GET", "/old", f"Bearer {TOKEN}", 0),
        ("GET", "/new", f"Bearer {TOKEN}", 0),
    ]
    assert b.requests == []


@pytest.mark.parametrize("target", ["same-origin", "relative", *CROSS_ORIGIN])
@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("method", ["POST", "PATCH"])
def test_a_redirected_write_is_never_sent_on_in_any_form(
    method: str, code: int, target: str, servers: tuple[_Server, _Server]
) -> None:
    # Before the fix: red for a POST answered 301, 302 or 303 (a body-less GET
    # with the token went to the Location). The other rows are urllib's own
    # refusals and were green; they are here so the table is whole.
    a, b = servers
    a.redirect = (code, _location(target, a, b))
    with pytest.raises(RuntimeError) as excinfo:
        _send(method, a)
    message = str(excinfo.value)
    assert message.startswith(f"GitHub API {method} {a.base}/old -> {code}: a redirect to ")
    assert "which was not followed, so nothing was written" in message
    assert TOKEN not in message
    assert len(a.requests) == 1
    assert a.requests[0][:3] == (method, "/old", f"Bearer {TOKEN}")
    assert a.requests[0][3] > 0
    assert b.requests == []


def test_a_second_hop_to_another_origin_is_refused_at_that_hop(
    servers: tuple[_Server, _Server],
) -> None:
    a, b = servers
    a.redirect_paths["/old"] = (302, "/moved")
    a.redirect_paths["/moved"] = (302, f"{b.base}/new")
    with pytest.raises(RuntimeError) as excinfo:
        _send("GET", a)
    assert f"-> 302: a redirect to {b.base}/new, which was not followed" in str(excinfo.value)
    assert [r[:2] for r in a.requests] == [("GET", "/old"), ("GET", "/moved")]
    assert b.requests == []


def test_a_same_origin_redirect_loop_is_not_described_as_another_origin(
    servers: tuple[_Server, _Server],
) -> None:
    # Control: green before the fix as well. urllib gives up on the loop; the
    # error is the status and body, as for any other status on the listing.
    a, b = servers
    a.redirect_paths["/old"] = (302, "/old")
    with pytest.raises(RuntimeError) as excinfo:
        _send("GET", a)
    assert str(excinfo.value) == f"GitHub API GET {a.base}/old -> 302: HTTP 302 with an empty body"
    assert b.requests == []


def test_find_sticky_comment_does_not_carry_the_token_to_another_host(
    servers: tuple[_Server, _Server],
) -> None:
    # The issue's measurement, through the public function: the listing is
    # redirected to B, which before the fix received the Bearer token.
    a, b = servers
    a.redirect_paths["/repos/o/r/issues/7/comments?per_page=100&page=1"] = (
        302,
        f"http://localhost:{b.port}/repos/o/r/issues/7/comments?per_page=100&page=1",
    )
    with pytest.raises(RuntimeError, match="which was not followed"):
        comment.find_sticky_comment("o/r", 7, token=TOKEN, api_base=a.base)
    assert [r[2] for r in a.requests] == [f"Bearer {TOKEN}"]
    assert b.requests == []


@pytest.mark.parametrize(
    ("url", "other", "same"),
    [
        ("https://api.github.com/a", "https://api.github.com/b?x=1", True),
        ("https://api.github.com/a", "https://API.GitHub.com/b", True),
        ("https://api.github.com/a", "https://api.github.com:443/b", True),
        ("http://127.0.0.1/a", "http://127.0.0.1:80/b", True),
        ("http://[::1]:8080/a", "http://[::1]:8080/b", True),
        ("https://api.github.com/a", "http://api.github.com/b", False),
        ("https://api.github.com/a", "https://api.github.com:8443/b", False),
        ("https://api.github.com/a", "https://api.github.com:80/b", False),
        ("https://api.github.com/a", "https://uploads.github.com/b", False),
        ("https://api.github.com/a", "https://api.github.com.example.org/b", False),
        ("https://api.github.com/a", "https://api.github.com@example.org/b", False),
        ("https://api.github.com/a", "https://api.github.com:443@example.org/b", False),
        ("https://api.github.com/a", "https://api.github.com:notaport/b", False),
        ("https://api.github.com/a", "ftp://api.github.com/b", False),
        ("https://api.github.com/a", "//api.github.com/b", False),
        ("https://api.github.com/a", "/b", False),  # callers join a relative Location first
        ("https://api.github.com/a", "", False),
        ("not a url", "not a url", False),
    ],
)
def test_same_origin(url: str, other: str, same: bool) -> None:
    assert comment._same_origin(url, other) is same


def test_a_replaced_urlopen_still_receives_every_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Control: green before the fix as well, and the reason the fix is shaped
    # as it is. Many tests stand in for the network by replacing
    # `request.urlopen`; a request that went around the replacement would go
    # to the real api.github.com (the network guard would then fail the test).
    sent: list[tuple[str, str]] = []

    class Resp:
        def __init__(self, url: str, payload: bytes) -> None:
            self.url, self._payload = url, payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> Resp:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        sent.append((req.get_method(), req.full_url))
        return Resp(req.full_url, b"[]" if req.get_method() == "GET" else b'{"id": 5}')

    monkeypatch.setattr(comment.request, "urlopen", fake_urlopen)
    assert comment.upsert_sticky_comment("o/r", 7, BODY, token=TOKEN) == 5
    assert [m for m, _ in sent] == ["GET", "POST"]
    assert all(url.startswith("https://api.github.com/repos/o/r/") for _, url in sent)


def test_a_replaced_urlopen_that_followed_a_write_redirect_is_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Control: green before the fix as well. #492's after-the-fact check is
    # kept for a replaced `request.urlopen` that follows redirects as urllib does.
    class Resp:
        url = "https://api.github.com/repositories/42/issues/7/comments"

        def read(self) -> bytes:
            return b"[]"

        def __enter__(self) -> Resp:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def following_urlopen(req: object, timeout: float) -> Resp:
        return Resp()

    monkeypatch.setattr(comment.request, "urlopen", following_urlopen)
    with pytest.raises(RuntimeError, match="re-sent there as a GET without its body"):
        comment._do_request(
            "POST", "https://api.github.com/repos/o/r/issues/7/comments", TOKEN, {"body": BODY}
        )
