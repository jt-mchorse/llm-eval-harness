"""A redirected write is an error at exit 2, never "upserted ... id=0" (#492).

`urllib` follows a 301, 302 or 303 on a POST by sending a GET with no body to
the new location. For the comment-creating POST that GET lists the comments
under a 200, `_written_id` fell back to 0, and `eval-harness comment` printed
"upserted sticky comment id=0" at exit 0 with nothing posted. On main:

    POST  -> 301/302/303   returns 0, a body-less GET sent on, 0 comments stored
    POST  -> 307/308       RuntimeError, without the Location
    PATCH -> any of five   RuntimeError, without the Location
    GET   -> any of five   followed as a GET (unchanged)

`urllib` still sends that body-less GET for the first row: the write goes
through `request.urlopen` like every other request, and the redirect is
refused once the reply shows it was followed. The other write rows are
`urllib`'s own refusals, which now name the Location.

Driven through a real loopback server that answers the old repository path
with a redirect to `/repositories/42/...`, as GitHub does for a renamed
repository, and records every request it receives.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from eval_harness import comment
from eval_harness.cli import main
from eval_harness.comment import STICKY_MARKER

BODY = f"{STICKY_MARKER}\nreport"
OLD = "/repos/old-owner/old-name/"
NEW = "/repositories/42/"
CODES = [301, 302, 303, 307, 308]
FOLLOWED_AS_GET = (301, 302, 303)  # what urllib does with these on a POST


class _Server:
    """Redirects everything under `OLD` with `code`; serves comments under `NEW`."""

    def __init__(
        self,
        code: int | None,
        location: str | None = "{base}{path}",
        redirected: tuple[str, ...] = ("GET", "POST", "PATCH"),
    ) -> None:
        self.requests: list[tuple[str, str, int]] = []
        self.comments: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                sent = self.rfile.read(length) if length else b""
                path = self.path.split("?")[0]
                outer.requests.append((self.command, path, len(sent)))
                if code is not None and path.startswith(OLD) and self.command in redirected:
                    self.send_response(code)
                    if location is not None:
                        target = location.format(
                            base=outer.base, path=path.replace(OLD, NEW), same=path
                        )
                        self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload: object
                if self.command == "POST":
                    outer.comments.append(json.loads(sent)["body"])
                    payload, status = {"id": len(outer.comments)}, 201
                elif self.command == "PATCH":
                    comment_id = int(path.rsplit("/", 1)[1])
                    outer.comments[comment_id - 1] = json.loads(sent)["body"]
                    payload, status = {"id": comment_id}, 200
                else:
                    payload = [{"id": i + 1, "body": b} for i, b in enumerate(outer.comments)]
                    status = 200
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _handle  # noqa: N815
            do_POST = _handle  # noqa: N815
            do_PATCH = _handle  # noqa: N815

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def after(self, method: str) -> list[tuple[str, str, int]]:
        """The requests received after the first `method` request."""
        first = next(i for i, r in enumerate(self.requests) if r[0] == method)
        return self.requests[first + 1 :]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def serve() -> Iterator[Callable[..., _Server]]:
    servers: list[_Server] = []

    def start(code: int | None, **kwargs: Any) -> _Server:
        servers.append(_Server(code, **kwargs))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def _expected(server: _Server, method: str, code: int, path: str) -> str:
    """The start of the error for *method* to the old *path* answered with *code*."""
    head = f"GitHub API {method} {server.base}{OLD}{path} -> "
    if method == "POST" and code in FOLLOWED_AS_GET:
        return (
            f"{head}redirected to {server.base}{NEW}{path}: the request was re-sent there as a GET"
        )
    return f"{head}{code}: a redirect to {server.base}{NEW}{path}, which was not followed, "


def _upsert(server: _Server) -> int:
    return comment.upsert_sticky_comment(
        "old-owner/old-name", 7, BODY, token="tok", api_base=server.base
    )


@pytest.mark.parametrize("code", CODES)
def test_a_redirected_post_is_an_error_naming_the_status_and_location(
    code: int, serve: Callable[..., _Server]
) -> None:
    server = serve(code)
    with pytest.raises(RuntimeError) as excinfo:
        _upsert(server)
    message = str(excinfo.value)
    assert message.startswith(_expected(server, "POST", code, "issues/7/comments"))
    assert "nothing was written" in message
    assert "--repo" in message
    # The POST reached the old path with its body. All that can follow it is
    # the GET urllib sends on, which has no body and writes nothing.
    post = server.requests[-2] if code in FOLLOWED_AS_GET else server.requests[-1]
    assert post[:2] == ("POST", f"{OLD}issues/7/comments")
    assert post[2] > 0
    followed = [("GET", f"{NEW}issues/7/comments", 0)] if code in FOLLOWED_AS_GET else []
    assert server.after("POST") == followed
    assert server.comments == []


@pytest.mark.parametrize("code", CODES)
def test_a_redirected_patch_is_an_error_naming_the_status_and_location(
    code: int, serve: Callable[..., _Server]
) -> None:
    server = serve(code)
    server.comments.append(f"{STICKY_MARKER}\nearlier report")
    with pytest.raises(RuntimeError) as excinfo:
        _upsert(server)
    message = str(excinfo.value)
    assert message.startswith(_expected(server, "PATCH", code, "issues/comments/1"))
    assert "nothing was written" in message
    assert server.after("PATCH") == []
    assert server.comments == [f"{STICKY_MARKER}\nearlier report"]


@pytest.mark.parametrize("code", CODES)
def test_the_listing_get_still_follows_a_redirect(code: int, serve: Callable[..., _Server]) -> None:
    # Control: green before the fix as well. The read path is not changed.
    server = serve(code)
    server.comments.extend(["someone else's comment", BODY])
    found = comment.find_sticky_comment("old-owner/old-name", 7, token="tok", api_base=server.base)
    assert found == 2
    assert [r[:2] for r in server.requests] == [
        ("GET", f"{OLD}issues/7/comments"),
        ("GET", f"{NEW}issues/7/comments"),
    ]


def test_writes_that_are_not_redirected_still_report_their_id(
    serve: Callable[..., _Server],
) -> None:
    # Control: green before the fix as well. Create, then update in place.
    server = serve(None)
    assert _upsert(server) == 1
    assert _upsert(server) == 1
    assert [r[0] for r in server.requests] == ["GET", "POST", "GET", "PATCH"]
    assert server.comments == [BODY]


def test_a_post_redirected_back_to_its_own_url_is_refused(serve: Callable[..., _Server]) -> None:
    # The reply then comes from the URL the POST was sent to, so the URL alone
    # does not show the redirect. Only the POST is redirected here; the GET
    # urllib sends on is answered with the comment list.
    server = serve(302, location="{base}{same}", redirected=("POST",))
    with pytest.raises(RuntimeError, match="re-sent there as a GET without its body"):
        _upsert(server)
    assert [r[0] for r in server.requests] == ["GET", "POST", "GET"]
    assert server.comments == []


def test_a_redirect_with_no_location_says_so(serve: Callable[..., _Server]) -> None:
    server = serve(301, location=None)
    with pytest.raises(RuntimeError, match=r"-> 301: a redirect with no Location, which was not"):
        comment._do_request("POST", f"{server.base}{OLD}issues/7/comments", "tok", {"body": BODY})


@pytest.mark.parametrize("code", [302, 307])
def test_a_long_location_is_capped_on_one_line(code: int, serve: Callable[..., _Server]) -> None:
    server = serve(code, location="{base}{path}?" + "q" * 500)
    with pytest.raises(RuntimeError) as excinfo:
        comment._do_request("POST", f"{server.base}{OLD}issues/7/comments", "tok", {"body": BODY})
    message = str(excinfo.value)
    assert "\n" not in message
    assert "\r" not in message
    assert "q" * 100 + "...: the request" in message or "q" * 100 + "..., which" in message
    assert "q" * 300 not in message


def test_a_non_redirect_error_on_a_write_keeps_its_body_detail() -> None:
    # Control: green before the fix as well. Only the five redirect codes are reworded.
    class Refusing(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            data = b'{"message": "Not Found"}'
            self.send_response(404)
            self.send_header("Location", "http://127.0.0.1:1/elsewhere")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = HTTPServer(("127.0.0.1", 0), Refusing)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_port}/x"
        with pytest.raises(RuntimeError) as excinfo:
            comment._do_request("POST", url, "tok", {"body": BODY})
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert str(excinfo.value) == f'GitHub API POST {url} -> 404: {{"message":"Not Found"}}'


@pytest.mark.parametrize("code", CODES)
def test_the_cli_exits_two_with_one_error_line_and_no_upserted_line(
    code: int,
    serve: Callable[..., _Server],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = serve(code)
    # The CLI has no flag for the API host; point the keyword default at the server.
    monkeypatch.setitem(comment.upsert_sticky_comment.__kwdefaults__, "api_base", server.base)
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    delta = tmp_path / "delta.json"
    delta.write_text(json.dumps({"threshold": 0.05, "mean_delta": 0.0, "rows": []}), "utf-8")
    rc = main(["comment", "--repo", "old-owner/old-name", "--pr", "7", "--delta-json", str(delta)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "upserted" not in captured.err
    lines = captured.err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("::error::" + _expected(server, "POST", code, "issues/7/comments"))
    assert server.comments == []
