"""A legacy sticky comment survives a full last page of comments (#479).

`find_sticky_comment` reads 100 comments per page. When a PR has an exact
multiple of 100 comments, the last full page is followed by an empty one, and
the empty-page exit returned ``None`` instead of the legacy comment id it had
already collected. On main, with the bare pre-#455 marker on comment 4242:

      99 comments: find -> 4242; upsert -> PATCH
     100 comments: find -> None; upsert -> POST
     101 comments: find -> 4242; upsert -> PATCH
     200 comments: find -> None; upsert -> POST

so the first suite to post after the upgrade left a second sticky comment on
the PR. The other two exits (a short page, the 1000-comment cap) already
returned the legacy id.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from eval_harness.comment import (
    STICKY_MARKER,
    find_sticky_comment,
    sticky_marker,
    upsert_sticky_comment,
)
from tests.test_comment import _FakeGithubHandler

_LEGACY_ID = 4242
_SUITE = "faithfulness"


class _PagingGithubHandler(_FakeGithubHandler):
    """The fake API, but the comment listing honours ``per_page`` and ``page``."""

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        per_page = int(query.get("per_page", ["30"])[0])
        page = int(query.get("page", ["1"])[0])
        self.server.pages_requested.append(page)  # type: ignore[attr-defined]
        start = (page - 1) * per_page
        self._send_json(200, self.server.comments[start : start + per_page])  # type: ignore[attr-defined]


@pytest.fixture
def gh() -> Iterator[tuple[HTTPServer, str]]:
    server = HTTPServer(("127.0.0.1", 0), _PagingGithubHandler)
    server.comments = []  # type: ignore[attr-defined]
    server.events = []  # type: ignore[attr-defined]
    server.pages_requested = []  # type: ignore[attr-defined]
    server.next_id = 9999  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)


def _chatter(n: int) -> list[dict[str, object]]:
    return [{"id": i + 1, "body": f"chatter {i}"} for i in range(n)]


def _with_legacy(n: int, at: int) -> list[dict[str, object]]:
    comments = _chatter(n)
    comments[at] = {"id": _LEGACY_ID, "body": f"{STICKY_MARKER}\n\n# Eval delta\n"}
    return comments


def _find(base: str, **overrides: object) -> int | None:
    kwargs: dict[str, object] = {
        "token": "t",
        "api_base": base,
        "marker": sticky_marker(_SUITE),
        "legacy_marker": STICKY_MARKER,
    }
    kwargs.update(overrides)
    return find_sticky_comment("o/r", 7, **kwargs)  # type: ignore[arg-type]


# ------------------------------------------------------------------ the bug


@pytest.mark.parametrize("n_comments", [100, 200, 300])
@pytest.mark.parametrize("position", ["first_page", "last_slot"])
def test_a_legacy_comment_is_found_when_the_last_page_is_full(
    gh, n_comments: int, position: str
) -> None:
    server, base = gh
    at = 5 if position == "first_page" else n_comments - 1
    server.comments = _with_legacy(n_comments, at)
    assert _find(base) == _LEGACY_ID
    # The listing really did end on an empty page.
    assert server.pages_requested == list(range(1, n_comments // 100 + 2))


@pytest.mark.parametrize("n_comments", [100, 200])
def test_the_legacy_comment_is_patched_not_duplicated_when_the_last_page_is_full(
    gh, n_comments: int
) -> None:
    server, base = gh
    server.comments = _with_legacy(n_comments, 5)
    body = f"{sticky_marker(_SUITE)}\n\n# Eval delta · `{_SUITE}`\n"
    comment_id = upsert_sticky_comment(
        "o/r",
        7,
        body,
        token="t",
        api_base=base,
        marker=sticky_marker(_SUITE),
        legacy_marker=STICKY_MARKER,
    )
    assert comment_id == _LEGACY_ID
    assert server.events == [("PATCH", _LEGACY_ID)]
    assert len(server.comments) == n_comments
    assert server.comments[5]["body"] == body


# ------------------------------------------------------------------ controls


@pytest.mark.parametrize("n_comments", [1, 99, 101, 250])
def test_a_legacy_comment_is_found_when_the_last_page_is_short(gh, n_comments: int) -> None:
    server, base = gh
    server.comments = _with_legacy(n_comments, min(5, n_comments - 1))
    assert _find(base) == _LEGACY_ID


@pytest.mark.parametrize("n_comments", [0, 99, 100, 200])
def test_a_pr_with_no_sticky_comment_has_none(gh, n_comments: int) -> None:
    server, base = gh
    server.comments = _chatter(n_comments)
    assert _find(base) is None


@pytest.mark.parametrize("n_comments", [100, 200])
def test_a_legacy_comment_is_not_adopted_without_a_legacy_marker(gh, n_comments: int) -> None:
    server, base = gh
    server.comments = _with_legacy(n_comments, 5)
    assert _find(base, legacy_marker=None) is None


@pytest.mark.parametrize("n_comments", [200, 250])
def test_a_suites_own_comment_on_a_later_page_wins_over_an_earlier_legacy_one(
    gh, n_comments: int
) -> None:
    server, base = gh
    server.comments = _with_legacy(n_comments, 5)
    server.comments[150] = {"id": 7777, "body": f"{sticky_marker(_SUITE)}\n\n# Eval delta\n"}
    assert _find(base) == 7777


def test_the_first_of_two_legacy_comments_is_the_one_adopted(gh) -> None:
    server, base = gh
    server.comments = _with_legacy(200, 5)
    server.comments[150] = {"id": 7777, "body": f"{STICKY_MARKER}\n\n# Eval delta\n"}
    assert _find(base) == _LEGACY_ID


def test_a_legacy_comment_is_found_at_the_thousand_comment_cap(gh) -> None:
    # Ten full pages: the loop ends without ever seeing a short or empty page.
    server, base = gh
    server.comments = _with_legacy(1000, 5)
    assert _find(base) == _LEGACY_ID
    assert server.pages_requested == list(range(1, 11))
