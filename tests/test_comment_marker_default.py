"""`upsert_sticky_comment` with no `marker` upserts a rendered body (#460).

#458 moved the renderer to `sticky_marker(suite)` and left `marker`'s default
at the bare `STICKY_MARKER`, which that body does not contain. On origin/main
2852e06 the module docstring's own call,
``upsert_sticky_comment("o/r", 1, render_delta_markdown(report), token="t")``,
raised ``ValueError: body is missing the sticky marker; refusing to upsert``.

The marker is now the one on the body's first line, when that line is a sticky
marker this module writes. Otherwise it is `STICKY_MARKER`, as before #458.
Matching is still D-009's substring rule (#456 is JT's call).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import HTTPServer

import pytest

from eval_harness.comment import (
    STICKY_MARKER,
    render_delta_markdown,
    sticky_marker,
    upsert_sticky_comment,
)
from tests.test_comment import _FakeGithubHandler
from tests.test_comment_suite_marker import _report


@pytest.fixture
def gh() -> Iterator[tuple[HTTPServer, str]]:
    server = HTTPServer(("127.0.0.1", 0), _FakeGithubHandler)
    server.comments = []  # type: ignore[attr-defined]
    server.events = []  # type: ignore[attr-defined]
    server.next_id = 1  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)


def _upsert(base: str, body: str, **kw: object) -> int:
    return upsert_sticky_comment("o/r", 7, body, token="t", api_base=base, **kw)  # type: ignore[arg-type]


def test_a_rendered_body_upserts_with_no_marker_argument(gh) -> None:
    server, base = gh
    assert _upsert(base, render_delta_markdown(_report("faithfulness", 0.9, 0.3))) == 1
    assert _upsert(base, render_delta_markdown(_report("faithfulness", 0.9, 0.9))) == 1
    assert server.events == [("POST", 1), ("PATCH", 1)]


def test_two_suites_keep_two_comments_with_no_marker_argument(gh) -> None:
    server, base = gh
    _upsert(base, render_delta_markdown(_report("faithfulness", 0.9, 0.3)))
    _upsert(base, render_delta_markdown(_report("factuality", 0.9, 0.9)))
    _upsert(base, render_delta_markdown(_report("faithfulness", 0.3, 0.9)))
    assert server.events == [("POST", 1), ("POST", 2), ("PATCH", 1)]


def test_a_pre_455_comment_is_taken_over_not_duplicated(gh) -> None:
    # The same pairing `comment` passes: the docstring call does what the CLI does.
    server, base = gh
    server.comments.append({"id": 50, "body": f"{STICKY_MARKER}\n\nold"})
    server.next_id = 60
    _upsert(base, render_delta_markdown(_report("faithfulness", 0.9, 0.3)))
    _upsert(base, render_delta_markdown(_report("factuality", 0.9, 0.9)))
    assert server.events == [("PATCH", 50), ("POST", 60)]


def test_an_explicit_marker_is_used_as_given_and_adopts_no_legacy_comment(gh) -> None:
    server, base = gh
    server.comments.append({"id": 50, "body": f"{STICKY_MARKER}\n\nold"})
    server.next_id = 60
    body = render_delta_markdown(_report("faithfulness", 0.9, 0.3))
    _upsert(base, body, marker=sticky_marker("faithfulness"))
    assert server.events == [("POST", 60)]


def test_a_bare_marker_body_still_upserts_on_the_bare_marker(gh) -> None:
    # What every call did before #458, the bare marker anywhere in the body.
    server, base = gh
    server.comments.append({"id": 50, "body": f"{STICKY_MARKER}\n\nold"})
    _upsert(base, f"{STICKY_MARKER}\n\nnew")
    _upsert(base, f"# heading\n\n{STICKY_MARKER}\n")
    assert server.events == [("PATCH", 50), ("PATCH", 50)]


@pytest.mark.parametrize(
    "first_line",
    [
        "# Eval delta",
        # Not what `sticky_marker` writes for any suite, so not a marker.
        "<!-- eval-harness:sticky-comment suite=a--b -->",
        "<!-- eval-harness:sticky-comment suite=%41 -->",
        "<!-- eval-harness:sticky-comment suite=%ZZ -->",
        " " + sticky_marker("a"),
    ],
)
def test_a_first_line_that_is_not_a_written_marker_is_refused(gh, first_line: str) -> None:
    server, base = gh
    with pytest.raises(ValueError, match="missing the sticky marker"):
        _upsert(base, f"{first_line}\n\nbody")
    assert server.events == []


@pytest.mark.parametrize("suite", ["a", "a b", "a--b", "é", "x-->y", ""])
def test_a_suite_marker_on_the_first_line_is_the_marker(gh, suite: str) -> None:
    server, base = gh
    server.comments.append({"id": 9, "body": f"{sticky_marker(suite + 'z')}\n"})
    server.comments.append({"id": 10, "body": f"{sticky_marker(suite)}\n"})
    _upsert(base, f"{sticky_marker(suite)}\n\nnew")
    assert server.events == [("PATCH", 10)]
