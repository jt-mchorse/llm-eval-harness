"""Render eval deltas as GitHub-flavored markdown + upsert the sticky PR comment.

Two pieces:

- `render_delta_markdown(report)` — produces a GFM table with a hidden HTML
  sticky-comment marker. Same data as `render_delta_ascii(report)` (in
  `runner.py`), different audience: this output lands as a comment on a
  GitHub PR; the ascii version is for terminals.
- `upsert_sticky_comment(repo, pr, body)` — finds the prior eval-harness
  comment on the PR by HTML marker and edits it; otherwise creates a new
  comment. Marker-based identity (D-009) is reliable across bot renames
  and across consumers calling the same action from different repos. The
  marker names the suite (`sticky_marker`), so each suite keeps its own
  comment on a PR (#455).

The HTTP plumbing is `urllib.request` so the module has zero pip-installable
deps; CI passes `GITHUB_TOKEN` (the workflow's automatic token) via env.
"""

from __future__ import annotations

import http.client
import json
import os
import re
from typing import Any
from urllib import error, request
from urllib.parse import quote, unquote, urljoin, urlsplit

from eval_harness.comparison import (
    render_configured,
    render_delta_cell,
    render_score,
    render_score_pair,
    render_signed_classified,
)
from eval_harness.io_utils import loads_json
from eval_harness.markdown import md_code_cell, md_code_span, md_table_cell
from eval_harness.runner import DeltaReport, RowDelta

STICKY_MARKER = "<!-- eval-harness:sticky-comment -->"
"""The bare marker every comment carried before #455, kept to find those comments.

The renderer now writes :func:`sticky_marker` instead. ``comment`` still
adopts a comment that carries this one when its suite has none yet, so a
PR's existing comment is updated rather than orphaned.
"""

# GitHub refuses an issue comment longer than 65,536 characters with a 422
# ("Body is too long"), on POST and on the PATCH that updates the sticky
# comment in place (#312). The budget is measured in UTF-8 *bytes*, which is
# never less than the character count however GitHub counts, with headroom
# for the footer and the omission line.
COMMENT_BODY_BUDGET = 65_000

# Which rows a capped comment keeps first. The flagged rows are the verdict;
# unchanged rows are the ones a reader loses least by not seeing.
_KEEP_ORDER: dict[str, int] = {
    "regressed": 1,
    "new": 2,
    "removed": 3,
    "improved": 4,
    "unchanged": 5,
}


def sticky_marker(suite: str) -> str:
    """Hidden HTML marker the bot uses to find its prior comment for *suite*.

    The first line of the rendered comment body. Renaming the bot or rotating
    tokens doesn't break identity (D-009). One marker for every suite meant a
    PR whose workflow runs ``diff-json`` + ``comment`` once per suite had one
    comment, and the last suite to post overwrote the other's delta (#455).

    ``suite`` is free-form, so it is percent-encoded (UTF-8) with nothing left
    safe but ``A-Z a-z 0-9 _ . - ~``, and a ``-`` that follows a ``-`` is
    encoded too. The value then cannot hold ``--`` or ``>`` (which would end
    the HTML comment and show the rest on the PR), a space (which ends the
    value) or a newline. Two suites never share a marker, and none is
    contained in another, so the find step's substring match stays exact:
    ``<!--`` occurs once, at the start, and every value is followed by the
    same `` -->``.
    """
    value = re.sub(r"(?<=-)-", "%2D", quote(suite, safe=""))
    return f"<!-- eval-harness:sticky-comment suite={value} -->"


_SUITE_MARKER = re.compile(r"<!-- eval-harness:sticky-comment suite=(\S*) -->")


def _body_marker(body: str) -> str | None:
    """The sticky marker on *body*'s first line, or None if it carries none.

    Only a marker this module writes counts: the bare `STICKY_MARKER`, or
    exactly what `sticky_marker` returns for some suite (the value must
    decode and re-encode to itself).
    """
    line = body.split("\n", 1)[0]
    if line == STICKY_MARKER:
        return line
    match = _SUITE_MARKER.fullmatch(line)
    if match is not None and sticky_marker(unquote(match.group(1))) == line:
        return line
    return None


def render_delta_markdown(report: DeltaReport, *, max_bytes: int | None = None) -> str:
    """Markdown for the sticky PR comment. Includes the marker.

    The shape:
      `# Eval delta · <suite>`
      summary line (mean Δ + flagged + improved/regressed counts)
      table (status, example_id, baseline, current, delta, flag)
      either "no rows" callout or the per-row table

    ``max_bytes`` caps the UTF-8 size of the result (``comment`` passes
    :data:`COMMENT_BODY_BUDGET`; the ``diff-json`` markdown output is
    uncapped). Under the cap the output is unchanged. Over it, rows are kept
    flagged first, then regressed / new / removed / improved, then unchanged,
    still rendered in their original order, and a line after the table says
    how many rows of each status were left out (#312). Without it a suite of
    roughly 1,100 rows could never post its comment, and a PR whose earlier,
    smaller run had posted one kept that stale verdict.
    """
    summary = report.summary
    # A present-but-null mean_delta (an undefined mean Δ — e.g. an all-new
    # suite — serialized as JSON null) reached the `:+.3f` format and raised
    # TypeError, so null was coerced to 0.0 — and printed `+0.000`, a mean Δ
    # nobody measured, as did a missing key. A missing one has nothing to be
    # checked against (a present one is, #449), so it renders as the table's
    # missing-value dash (#435); `is not None` (not `or`) keeps a real 0.0.
    raw_mean_delta = summary.get("mean_delta")
    mean_delta_cell = (
        render_signed_classified(float(raw_mean_delta), (0.0,))
        if raw_mean_delta is not None
        else "—"
    )

    # The sibling count fields were left with bare `int(...)`, so a present-but-null
    # count (an undefined count serialized as JSON null, the same shape as the
    # null mean_delta handled above) reached `int(None)` and raised a TypeError —
    # crashing the whole comment render and escaping `_run_comment` as exit 1 (it
    # catches ValueError/KeyError, not TypeError). Coerce null → 0: since #435 the
    # report refuses a missing or null count unless its rows give 0 too.
    def _count(key: str) -> int:
        v = summary.get(key)
        return int(v) if v is not None else 0

    n_flag = _count("n_flagged")
    n_reg = _count("n_regressed")
    n_imp = _count("n_improved")
    n_new = _count("n_new")
    n_rem = _count("n_removed")
    n_same = _count("n_unchanged")

    lines: list[str] = [sticky_marker(report.suite), ""]
    # `suite` is a free-form operator-chosen name; a backtick in it closes this
    # heading's code span early (#180 fixed the same class in the table cells but
    # not this non-table span). `md_code_span` neutralizes the backtick without
    # pipe-escaping (a `\|` would render literal outside a table).
    lines.append(f"# Eval delta · {md_code_span(report.suite)}")
    headline_status = "[X]" if n_flag > 0 else "[!]" if n_reg > 0 else "[+]" if n_imp > 0 else "[=]"
    lines.append(
        f"{headline_status} mean Δ **{mean_delta_cell}** · "
        f"flagged **{n_flag}** · regressed {n_reg} · improved {n_imp} · "
        f"unchanged {n_same} · new {n_new} · removed {n_rem}"
    )
    lines.append("")
    # The run ids load from the delta JSON (hand-editable); a backtick in one
    # breaks these code spans just like the suite heading above. They are
    # printed whole, as in the ASCII header (#355): an 8-character prefix is
    # an id `diff --baseline` refuses.
    # `threshold_drop` is a formatted float — no backtick possible — so it stays raw.
    # It is also the operator's configured `--threshold-drop`, and a fixed `.3f`
    # republished `0.0125` as `0.013` here while the ASCII header said `0.01`
    # (#257). `render_configured` widens from three places only as far as the
    # round trip requires, so the shipped default still publishes `0.100`.
    lines.append(
        f"_current_ {md_code_span(report.current_run_id)} "
        f"vs _baseline_ {md_code_span(report.baseline_run_id)} "
        f"· threshold drop: `{render_configured(report.threshold_drop)}`"
    )
    lines.append("")

    if not report.rows:
        lines.append("_(no rows in either run)_")
        return "\n".join(lines) + "\n"

    lines.append("| status | example_id | baseline | current | Δ | flag |")
    lines.append("| ------ | ---------- | -------: | ------: | -: | :--: |")
    footer = [
        "",
        "<sub>posted by "
        "[eval-harness](https://github.com/jt-mchorse/llm-eval-harness) · "
        "this comment is updated in-place on every push</sub>",
    ]
    rendered = [_row_to_md(row, report.threshold_drop) for row in report.rows]
    full = "\n".join([*lines, *rendered, *footer]) + "\n"
    if max_bytes is None or len(full.encode("utf-8")) <= max_bytes:
        return full
    kept = _rows_within_budget(report.rows, rendered, lines, footer, max_bytes)
    omitted: dict[str, int] = {}
    for i, row in enumerate(report.rows):
        if i not in kept:
            omitted[row.status] = omitted.get(row.status, 0) + 1
    lines.extend(rendered[i] for i in sorted(kept))
    lines.append("")
    lines.append(_omission_line(omitted, len(report.rows)))
    return "\n".join([*lines, *footer]) + "\n"


def _omission_line(omitted: dict[str, int], n_rows: int) -> str:
    parts = ", ".join(
        f"{n} {status}"
        for status, n in sorted(omitted.items(), key=lambda kv: _KEEP_ORDER.get(kv[0], 9))
    )
    total = sum(omitted.values())
    return (
        f"_{total} of {n_rows} rows not shown ({parts}): GitHub caps a comment at "
        "65,536 characters. `eval-harness diff-json --format markdown` prints the "
        "full table._"
    )


def _rows_within_budget(
    rows: list[RowDelta] | tuple[RowDelta, ...],
    rendered: list[str],
    head: list[str],
    footer: list[str],
    max_bytes: int,
) -> set[int]:
    """Indices of the rows to keep, highest priority first, within ``max_bytes``.

    The omission line is reserved at its longest possible size first, so adding
    it after the choice cannot push the body back over the cap.
    """
    worst_line = _omission_line({status: len(rows) for status in _KEEP_ORDER}, len(rows))
    used = len(("\n".join([*head, "", worst_line, *footer]) + "\n").encode("utf-8"))
    order = sorted(
        range(len(rows)),
        key=lambda i: (0 if rows[i].flagged else _KEEP_ORDER.get(rows[i].status, 9), i),
    )
    kept: set[int] = set()
    for i in order:
        cost = len(rendered[i].encode("utf-8")) + 1  # its newline
        if used + cost > max_bytes:
            break
        kept.add(i)
        used += cost
    return kept


def _row_to_md(r: RowDelta, threshold_drop: float) -> str:
    # A lone score on a `new` / `removed` row, printed the way a paired cell
    # prints the same score in this column: its decimal, half to even (#446).
    def fmt(v: float | None) -> str:
        return "—" if v is None else render_score(v)

    # Beside its `:warning:` and its status, so it may not read as the other
    # verdict: two rows both showing `-0.100`, one flagged (#291). Rendered from
    # the decimal difference the flag is decided on, not the published float
    # `delta`, which can round onto `-threshold_drop` itself (#437).
    if r.baseline_score is not None and r.current_score is not None:
        delta_str = render_delta_cell(r.baseline_score, r.current_score, threshold_drop)
    else:
        delta_str = "—"
    flag = ":warning:" if r.flagged else ""
    # Wrap example_id in `code` so multi-word IDs stay legible — but backticks
    # protect neither GFM table delimiter: a literal `|` injects an extra column
    # (#130) and a literal newline splits the row across two physical lines
    # (#142), both before inline-code spans are parsed. AND a backtick in the id
    # closes the wrapping code span early, splitting it and leaking the middle out
    # as prose (#180). `md_code_cell` escapes the pipe, collapses any CR/LF run,
    # neutralizes interior backticks, and wraps the result in a single span.
    # `status` is free-form too (it round-trips through externally-produced delta
    # JSON, e.g. a hand-edited or CI-generated DeltaReport), so it defends the
    # same two GFM delimiters as `example_id`: an unescaped `|` injects an extra
    # column and a literal newline splits the row across two physical lines. It is
    # NOT wrapped in a code span, so `md_table_cell` (no backtick pass) suffices.
    example_id = md_code_cell(r.example_id)
    status = md_table_cell(r.status)
    if r.baseline_score is not None and r.current_score is not None:
        # As a pair, so the two cells cannot read as the other verdict (#350).
        baseline, current = render_score_pair(r.baseline_score, r.current_score, threshold_drop)
    else:
        baseline, current = fmt(r.baseline_score), fmt(r.current_score)
    return f"| {status} | {example_id} | {baseline} | {current} | {delta_str} | {flag} |"


# ---------------------------------------------------------------------------
# GitHub API plumbing — stdlib-only, GITHUB_TOKEN-driven
# ---------------------------------------------------------------------------

# `repo` is `owner/name`; `pr_number` is the PR number (issue API treats
# PRs as issues for comments).

_GITHUB_API = "https://api.github.com"

#: GitHub's ``owner/name`` grammar (#394): an owner is up to 39 ASCII
#: alphanumerics and hyphens, not starting with a hyphen; a name is up to 100
#: of ``[A-Za-z0-9._-]``. ``fullmatch``, so a trailing newline is refused too.
_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}")


def check_repo(repo: str) -> None:
    """Raise ``ValueError`` unless ``repo`` is a GitHub ``owner/name``.

    A space, a non-ASCII character or a newline in ``--repo`` used to reach
    ``http.client``, which raised ``InvalidURL``/``UnicodeEncodeError`` while
    building the request line -- a traceback at exit 1, the code ``eval.yml``
    reads as a regression (#394). The CLI calls this before it reads the
    delta JSON so a malformed ``--repo`` is a usage error at exit 2.
    """
    name = repo.partition("/")[2]
    if not _REPO_RE.fullmatch(repo) or name in (".", ".."):
        raise ValueError(f'--repo must be a GitHub "owner/name"; got {repo!r}')


def _auth_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "eval-harness-sticky-comment/1",
    }


def _error_body_detail(status: int, body: str) -> str:
    """What a non-2xx's body contributes to the one error line (#380, after #378).

    GitHub reports a 401/403/404/422 as a JSON object whose ``message`` says
    what was wrong, so a JSON body keeps its detail -- re-serialised compactly,
    because a pretty-printed body has newlines between its tokens and the
    ``::error::`` annotation would end at the first of them. Anything else is a gateway's or
    proxy's page, which was echoed whole: every line of it went into the job
    log and the annotation read ``-> 502: <html>``. It is described by its size
    instead, which is #378's rule for the judge backend.
    """
    try:
        return json.dumps(loads_json(body), ensure_ascii=False, separators=(",", ":"))
    except ValueError:  # `JSONDecodeError` is one
        pass
    size = f"a non-JSON body of {len(body)} characters" if body else "an empty body"
    return f"HTTP {status} with {size}"


_NOT_WRITTEN = (
    "so nothing was written. A renamed or transferred repository answers this way: check --repo"
)


def _one_line(text: object) -> str:
    """The peer's *text* on one line and capped, as the ``HTTPException`` arm does.

    The ``::error::`` annotation ends at the first newline.
    """
    line = " ".join(str(text).split())
    return line[:200] + "..." if len(line) > 200 else line


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin(url: str) -> tuple[str, str, int] | None:
    """The (scheme, host, port) *url* is sent to, or ``None`` if that cannot be said.

    ``None`` is never equal to another origin, so a URL with a user-info part
    (``http://api.github.com@other.example/``), a port that is not a number,
    or a scheme other than http(s) is always "somewhere else".
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname or "@" in parts.netloc:
        return None
    return scheme, parts.hostname.lower(), port if port is not None else _DEFAULT_PORTS[scheme]


def _same_origin(url: str, other: str) -> bool:
    origin = _origin(url)
    return origin is not None and origin == _origin(other)


class _RedirectPolicy(request.HTTPRedirectHandler):
    """Follow a redirect only for a GET, and only to the origin it was sent to (#494).

    ``urllib`` re-sends every header to wherever a ``Location`` points, the
    ``Authorization`` header included, and follows a 301, 302 or 303 on a POST
    by sending a GET with no body. Here a redirect to another scheme, host or
    port, and any redirect on a write, is the ``HTTPError`` for that status
    and nothing is sent to the new location; ``_do_request`` reports it.
    """

    def redirect_request(
        self, req: request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> request.Request | None:
        if req.get_method() == "GET" and _same_origin(req.full_url, newurl):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        raise error.HTTPError(req.full_url, code, msg, headers, fp)


_STDLIB_URLOPEN = request.urlopen
_opener = request.build_opener(_RedirectPolicy)


def _open(req: request.Request, timeout: float) -> Any:
    """Send *req* with ``_RedirectPolicy`` in place of urllib's redirect handling.

    ``request.urlopen`` has no way to take a redirect handler, so the real one
    is not called. A ``request.urlopen`` that has been replaced still receives
    every request: that name is where the tests stand in for the network, and
    going around it is how an earlier attempt sent requests to api.github.com
    from the test suite (#494).
    """
    if request.urlopen is not _STDLIB_URLOPEN:
        return request.urlopen(req, timeout=timeout)
    return _opener.open(req, timeout=timeout)


def _refuse_followed_redirect(method: str, url: str, req: request.Request, resp: Any) -> None:
    """Raise ``RuntimeError`` if the write *req* was answered through a redirect (#492).

    ``urllib`` follows a 301, 302 or 303 on a POST by sending a GET with no
    body to the new location. For the comment-creating POST that GET lists
    the comments under a 200, so a POST to a renamed repository was reported
    as "upserted ... id=0" with nothing written.

    ``_RedirectPolicy`` now refuses the redirect before anything is re-sent
    (#494), so this does not fire for a request ``_open`` sends itself. It
    stays for a replaced ``request.urlopen`` that follows redirects as urllib
    does. The response's URL is where it finally came from. The redirect
    handler also leaves the locations it followed on the request, which
    covers a redirect back to the same URL.
    """
    final = getattr(resp, "url", None) or url
    if final == url and not getattr(req, "redirect_dict", None):
        return
    raise RuntimeError(
        f"GitHub API {method} {url} -> redirected to {_one_line(final)}: the request was "
        "re-sent there as a GET without its body (urllib does this for a 301, 302 or 303), "
        f"{_NOT_WRITTEN}"
    )


def _redirect_detail(method: str, url: str, e: error.HTTPError) -> str | None:
    """What to say about a redirect that was not followed, or ``None`` to describe the body.

    A write is never followed. The listing GET is followed within its origin,
    so for a GET this speaks only of a ``Location`` on another origin; a
    same-origin redirect that still ended here (a loop, or no ``Location``)
    is described by its body like any other status.
    """
    if e.code not in (301, 302, 303, 307, 308):
        return None
    raw = (e.headers.get("Location") if e.headers else None) or ""
    location = _one_line(raw)
    if method == "GET":
        sent_to = e.filename or url  # the hop that was answered with the redirect
        if not raw or _same_origin(sent_to, urljoin(sent_to, raw)):
            return None
        return (
            f"a redirect to {location}, which was not followed: it is a different scheme, "
            "host or port from the one the request was sent to, and the request carries the token"
        )
    where = f"a redirect to {location}" if location else "a redirect with no Location"
    return f"{where}, which was not followed, {_NOT_WRITTEN}"


def _do_request(
    method: str, url: str, token: str, body: dict[str, Any] | None = None
) -> dict[str, Any] | list[Any]:
    data: bytes | None = json.dumps(body).encode("utf-8") if body is not None else None
    try:
        req = request.Request(url, data=data, method=method, headers=_auth_headers(token))
        if data is not None:
            req.add_header("Content-Type", "application/json; charset=utf-8")
        with _open(req, timeout=30) as resp:
            # A redirected write is refused, not read as its own reply (#492).
            # The listing GET is followed only within its own origin (#494).
            if method != "GET":
                _refuse_followed_redirect(method, url, req, resp)
            raw = resp.read().decode("utf-8")
            return loads_json(raw) if raw else {}
    except error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8")
        except Exception:
            err_body = ""
        # A redirect that was not followed (any on a write, one to another
        # origin on the listing) names its Location, so the operator can
        # correct `--repo` or the API host.
        detail = _redirect_detail(method, url, e) or _error_body_detail(e.code, err_body)
        raise RuntimeError(f"GitHub API {method} {url} -> {e.code}: {detail}") from e
    # The rest of what talking to GitHub can raise, onto the same RuntimeError
    # the CLI translates to exit 2 (#303). Only HTTPError was caught, so a
    # refused connection, a timeout or a proxy's HTML page under a 200 escaped
    # as a traceback at exit 1 -- the code that means "a regression was
    # flagged". After the HTTPError arm: HTTPError is a URLError, which is an
    # OSError, as are TimeoutError and ConnectionResetError.
    except OSError as e:
        reason = e.reason if isinstance(e, error.URLError) else e
        raise RuntimeError(f"GitHub API {method} {url} failed: {reason}") from e
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise RuntimeError(
            f"GitHub API {method} {url} returned a body that is not JSON: {e}"
        ) from e
    # After the body arm (UnicodeDecodeError and JSONDecodeError are
    # ValueErrors too): a URL `http.client` will not put on a request line --
    # `InvalidURL` (an HTTPException, not a ValueError) for a space or control
    # character, `UnicodeEncodeError` for non-ASCII, urllib's "unknown url
    # type" -- raised before anything was sent and escaped as a traceback at
    # exit 1 (#394). Same RuntimeError as #303. Only `InvalidURL` keeps its
    # detail, which is about the URL already on this line. A ValueError's
    # message can quote a request header, and the Authorization header is the
    # token: `Invalid header value b'Bearer <token>\n'` reached the
    # `::error::` line this way (#406). `_check_token` now refuses such a
    # token first; this arm is the second guard, and names only the class.
    except http.client.InvalidURL as e:
        raise RuntimeError(f"GitHub API {method} {url!r} is not a valid request: {e}") from e
    except ValueError as e:
        raise RuntimeError(
            f"GitHub API {method} {url!r} is not a valid request "
            f"({type(e).__name__}; detail withheld, it can quote a request header)"
        ) from e
    # The rest of the `http.client.HTTPException` tree: the request was sent,
    # but the response broke at the HTTP layer. Examples are a body cut short
    # of its Content-Length or a bad chunk (`IncompleteRead`), a status line
    # that is not HTTP (`BadStatusLine`), a 64 KiB header line (`LineTooLong`),
    # or more than 100 headers. None of them is an OSError, so after #394
    # only `InvalidURL` was caught and the rest escaped as a traceback at
    # exit 1 (#402). This arm comes after the `InvalidURL` arm because
    # `InvalidURL` is a member of the same tree. The detail is collapsed onto
    # one line and capped: a `BadStatusLine` carries the peer's raw line,
    # trailing CRLF included, and the `::error::` annotation would stop at
    # the first newline.
    except http.client.HTTPException as e:
        detail = " ".join(str(e).split())
        if len(detail) > 200:
            detail = detail[:200] + "..."
        raise RuntimeError(
            f"GitHub API {method} {url} failed: malformed HTTP response "
            f"({type(e).__name__}: {detail or 'no detail'})"
        ) from e


def find_sticky_comment(
    repo: str,
    pr_number: int,
    *,
    token: str | None = None,
    marker: str = STICKY_MARKER,
    legacy_marker: str | None = None,
    api_base: str = _GITHUB_API,
) -> int | None:
    """Return the id of the prior sticky comment on this PR, or None.

    Paginates through `/issues/<n>/comments` (100 per page) and matches
    bodies against `marker`. First match wins. If none matches, the first
    body that contains `legacy_marker` is returned instead: ``comment``
    passes the bare pre-#455 marker, so the first suite to post after an
    upgrade takes over the PR's old comment rather than orphaning it.
    `marker` defaults to that bare marker, as it did before #455: there is no
    body here to read a suite from, so pass `sticky_marker(suite)` to find a
    comment the renderer writes now. `upsert_sticky_comment` does (#460).
    Pagination caps at 1000 comments so a runaway query doesn't burn rate
    limit; if a real PR has 1000+ comments this query would need
    refinement, but that's not a portfolio-scale concern today.
    """
    token = _resolve_token(token)
    legacy_id: int | None = None
    for page in range(1, 11):
        url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments?per_page=100&page={page}"
        result = _do_request("GET", url, token)
        # A 200 whose page is not the documented shape is refused, not read as
        # "no comments" (#382): `upsert_sticky_comment` then POSTs, and a second
        # sticky comment is exactly what the marker exists to prevent. A
        # non-object item or a non-string body used to escape as an
        # AttributeError/TypeError at exit 1 -- the code `eval.yml` reads as a
        # regression -- rather than #303's RuntimeError at exit 2.
        if not isinstance(result, list):
            raise RuntimeError(
                f"GitHub API GET {url} returned {type(result).__name__}, not a list of comments"
            )
        # An empty page ends the listing; it is what follows a full last page
        # when the PR has an exact multiple of 100 comments. The legacy comment
        # found on an earlier page is still the answer (#479).
        if not result:
            return legacy_id
        for item in result:
            if not isinstance(item, dict):
                raise RuntimeError(
                    f"GitHub API GET {url} returned a comment that is a "
                    f"{type(item).__name__}, not an object"
                )
            body = item.get("body")
            if body is None:
                body = ""
            if not isinstance(body, str):
                raise RuntimeError(
                    f"GitHub API GET {url} returned a comment body that is a "
                    f"{type(body).__name__}, not a string"
                )
            is_match = marker in body
            is_legacy = (
                not is_match
                and legacy_id is None
                and legacy_marker is not None
                and legacy_marker in body
            )
            if is_match or is_legacy:
                comment_id = _comment_id(item.get("id"))
                if comment_id is None:
                    raise RuntimeError(
                        f"GitHub API GET {url} returned the sticky comment with id "
                        f"{item.get('id')!r}, not an integer"
                    )
                if is_match:
                    return comment_id
                legacy_id = comment_id
        if len(result) < 100:
            return legacy_id
    return legacy_id


def _comment_id(value: object) -> int | None:
    """*value* as a comment id, or ``None`` if it is not a positive integer (#382)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def upsert_sticky_comment(
    repo: str,
    pr_number: int,
    body: str,
    *,
    token: str | None = None,
    marker: str | None = None,
    legacy_marker: str | None = None,
    api_base: str = _GITHUB_API,
) -> int:
    """Edit the existing sticky comment in place, or create a new one.

    Returns the comment id. `legacy_marker` is passed to
    `find_sticky_comment`.

    With no `marker`, the marker is the one on the body's first line, so a
    `render_delta_markdown` body upserts as is (#460). When that marker names
    a suite and no `legacy_marker` is given, the bare `STICKY_MARKER` is the
    legacy marker, as in ``comment``, so a comment posted before #455 is taken
    over rather than duplicated. A body whose first line is not a sticky
    marker falls back to `STICKY_MARKER`, the default before #458.
    """
    token = _resolve_token(token)
    if marker is None:
        # #458 moved the renderer to `sticky_marker(suite)` and left this
        # default at the bare marker, which that body does not contain, so the
        # module docstring's own call raised the ValueError below (#460).
        marker = _body_marker(body) or STICKY_MARKER
        if legacy_marker is None and marker != STICKY_MARKER:
            legacy_marker = STICKY_MARKER
    # Sanity: refuse to upsert a body that's missing the marker — the next
    # upsert wouldn't find this one and the comment would double.
    if marker not in body:
        raise ValueError("body is missing the sticky marker; refusing to upsert")
    existing_id = find_sticky_comment(
        repo,
        pr_number,
        token=token,
        marker=marker,
        legacy_marker=legacy_marker,
        api_base=api_base,
    )
    if existing_id is not None:
        url = f"{api_base}/repos/{repo}/issues/comments/{existing_id}"
        result = _do_request("PATCH", url, token, body={"body": body})
        return _written_id(result, existing_id)
    url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments"
    result = _do_request("POST", url, token, body={"body": body})
    return _written_id(result, 0)


def _written_id(result: object, fallback: int) -> int:
    """The id a PATCH/POST response reports, or *fallback* if it reports none.

    The comment has been written by the time this runs and the id is only
    printed, so an unreadable id (``null``, a string) falls back the way a
    missing one always did, instead of raising ``int(None)``'s TypeError at
    exit 1 after a successful write (#382).
    """
    reported = _comment_id(result.get("id")) if isinstance(result, dict) else None
    return fallback if reported is None else reported


def _resolve_token(token: str | None) -> str:
    if token is not None:
        return _check_token(token, "token=")
    # `GITHUB_TOKEN or GH_TOKEN`, keeping which one was read so a refusal
    # can name it (#406). Literal names: `test_env_example` scans for them.
    for name, env in (
        ("GITHUB_TOKEN", os.environ.get("GITHUB_TOKEN")),
        ("GH_TOKEN", os.environ.get("GH_TOKEN")),
    ):
        if env:
            return _check_token(env, name)
    raise RuntimeError(
        "GitHub token missing: pass `token=` or set GITHUB_TOKEN / GH_TOKEN. "
        "In Actions, `permissions: pull-requests: write` makes this automatic."
    )


def _check_token(token: str, source: str) -> str:
    """Return *token*, or raise ``RuntimeError`` if it cannot be a Bearer value (#406).

    A secret pasted with a trailing newline, or read from a CRLF ``.env``, made
    ``http.client`` refuse the Authorization header with a ``ValueError`` that
    quotes it -- ``Invalid header value b'Bearer <token>\\n'`` -- and #394's
    arm in ``_do_request`` copied that into the ``::error::`` line. A newline
    followed by a space was worse: ``http.client`` reads it as a folded header
    and sent it. GitHub tokens are visible ASCII (RFC 6750's ``b64token`` is a
    subset), so anything else is refused here, before any request. The message
    names where the token came from and what is wrong with it, never the value.
    """
    for i, ch in enumerate(token):
        if "!" <= ch <= "~":
            continue
        hint = ""
        if ch in "\r\n":
            what = "a newline (CR or LF)"
            hint = " Was the secret saved with a trailing newline, or read from a CRLF file?"
        elif ch.isascii():
            what = "whitespace or a control character"
        else:
            what = "a non-ASCII character"
        raise RuntimeError(
            f"GitHub token from {source} contains {what} at position {i} of "
            f"{len(token)}; the token is not shown.{hint}"
        )
    return token
