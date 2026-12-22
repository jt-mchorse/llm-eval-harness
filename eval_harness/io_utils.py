"""Atomic on-disk write helpers.

The eval harness writes several artifact kinds that downstream steps consume:
- `run` / `diff` / `diff-json` / `list --out` write JSON/markdown that the
  GitHub Action's `comment` step (D-009) reads via the sticky-comment workflow.
- `calibrate --report` writes the calibration HTML report consumed by JT.
- `drift --output` writes the drift HTML report read in browser or uploaded
  as a workflow artifact.
- `Dataset.dump_jsonl` writes JSONL golden files consumed by every other
  subcommand and by the pytest plugin.

`Path.write_text` (and `open(path, "w").write(...)`) are not atomic: SIGINT /
SIGTERM / disk-full / OOM between the implicit `open(..., "w")` truncate and
`close()` flush leaves the destination zero-length or partially written. The
downstream consumer then either crashes with a misleading `json.JSONDecodeError`
or, worst case for D-006's sticky-comment workflow, posts garbage to the PR.

`atomic_write_text` writes to a sibling temp file in the same directory,
`fsync`s, then `os.replace`s. Same-directory placement is load-bearing:
guarantees same filesystem so the POSIX rename cannot fall back to a copy.

This module is the package-level home for the helper. PR #49 originally placed
it private to `cli.py`; promotion here matches the `rag_kit/io_utils.py`
pattern established in `rag-production-kit#44/#45` and is the portfolio
standard going forward.
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import math
import os
import re
import secrets
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

# Cap the target basename's contribution to the temp filename. The temp name is
# `.<base>.<random>.tmp`; the affixes add ~13-20 bytes, so prepending a full
# basename that is itself near NAME_MAX (255 on ext4/APFS) overflows the limit
# and the write fails with `OSError: [Errno 63] File name too long` — even though
# a plain `Path.write_text` of that same target succeeds (sibling of
# rag-production-kit#128 and mcp-server-cookbook#96). The base in the temp name
# is cosmetic (`ls`-ability); uniqueness comes from the random component (and
# `O_EXCL` in `_open_temp`), so truncating it is safe. Budget is in BYTES (NAME_MAX is a byte
# limit) and we trim on a char boundary so multibyte names are never split
# mid-codepoint.
_MAX_TEMP_BASE_BYTES = 200


def _name_bytes(base: str) -> int:
    """Length of *base* in the bytes the filesystem actually sees.

    `os.fsencode`, not `base.encode("utf-8")` (#226). Both halves of the
    comment above are true and the old implementation still counted the wrong
    bytes: NAME_MAX limits the bytes handed to the kernel, which is
    `os.fsencode` — `sys.getfilesystemencoding()` with
    `sys.getfilesystemencodeerrors()`, i.e. `surrogateescape` on POSIX.

    That handler is why the distinction bites rather than being pedantry. A
    path byte that is not valid UTF-8 arrives in Python as a lone surrogate in
    `U+DC80..U+DCFF`, and strict `str.encode("utf-8")` refuses to encode it —
    so `_cap_base_for_temp` used to raise `UnicodeEncodeError` on a
    destination the OS can perfectly well name, *before* reaching the length
    question. `sys.argv` is decoded with the same handler, so
    `--out $'report\\xff.html'` is enough to produce one; so is a name read
    back off a filesystem that holds non-UTF-8 bytes.

    The consequence was not a clean refusal. On a byte-transparent filesystem
    (ext4 — the CI and Action runner) the write would have *succeeded*. On a
    UTF-8-validating one (APFS) it fails either way, but the class changes:
    `OSError: [Errno 92] Illegal byte sequence`, which is what a plain
    `Path.write_text` of that target raises and what every write seam in this
    package catches, became `UnicodeEncodeError`, a `ValueError` subclass that
    `drift.cli` does not catch at all and that `cli._write_output` reports as
    *content* that "is not encodable as UTF-8" — sending the operator to look
    at their dataset over a byte in their filename.

    `os.fsencode` never raises: it uses `surrogateescape` on POSIX and
    `surrogatepass` on Windows, so every `str` a `Path` can hold round-trips.
    For a name that is valid UTF-8 it returns exactly the old number, so the
    budget is unchanged for every name that worked before.
    """
    return len(os.fsencode(base))


# --- representability (#213, #215) ------------------------------------------
#
# Every writer listed in this module's docstring encodes to UTF-8, so a string
# with no UTF-8 encoding is unwritable by all of them. In practice that means a
# *lone* surrogate: `"\ud800"` is legal JSON escape syntax, `json.loads` decodes
# it happily, and it then dies at the write with `UnicodeEncodeError`, long after
# whatever validated the input reported clean. RFC 8259 section 8.2 names
# unpaired surrogates as non-interoperable; they reach production traffic
# samples from broken UTF-16 handling upstream.
#
# A *valid* surrogate pair is not this. `json.loads('"\ud83c\udf89"')` combines
# the two escapes into a single U+1F389 codepoint, which encodes fine — so the
# rule is "does `.encode("utf-8")` succeed", never "does the source contain an
# escape above U+FFFF".
#
# One definition, here rather than in any caller, because the rule now has
# five enforcement sites with different consequences to describe:
#   `dataset._validate_record`       (#213)  -- `dump_jsonl` cannot emit it
#   `drift.compute_drift`            (#215)  -- `render_html` cannot be written
#   `calibration._row_from_dict`     (#217)  -- `render_report` cannot be written,
#                                               and by then the judge tokens are spent
#   `cli._write_output`              (#217)  -- the backstop: whatever slipped past
#                                               the loaders exits 2, not 1-with-a-traceback
#   `Dataset.dump_jsonl`             (#234)  -- the writer itself, for a record
#                                               that reached it without a loader
# Each phrases its own consequence; all share the detection so they cannot
# answer differently for the same string. `find_unencodable` is the per-string
# half; `find_unrepresentable` below is the record walk the loader sites and
# the writer share.
#
# The fifth arrived late for a reason worth leaving here. For four sites this
# list read as a survey of where the rule is enforced, and every member of it
# was an *ingress* -- two loaders, a drift compute seam, a CLI backstop. The
# question none of them asks is whether the rule's own writer can be reached
# without passing one, and `Dataset.dump_jsonl` could: `Example` is exported,
# has no `__post_init__`, and a `Dataset` assembled in Python never sees
# `load_jsonl`. So the canonical writer emitted `{"cost_usd":Infinity}` --
# a file its own loader rejects on the very next read (#234).


def find_unencodable(text: str) -> tuple[str, int] | None:
    """Return ``(offending_text, position)`` for the first run of characters in
    *text* that has no UTF-8 encoding, or ``None`` when the whole string is
    encodable.

    ``position`` is a character index into *text*, not a byte offset -- there is
    no byte offset to report, precisely because the string cannot be encoded.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as e:
        return text[e.start : e.end], e.start
    return None


#: The shapes a record can carry that a canonical JSON writer cannot faithfully
#: emit. Named so a caller can enforce a subset: the axes have different
#: consequences and not every seam has one to name for all of them.
UNENCODABLE = "unencodable"
NON_FINITE = "non_finite"
NON_STRING_KEY = "non_string_key"
UNSERIALIZABLE_TYPE = "unserializable_type"
#: A container reachable from itself. `json.dumps` raises
#: ``ValueError: Circular reference detected`` on one, so unlike the four kinds
#: above it does not *silently* corrupt a round trip, and the failure is already
#: a `ValueError`. It is a finding anyway, because the walk meant to describe a
#: record **could not terminate on it** (#259): iterative with no ancestor
#: tracking, a cycle grew both the stack and the path string without bound until
#: the process was OOM-killed. The docstring's own argument is why that matters --
#: a `RecursionError` is unacceptable because it "would escape a caller's
#: `except ValueError`", and a hang escapes it too, and forever. Reported here so
#: the enforcement sites name the field path, as they do for every other kind.
CIRCULAR_REFERENCE = "circular_reference"
_ALL_KINDS = frozenset(
    {UNENCODABLE, NON_FINITE, NON_STRING_KEY, UNSERIALIZABLE_TYPE, CIRCULAR_REFERENCE}
)

#: The Python types `json.dumps` emits *faithfully* -- one JSON value out, the
#: same Python value back from `json.loads`. A `Counter`, an `OrderedDict`, an
#: `IntEnum`, a `str` subclass and a `list` subclass all round-trip **equal**
#: through this writer (measured, #238), so all five must pass.
#:
#: Four of them pass because the arms *above* the type check are spelled with
#: `isinstance` and consume them first -- a `Counter` is handled by the `dict`
#: arm, a `str` subclass by the `str` arm. Only an `int` subclass reaches the
#: type check, `int` having no arm of its own. So the faithful set is enforced
#: by two mechanisms that have to agree, and `type(v) in` here is red on
#: exactly one of the five (measured: `IntEnum`) while `type(v) ==` in the arms
#: above would be red on the other four. Both halves are pinned in
#: `tests/test_dataset_dump_value_types.py`; neither is obvious from reading
#: this line alone, which is why the count is written down.
#:
#: `tuple` is deliberately absent. It is the one type that serializes without
#: erroring and still is not faithful -- `("a","b")` is written as a JSON array
#: and reloads as a `list`, so the record survives and the *value* does not.
#: That is the silent half of this axis, and the reason the axis is a type
#: check rather than a `try: json.dumps(...) except TypeError` (which is green
#: on exactly the tuple rows).
_FAITHFUL_JSON_TYPES: tuple[type, ...] = (str, int, float, bool, dict, list)


def _safe_path_segment(key: str) -> str:
    """Render a dict key for an error message without ever emitting a raw
    unencodable character.

    The offending key is itself a candidate for the surrogate failure this
    check exists to catch, so interpolating it verbatim would make the *error
    path* crash when the message is written to stderr. `ascii()` escapes it.
    """
    if find_unencodable(key) is not None:
        return ascii(key)
    return key if key.isprintable() else ascii(key)


#: A node's JSON path as a chain of ``(parent, segment)`` links, ``None`` for the
#: empty path (#432). Each child holds its parent and one segment, so a level
#: costs O(1); the string is only built, by `_join_path`, for the finding that
#: is returned.
_PathLink = tuple[Any, str] | None


def _key_path(parent: _PathLink, key: str) -> _PathLink:
    """The link for dict key *key* (already rendered) under *parent*.

    Its joined string is the old ``f"{path}.{key}" if path else key``: the ``.``
    is dropped when the path *so far* is empty, which is at the root and also
    below a ``""`` key at the root. ``None`` is that empty path, so a ``""`` key
    under it stays ``None`` and the rule is decided on the link, not a string.
    List indices and the `` (object key)`` suffix append unconditionally and
    need no helper.
    """
    if parent is None:
        return None if key == "" else (None, key)
    return (parent, f".{key}")


def _join_path(link: _PathLink) -> str:
    segments: list[str] = []
    while link is not None:
        link, segment = link
        segments.append(segment)
    return "".join(reversed(segments))


def find_unrepresentable(
    record: Any, *, kinds: frozenset[str] = _ALL_KINDS
) -> tuple[str, str, str] | None:
    """Return ``(json_path, kind, detail)`` for the first value in *record* that
    a canonical JSON writer cannot faithfully emit, or ``None`` when the whole
    record is representable.

    ``kind`` is :data:`UNENCODABLE`, :data:`NON_FINITE`,
    :data:`NON_STRING_KEY` or :data:`UNSERIALIZABLE_TYPE`; ``detail`` is the
    fragment a caller interpolates into its own message --
    ``"'\\ud800' at position 4"``, ``"nan"``, ``"1 (int)"``, ``"tuple"``.
    **The caller phrases the consequence.** That is the split #215
    established for a single string (`find_unencodable` is shared; each site
    says what breaks) applied one level up to the record walk, so the
    record-level enforcement sites -- ``dataset._validate_record`` (#213),
    ``calibration._row_from_dict`` (#217) and ``Dataset.dump_jsonl`` (#234) --
    cannot answer differently for the same input while still naming different
    harms.

    :data:`NON_STRING_KEY` arrived with the write-side site (#234) and is the
    reason it had to. The two loader sites are fed `json.loads` output, whose
    object keys are always `str`; a `Dataset` built in Python is not, so
    ``dump_jsonl`` is the first caller that can hand this walk a non-string
    key. It is a representability finding on its own terms, not merely a crash
    to avoid: `json.dumps` *coerces* an `int`/`float`/`bool`/`None` key to a
    string (``{1: "one"}`` is written ``{"1": "one"}``, and reloads as the
    string ``"1"``), and raises a raw `TypeError` for any other key type. The
    first is the sharper half -- silent, and it breaks the round-trip identity
    ``dump_jsonl`` exists to guarantee.

    :data:`UNSERIALIZABLE_TYPE` is the *value*-side twin of
    :data:`NON_STRING_KEY`, and arrived for the same reason one axis later
    (#238). This walk type-checked a record's keys and only three *axes* of its
    values, so every other value type fell straight through it. The two harms
    are the pair the non-string-key paragraph above already names, on the other
    side of the colon: a `tuple` is *coerced* -- written as a JSON array,
    reloaded as a `list`, no error, and the round-trip identity ``dump_jsonl``
    exists to guarantee quietly broken -- while a `set`, `bytes`, `date`,
    `Decimal`, `mappingproxy` or plain object raises a bare `TypeError` naming
    no example, no id and no field path. `provenance` is documented free-form
    (``dict[str, Any]``), so it is the one field where an arbitrary Python
    object is the *ordinary* input, and `Example.expected_outputs` and
    `Example.tags` are both declared as tuples, which makes a tuple-valued
    `provenance` entry this package's own house idiom rather than an exotic.

    ``kinds`` selects which axes are enforced. It is not decoration: the
    calibration loader enforces ``UNENCODABLE`` only, because no calibration
    writer emits ``provenance``, so there is no non-finite consequence to name
    there and a rejection with no reason is how a guard drifts away from the
    harm it was written for.

    Walked with an explicit stack rather than recursion on purpose. A record
    that `json.loads` accepted can be nested to the parser's own depth limit,
    and a recursive walk would add frames on top of that and could raise
    `RecursionError` -- which is not a `ValueError`, so it would escape a
    caller's `except ValueError` and abort a collecting validation pass instead
    of becoming one finding.
    """
    # `(path, node, on_path_at_entry)`. **Ancestors, not a global visited set**
    # (#259): two keys pointing at one dict is a legal DAG, and a `visited` set
    # reports the second reference as circular -- built and run, and it flags the
    # DAG control. Only a container reachable *from itself* is a cycle.
    #
    # Tracked with one mutable set plus an exit marker rather than a fresh
    # `frozenset` per node, which is what `rag-production-kit`'s `_json_safe`
    # does. That version is O(depth) per node and so quadratic in depth, and this
    # walk has no depth cap where that one truncates at `_MAX_DEPTH`. A walk whose
    # cost depends quadratically on a caller's nesting is the same class of
    # host-dependent boundary the iterative rewrite existed to remove. Measured
    # on a linear chain, marker vs frozenset: 5000 levels 0.005s vs 0.088s;
    # 20000 levels 0.059s vs 1.573s. Four times the depth costs 12x here and 18x
    # there -- the quadratic showing up, not a constant factor.
    #
    # The path had the same shape and kept it (#432). Every push built the
    # child's whole path string, ``f"{path}[{i}]"``, so a node N levels down
    # held an O(N) string and a linear chain held O(depth^2) bytes across the
    # walk: 218 MB of tracemalloc peak at 12000 levels, 605 MB at 20000, and
    # the 100,000 levels `loads_json` decodes (#333) put a `dump_jsonl` near
    # 2.6 GB of RSS. The ancestor set above was made O(1) per level and this,
    # one line further down the same tuple, was not. A node now carries a
    # `_PathLink` -- its parent's link plus one segment -- and `_join_path`
    # builds the string only for the finding returned, which is the same
    # string the old spelling produced, character for character.
    on_path: set[int] = set()
    # `False` = descend into this node; `True` = leaving it, drop it from the
    # path. LIFO, so the exit marker is pushed *before* the children and popped
    # after all of them.
    stack: list[tuple[_PathLink, Any, bool]] = [(None, record, False)]
    while stack:
        path, node, leaving = stack.pop()
        if leaving:
            on_path.discard(id(node))
            continue
        if isinstance(node, (dict, list, tuple)):
            if id(node) in on_path:
                if CIRCULAR_REFERENCE in kinds:
                    return _join_path(path), CIRCULAR_REFERENCE, type(node).__name__
                # Axis not enforced by this caller, so do not descend. Unlike the
                # other not-enforced arms, skipping loses no coverage: nothing
                # below a back-reference is absent from the path already, and
                # descending is the non-termination this arm exists to stop.
                continue
            on_path.add(id(node))
            stack.append((path, node, True))
        # `bool` first: it is an `int` subclass, and `math.isfinite(True)` is
        # True anyway, but branching on it explicitly keeps the numeric arm
        # about numbers.
        if isinstance(node, bool):
            continue
        if isinstance(node, str):
            if UNENCODABLE in kinds:
                unencodable = find_unencodable(node)
                if unencodable is not None:
                    bad, pos = unencodable
                    return _join_path(path), UNENCODABLE, f"{bad!r} at position {pos}"
        elif isinstance(node, float):
            if NON_FINITE in kinds and not math.isfinite(node):
                return _join_path(path), NON_FINITE, repr(node)
        elif isinstance(node, dict):
            for k, v in node.items():
                if not isinstance(k, str):
                    # Reported where it is found, not pushed as a node: there
                    # is no path segment to push it under until the key has
                    # been rendered, and rendering it is the step that used to
                    # crash. `_safe_path_segment` calls `find_unencodable`,
                    # which calls `k.encode` -- so an `int` key raised
                    # `AttributeError` out of the line below, escaping every
                    # caller's `except ValueError` exactly the way the
                    # `RecursionError` this walk is iterative to avoid would
                    # (#231). `ascii()` and not `repr()` because a key can be a
                    # *container* of strings, and a tuple holding a lone
                    # surrogate would put it back into the message this
                    # function exists to keep clean.
                    if NON_STRING_KEY in kinds:
                        return (
                            _join_path(path),
                            NON_STRING_KEY,
                            f"{ascii(k)} ({type(k).__name__})",
                        )
                    # Axis not enforced here, but the *value* still is: descend
                    # under a rendered key so a caller enforcing only
                    # UNENCODABLE keeps finding surrogates below a non-string
                    # key instead of losing that subtree.
                    seg = _safe_path_segment(ascii(k))
                    stack.append((_key_path(path, seg), v, False))
                    continue
                seg = _safe_path_segment(k)
                child = _key_path(path, seg)
                # A key is a string on the record too, and is subject to the
                # same UTF-8 rule as a value. Push it under its own path so the
                # message points at the key rather than at whatever it maps to.
                stack.append(((child, " (object key)"), k, False))
                stack.append((child, v, False))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                stack.append(((path, f"[{i}]"), v, False))
        elif node is not None and not isinstance(node, _FAITHFUL_JSON_TYPES):
            # The value-side twin of the non-string-key arm above, and it
            # carries the same pair of harms that arm's own comment names for
            # keys: `json.dumps` either *coerces* the value (a `tuple` becomes
            # a JSON array and reloads as a `list`) or raises a bare
            # `TypeError` (`set`, `bytes`, `date`, `Decimal`, `mappingproxy`,
            # any plain object) -- which escapes every caller's
            # `except ValueError` exactly as the `AttributeError` on an int key
            # did (#231) and as a non-`ExpectedOutput` item reaching
            # `to_dict()` did (#235). Keys got both halves closed; values had
            # neither (#238).
            #
            # The membership test is written over the whole faithful set even
            # though the arms above already consumed `bool`/`str`/`float`/
            # `dict`/`list`, so the rule reads in one place and survives a
            # reordering of the chain. `int` and `None` are what actually
            # reach here and pass.
            #
            # `type(node).__name__` and never the value: a `tuple` can hold a
            # lone surrogate, which is the exact string `_safe_path_segment`
            # and the `ascii(k)` above exist to keep out of these messages.
            if UNSERIALIZABLE_TYPE in kinds:
                return _join_path(path), UNSERIALIZABLE_TYPE, type(node).__name__
            # Axis not enforced by this caller, but the items still are, on the
            # same reasoning as the non-string-key arm: a caller asking only
            # for UNENCODABLE should keep finding a surrogate inside a tuple
            # rather than losing that subtree. Only `tuple` -- a `set` has no
            # stable index to name in a path, so there is no honest `[i]` to
            # report and descending would make the message order-dependent.
            if isinstance(node, tuple):
                for i, v in enumerate(node):
                    stack.append(((path, f"[{i}]"), v, False))
    return None


def loads_json(text: str) -> Any:
    """`json.loads`, with input nested too deep to decode raised as a `JSONDecodeError`.

    The one JSON reader every loader in this package goes through (#333).
    `json.loads` raises `RecursionError` -- not `JSONDecodeError`, and not a
    `ValueError` at all -- on nesting deeper than the interpreter's stack allows:
    about 100,000 levels of ``[`` on 3.11/3.12, the interpreters CI and
    `eval.yml` run. Every reader caught `JSONDecodeError` only, so that input
    escaped as a traceback at exit 1, which is the code `diff-json` uses for
    "a row regressed" and `validate` for "findings". `eval.yml` and the README's
    downstream snippet only fail on ``rc > 1``, so a corrupt run JSON took the
    regression path instead of the bad-input path (sibling of
    rag-production-kit#299).

    Re-raised as a `JSONDecodeError` so the handlers that already exist at each
    site -- exit 2 in the CLI, a ``parse`` finding in the collecting
    validators -- apply unchanged. Translating in one helper rather than at each
    site is the point: the next reader cannot catch one of the two and miss the
    other. A test pins that no module calls `json.loads` directly.

    An integer literal longer than the int/str conversion limit
    (`sys.get_int_max_str_digits()`, 4300 on 3.11/3.12) is the other input
    `json.loads` refuses with something that is not a `JSONDecodeError`: a
    plain `ValueError`. It escaped the same way, so `validate` and `run` exited
    1 with a traceback (#365). It gets the same translation.

    A key repeated inside one object is refused as a `JSONDecodeError` too
    (#421). Bare `json.loads` keeps the last value, so a calibration row with
    ``"human_score"`` written twice loaded the second label, a dataset row with
    ``"id"`` written twice loaded the second id, and `validate` reported both
    files clean. Which value the author meant is not recoverable, so it is a
    malformed row. Only keys of the SAME object collide: ``{"a": {"a": 1}}``
    still decodes.
    """

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            seen: set[str] = set()
            for key, _ in pairs:
                if key in seen:
                    raise json.JSONDecodeError(f"duplicate key {key!r}", text, 0)
                seen.add(key)
        return obj

    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except RecursionError:
        raise json.JSONDecodeError("nesting too deep to decode", text, 0) from None
    except json.JSONDecodeError:
        raise
    except ValueError:
        raise json.JSONDecodeError(
            f"integer literal longer than the {sys.get_int_max_str_digits()}-digit "
            "limit for int conversion",
            text,
            0,
        ) from None


def _cap_base_for_temp(base: str) -> str:
    if _name_bytes(base) <= _MAX_TEMP_BASE_BYTES:
        return base
    out = base
    while out and _name_bytes(out) > _MAX_TEMP_BASE_BYTES:
        out = out[:-1]
    return out


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    """Write *text* to *path* atomically.

    On success the destination contains exactly *text*. On any failure path
    (signal, disk-full, OOM during flush), the destination is either unchanged
    (overwrite case) or absent (new-file case) — never partial.

    Parent directories are created with `mkdir(parents=True, exist_ok=True)`
    so callers don't have to gate on `.parent.mkdir(...)` themselves; this is
    the shape every existing caller used before promotion.

    A symlinked destination is written THROUGH, as `Path.write_text` does
    (#327): see `_resolve_symlinked_target`.

    A read-only existing destination is refused with `PermissionError`, as
    `Path.write_text` refuses it, instead of being renamed over (#457): see
    `_refuse_unwritable_target`.

    By kind of existing target: a regular file is replaced by the rename; a
    read-only one is refused (#457); a directory is refused; a unix socket is
    refused (#469), see `_refuse_socket_target`; anything else (`/dev/null`, a
    FIFO) is written straight through with no temp file and no rename (#461),
    see `_is_passthrough_target`.

    A descriptor alias (`/dev/stdout`, `/dev/fd/3`, ...) is decided on the path
    as given, before any of the above, and written to the descriptor it names
    (#469): see `_descriptor_alias`.
    """
    fd = _descriptor_alias(path)
    if fd is not None:
        _write_to_descriptor(fd, path, text, encoding)
        return
    target = _resolve_symlinked_target(Path(path))
    _refuse_socket_target(target)
    if _is_passthrough_target(target):
        _write_through(target, text, encoding)
        return
    _refuse_unwritable_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_path = _open_temp(target)
        # `os.fdopen` closes `fd` itself if building the text wrapper fails
        # (e.g. an unknown encoding), so no separate close is needed here.
        with os.fdopen(fd, "w", encoding=encoding) as tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        _copy_existing_mode(target, tmp_path)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()


# File mode (#274, portfolio-ops#81). This helper used to create its temp file
# with `tempfile.NamedTemporaryFile`, which always creates 0600 -- it is built
# for private scratch files -- and `os.replace` carries the temp's mode onto the
# target. So every new artifact was owner-only regardless of the umask, and
# overwriting an existing 0644 file demoted it to 0600, where the
# `Path.write_text` this helper replaced did neither. The temp is now created
# with `0o666` so the KERNEL applies the umask (reading the umask in Python
# needs `os.umask(0)`, which briefly changes it for every thread), and an
# existing target's mode is copied onto the temp before the rename.
def check_writable(path: str | Path) -> None:
    """Raise the `OSError` `atomic_write_text(path, ...)` would, without writing (#287).

    A preflight for a write that comes after paid work: `calibrate --report` and
    `run --out` were checked only when the result was ready, so an unwritable
    path cost a judge call per row first. This does what the writer does -- the
    same parent `mkdir` and the same temp file created beside the target -- and
    removes the temp file again, so a path passes exactly when the real write
    would get that far. A target that is an existing directory is refused too:
    the writer's final `os.replace` onto it would fail.

    A symlinked target is resolved exactly as the writer resolves it (#327),
    so the temp file is tried beside the file that will actually be written:
    a link in a writable directory pointing into a read-only one would
    otherwise pass here and fail after the paid loop. The target is then
    stat'ed as `_copy_existing_mode` stats it, so a link loop (left
    unresolved by non-strict `realpath`) raises its ELOOP here too.

    A device or a FIFO (#461) is written straight through by the writer, with
    no temp file, so the answer for it is the target's own write permission
    and not the parent directory's: `/dev/null` passes although `/dev` is not
    writable. Nothing is opened, so a FIFO with no reader does not block here.

    A descriptor alias (#469) is answered by the descriptor's own access mode,
    the one question the writer asks before it writes to it, and a unix socket
    is refused by the same call the writer makes. Neither answer was right
    before: `/dev/stdout` redirected to a file was refused for a temp file in
    `/dev/fd`, and a socket passed here and failed in the writer.
    """
    fd = _descriptor_alias(path)
    if fd is not None:
        _refuse_unwritable_descriptor(fd, path)
        return
    target = _resolve_symlinked_target(Path(path))
    _refuse_socket_target(target)
    if _is_passthrough_target(target):
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
        return
    if target.is_dir():
        raise IsADirectoryError(21, "Is a directory", str(target))
    with contextlib.suppress(FileNotFoundError):
        os.stat(target)
    _refuse_unwritable_target(target)  # a read-only existing file (#457)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = _open_temp(target)
    os.close(fd)
    tmp_path.unlink()


_TEMP_ATTEMPTS = 100


def _open_temp(target: Path) -> tuple[int, Path]:
    """Create `.<base>.<random>.tmp` beside *target*; return `(fd, path)`.

    `O_EXCL` makes the create fail rather than reuse a name that already
    exists, which is the guarantee `NamedTemporaryFile` gave; the random part
    is 8 characters, the same length it used, so the NAME_MAX budget above is
    unchanged.
    """
    prefix = f".{_cap_base_for_temp(target.name)}."
    for _ in range(_TEMP_ATTEMPTS):
        candidate = target.parent / f"{prefix}{secrets.token_hex(4)}.tmp"
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        return fd, candidate
    raise FileExistsError(f"could not create a unique temp file beside {target}")


def _resolve_symlinked_target(target: Path) -> Path:
    """The file a write to *target* lands in: through a symlink, as `write_text` does (#327).

    `os.replace` renames onto the LINK, not the file it points at. So a
    symlinked `--out` became a regular file and the linked file kept its old
    contents, while the `Path.write_text` this helper replaced writes through
    the link. `_copy_existing_mode` already followed the link (`os.stat`), so
    the linked file's mode was copied onto a file that then replaced the link
    instead (sibling of python-async-llm-pipelines#157).

    Resolving here also places the temp file beside the RESOLVED file, which
    keeps the rename on one filesystem when the link points at a different
    one, and hands `_open_temp` the resolved basename to cap. A dangling link
    resolves to the path it names, and the write creates that file, as
    `write_text` would. With a link loop, non-strict `realpath` returns the
    path unresolved, and the `os.stat` in `_copy_existing_mode` raises
    `OSError` (ELOOP), which `_write_output` translates to exit 2. A plain
    path comes back unchanged.
    """
    if not target.is_symlink():
        return target
    return Path(os.path.realpath(target))


# `/dev/stdin`, `/dev/stdout`, `/dev/stderr`, `/dev/fd/N`, `/proc/self/fd/N`,
# `/proc/thread-self/fd/N` and `/proc/<pid>/fd/N`. Nine digits at most for N, so
# the number always fits the C int `os.dup` takes. The pid part has no such
# cap: it is compared as text and never converted, see `_is_own_pid`.
_STD_STREAM_ALIASES = {"/dev/stdin": 0, "/dev/stdout": 1, "/dev/stderr": 2}
_FD_ALIAS = re.compile(r"/(?:dev|proc/(?P<owner>self|thread-self|[0-9]+))/fd/(?P<fd>[0-9]{1,9})")
_MAX_ALIAS_HOPS = 40


def _descriptor_alias(path: str | Path) -> int | None:
    """The descriptor number *path* names, or `None` if it is not a descriptor alias (#469).

    `--out /dev/stdout` is how an operator asks for the output on stdout, and
    what that path IS depends on the platform and on the shell redirection in
    force. On macOS it is a character device whose `os.stat` reports whatever
    descriptor 1 is open on: piped it looked like a FIFO and was written
    through (#461), but with `> o.txt` it looked like a regular file, so the
    temp file was attempted in `/dev/fd/` and the write failed with `ENOENT`
    (measured on 6e2bc5a). On Linux it is a symlink into `/proc/self/fd`, which
    `realpath` resolves to the redirected file itself; renaming a new file over
    that leaves the shell's descriptor on the old inode, so a `>> log` would
    lose what the command wrote.

    So the decision is made on the path AS GIVEN, before `realpath` or `stat`
    can turn it into something else, and it is the same on both platforms. A
    symlink is followed one hop at a time for the same reason: a link to
    `/dev/stdout` is an alias as well, and resolving it in one step would skip
    past the name that says so. A hop containing `..` is not matched, since
    `/dev/fd/../x` does not mean the same file on both platforms.

    `/proc/<pid>/fd/N` counts only for this process's own pid, the form
    `realpath` produces on Linux; another process's descriptor cannot be
    duplicated from here and keeps the ordinary path rules. The pid is
    compared as text, so one with more digits than `int()` converts is another
    process's like any other (#477): see `_is_own_pid`.
    """
    current = os.path.abspath(os.fspath(path)) if ".." not in Path(path).parts else None
    for _ in range(_MAX_ALIAS_HOPS):
        if current is None:
            return None
        if current in _STD_STREAM_ALIASES:
            return _STD_STREAM_ALIASES[current]
        match = _FD_ALIAS.fullmatch(current)
        if match is not None:
            owner = match.group("owner")
            if owner is None or not owner.isdigit() or _is_own_pid(owner):
                # At most nine digits (`_FD_ALIAS`), so this `int()` is bounded.
                return int(match.group("fd"))
            return None
        try:
            link = os.readlink(current)
        except OSError:
            return None
        if ".." in Path(link).parts:
            return None
        current = os.path.normpath(os.path.join(os.path.dirname(current), link))
    return None


def names_stdout(path: str | Path) -> bool:
    """Whether *path* is an alias of this process's standard output (#483).

    A command that writes its artifact to `--output PATH` and then prints a
    status line on stdout puts both on one stream when PATH is `/dev/stdout`:
    the line lands after the artifact, in the file or pipe the operator asked
    for the artifact alone. Callers ask this before printing and send the
    line to stderr when it is true.

    True for every spelling `_descriptor_alias` reads as descriptor 1
    (`/dev/stdout`, `/dev/fd/1`, `/proc/self/fd/1`, a symlink to one of them).
    The answer comes from the path, not from what the descriptor is open on:
    in a terminal descriptors 1 and 2 are the same device, so comparing open
    files would call `/dev/stderr` stdout and move the status line onto the
    stream the artifact was just written to. For the same reason `/dev/fd/3`
    is not stdout here even under `3>&1`.
    """
    return _descriptor_alias(path) == 1


def _is_own_pid(digits: str) -> bool:
    """Whether the decimal string *digits* is this process's pid (#477).

    Compared as text and never handed to `int()`. The pattern puts no limit on
    the pid part of `/proc/<pid>/fd/N`, and `int()` refuses a string of more
    than `sys.get_int_max_str_digits()` digits (4300 on 3.11/3.12) with a
    `ValueError`. That is not an `OSError`, so no write seam caught it:
    `--output /proc/<4301 digits>/fd/1` ended in a traceback at exit 1 where
    the same path one digit shorter was the `::error::` line at exit 2.

    Leading zeros are dropped first, which is what `int()` did with them for
    every length it could convert: `/proc/0<pid>/fd/N` was this process's
    descriptor before and still is. A pid is at least 1, so a run of nothing
    but zeros strips to the empty string and matches no process.
    """
    return digits.lstrip("0") == str(os.getpid())


def _refuse_unwritable_descriptor(fd: int, path: str | Path) -> None:
    """Raise `OSError` (`EBADF`) if *fd* is not open, or not open for writing (#469).

    The one check the writer and `check_writable` share for a descriptor
    alias, so the pre-flight passes exactly the descriptors the writer goes on
    to write to. The access mode is read from the descriptor's own flags;
    nothing is opened, so a pipe with no reader does not block. The error is
    the one `os.write` raises on a read-only descriptor, and it names the path
    the caller gave.
    """
    import fcntl  # POSIX only, like every path `_descriptor_alias` recognises

    try:
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    except OSError as e:
        raise OSError(e.errno, os.strerror(e.errno or errno.EBADF), str(path)) from None
    if flags & os.O_ACCMODE == os.O_RDONLY:
        raise OSError(errno.EBADF, os.strerror(errno.EBADF), str(path))


def _write_to_descriptor(fd: int, path: str | Path, text: str, encoding: str) -> None:
    """Write *text* to the open descriptor *fd* that *path* is an alias of (#469).

    Written to a duplicate of the descriptor, never by opening the path.
    Opening `/dev/stdout` for writing means two different things: on macOS it
    duplicates the descriptor, on Linux it opens the file behind it a second
    time, truncated and at offset 0, which wipes a log the shell opened with
    `>>`. A duplicate shares the original's offset and its append flag on both,
    so the text lands where the shell pointed the descriptor: after what a
    `>>` log already holds, at the start of a file `>` just truncated, into a
    pipe or a terminal. Closing the duplicate leaves the original open.

    Python's own buffered `sys.stdout` and `sys.stderr` are flushed first, so
    anything already printed stays ahead of this text in the stream.
    """
    _refuse_unwritable_descriptor(fd, path)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    with os.fdopen(os.dup(fd), "w", encoding=encoding) as out:
        out.write(text)


def _refuse_socket_target(target: Path) -> None:
    """Raise `OSError` (`EOPNOTSUPP`) if *target* is a unix socket (#469).

    A socket file cannot be opened for writing: `open()` fails with `ENXIO` on
    Linux and `EOPNOTSUPP` on macOS. #461 routed it to the write-through arm
    with devices and FIFOs, where the writer raised that error but
    `check_writable`, which only asks `os.access`, passed it, so `run --out
    <socket>` paid for every judge call and then failed to write. Both now
    call this first and raise one error, the same on both platforms, naming
    the target. Called on the RESOLVED target, so a symlink to a socket is
    refused too. A target that cannot be stat'ed is left to the checks that
    follow, as in `_is_passthrough_target`.
    """
    try:
        st_mode = os.stat(target).st_mode
    except OSError:
        return
    if stat.S_ISSOCK(st_mode):
        raise OSError(
            errno.EOPNOTSUPP,
            "destination is a unix socket, which cannot be opened for writing",
            str(target),
        )


def _is_passthrough_target(target: Path) -> bool:
    """True if *target* exists and is neither a regular file nor a directory (#461).

    A character device (`/dev/null`) or a FIFO; a socket is refused before
    this is asked (#469). Temp-file-plus-rename is wrong for both: `--out
    /dev/null` failed with `EPERM` on a temp file in `/dev` the operator never
    named, and a FIFO was renamed over, so
    it became a regular file and the process reading the pipe waited forever
    (measured on 2852e06). `Path.write_text`, the call this helper replaced,
    opens such a target and writes into it; atomicity has no meaning for a
    device or a pipe. The symlink fix (#327) and the read-only fix (#457) each
    restored `write_text` behaviour for one kind of existing target, and this
    is the kind neither covered.

    Called on the RESOLVED target, so a symlink to `/dev/null` counts. A
    missing target is the create case and a link loop raises its `ELOOP`
    later, as before, so both are `False` here. Regular files and directories
    keep every existing refusal. Same rule in each sibling repo that carries
    this helper.
    """
    try:
        st_mode = os.stat(target).st_mode
    except OSError:
        return False
    return not stat.S_ISREG(st_mode) and not stat.S_ISDIR(st_mode)


def _write_through(target: Path, text: str, encoding: str) -> None:
    """Write *text* into the existing device or FIFO *target* (#461).

    Text mode with the same `encoding` (and default newline handling) the temp
    file is opened with. No temp file, rename, fsync, chmod or parent `mkdir`;
    whatever `OSError` the open or the write raises propagates to the caller's
    write seam.
    """
    with open(target, "w", encoding=encoding) as out:
        out.write(text)


def _refuse_unwritable_target(target: Path) -> None:
    """Raise `PermissionError` if *target* exists and cannot be written (#457).

    `os.replace` swaps the directory ENTRY, so only the directory's write bit
    is checked and the target's own is never consulted: a `chmod 444` `--out`,
    `--report` or `--output` file was silently rewritten, mode still 0444.
    `Path.write_text`, the call this helper replaced, opens the file for
    writing and fails with `EACCES`, and the write seams (`_write_output`,
    `drift.cli`) document a read-only path as a clean exit 2. Raising the same
    error here, before the temp file exists, keeps that contract and leaves
    nothing behind. `check_writable` calls it too, so the pre-flight refuses
    what the writer refuses. Port of prompt-regression-suite#318.

    `os.access` asks the kernel the same question the open would, so root
    (which `Path.write_text` lets through) still writes. The `os.stat` first
    keeps a missing target -- the create case -- out of the check, and lets a
    link loop raise its own `ELOOP` rather than a misleading `EACCES`. Like
    `Path.write_text`, this is a check at open time, not a lock: a `chmod`
    racing the write is not covered.
    """
    try:
        os.stat(target)
    except FileNotFoundError:
        return
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))


def _copy_existing_mode(target: Path, tmp_path: Path) -> None:
    """Give *tmp_path* the permission bits *target* has now, if it exists.

    `Path.write_text` truncates in place, so an existing file keeps its mode;
    the rename replaces the inode, so the mode has to be carried over. A
    missing target is the new-file case and keeps the umask-derived mode.
    """
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        return
    os.chmod(tmp_path, mode)


def run_guarding_stdout(body: Callable[[], int]) -> int:
    """Run a command body; a stdout that cannot take the output is exit 2 (#485).

    The one place the CLI handles a consumer that closed stdout early
    (`eval-harness diff-json ... | head -1`). Every subcommand printed its
    output with a bare `print`, so the `BrokenPipeError` ended the process in
    a traceback at exit 1, the code these commands reserve for a finding,
    where the same bytes sent with `--out /dev/stdout` were an `::error::`
    line at exit 2. Handled here, around the whole command, so a subcommand
    cannot be left out.

    Two things can happen and both end the same way:

    - output larger than the stream's buffer raises inside *body*, from the
      `print` itself;
    - smaller output sits in Python's buffer and raises only when it is
      flushed, which Python otherwise does at interpreter exit, printing
      "Exception ignored ... BrokenPipeError" and exiting 120. So stdout is
      flushed here, after *body* and also when argparse leaves through
      `SystemExit` (`--help` prints to stdout).

    The exit code is 2 whatever *body* returned or would have returned: when
    rows are flagged and stdout is closed, the report was not delivered, and
    exit 1 would claim it was.

    Inside *body* only `BrokenPipeError` is caught, so a bug elsewhere keeps
    its traceback (D-020). The final flush writes to stdout and nothing else,
    so any `OSError` from it (a full disk behind a redirect) is the same
    failure.

    Afterwards the stdout descriptor is pointed at the null device, as the
    Python documentation's note on `SIGPIPE` describes: whatever is still
    buffered is flushed there at exit instead of failing a second time.

    The whole of it, the error line included, runs with a stderr that exists
    (#488): see `_standing_in_for_a_missing_stderr`.
    """
    with _standing_in_for_a_missing_stderr():
        try:
            code = body()
        except BrokenPipeError as e:
            return _stdout_failed(e)
        except SystemExit:
            if (failure := _flush_stdout()) is not None:
                return _stdout_failed(failure)
            raise
        if (failure := _flush_stdout()) is not None:
            return _stdout_failed(failure)
        return code


class _DiscardingStream(io.TextIOBase):
    """A text stream that accepts every write and keeps none of it."""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)


@contextlib.contextmanager
def _standing_in_for_a_missing_stderr() -> Iterator[None]:
    """Give the command a stderr to write to when the process has none (#488).

    Python sets `sys.stderr` to `None` when descriptor 2 is closed at startup
    (`2>&-`, some cron wrappers and daemons, `pythonw`), and `print(...,
    file=None)` writes to stdout. Every diagnostic the commands send to
    stderr was written to stdout instead: `drift --output /dev/stdout
    2>&- > drift.html` left the status line after `</html>` at exit 0, and
    argparse put its usage text there for a mistyped subcommand. Handled
    here, around the whole command, so that a `print(..., file=sys.stderr)`
    added later is covered too.

    Two things are put in place for as long as the command runs, and both
    are undone when it returns, so a program that calls `cli.main([...])`
    in process finds `sys.stderr` and descriptor 2 as it left them:

    - `sys.stderr`, when it is `None`, is a stream that discards what it is
      given. With no stderr there is nowhere to deliver a diagnostic, and
      the exit code still says what happened.
    - Descriptor 2, when it is closed, is opened on the null device. The
      operating system hands out the lowest free number, so the next file
      the command opened was given descriptor 2: measured for the temp file
      behind `drift --output`, `diff-json --out` and `calibrate --report`.
      Anything that writes to descriptor 2 by number (C code, a child
      process that inherits it) would then have written into that report.
      SQLite makes the same move itself for a database file. If the null
      device cannot be opened the command runs as before.

    A stderr that exists is left alone, whatever it is. So is a descriptor 2
    that is open, even when `sys.stderr` is `None`.
    """
    occupied = _occupy_closed_descriptor_2()
    replaced = sys.stderr is None
    if replaced:
        sys.stderr = _DiscardingStream()
    try:
        yield
    finally:
        if replaced:
            sys.stderr = None
        if occupied is not None:
            _release_descriptor_2(occupied)


_STDERR_FD = 2


def _occupy_closed_descriptor_2() -> tuple[int, int] | None:
    """Open the null device on descriptor 2 if it is closed.

    Returns the `(st_dev, st_ino)` of what was opened, or `None` if
    descriptor 2 was already open or the null device could not be put there.
    """
    try:
        os.fstat(_STDERR_FD)
    except OSError as e:
        if e.errno != errno.EBADF:
            return None
    else:
        return None
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return None
    try:
        if fd != _STDERR_FD:
            # Descriptors 0 or 1 were closed as well and `os.open` returned
            # one of those; `dup2` clears close-on-exec on the copy by default.
            try:
                os.dup2(fd, _STDERR_FD)
            finally:
                os.close(fd)
        else:
            os.set_inheritable(_STDERR_FD, True)
        st = os.fstat(_STDERR_FD)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _release_descriptor_2(occupied: tuple[int, int]) -> None:
    """Close descriptor 2 again if it is still what `_occupy_closed_descriptor_2` opened.

    The command may have pointed descriptor 2 somewhere else in the meantime;
    that descriptor is not this function's to close.
    """
    try:
        st = os.fstat(_STDERR_FD)
    except OSError:
        return
    if (st.st_dev, st.st_ino) == occupied:
        with contextlib.suppress(OSError):
            os.close(_STDERR_FD)


def _flush_stdout() -> OSError | None:
    """Flush `sys.stdout`; return the `OSError` if the flush failed.

    `sys.stdout` is `None` when the process was started with descriptor 1
    closed (`>&-`); `print` is a no-op then and there is nothing to flush.
    """
    if sys.stdout is None:
        return None
    try:
        sys.stdout.flush()
    except OSError as e:
        return e
    return None


def _stdout_failed(err: OSError) -> int:
    """Discard what stdout still holds, report on stderr, and return 2."""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        # `fileno()` raises on a replaced stream with no descriptor (a test's
        # capture buffer); there is nothing to redirect in that case.
        fd = sys.stdout.fileno()
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)
    print(f"::error::failed to write to stdout: {err}", file=sys.stderr)
    return 2


def copy_json_value(value: Any) -> Any:
    """Copy a JSON value deeply over *containers*, leaving everything else alone.

    The copy a frozen record needs for a free-form JSON field, and the one
    `dict(...)` is not (#254).

    `dataset.Example.provenance` and `calibration.CalibrationRow.provenance`
    are both documented free-form JSON objects held by `frozen=True`
    dataclasses. `frozen` prevents *rebinding* an attribute; it says nothing
    about the object the attribute points at. So a `dict(...)` at the boundary
    stops a caller swapping the whole mapping and lets them edit anything
    nested inside it — measured through `load_jsonl` → `to_dict` →
    `dump_jsonl`, where a nested edit to `to_dict()`'s return reached the
    frozen `Example` and then the file on disk, with no `FrozenInstanceError`
    anywhere, because nothing was ever rebound.

    **Deep over containers rather than `copy.deepcopy`**, on purpose. The
    contract on these fields is JSON, and every non-container JSON value —
    `str`, `int`, `float`, `bool`, `None` — is already immutable, so copying
    them buys nothing. `deepcopy` would additionally recurse into whatever a
    direct constructor happened to store there, which changes the failure mode
    for out-of-contract input (a `deepcopy` of an open file handle raises, at a
    boundary whose job is to copy metadata) without making any in-contract case
    safer.

    **Not `dict(...)` at a new site**, which is the trap this function exists
    to avoid: the defect here *is* a shallow copy, so a fix that re-spells one
    somewhere else would pass any test that only checks "was it copied at all".
    `embedding-model-shootout#133` recorded the general form on
    `portfolio-ops#71` — a shallow copy is only complete when the element type
    is proved immutable, and `dict[str, Any]` proves nothing about its values.

    **`dict` and `list` only, and that is a decision rather than an oversight.**
    The recursion covers exactly the two mutable containers
    `Dataset.dump_jsonl`'s faithfulness table *accepts*. Everything else it
    lists is rejected at the write seam with its own type named —
    ``tuple``/``namedtuple``, ``set``, ``frozenset``, ``bytes``,
    ``bytearray``, ``mappingproxy``, ``Decimal``, ``date``. Copying those would
    be actively wrong on two counts. A `namedtuple` rebuilt through
    ``tuple(...)`` loses its class, so the guard that must name ``_Point``
    reports ``tuple`` instead — measured, one red arm. And `bytearray`/`set`
    are mutable but unreachable as *harm*, because no artifact can carry them:
    `find_unrepresentable` refuses the record on the way in and `dump_jsonl`
    refuses it on the way out, so an aliased one has no writer to corrupt.

    A `dict` or `list` **subclass** is normalised to its base type. `Counter`,
    `OrderedDict` and a `list` subclass are all on the accept table, and all
    three compare equal to their base and serialize to identical JSON, so
    nothing a caller can observe through this package changes. Rebuilding via
    ``type(value)(...)`` instead would preserve the class for those three and
    raise for any subclass with a different ``__init__`` signature — a
    strictly worse trade at a boundary whose contract is JSON.

    **Iterative, with an `id()`-keyed memo, and D-027 shipped it recursive
    (#259).** A cyclic `provenance` never terminated and a deeply nested one
    exhausted the stack -- inside `__post_init__`, before any validation ran, so
    `Example(provenance=<cyclic>)` raised `RecursionError` straight out of its own
    constructor. :func:`find_unrepresentable` in this very module is iterative
    **on purpose** and its docstring gives the reason: a `RecursionError` "is not
    a `ValueError`, so it would escape a caller's `except ValueError` and abort a
    collecting validation pass instead of becoming one finding." D-027 put a
    recursive copy *upstream* of that walk. The reason was already written down;
    the copy just did not inherit it.

    `rag-production-kit`'s D-022 ported this function and its own SSE totality
    suite went 8 red on exactly this, which is how the sibling was found.

    **A cycle is preserved, not refused here**, and that is the half that needed
    deciding rather than copying. `rag` preserves *and emits*, because its wire
    seam is lenient by D-017 ("stream alive, don't raise"). This package refuses
    -- so the question was only *where*, and the answer is not "in the copier":
    a copier that refused would be a second enforcement site with its own
    message, and this module spent #213/#217/#234/#238 collapsing exactly that
    kind of duplication into one walk. The copy is isomorphic to its input and
    :data:`CIRCULAR_REFERENCE` refuses it at the seam, naming the field path.

    That ordering is load-bearing in one direction: **making this function
    iterative on its own is not shippable.** Before #259 the `RecursionError`
    here was *masking* a worse failure one call later -- `find_unrepresentable`
    is iterative and had no ancestor tracking, so a cycle that survived the copy
    grew its stack and its path string without bound. Fixing the copy alone turns
    a `RecursionError` into a hang. An arm states that so a future partial revert
    reads as a regression rather than a simplification.

    The memo does two jobs. It terminates on a cycle, and it **preserves the
    input's sharing structure** -- two keys pointing at one dict still point at
    one dict afterwards, a fresh one. The recursive version expanded that into
    independent copies, which is both less faithful and exponential on a
    DAG-shaped `provenance`.
    """
    if not isinstance(value, (dict, list)):
        return value
    root: Any = {} if isinstance(value, dict) else []
    memo: dict[int, Any] = {id(value): root}
    # Every source container stays referenced while the walk runs, so CPython
    # cannot recycle an `id` out from under `memo`.
    keep: list[Any] = [value]
    stack: list[tuple[Any, Any]] = [(value, root)]
    while stack:
        src, dst = stack.pop()
        items = src.items() if isinstance(src, dict) else enumerate(src)
        for key, child in items:
            if isinstance(child, (dict, list)):
                copied = memo.get(id(child))
                if copied is None:
                    copied = {} if isinstance(child, dict) else []
                    memo[id(child)] = copied
                    keep.append(child)
                    stack.append((child, copied))
            else:
                copied = child
            if isinstance(dst, dict):
                dst[key] = copied
            else:
                dst.append(copied)
    return root
