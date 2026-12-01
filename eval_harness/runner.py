"""Regression runner: score a suite, persist the run, diff against a baseline.

The runner sits on top of the existing dataset/judge/runs layers. It runs the
judge over every example in a dataset, persists the per-row + aggregate result
in SQLite, and can produce a delta against any prior run of the same suite.

Two seams keep the runner testable without API keys:

- `Backend` (existing in `judge.py`) is the judge model. Tests substitute a
  deterministic stub that returns canned SCORE/REASONING strings.
- `AnswerSource` (new here, see D-007) is the *model under test* — separate
  from the judge model so the runner can score one model's answers with
  another model's judge. The default `DatasetEchoSource` emits each
  example's `expected_outputs[0].value` so the full runner can be exercised
  hermetically; a real Anthropic-backed answer source lands when a
  consumer needs it.

Delta semantics:

- Per-example: `delta_score = current - baseline`. Rows in current but not
  baseline are tagged `new`; in baseline but not current are tagged
  `removed`.
- Regression flag: a row is flagged when `delta_score < -threshold_drop`
  (default 0.1). The set of flagged ids drives the CLI's non-zero exit.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Container
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

from eval_harness.calibration import _require_correlation_range
from eval_harness.comparison import (
    render_configured,
    render_delta_cell,
    render_score,
    render_score_pair,
    render_signed_classified,
)
from eval_harness.dataset import Dataset, Example, filter_examples_by_tags, load_jsonl
from eval_harness.io_utils import copy_json_value, find_unencodable, loads_json
from eval_harness.judge import (
    FAITHFULNESS_RUBRIC,
    Judge,
    JudgeParseError,
    JudgeScore,
    unsigned_zero,
)
from eval_harness.runs import (
    StoredRun,
    check_db,
    connect,
    init_db_on,
    latest_run_id_for_suite,
    new_run_id,
    read_run,
    utc_now_iso,
    write_run,
)

DEFAULT_THRESHOLD_DROP = 0.1


class AnswerSource(Protocol):
    """Provide a candidate response for an example. Pluggable for the same
    reason `Backend` is — tests substitute a deterministic source without
    requiring an API key, and consumers can plug their own model under test."""

    def answer(self, example: Example) -> str: ...


class DatasetEchoSource:
    """Echo the example's first `expected_outputs.value` as the response.

    Useful for two things: smoke-testing the runner machinery end-to-end
    (every score is 1.0 modulo judge noise) and as a sanity baseline when
    the harness is used in a CI pipeline before a real answer source is
    wired.
    """

    def answer(self, example: Example) -> str:
        if not example.expected_outputs:
            return ""
        return example.expected_outputs[0].value


@dataclass(frozen=True)
class RowScore:
    example_id: str
    score: float
    reasoning: str


@dataclass(frozen=True)
class RunResult:
    """Output of `run_suite`. The same shape that gets persisted to SQLite."""

    run_id: str
    started_at: str
    suite: str
    dataset_version: str
    judge_model: str | None
    judge_kappa: float | None
    mean_score: float
    n_rows: int
    git_sha: str | None
    rows: tuple[RowScore, ...]

    def __post_init__(self) -> None:
        # The write-side half of every rule `load_run_result_from_json` states
        # (#264, D-032). This class is what `render_run_json` serialises, and
        # without these a record could be written that the same module then
        # refused to read -- `run_suite` did exactly that for a NaN or bool
        # `judge_kappa`. One definition per rule, shared with the reader; see the
        # block of `_check*` helpers above the reader.
        _checked_run_id(self.run_id)
        _checked_mean_score(self.mean_score)
        _checked_judge_kappa(self.judge_kappa)
        # Shape before the per-row loop and the copy: a `str` is iterable, and
        # `tuple("ab")` would hand the loop two characters.
        if not isinstance(self.rows, (list, tuple)):
            raise TypeError(f"rows must be a tuple of RowScore; got {type(self.rows).__name__}")
        seen: set[str] = set()
        for index, row in enumerate(self.rows):
            if not isinstance(row, RowScore):
                raise TypeError(f"rows[{index}] must be a RowScore; got {type(row).__name__}")
            _check_example_id(row.example_id)
            _check_unique_example_id(row.example_id, seen)
            seen.add(row.example_id)
            _checked_row_score(row.score, row.example_id)
        _check_n_rows(self.n_rows, len(self.rows))
        # Validated, so owned (the D-019 pair D-031 pinned in this package): a
        # caller's list would otherwise let every check above become a snapshot.
        # `RowScore` is frozen with scalar fields, so a tuple is the whole depth.
        object.__setattr__(self, "rows", tuple(self.rows))

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "suite": self.suite,
            "dataset_version": self.dataset_version,
            "judge_model": self.judge_model,
            "judge_kappa": self.judge_kappa,
            "mean_score": self.mean_score,
            "n_rows": self.n_rows,
            "git_sha": self.git_sha,
            "rows": [
                {"example_id": r.example_id, "score": r.score, "reasoning": r.reasoning}
                for r in self.rows
            ],
        }


@dataclass(frozen=True)
class RunSpec:
    suite: str
    dataset_path: str | Path
    judge: Judge
    answer_source: AnswerSource
    judge_model: str | None = None
    judge_kappa: float | None = None
    rubric: str = FAITHFULNESS_RUBRIC
    tags: tuple[str, ...] = ()  # set-union filter on Example.tags; () = no filter

    def __post_init__(self) -> None:
        # Checked here, before `run_suite` spends a judge call per row, rather
        # than only when the finished `RunResult` is built (#264, D-032).
        _checked_judge_kappa(self.judge_kappa)


def _require_float(value: Any, field_name: str) -> float:
    """``float(_require_number(value))``, with an int too large for a double as a ValueError (#318).

    ``float(10**400)`` raises ``OverflowError``, which no reader catch block
    translates. A RunResult JSON whose ``score`` was a 401-digit integer literal
    escaped ``diff-json`` as a traceback at exit **1** -- the "a row was flagged
    as a regression" code -- while the same file with ``1e400`` gave the clean
    ``non-finite score`` error at exit 2. #190 closed ``int()`` on infinity; this
    is ``float()`` on a huge int, at every site that converts a payload number.
    """
    try:
        return float(_require_number(value, field_name))
    except OverflowError:
        raise ValueError(f"{field_name} is an integer too large to be a finite number") from None


def _require_number(value: Any, field_name: str) -> int | float | str:
    """Reject a JSON container/null before a bare ``float()``/``int()`` coercion.

    #150/#156 guarded the *container shape* of the run/delta payloads and #116
    translated null ids/counts, but the scalar numeric fields were still fed to
    a bare ``float()``/``int()``. A list/dict/null value (which ``json.loads``
    produces natively) raises a raw ``TypeError`` — which ``cli``'s catch blocks
    (``KeyError``/``ValueError``/``OSError``) don't translate — so it escaped as
    a traceback at exit 1 instead of the documented exit-2 contract (#160).

    Numbers and numeric strings pass through unchanged (a bad numeric string
    like ``"abc"`` still raises the original ``ValueError`` at the coercion,
    already exit-2); only a type ``float()``/``int()`` cannot accept is rejected
    here with a clean ``ValueError``, mirroring the sibling isinstance guards.

    ``bool`` is rejected explicitly: it is a subclass of ``int``, so a bare
    ``isinstance(value, (int, float, str))`` accepts ``True``/``False`` and the
    caller's ``float()``/``int()`` then fabricates a perfect ``1.0`` (from a JSON
    ``true``) or a zero ``0.0`` (from ``false``) — silently flipping the
    regression gate at exit 0, the same corruption class the sibling non-finite
    score guard rejects. ``SweepResult.from_dict`` in embedding-model-shootout
    (#108) rejects bool-before-coercion for the identical reason; this is its
    cross-repo twin at the run/delta loaders' single numeric choke-point.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        got = "bool" if isinstance(value, bool) else type(value).__name__
        raise ValueError(f"{field_name} must be a number; got {got}")
    return value


def _require_int(value: Any, field_name: str) -> int:
    """``int()``-coerce a whole-number field, closing the two gaps ``int()`` leaves.

    ``_require_number`` guarantees the value is a type ``int()`` *accepts*, but
    ``int()`` still has two failure modes past that point, and the callers that
    coerce a count relied on neither being possible (#190).

    **Infinity escapes the exit-2 contract.** ``int(float("inf"))`` raises
    ``OverflowError``, which is *not* a ``ValueError`` subclass, so it walks
    through ``cli``'s ``except ValueError`` translation and out as a raw
    traceback at exit 1 — the documented clean-failure contract the surrounding
    guards exist to honor. And it needs no exotic token: ``json.loads("1e400")``
    is ``inf``, a spec-valid JSON number literal, so a strict producer reaches it
    too. This is the cross-repo sibling of llm-cost-optimizer#166, where ``inf``
    defeated the same ``except ValueError`` at ``_sdk_request_total``.

    **A non-integral float truncates into agreement.** ``n_rows``'s guard exists
    because "a mismatch signals a corrupt or incompatible payload"; a payload
    declaring ``2.7`` next to two rows became ``2`` and matched, erasing the
    corruption signal in the coercion in front of the guard meant to catch it.

    Everything ``int()`` handles correctly is left alone: an ``int``, an integral
    float (``3.0`` — what a JSON round-trip of an int can produce), and a numeric
    string (``"3"``) all pass through as before, and a bad numeric string
    (``"abc"``) still raises the ``ValueError`` ``int()`` itself raises, keeping
    the existing caller messages intact.
    """
    number = _require_number(value, field_name)
    if isinstance(number, float):
        if not math.isfinite(number):
            raise ValueError(
                f"{field_name} must be a finite whole number; got {value!r} — an "
                "infinite value (JSON `1e400`, or a bare `Infinity` token) raises "
                "OverflowError from int(), which is not a ValueError and so escapes "
                "the CLI's exit-2 translation as a raw traceback"
            )
        if not number.is_integer():
            raise ValueError(
                f"{field_name} must be a whole number; got {value!r} — truncating it "
                "would silently erase the corrupt-payload signal the surrounding "
                "count checks exist to catch"
            )
    return int(number)


def _finite_or_none(value: Any, field_name: str, example_id: Any) -> float | None:
    """Pass ``None`` through; reject a present-but-non-finite score.

    A delta row's score fields are legitimately ``None`` (``new`` / ``removed``
    rows). Any present value must be finite — a NaN/Infinity (parseable from a
    bare JSON token) would render as ``inf`` / ``+nan`` in the posted PR comment
    (#89), the comment-path analog of the run-data guard in
    ``load_run_result_from_json`` (#42).
    """
    if value is None:
        return value
    f = _require_float(value, field_name)
    if not math.isfinite(f):
        raise ValueError(
            f"non-finite {field_name} {value} for example_id {example_id!r} in delta JSON; "
            f"{field_name} must be finite — a NaN/Infinity value renders as 'inf'/'+nan' in "
            "the posted PR comment"
        )
    # A delta JSON written before #405 can carry `-0.0`, which every check above
    # admits and both renderers print as `-0.000` (#412).
    return unsigned_zero(f)


# ----------------------------------------------------------------------
# The delta record's rules, one definition each, for both paths (#266)
# ----------------------------------------------------------------------
#
# The #264 sibling one record over. `DeltaReport.from_json` and
# `RowDelta.from_json` gained their rules one issue at a time (#42, #89, #116,
# #150, #190, #228, #230) and the constructors had none, so a hand-built report
# rendered -- or crashed the renderer -- in a shape the `comment` CLI's own
# reader refuses. And the reader was *looser* than the producer twice: it read
# back a negative `threshold_drop`, which `diff_runs` refuses, and any `status`
# string, where `diff_runs` produces five. Each rule is now one function called
# by the reader and by `__post_init__`, with the reader's messages unchanged;
# `test_the_delta_writer_enforces_every_rule_the_reader_states` fails if the
# reader gains a rule the constructor does not share.

#: Every `status` `diff_runs` gives a row: `_status_for`'s three for an id on
#: both sides, plus `new` and `removed`. The summary's `n_*` counts are keyed
#: on exactly these.
DELTA_ROW_STATUSES: tuple[str, ...] = ("improved", "regressed", "unchanged", "new", "removed")


def _checked_threshold_drop(value: Any) -> float:
    """A ``threshold_drop`` in ``[0, 1]`` -- ``diff_runs``' rule, now everyone's.

    ``_status_for`` flips the sign (``delta < -threshold_drop``), so a negative
    value inverts regression detection, and a NaN makes every comparison false
    so nothing is ever flagged (#42). The reader refused the second and read
    back the first (#266). Above 1 nothing can be flagged either (#363).
    """
    threshold_drop = _require_float(value, "threshold_drop")
    if not math.isfinite(threshold_drop):
        raise ValueError(
            f"non-finite threshold_drop {threshold_drop}; threshold_drop must be a "
            "finite number >= 0.0 — a NaN/Infinity value renders as 'nan' in the "
            "posted PR comment and flags nothing"
        )
    if threshold_drop < 0.0:
        raise ValueError(
            f"threshold_drop must be a finite number >= 0.0; got {threshold_drop} — "
            "the regression test is `delta < -threshold_drop`, so a negative value "
            "inverts it"
        )
    # `-0.0` passes the `< 0.0` check above and rendered as `threshold drop:
    # \`-0.000\`` from a delta JSON or `--threshold-drop -0` (#412).
    threshold_drop = unsigned_zero(threshold_drop)
    # The upper half of "flags nothing" (#363). Scores are in [0, 1], so a delta
    # is in [-1, 1] and `delta < -threshold_drop` cannot hold past 1: the guard
    # above refused `inf` for flagging nothing while `--threshold-drop 5` (a
    # percentage typed as a number) passed a run whose every row collapsed to 0
    # at exit 0. `1.0` stays accepted, the inclusive bound #40 gave the drift
    # thresholds.
    if threshold_drop > 1.0:
        raise ValueError(
            f"threshold_drop must be in [0.0, 1.0]; got {threshold_drop} — scores are "
            "in [0, 1], so a row's delta is in [-1, 1] and a larger threshold flags nothing"
        )
    return threshold_drop


def _check_delta_row_example_id(example_id: Any) -> str:
    if not isinstance(example_id, str) or not example_id:
        raise ValueError(
            f"example_id must be a non-empty string; got {example_id!r} — a "
            "null/non-string example_id renders as a literal 'None' row id in the "
            "posted PR comment"
        )
    _check_delta_encodable("example_id", example_id)
    return example_id


def _check_delta_row_status(status: Any, example_id: str) -> str:
    # `status` lands in two renderers -- the GFM cell in `comment._row_to_md`
    # and `render_delta_text`'s `f"{r.status:9}"` -- so a non-string was a raw
    # AttributeError/TypeError at exit 1 (#124). An unknown string rendered
    # fine and was counted by none of the summary's `n_*` fields (#266).
    if not isinstance(status, str):
        raise ValueError(
            f"status must be a string; got {type(status).__name__} for example_id {example_id!r}"
        )
    if status not in DELTA_ROW_STATUSES:
        raise ValueError(
            f"status must be one of {', '.join(DELTA_ROW_STATUSES)}; got {status!r} for "
            f"example_id {example_id!r} — diff_runs produces no other, and the "
            "summary counts are keyed on these"
        )
    return status


def _check_delta_row_flagged(flagged: Any, example_id: str) -> bool:
    # Required *exactly* a bool (#230): every consumer reads it by truthiness,
    # so `"false"` invents a flag and `0` suppresses one, and `isinstance(v,
    # int)` would accept both `1` and `True`. The full reasoning is at the
    # call site in `RowDelta.from_json`.
    if not isinstance(flagged, bool):
        raise ValueError(
            f"flagged must be a boolean when present; got {flagged!r} for example_id "
            f"{example_id!r} — every consumer reads it by truthiness, so a non-bool "
            "silently invents a regression flag (any truthy value, including the "
            'JSON string "false") or suppresses a real one (0, "", [], null), '
            "contradicting the n_flagged count rendered on the same comment"
        )
    return flagged


def _check_delta_summary(summary: dict[str, Any]) -> None:
    mean_delta = summary.get("mean_delta")
    # `mean_delta` may be legitimately absent or an explicit null (an
    # undefined mean Δ, e.g. an all-new suite — the renderers print a dash,
    # #435). Only a present, non-null, non-finite value is corruption.
    if mean_delta is not None and not math.isfinite(_require_float(mean_delta, "mean_delta")):
        raise ValueError(
            f"non-finite mean_delta {mean_delta} in delta JSON summary; mean_delta must be "
            "finite — a NaN/Infinity value renders as '+nan' in the posted PR comment"
        )
    # The count fields are rendered by `comment._count` via a bare `int(v)`
    # (#116), outside `_run_comment`'s exit-2 try. `_require_int` rather than
    # `int(_require_number(...))` is what keeps `1e400` from raising
    # OverflowError past `except ValueError` (#190). The full history is at the
    # call site in `DeltaReport.from_json`.
    for count_key in (
        "n_flagged",
        "n_regressed",
        "n_improved",
        "n_new",
        "n_removed",
        "n_unchanged",
    ):
        count_val = summary.get(count_key)
        if count_val is not None:
            try:
                _require_int(count_val, count_key)
            except ValueError as e:
                raise ValueError(
                    f"delta JSON summary '{count_key}' must be an integer count when "
                    f"present; got {count_val!r} — {e}"
                ) from None


def _check_delta_run_id(label: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"{label} must be a string when present; got {value!r} — a null value "
            f"crashes the PR-comment renderer's code span with a raw AttributeError"
        )
    _check_delta_encodable(label, value)
    return value


def _check_delta_suite(suite: Any) -> str:
    if not isinstance(suite, str):
        raise ValueError(
            f"suite must be a string when present; got {suite!r} — a null/non-string "
            "suite crashes the markdown renderer's code span with a raw AttributeError "
            "and renders as a literal 'None' suite name in the ascii header"
        )
    _check_delta_encodable("suite", suite)
    return suite


def _check_delta_encodable(label: str, value: str) -> None:
    # A lone surrogate has no UTF-8 encoding. A delta JSON is hand-editable and
    # `\ud800` is a legal JSON escape, so `from_json` read one back and
    # `comment` crashed in `sticky_marker`'s `quote()` (suite) or the size
    # cap's `.encode` (any rendered string) -- a traceback at exit 1, the code
    # `eval.yml` reads as a regression (#460). Called from the three string
    # rules the reader and the constructors share (#266), so `diff_runs` refuses
    # it too: a run JSON carries the same escape, and the markdown render sits
    # outside every try block. `status` needs no check: it must be one of
    # `DELTA_ROW_STATUSES`.
    bad = find_unencodable(value)
    if bad is not None:
        raise ValueError(
            f"{label} {value!r} contains {ascii(bad[0])} at index {bad[1]}, which is "
            "not encodable as UTF-8; neither the PR comment nor a terminal can carry it"
        )


def _row_verdict(
    example_id: str,
    baseline_score: float | None,
    current_score: float | None,
    threshold_drop: float,
) -> tuple[float | None, str, bool]:
    """``(delta, status, flagged)`` for one example id: ``diff_runs``' rule.

    ``diff_runs`` builds every row from this, and ``_check_delta_rows`` refuses
    a row that disagrees with it (#435), so a delta record can only carry the
    verdict its own scores and threshold produce. Exact on the decimals (D-034).
    """
    if baseline_score is not None and current_score is not None:
        exact = _decimal(current_score) - _decimal(baseline_score)
        status, flagged = _status_for(exact, _decimal(threshold_drop))
        delta = _published(exact, f"the score difference for example_id {example_id!r}")
        return delta, status, flagged
    if current_score is not None:
        return None, "new", False
    if baseline_score is not None:
        return None, "removed", False
    raise ValueError(
        f"delta row for example_id {example_id!r} has neither a baseline_score nor a "
        "current_score — diff_runs gives a row only to an id in one of the two runs"
    )


def _check_delta_rows(rows: tuple[RowDelta, ...], threshold_drop: float) -> None:
    # The reader checked each row's fields and never the row against its own
    # scores, so `status: "unchanged"` beside `delta: +0.4, flagged: true` read
    # back, and so did a repeated example_id, which the run reader refuses
    # (#79). A flag the scores do not produce is a verdict nobody computed (#435).
    seen: set[str] = set()
    for row in rows:
        if row.example_id in seen:
            raise ValueError(
                f"duplicate example_id {row.example_id!r} in delta rows — diff_runs gives "
                "each id one row, and the summary counts would count it twice"
            )
        seen.add(row.example_id)
        expected = _row_verdict(
            row.example_id, row.baseline_score, row.current_score, threshold_drop
        )
        if (row.delta, row.status, row.flagged) != expected:
            delta, status, flagged = expected
            raise ValueError(
                f"delta row for example_id {row.example_id!r} says delta={row.delta!r}, "
                f"status={row.status!r}, flagged={row.flagged!r}, but its scores "
                f"(baseline {row.baseline_score!r}, current {row.current_score!r}) at "
                f"threshold_drop {threshold_drop!r} give delta={delta!r}, status={status!r}, "
                f"flagged={flagged!r} — diff_runs produces no such row"
            )


def _check_delta_summary_counts(summary: dict[str, Any], rows: tuple[RowDelta, ...]) -> None:
    # Both renderers take the headline counts and the `[X]/[!]/[+]/[=]` verdict
    # from `summary` alone, a missing or null count read as 0, so a delta JSON
    # without its summary posted `[=] ... flagged **0**` above a `:warning:` row
    # (#435). Each count is compared the way the renderers read it: a missing
    # key is refused exactly when the rows say the count is not 0.
    from_rows = {
        "n_flagged": sum(1 for r in rows if r.flagged),
        **{
            f"n_{status}": sum(1 for r in rows if r.status == status)
            for status in DELTA_ROW_STATUSES
        },
    }
    for count_key, count in from_rows.items():
        value = summary.get(count_key)
        stated = _require_int(value, count_key) if value is not None else 0
        if stated != count:
            raise ValueError(
                f"delta JSON summary '{count_key}' is {value!r} but the rows give {count} — "
                "the comment headline and its verdict are rendered from the summary, so "
                "it would contradict the table under it"
            )


def _check_delta_summary_mean(summary: dict[str, Any], rows: tuple[RowDelta, ...]) -> None:
    """Refuse a `mean_delta` that `diff_runs` could not have published (#449).

    #435 checked the counts and left the mean, on the premise that a mean
    cannot be checked against the rows. The record holds what `diff_runs`
    computed it from, though: each run's `mean_score_*`, and every score (a
    paired row carries both, `removed` the baseline's, `new` the current's).
    `diff_runs` publishes `_decimal_mean(current) - _decimal_mean(baseline)`,
    and each side is one of two values: the exact mean of that run's row
    scores, or the decimal its `mean_score` was written as. Which one depends
    on whether the rows reproduce `mean_score` in *scoring* order, and 3.11's
    `sum` is order-dependent while these rows are sorted by id, so the check
    accepts any pairing rather than re-deciding it. It also accepts the plain
    float difference of the two means, which a record written before #336
    carries. A hand-edited `+0.5` over means of 0.77 and 0.84 matches none.
    Absent or null stays accepted (the renderers print a dash), and a side with
    neither a mean nor a score cannot be checked.
    """
    stated = summary.get("mean_delta")
    if stated is None:
        return
    sides = []
    for mean_key, score_of in (
        ("mean_score_current", lambda r: r.current_score),
        ("mean_score_baseline", lambda r: r.baseline_score),
    ):
        scores = [score for score in map(score_of, rows) if score is not None]
        candidates: set[Fraction] = set()
        if scores:
            candidates.add(sum((_decimal(score) for score in scores), Fraction(0)) / len(scores))
        mean = summary.get(mean_key)
        if mean is not None:
            mean = _require_float(mean, mean_key)
            if math.isfinite(mean):
                candidates.add(_decimal(mean))
        if not candidates:
            return
        sides.append(candidates)
    current, baseline = sides
    possible = set()
    for a in current:
        for b in baseline:
            try:
                possible.add(_published(a - b, "mean_delta"))
            except ValueError:
                continue
    # A record written before #336 published the plain float difference of the
    # two means (`0.15000000000000002 - 0.15` is `2.8e-17`); it still reads.
    cur_mean = summary.get("mean_score_current")
    base_mean = summary.get("mean_score_baseline")
    if (
        isinstance(cur_mean, (int, float))
        and isinstance(base_mean, (int, float))
        and not isinstance(cur_mean, bool)
        and not isinstance(base_mean, bool)
    ):
        legacy = float(cur_mean) - float(base_mean)
        if math.isfinite(legacy):
            possible.add(legacy)
    if _require_float(stated, "mean_delta") not in possible:
        shown = ", ".join(repr(v) for v in sorted(possible))
        raise ValueError(
            f"delta JSON summary 'mean_delta' is {stated!r} but its means and rows give "
            f"{shown} — the comment headline is rendered from the summary, so it would "
            "contradict the record it heads"
        )


@dataclass(frozen=True)
class RowDelta:
    example_id: str
    baseline_score: float | None  # None when row is `new` in current
    current_score: float | None  # None when row is `removed`
    delta: float | None  # None when either side is missing
    status: str  # one of DELTA_ROW_STATUSES
    flagged: bool

    def __post_init__(self) -> None:
        # The write-side half of every rule `from_json` states (#266), sharing
        # its definitions. The three scores are *stored* as the checked float,
        # not only checked: the reader coerces a numeric string with `float()`,
        # and both renderers format these as numbers, so a stored `"0.5"` would
        # be a raw error at render time rather than a value.
        _check_delta_row_example_id(self.example_id)
        _check_delta_row_status(self.status, self.example_id)
        _check_delta_row_flagged(self.flagged, self.example_id)
        for name in ("baseline_score", "current_score", "delta"):
            checked = _finite_or_none(getattr(self, name), name, self.example_id)
            object.__setattr__(self, name, checked)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> RowDelta:
        """Inverse of the per-row dict shape emitted by :meth:`DeltaReport.to_json`.

        ``baseline_score`` / ``current_score`` / ``delta`` default to
        ``None`` (the to_json side may emit explicit ``null`` for
        ``new`` / ``removed`` rows; older payloads may omit the keys
        entirely). ``flagged`` defaults to ``False`` when the key is
        *missing*, matching the previous ``SimpleNamespace`` shim's
        defensive read in ``cli._run_comment``, and is rejected when
        present-but-not-a-``bool`` (#230) — it is read by truthiness
        everywhere, so a non-bool is not a crash but a wrong answer at
        exit 0. ``example_id`` and ``status`` are required — missing
        them raises :class:`KeyError` naming the field.

        With ``flagged`` checked, every one of this row shape's six
        fields is now validated at this boundary: three by type
        (``example_id``, ``status``, ``flagged``) and three by
        finiteness (``baseline_score``, ``current_score``, ``delta``).
        Since #266 ``status`` must also be one of ``DELTA_ROW_STATUSES``,
        and every rule here is shared with :meth:`__post_init__`, so a
        hand-built row is held to the same contract.

        ``baseline_score`` / ``current_score`` / ``delta`` are rejected
        when present-but-non-finite (NaN / +/-Infinity), the same
        finiteness contract ``load_run_result_from_json`` enforces on the
        run-data side (#42): ``json.loads`` parses the bare ``NaN`` /
        ``Infinity`` tokens natively, so a hand-edited or externally-
        produced delta artifact can carry one, and it would otherwise
        render as ``inf`` / ``+nan`` in the posted PR comment (#89).
        """
        # A non-object row (bare string/number in the delta `rows` array)
        # otherwise reached `payload["example_id"]` and raised a raw `TypeError`
        # (exit 1) — the per-row sibling of the top-level delta guard. Reject it
        # as a clean ValueError so the exit-2 contract holds.
        if not isinstance(payload, dict):
            raise ValueError(f"each delta row must be a JSON object; got {type(payload).__name__}")
        example_id = payload["example_id"]
        # Mirror the `load_run_result_from_json` guard on the comment path: a
        # present-but-null/non-string example_id otherwise flows straight into
        # `render_delta_markdown` and posts the literal string 'None' as the row
        # id in the PR comment (exit 0, silently wrong) instead of failing clean.
        # `_run_comment` already translates this ValueError to exit 2.
        _check_delta_row_example_id(example_id)
        # Same parity guard as `example_id` above: `status` is a required
        # string (free-form until #266) that lands in two renderers — the GFM table cell in
        # `comment._row_to_md` (escaped via `md_table_cell`) and the ascii row
        # in `render_delta_text` (`f"{r.status:9}"`). A present-but-non-string
        # status from an externally-produced delta JSON would raise a raw
        # AttributeError (`md_table_cell(...).replace`) or TypeError (the `:9`
        # format spec) at exit 1, breaking the exit-2 contract the comment path
        # honors (#124). Reject it as a clean ValueError here instead.
        #
        # And a *string* outside `DELTA_ROW_STATUSES` read back fine (#266),
        # though `diff_runs` produces five values and the summary counts are
        # keyed on exactly those.
        status = _check_delta_row_status(payload["status"], example_id)
        # `flagged` was the last field on this row read with a bare `.get` and no
        # type check at all — the row-level sibling of the `suite` gap #228 closed
        # one level up. It is annotated `bool` and every consumer reads it by
        # *truthiness*, never by value:
        #   `comment._row_to_md`          `":warning:" if r.flagged else ""`
        #   `runner.render_delta_ascii`   `"FLAG" if r.flagged else "    "`
        #   `DeltaReport.regressed_ids`   `[... for r in self.rows if r.flagged]`
        # so a non-bool does not crash a renderer the way a non-string
        # `status`/`example_id` does — it is read successfully, as the wrong
        # answer, at exit 0. Both directions are reachable and neither is louder
        # than the other: a truthy non-bool (`"false"` — the shape a shell-
        # templated CI step produces, since every JSON string is truthy — but also
        # `1`, `[0]`, `{"x": 1}`) *invents* a flag, and a falsy non-bool (`0`,
        # `""`, `[]`, and a present explicit `null`) *suppresses* a real one.
        #
        # Measured harm, on the surface a reviewer actually reads: a row carrying
        # `"flagged": "false"` posts `| unchanged | qa_001 | 0.900 | 0.900 |
        # +0.000 | :warning: |` under a summary line reading `flagged **0** ·
        # regressed 0 · unchanged 1`. The summary counts come from
        # `summary["n_flagged"]`, which `_require_int` (#116/#190) already
        # validates, so the two halves of one comment contradict each other and
        # the *unvalidated* half is the one that wins visually. `regressed_ids`
        # (public, consumed by `examples/regression_run_and_diff.py`) gains the
        # same phantom id. The CLI's non-zero exit is *not* affected — it gates on
        # `summary["n_flagged"]` (cli.py) — so this is silently-wrong output
        # rather than a wrong gate, which is why it is the quieter bug and not the
        # smaller one.
        #
        # Require a real `bool` rather than coercing: `bool(payload.get(...))`
        # looks like a fix and is not one, because `bool("false")` is `True` — it
        # would launder the issue's own reproducer into a flag. Require it
        # *exactly*: `isinstance(True, int)` is `True` in Python, so an
        # `isinstance(v, int)` check reads as correct while still accepting a raw
        # JSON `1`/`0`, which `to_json` can never emit. A present-but-null is
        # rejected for the same reason the `current_run_id`/`baseline_run_id`
        # guard below rejects one — `.get` defaults only fire on a MISSING key —
        # while a genuinely missing key still defaults to `False` for the older
        # payloads the docstring promises to keep reading.
        flagged = _check_delta_row_flagged(payload.get("flagged", False), example_id)
        return cls(
            example_id=example_id,
            baseline_score=_finite_or_none(
                payload.get("baseline_score"), "baseline_score", example_id
            ),
            current_score=_finite_or_none(
                payload.get("current_score"), "current_score", example_id
            ),
            delta=_finite_or_none(payload.get("delta"), "delta", example_id),
            status=status,
            flagged=flagged,
        )


@dataclass(frozen=True)
class DeltaReport:
    current_run_id: str
    baseline_run_id: str
    suite: str
    threshold_drop: float
    rows: tuple[RowDelta, ...]
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # D-027 cleared `summary` as "built locally" by `diff_runs`, which is
        # true of `diff_runs` and says nothing about the class (#262). It is the
        # field the CLI exit code reads (`summary["n_flagged"]`) and the sticky
        # PR comment renders, so a caller's later edit to the dict they passed
        # changed both. `dict[str, Any]` proves nothing about its values, so this
        # is the `copy_json_value` row, the same as `Example.provenance`. Shape
        # first: the copy leaves a non-container by reference, so it cannot be
        # what rejects one.
        if not isinstance(self.summary, dict):
            raise TypeError(f"summary must be a dict; got {type(self.summary).__name__}")
        object.__setattr__(self, "summary", copy_json_value(self.summary))
        # The write-side half of every rule `from_json` states (#266), sharing
        # its definitions; the summary is checked *after* the copy, so what was
        # checked is what is kept. `threshold_drop` is stored as the checked
        # float for the reason `RowDelta`'s scores are: both renderers format it
        # through `render_configured`, which a numeric string crashes.
        _check_delta_run_id("current_run_id", self.current_run_id)
        _check_delta_run_id("baseline_run_id", self.baseline_run_id)
        _check_delta_suite(self.suite)
        object.__setattr__(self, "threshold_drop", _checked_threshold_drop(self.threshold_drop))
        _check_delta_summary(self.summary)
        # After the check, on the owned copy, and only on a `float`: `False ==
        # 0.0`, so normalising first would launder a bool past the check. A delta
        # JSON written before #405 carries `-0.0` here, and the comment path
        # printed `mean Δ **-0.000**` (#412). `from_json` builds through this.
        for mean_key in ("mean_delta", "mean_score_baseline", "mean_score_current"):
            mean_val = self.summary.get(mean_key)
            if isinstance(mean_val, float):
                self.summary[mean_key] = unsigned_zero(mean_val)
        # Shape before the per-row loop and the copy: a `str` is iterable.
        # Validated, so owned (D-019): a caller's list would otherwise let a
        # later append reach the frozen report. `RowDelta` validates itself and
        # is frozen with scalar fields, so a tuple is the whole depth.
        if not isinstance(self.rows, (list, tuple)):
            raise TypeError(f"rows must be a tuple of RowDelta; got {type(self.rows).__name__}")
        for index, row in enumerate(self.rows):
            if not isinstance(row, RowDelta):
                raise TypeError(f"rows[{index}] must be a RowDelta; got {type(row).__name__}")
        object.__setattr__(self, "rows", tuple(self.rows))
        # On the owned rows: each must be the row `diff_runs` builds from its
        # scores, and the summary's counts must be the rows' (#435).
        _check_delta_rows(self.rows, self.threshold_drop)
        _check_delta_summary_counts(self.summary, self.rows)
        _check_delta_summary_mean(self.summary, self.rows)

    @property
    def regressed_ids(self) -> list[str]:
        return [r.example_id for r in self.rows if r.flagged]

    def to_json(self) -> dict[str, Any]:
        # Copied on the way out too, for the reason `Example.to_dict` is: this
        # dict is handed to callers (`cli`, `comment`), and returning the
        # record's own mapping let an edit to the payload reach the frozen
        # report.
        return {
            "current_run_id": self.current_run_id,
            "baseline_run_id": self.baseline_run_id,
            "suite": self.suite,
            "threshold_drop": self.threshold_drop,
            "summary": copy_json_value(self.summary),
            "rows": [
                {
                    "example_id": r.example_id,
                    "baseline_score": r.baseline_score,
                    "current_score": r.current_score,
                    "delta": r.delta,
                    "status": r.status,
                    "flagged": r.flagged,
                }
                for r in self.rows
            ],
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> DeltaReport:
        """Inverse of :meth:`to_json`.

        Top-level fields carry permissive defaults so the CLI's
        delta-json read path (``cli._run_comment``) doesn't have to
        wrap this with its own defensive ``.get(...)`` chain — the
        previous ``SimpleNamespace`` shim's defaults move into the
        classmethod instead. ``rows`` is rebuilt as a tuple of
        :class:`RowDelta` (frozen-dataclass invariant). ``summary``
        defaults to ``{}`` matching the dataclass default.

        No required fields at the top level — every field has a
        documented default. ``KeyError`` only surfaces per-row from
        ``RowDelta.from_json`` (``example_id`` / ``status``).

        Permissive about *presence*, strict about *type*: the three
        string-typed top-level fields (``current_run_id``,
        ``baseline_run_id``, ``suite``) each default when the key is
        missing and each raise ``ValueError`` when present-but-not-a-string,
        because a ``None`` that reaches a renderer is a raw ``TypeError`` /
        ``AttributeError`` at exit 1 rather than the exit-2 contract
        ``cli._run_comment`` honors. ``suite`` was the last one without
        that check (#228).

        ``threshold_drop`` and ``summary["mean_delta"]`` (when present
        and non-null) are rejected when non-finite, mirroring the
        run-data finiteness contract in ``load_run_result_from_json``
        (#42). A bare ``NaN`` / ``Infinity`` token parses natively via
        ``json.loads`` and would otherwise render as ``nan`` (threshold
        line) / ``+nan`` (mean Δ) in the posted PR comment (#89).

        Since #435 the record must also agree with itself: each row must be
        the row ``diff_runs`` builds from its own scores and ``threshold_drop``
        (``delta``, ``status`` and ``flagged`` included), no ``example_id``
        may repeat, and each ``summary`` ``n_*`` count, read as the renderers
        read it (missing or null is 0), must equal the rows' count. A missing
        summary therefore reads back only beside rows that give every count 0.
        """
        # A bare list/number/string/null is valid JSON but not the
        # `DeltaReport.to_json()` object shape; without this guard `payload.get`
        # raised a raw `AttributeError` (exit 1), bypassing the exit-2 contract
        # `_run_comment` honors for ValueError/KeyError. Reject it loudly, the
        # sibling of `load_run_result_from_json`'s top-level guard.
        if not isinstance(payload, dict):
            raise ValueError(
                f"delta JSON top-level value must be a JSON object; got {type(payload).__name__}"
            )
        # Non-finite was refused here since #89; a negative value read back
        # until #266, though `diff_runs` refuses it. One rule now, `diff_runs`'.
        threshold_drop = _checked_threshold_drop(
            payload.get("threshold_drop", DEFAULT_THRESHOLD_DROP)
        )
        # A present-but-non-object `summary` (a JSON number/list/bool) reaches
        # `dict(...)` and raises a raw `TypeError` (exit 1) — the nested-container
        # sibling of the top-level guard above (#150 covered the top level and the
        # per-row shape, not the `summary`/`rows` fields). Reject it as a clean
        # ValueError so the exit-2 contract holds. `summary=None` (explicit null)
        # falls through to the default `{}` like a missing key.
        summary_raw = payload.get("summary")
        if summary_raw is not None and not isinstance(summary_raw, dict):
            raise ValueError(
                f"delta JSON 'summary' must be a JSON object when present; "
                f"got {type(summary_raw).__name__}"
            )
        summary = dict(summary_raw or {})
        # `mean_delta` must be finite when present (#89). The summary count fields (`n_flagged` etc.) are rendered by
        # `comment._count` via a bare `int(v)`; #116 guarded the present-but-null
        # case there, but a present-but-non-numeric value — a JSON array/object
        # (`int([1,2])` → TypeError) or a non-numeric string (`int("abc")` →
        # ValueError) — still crashed the renderer, which runs *outside*
        # `_run_comment`'s exit-2 try (cli.py), so it escaped as a raw traceback
        # at exit 1. Validate each present-non-null count is int-coercible here at
        # the parse boundary, the count sibling of the `mean_delta` guard above:
        # `_require_int` rejects containers, non-finite and non-integral values,
        # and `int(...)` rejects non-numeric strings, all as a clean ValueError →
        # exit 2. A missing or null count falls through to the renderer's null→0
        # coercion unchanged. The `_require_int` wrapper (rather than a bare
        # `int(_require_number(...))`) is what keeps an infinite count — `1e400`
        # is a plain JSON number — from raising OverflowError straight through
        # the `except ValueError` below and out as a traceback at exit 1 (#190).
        _check_delta_summary(summary)
        # `.get` defaults only fire on a MISSING key; a present-but-null
        # current_run_id/baseline_run_id passes None straight to the renderers,
        # where the PR comment's code span raised a raw error (exit 1) instead of the
        # documented exit-2 clean failure — the run-id sibling of the present-null
        # mean_delta guard above. Reject a non-string value here.
        current_run_id = payload.get("current_run_id", "current")
        baseline_run_id = payload.get("baseline_run_id", "baseline")
        _check_delta_run_id("current_run_id", current_run_id)
        _check_delta_run_id("baseline_run_id", baseline_run_id)
        # `suite` is the third top-level string read with a bare `.get` default, and
        # until #228 it was the only field in this classmethod with no type check at
        # all. `RowDelta.from_json`'s `status` guard below already states the
        # mechanism exactly — "a free-form string that lands in two renderers ...
        # would raise a raw AttributeError (`md_table_cell(...).replace`) ... at exit
        # 1, breaking the exit-2 contract the comment path honors" — and every word
        # of it is true one level up:
        #   `comment.render_delta_markdown`  `md_code_span(report.suite)` -> AttributeError
        #   `runner.render_delta_ascii`      f"(suite={report.suite}, ...)" -> renders
        #                                    a header naming the suite `None`
        # Two different failures, one cause, so the guard belongs here at the parse
        # boundary rather than in either renderer. `_run_comment` translates this
        # ValueError to the clean exit-2 line.
        suite = _check_delta_suite(payload.get("suite", "(unknown)"))
        # A present-but-non-array `rows` (a JSON number/object/bool) reaches the
        # `for r in ...` and raises a raw `TypeError: not iterable` (exit 1) —
        # the same nested-container sibling as `summary` above. Reject it as a
        # clean ValueError; a missing `rows` still defaults to the empty tuple.
        rows_raw = payload.get("rows", ())
        if "rows" in payload and not isinstance(rows_raw, list):
            raise ValueError(
                f"delta JSON 'rows' must be a JSON array when present; "
                f"got {type(rows_raw).__name__}"
            )
        rows = tuple(RowDelta.from_json(r) for r in rows_raw)
        # A row its own scores contradict, a repeated id, and a summary count
        # the rows disagree with -- a missing summary included -- all read back
        # until #435, and the headline then contradicted the table under it.
        _check_delta_rows(rows, threshold_drop)
        _check_delta_summary_counts(summary, rows)
        _check_delta_summary_mean(summary, rows)
        return cls(
            current_run_id=current_run_id,
            baseline_run_id=baseline_run_id,
            suite=suite,
            threshold_drop=threshold_drop,
            rows=rows,
            summary=summary,
        )


def _detect_git_sha(dataset_path: Path) -> str | None:
    """Best-effort current commit SHA. Returns None when not in a git repo or git is missing."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=dataset_path.parent if dataset_path.exists() else Path.cwd(),
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


class EmptyTagFilterError(ValueError):
    """Raised when a `tags` filter matches zero rows in the dataset.

    Distinct from a generic empty dataset because the cause is operator-
    requested filtering, and the operator wants to know exactly which tags
    were requested and which exist in the file so they can self-correct.
    """

    def __init__(
        self, dataset_path: Path, requested: tuple[str, ...], inventory: list[str]
    ) -> None:
        self.dataset_path = dataset_path
        self.requested = requested
        self.inventory = inventory
        super().__init__(
            f"--tags {list(requested)} matched zero rows in {dataset_path}; "
            f"available tags: {inventory}"
        )


def _load(dataset_path: str | Path, *, tags: tuple[str, ...] = ()) -> tuple[Dataset, list[Example]]:
    p = Path(dataset_path)
    full = list(load_jsonl(p))
    if not full:
        raise ValueError(f"dataset at {p} is empty")
    if tags:
        examples = filter_examples_by_tags(full, tags)
        if not examples:
            from eval_harness.dataset import collect_tag_inventory

            raise EmptyTagFilterError(p, tags, collect_tag_inventory(full))
    else:
        examples = full
    dataset = Dataset(version=full[0].dataset_version, examples=examples)
    return dataset, examples


def run_suite(
    spec: RunSpec,
    *,
    db_path: str | Path,
    started_at: str | None = None,
    run_id: str | None = None,
) -> RunResult:
    """Score every example in the suite's dataset and persist a new run.

    `started_at` and `run_id` are caller-overridable so tests can pin them.
    The git SHA is best-effort: read from `git rev-parse HEAD` relative to
    the dataset's directory, or `None` when the lookup fails.
    """
    dataset, examples = _load(spec.dataset_path, tags=spec.tags)
    # The database is checked BEFORE the judge loop (#275). It was opened only
    # to write the finished run, so an unusable `db_path` raised after a judge
    # call per row had been paid for, and the scores were lost.
    check_db(db_path)
    rid = run_id or new_run_id()
    when = started_at or utc_now_iso()
    git_sha = _detect_git_sha(Path(spec.dataset_path))

    scored: list[RowScore] = []
    for ex in examples:
        response = spec.answer_source.answer(ex)
        try:
            verdict: JudgeScore = spec.judge.score(ex.input, response, spec.rubric)
        except JudgeParseError as e:
            # Which row failed is the operator's first question, and this loop
            # is the only frame that knows. `parse_judge_output` quotes the raw
            # judge output but has no id in scope, so on a 200-row dataset the
            # error named the symptom and not the site (#218). Re-raised as the
            # same class so `cli`'s exit-2 arm is unaffected.
            raise JudgeParseError(f"example {ex.id!r}: {e}") from e
        # The reasoning is stored in the run record, and a lone surrogate (a
        # gateway's `\ud83d` escape, a custom backend's surrogateescape byte)
        # has no UTF-8 encoding. SQLite refused it in `write_run` -- after
        # every row was paid for, as a UnicodeEncodeError at exit 1, the "a row
        # regressed" code (#398, the judge-output half of #344). Refused at the
        # row, as the parse error it is, so `cli`'s exit-2 arm reports it.
        bad = find_unencodable(verdict.reasoning) if isinstance(verdict.reasoning, str) else None
        if bad is not None:
            raise JudgeParseError(
                f"example {ex.id!r}: judge reasoning contains {ascii(bad[0])} at index "
                f"{bad[1]}, which has no UTF-8 encoding; the run record cannot store it"
            )
        scored.append(RowScore(example_id=ex.id, score=verdict.score, reasoning=verdict.reasoning))

    mean = sum(r.score for r in scored) / len(scored)

    with connect(db_path) as conn:
        init_db_on(conn)
        write_run(
            conn,
            run_id=rid,
            started_at=when,
            suite=spec.suite,
            dataset_version=dataset.version,
            judge_model=spec.judge_model,
            judge_kappa=spec.judge_kappa,
            mean_score=mean,
            n_rows=len(scored),
            git_sha=git_sha,
            rows=[(r.example_id, r.score, r.reasoning) for r in scored],
        )

    return RunResult(
        run_id=rid,
        started_at=when,
        suite=spec.suite,
        dataset_version=dataset.version,
        judge_model=spec.judge_model,
        judge_kappa=spec.judge_kappa,
        mean_score=mean,
        n_rows=len(scored),
        git_sha=git_sha,
        rows=tuple(scored),
    )


def _decimal(score: float) -> Fraction:
    """The decimal value a float score stands for -- its shortest round-trip repr.

    The regression gate compares a drop against `threshold_drop`, and both
    come from decimals a judge or an operator wrote (`SCORE: 0.8`,
    `--threshold-drop 0.1`). Subtracting the floats did not compare those:
    `0.7 - 0.8` is `-0.10000000000000009` but `0.6 - 0.7` is
    `-0.09999999999999998`, so a drop of exactly the threshold was flagged for
    0.8 -> 0.7 and 0.4 -> 0.3 and passed for the other eight one-decimal steps
    (#289). Exact arithmetic on the *binary* values does not help -- 0.7 and
    0.8 are not representable, and `Fraction(0.7) - Fraction(0.8)` keeps the
    same split. The decimal each float stands for does: `0.7 - 0.8` is exactly
    `-1/10`. Cohen's kappa got the same treatment for the same reason (#283);
    its inputs are integer counts, these are floats. (D-034)
    """
    return Fraction(repr(score))


def _published(exact: Fraction, what: str) -> float:
    """The nearest float to an exact difference, which D-034 publishes.

    #289 and #336 compute a difference exactly and then publish `float()` of
    it. A difference past the double range has no nearest float, and
    `float(Fraction)` raises `OverflowError`, which no CLI catch translates:
    `diff-json` on two run files its own reader accepts exited 1 with a
    traceback, the code that means "a row regressed" (#368). Before #289 the
    float subtraction gave `inf` and the delta record refused it as a
    ValueError, so this is that exit 2 again, said about the input.
    """
    try:
        return float(exact)
    except OverflowError:
        raise ValueError(
            f"{what} is outside the float range, so it cannot be published; "
            "scores must be finite and their difference must be too"
        ) from None


def _decimal_mean(run: StoredRun) -> Fraction:
    """The decimal mean a run's float `mean_score` stands for (#336).

    `mean_score` is a float `sum / len`, so `[0.2, 0.1]` records
    `0.15000000000000002` and `[0.3, 0.0]` records `0.15`, and the two runs'
    float difference published `mean_delta` -2.8e-17 -- printed `-0.000`, a
    fall that did not happen. When the rows reproduce `mean_score` the way
    the runner computed it, they are its source, and the exact mean of their
    D-034 decimals is what it stands for. Otherwise the field is what the run
    says, and it is read as its own decimal.
    """
    scores = [score for score, _ in run.rows.values()]
    if scores and run.mean_score in _float_means(scores):
        return sum((_decimal(score) for score in scores), Fraction(0)) / len(scores)
    return _decimal(run.mean_score)


def _float_means(scores: list[float]) -> set[float]:
    """Every float mean a supported interpreter's runner can have recorded (#386).

    `run_suite` records `sum(scores) / n`, and float `sum` is not one function
    across the supported versions: 3.11's is a plain left fold, whose result
    depends on order, and 3.12+ compensate, rounding as `math.fsum` does in
    practice. A run is persistent and CI spans both, so a baseline written on
    one interpreter is read on the other; and the rows must be in scoring order
    for the left fold to reproduce it (`read_run` reads them `ORDER BY rowid`).
    """
    n = len(scores)
    left_fold = 0.0
    for score in scores:
        left_fold += score
    return {sum(scores) / n, left_fold / n, math.fsum(scores) / n}


def _status_for(delta: float | Fraction, threshold_drop: float | Fraction) -> tuple[str, bool]:
    if delta < -threshold_drop:
        return "regressed", True
    if delta < 0:
        return "regressed", False
    if delta > 0:
        return "improved", False
    return "unchanged", False


def diff_runs(
    current: StoredRun,
    baseline: StoredRun,
    *,
    threshold_drop: float = DEFAULT_THRESHOLD_DROP,
) -> DeltaReport:
    """Per-row delta with threshold flagging and a summary block."""
    # `_status_for` flips the sign (`delta < -threshold_drop`), so a negative
    # `threshold_drop` silently inverts regression detection — passing PRs
    # would be reported as failing and vice versa. The CLI exposes this as
    # `--threshold-drop` three times (`run`, `diff`, `diff-json`); raising
    # here funnels every path through one canonical guard.
    #
    # NaN and +/-Infinity also need to be rejected (#42): a sign-only check
    # passes them through, then `delta < -NaN` is always false → every row
    # is silently non-flagged → the CI regression gate silently disables.
    # Same shape as the sweep landed in ai-app-integration-tests #24 and
    # sister repos.
    #
    # Since #266 this is the one definition the delta reader and `DeltaReport`
    # share, so a report `diff_runs` would refuse to build cannot be read back.
    threshold_drop = _checked_threshold_drop(threshold_drop)
    if current.suite != baseline.suite:
        raise ValueError(
            f"cannot diff across suites: current={current.suite} baseline={baseline.suite}"
        )

    all_ids = sorted(set(current.rows) | set(baseline.rows))
    rows: list[RowDelta] = []
    n_flag = n_reg = n_imp = n_same = n_new = n_rem = 0
    for ex_id in all_ids:
        cur = current.rows.get(ex_id)
        base = baseline.rows.get(ex_id)
        base_score = base[0] if base is not None else None
        cur_score = cur[0] if cur is not None else None
        # Exact, so the verdict and the published delta agree with the
        # decimals the scores and the threshold were written as (#289). The
        # one definition the delta record checks its rows against (#435).
        delta, status, flagged = _row_verdict(ex_id, base_score, cur_score, threshold_drop)
        rows.append(RowDelta(ex_id, base_score, cur_score, delta, status, flagged))
        if flagged:
            n_flag += 1
        if status == "regressed":
            n_reg += 1
        elif status == "improved":
            n_imp += 1
        elif status == "unchanged":
            n_same += 1
        elif status == "new":
            n_new += 1
        else:
            n_rem += 1

    summary = {
        "mean_score_current": current.mean_score,
        "mean_score_baseline": baseline.mean_score,
        "mean_delta": _published(
            _decimal_mean(current) - _decimal_mean(baseline), "the mean_delta of the two runs"
        ),
        "n_flagged": n_flag,
        "n_regressed": n_reg,
        "n_improved": n_imp,
        "n_unchanged": n_same,
        "n_new": n_new,
        "n_removed": n_rem,
    }
    return DeltaReport(
        current_run_id=current.run_id,
        baseline_run_id=baseline.run_id,
        suite=current.suite,
        threshold_drop=threshold_drop,
        rows=tuple(rows),
        summary=summary,
    )


def load_baseline(
    conn,
    suite: str,
    baseline_run_id: str | None,
    *,
    exclude_run_id: str | None = None,
) -> StoredRun | None:
    """Pick a baseline by id, or fall back to the latest prior run for the suite.

    `exclude_run_id` is the just-inserted current run — passed in to prevent
    picking the current run as its own baseline when two runs share a
    1-second-resolution `started_at`.

    That reason was only ever half the story (#206). It correctly identified
    the collision — `utc_now_iso()` returned one distinct value across 2000
    back-to-back calls — but `exclude_run_id` only covers the case where the
    *current* run is the collider. Two *prior* runs sharing a timestamp still
    tied, and `latest_run_id_for_suite` resolved the tie in insertion order, so
    the baseline was arbitrary. Measured on two prior runs at one second
    scoring 0.90 and 0.30 against a current run of 0.60:

        good written first -> baseline 0.30, mean_delta +0.30, nothing flagged
        bad  written first -> baseline 0.90, mean_delta -0.30, every row flagged

    A clean pass or a regression, for the same three runs, decided by write
    order — and that is the artifact the CI Action posts on a PR.
    `latest_run_id_for_suite` now breaks ties on `run_id`, so both halves are
    closed: `exclude_run_id` keeps the current run out, and the tiebreak makes
    the choice among the remainder a pure function of the stored data.
    """
    if baseline_run_id is not None:
        return read_run(conn, baseline_run_id)
    latest = latest_run_id_for_suite(conn, suite, exclude_run_id=exclude_run_id)
    return read_run(conn, latest) if latest is not None else None


def render_delta_ascii(report: DeltaReport) -> str:
    """Markdown-friendly ASCII table for CLI/PR-comment output."""
    # `threshold_drop` is the operator's `--threshold-drop`, echoed back. At the
    # shipped `.2f` this header published `0.0125` as `0.01` while `comment.py`
    # published the same field as `0.013`, and `--threshold-drop 0.001` as
    # `0.00` -- the strictest setting the flag has, for a run gated at 0.001
    # (#257). `render_configured` widens until the rendering reads back as the
    # value that was set; the starting width moves 2 -> 3 so this surface and
    # the PR comment share one precision without narrowing the comment (D-029).
    #
    # The run ids are printed whole (#355). They were cut to 8 characters, and
    # when `run` picks the suite's latest run as its baseline this header is the
    # only place that run is named -- but `diff` and `run --baseline` match an
    # id exactly, so the id shown here was refused with "no run with id" (the
    # #348 class, fixed for the `list` table the same way).
    header = (
        f"# delta {report.current_run_id} vs {report.baseline_run_id} "
        f"(suite={report.suite}, threshold_drop={render_configured(report.threshold_drop)})"
    )
    columns = ["status", "example_id", "baseline", "current", "delta", "flag"]
    # Text columns read left to right, numbers line up on their last digit.
    right = {"baseline", "current", "delta"}
    sep = "  "
    cells: list[list[str]] = []
    for r in report.rows:
        if r.baseline_score is not None and r.current_score is not None:
            # As a pair, so the two cells cannot read as the other verdict (#350).
            baseline, current = render_score_pair(
                r.baseline_score, r.current_score, report.threshold_drop
            )
        else:
            # A lone score prints as a paired cell prints it: its decimal,
            # half to even, not `.3f` of the float (#446).
            baseline = render_score(r.baseline_score) if r.baseline_score is not None else "-"
            current = render_score(r.current_score) if r.current_score is not None else "-"
        # Beside its verdict, so it may not read as the other verdict (#291),
        # from the decimal difference that verdict was decided on (#437).
        delta = (
            render_delta_cell(r.baseline_score, r.current_score, report.threshold_drop)
            if r.baseline_score is not None and r.current_score is not None
            else "-"
        )
        cells.append(
            [r.status, r.example_id, baseline, current, delta, "FLAG" if r.flagged else ""]
        )
    # Each column as wide as its header and its widest cell (#307). The widths
    # were fixed format pads (status 9, example_id 12) under headers sized to
    # the column NAMES (6, 10), and real ids run past 12, so no column lined up
    # with its header and the FLAG marker sat under `delta`.
    widths = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(columns)]

    def fmt(row: list[str]) -> str:
        return sep.join(
            v.rjust(w) if c in right else v.ljust(w)
            for c, v, w in zip(columns, row, widths, strict=True)
        ).rstrip()

    lines = [header, "", fmt(columns), sep.join("-" * w for w in widths)]
    lines.extend(fmt(row) for row in cells)
    s = report.summary
    # `DeltaReport.from_json` permits a partial summary (`mean_delta` may be
    # legitimately absent or an explicit null). Direct subscripting here raised KeyError on a missing key,
    # and `f"{None:+.3f}"` raised TypeError on a present-null mean_delta — while
    # the sibling `render_delta_markdown` (comment.py) already defends both. Use
    # `.get` + an explicit None check (`is not None`, so a real 0.0 mean Δ is
    # preserved) to bring the two renderers to parity (#100). The None arm was
    # a coercion to 0.0, which printed `+0.000`, a mean nobody measured; since
    # #435 it prints this table's missing-value dash, as the PR comment prints
    # its own. The mean is checked against the record's means and rows (#449).
    raw_mean_delta = s.get("mean_delta")
    mean_delta_cell = (
        render_signed_classified(float(raw_mean_delta), (0.0,))
        if raw_mean_delta is not None
        else "-"
    )

    # A present-but-null count (e.g. `{"n_flagged": null}` in a hand-edited delta
    # JSON) was interpolated raw and rendered the literal string `None` — silent
    # wrong output, the ascii sibling of the `int(None)` TypeError in
    # render_delta_markdown. Coerce null → 0, as the PR comment does; since #435
    # the report refuses a missing or null count unless its rows give 0 too.
    def _count(key: str) -> int:
        v = s.get(key)
        return int(v) if v is not None else 0

    lines.append("")
    lines.append(
        f"summary: mean Δ={mean_delta_cell}  "
        f"regressed={_count('n_regressed')} (flagged={_count('n_flagged')})  "
        f"improved={_count('n_improved')}  unchanged={_count('n_unchanged')}  "
        f"new={_count('n_new')}  removed={_count('n_removed')}"
    )
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# The run record's rules, one definition each, for both paths (#264, D-032)
# ----------------------------------------------------------------------
#
# Each of these was written inline in `load_run_result_from_json`, one issue at
# a time (#83, #116, #150, #185, #186, #190), and the *write* path had none of
# them: `RunResult` had no `__post_init__` and `run_suite` copied
# `RunSpec.judge_kappa` into both stores unchecked. So `judge_kappa=nan` wrote a
# bare `NaN` token that this module's own reader refuses -- and a `NULL` into
# SQLite, because SQLite stores NaN as NULL, so the same run read back as "no
# κ" from the database. Extracted verbatim, messages unchanged, and called from
# both sides; `test_the_writer_enforces_every_rule_the_reader_states` fails if
# the reader gains a rule the writer does not share.


def _check_example_id(example_id: Any) -> str:
    if not isinstance(example_id, str) or not example_id:
        raise ValueError(
            f"example_id must be a non-empty string; got {example_id!r} — a "
            "null/non-string example_id crashes diff_runs' sorted() join with a "
            "raw TypeError and renders as a literal 'None' in the posted PR comment"
        )
    return example_id


def _check_unique_example_id(example_id: str, seen: Container[str]) -> None:
    if example_id in seen:
        raise ValueError(
            f"duplicate example_id {example_id!r} in run rows; ids must be unique within a run"
        )


def _checked_row_score(value: Any, example_id: str) -> float:
    score = _require_float(value, "score")
    if not math.isfinite(score):
        raise ValueError(
            f"non-finite score {score} for example_id {example_id!r}; scores must be "
            "finite — a NaN/Infinity row score silently disables the regression gate "
            "(its delta is classified 'unchanged' and never flagged)"
        )
    # A run JSON written before #405 stored a judge's `SCORE: -0` as `-0.0`.
    # SQLite `REAL` drops the sign and this reader kept it, so `diff` and
    # `diff-json` still rendered the same old file differently (#412).
    return unsigned_zero(score)


def _check_n_rows(declared: Any, actual: int) -> int:
    n_rows_declared = _require_int(declared, "n_rows")
    if n_rows_declared != actual:
        raise ValueError(
            f"n_rows {n_rows_declared} disagrees with the actual row count "
            f"{actual}; a mismatch signals a corrupt or incompatible payload and "
            "would corrupt the per-example deltas diff_runs computes off rows"
        )
    return n_rows_declared


def _checked_mean_score(value: Any) -> float:
    mean_score = _require_float(value, "mean_score")
    if not math.isfinite(mean_score):
        raise ValueError(
            f"non-finite mean_score {mean_score}; mean_score must be finite — a "
            "NaN/Infinity value corrupts the mean_delta diff_runs computes"
        )
    # The mean of an all-`-0.0` run is `-0.0` too (#412, as the row score above).
    return unsigned_zero(mean_score)


def _checked_run_id(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"run_id must be a non-empty string; got {value!r} — a null/empty run_id "
            "crashes the PR-comment renderer's code span with a raw AttributeError"
        )
    return value


def _checked_judge_kappa(value: Any) -> float | None:
    """`None`, or a finite κ in `[-1, 1]`.

    The range is new with #264 and is the calibration report's own bound
    (`_require_correlation_range`, #204) -- this field *is* that κ, carried on
    the run record, and it accepted `1.5` on both paths. Every committed
    fixture, example and test value is in `0.71..0.82`.
    """
    if value is None:
        return None
    kappa = _require_float(value, "judge_kappa")
    if not math.isfinite(kappa):
        raise ValueError(
            f"non-finite judge_kappa {kappa}; judge_kappa must be finite when "
            "present — a NaN/Infinity value egresses as an invalid bare NaN token in the "
            "run JSON the dashboard reads"
        )
    _require_correlation_range(kappa, "judge_kappa")
    return kappa


def load_run_result_from_json(path: str | Path) -> StoredRun:
    """Read a `RunResult.to_json()` payload from disk; return as `StoredRun`.

    `StoredRun` is the shape `diff_runs` consumes (`rows` is a dict keyed
    by example_id). Doing the conversion here lets CI workflows diff two
    JSON files without an intermediate SQLite — which is what #6's
    GitHub Action needs since the action runner is ephemeral.
    """
    raw = Path(path).read_text(encoding="utf-8")
    payload = loads_json(raw)
    # `json.loads` returns whatever JSON the file holds — a bare list, number,
    # string, or null are all valid JSON but not the `RunResult.to_json()` object
    # shape. Without this guard `payload.get(...)` raised a raw `AttributeError`
    # (exit 1), bypassing the exit-2 clean-failure contract `_run_diff_json`
    # honors for ValueError/KeyError but not AttributeError. Reject it loudly,
    # mirroring `dataset._validate_record`'s "top-level value must be JSON object".
    if not isinstance(payload, dict):
        raise ValueError(
            f"run JSON top-level value must be a JSON object; got {type(payload).__name__}"
        )
    # A present-but-non-array `rows` (a JSON number/object/bool) reaches the
    # `for r in ...` and raises a raw `TypeError: not iterable` (exit 1) — the
    # nested-container sibling of the top-level guard above and the per-row guard
    # below (#150 covered the top level and per-row shape, not the `rows` field).
    rows_field = payload.get("rows", [])
    if "rows" in payload and not isinstance(rows_field, list):
        raise ValueError(
            f"run JSON 'rows' must be a JSON array when present; got {type(rows_field).__name__}"
        )
    rows: dict[str, tuple[float, str]] = {}
    for r in rows_field:
        # A non-object row (a bare string/number in the `rows` array) otherwise
        # reached `r["example_id"]` and raised a raw `TypeError` (exit 1) — the
        # per-row sibling of the top-level guard above. Reject it as a clean
        # ValueError so the exit-2 contract holds.
        if not isinstance(r, dict):
            raise ValueError(f"each run row must be a JSON object; got {type(r).__name__}")
        example_id = r["example_id"]
        # `example_id` is the dict key `diff_runs` joins on, but unlike its
        # sibling load-bearing fields (`run_id`, `mean_score`, `n_rows`, per-row
        # `score`) it was read by bare bracket access with no type check. A
        # present-but-null id (parseable from a raw JSON `null` token) became a
        # `None` dict key, then `diff_runs`' `sorted(set(current.rows) | ...)`
        # raised a raw `TypeError` ('<' not supported between str and NoneType)
        # — exit 1, bypassing the documented exit-2 clean-failure contract the
        # CLI catch blocks honor for ValueError/KeyError but not TypeError. A
        # numeric id similarly slips through and renders wrong downstream. Reject
        # a non-string/empty example_id loudly, same loader guard as `run_id`.
        _check_example_id(example_id)
        # Reject duplicates loudly rather than silently overwriting the earlier
        # row — a silent dict-overwrite would drop a score and leave `n_rows`
        # (read from the payload below) disagreeing with `len(rows)`, corrupting
        # the per-example deltas `diff_runs` computes off `rows`. Mirrors the
        # uniqueness contract `dataset.load_jsonl` already enforces on ids.
        _check_unique_example_id(example_id, rows)
        score = _checked_row_score(r["score"], example_id)
        # A non-finite score (NaN / +/-Infinity) is corruption, not a measurement.
        # `json.loads` parses the bare `NaN`/`Infinity` tokens natively, so an
        # externally-produced or hand-edited artifact can carry one. It must not
        # load silently: in `diff_runs`, `_status_for` is a sign-only check
        # (`delta < -t`, `delta < 0`, `delta > 0`), every comparison against NaN
        # is False, so a NaN delta falls through to "unchanged"/not-flagged and
        # `cli._run_diff_json` exits 0 — silently disabling the regression gate
        # for that row. Same failure mode the #42 `threshold_drop` finiteness
        # guard closes, here on the data side. Fail loud, like the duplicate-id
        # guard above.
        rows[example_id] = (score, str(r.get("reasoning", "")))
    # `n_rows` is load-bearing the same way: `cli` renders it as the `n=` column
    # of the run table and `runs.py` persists it to SQLite. The duplicate-id guard
    # above closes one path to `n_rows` disagreeing with `len(rows)` (a dict
    # overwrite), but a plain payload carrying `n_rows: 3` with two non-duplicate
    # rows still loads silently inconsistent — exactly the corruption that guard's
    # comment warns about, reached a different way. Reject a present-but-mismatched
    # `n_rows` loudly; keep the `len(rows)` default for payloads that omit it.
    # Coerce via `_require_int`, not a bare `int(...)`: a non-integral `2.7` used
    # to truncate to `2`, match `len(rows)` and load clean — the coercion in front
    # of this guard erasing the very corruption signal the guard is here to catch —
    # and an infinite `1e400` raised OverflowError past the CLI's exit-2 translation
    # (#190).
    if "n_rows" in payload:
        _check_n_rows(payload["n_rows"], len(rows))
    # `mean_score` is load-bearing: `diff_runs` computes `mean_delta` directly
    # off it (current - baseline), and `RunResult.to_json` always emits it. A
    # silent `.get("mean_score", 0.0)` made an absent field indistinguishable
    # from a genuine 0.0 run, so a corrupt/incompatible payload silently turned
    # an improvement into a fabricated regression (or masked a real one) in the
    # CI gate and PR comment. Fail loud instead, matching the duplicate-id guard
    # above and the required top-level fields read by bracket access.
    if "mean_score" not in payload:
        raise ValueError(
            "required field 'mean_score' missing from run JSON; RunResult.to_json "
            "always emits it, so its absence signals a corrupt or incompatible "
            "payload — refusing to default it to 0.0, which would silently corrupt "
            "the mean_delta diff_runs computes"
        )
    mean_score = _checked_mean_score(payload["mean_score"])
    # `mean_score` feeds `diff_runs`' `mean_delta` (current - baseline) directly;
    # a non-finite value (parseable from a raw NaN/Infinity JSON token) propagates
    # NaN into the summary the PR comment renders and the dashboard reads. Reject
    # it loudly, same finiteness contract as the per-row scores above.
    # `run_id` is required (bracket access → KeyError → exit 2 when missing), but
    # a present-but-null value passed straight through to `StoredRun.run_id`, then
    # to `DeltaReport.current_run_id`, where `render_delta_ascii`/`render_delta_markdown`
    # print it (the `[:8]` slice raised `TypeError` until #355 dropped it; the
    # markdown code span still raises `AttributeError`) at exit 1 — bypassing the
    # documented exit-2 clean-failure contract the CLI catch blocks honor for
    # ValueError/KeyError but not TypeError. Reject a non-string/empty run_id loudly,
    # same finiteness-style loader guard as `mean_score`/`n_rows` above.
    run_id = _checked_run_id(payload["run_id"])
    # `judge_kappa` is the one numeric field this loader read by a bare `.get()`,
    # skipping the `_require_number` + finiteness contract its siblings (`mean_score`,
    # `n_rows`, per-row `score`) all enforce. It is optional (`float | None`), so a
    # missing/null value stays None — but a present, non-null value must be a finite
    # number: a bool/string/container silently violated the `float | None` type
    # contract (bool slipped past #185's choke-point because it never called it),
    # and a NaN/Infinity token (round-tripped natively by `json.dumps`/`json.loads`)
    # egresses as an invalid bare `NaN` token in the run JSON `cli` re-emits — which
    # strict JSON parsers (the dashboard, `jq`, browser `JSON.parse`) reject. Same
    # finiteness rationale as the `mean_score` guard above, mirrored for the optional
    # `mean_delta` field in `DeltaReport.from_json`.
    judge_kappa_raw = _checked_judge_kappa(payload.get("judge_kappa"))
    return StoredRun(
        run_id=run_id,
        started_at=payload["started_at"],
        suite=payload["suite"],
        dataset_version=payload.get("dataset_version", ""),
        judge_model=payload.get("judge_model"),
        judge_kappa=judge_kappa_raw,
        mean_score=mean_score,
        n_rows=int(payload.get("n_rows", len(rows))),
        git_sha=payload.get("git_sha"),
        rows=rows,
    )


def render_run_json(result: RunResult) -> str:
    return json.dumps(result.to_json(), indent=2, sort_keys=True)
