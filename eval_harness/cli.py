"""`eval-harness` CLI entry point.

Public subcommands (issue #7 contract — `run / list / calibrate / diff`):
- `run` — score a dataset, persist the run, optionally diff against a baseline.
  Exits non-zero when any row regresses beyond `--threshold-drop`.
- `list` — show the most-recent N runs from the SQLite history. `--suite`
  filters, `--json` switches to machine output.
- `calibrate` — run the judge over `fixtures/calibration.jsonl` and write
  `docs/calibration_report.md`. Exits non-zero if Cohen's κ < threshold.
  `judge calibrate` remains as a hidden nested alias for backwards compat.
- `diff` — show the delta between two stored runs (SQLite-backed history).

Plus two consumer-workflow subcommands:
- `diff-json` — diff two `RunResult` JSON files without SQLite (D-010). Used
  by CI workflows where the action runner is ephemeral.
- `comment` — render a delta JSON as markdown and upsert it as a sticky
  comment on a PR (D-009).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from eval_harness.calibration import (
    calibrate,
    checked_threshold_kappa,
    load_calibration,
    render_report,
    validate_calibration,
)
from eval_harness.comment import (
    COMMENT_BODY_BUDGET,
    STICKY_MARKER,
    check_repo,
    render_delta_markdown,
    sticky_marker,
    upsert_sticky_comment,
)
from eval_harness.comparison import render_comparison
from eval_harness.dataset import DatasetLoadError, load_jsonl, validate_dataset
from eval_harness.io_utils import (
    atomic_write_text,
    check_writable,
    find_unencodable,
    loads_json,
    names_stdout,
    run_guarding_stdout,
)
from eval_harness.judge import (
    AnthropicBackend,
    Judge,
    JudgeAuthError,
    JudgeBackendError,
    JudgeParseError,
    resolve_judge_model,
)
from eval_harness.runner import (
    DEFAULT_THRESHOLD_DROP,
    DatasetEchoSource,
    DeltaReport,
    RunSpec,
    _checked_threshold_drop,
    diff_runs,
    load_baseline,
    load_run_result_from_json,
    render_delta_ascii,
    render_run_json,
    run_suite,
)
from eval_harness.runs import (
    RunSummary,
    check_db,
    check_limit,
    connect,
    init_db_on,
    list_runs,
    read_run,
)

DEFAULT_DB_PATH = Path.home() / ".eval-harness" / "runs.db"


def _db_fail(path: object, err: Exception) -> int:
    """The ``--db`` seam's exit-2 line (#275).

    ``sqlite3.DatabaseError`` (not a database), ``OperationalError`` (a
    directory, an unreadable file) and the ``FileExistsError`` /
    ``NotADirectoryError`` from ``connect``'s ``mkdir`` (a parent that is a
    regular file) escaped ``run``, ``diff`` and ``list`` as raw tracebacks at
    exit 1, the code these subcommands use for "a row regressed".
    """
    return _fail(f"cannot use --db {path}: {err}")


def _fail(message: str) -> int:
    """Print a clean ``::error::`` line to stderr and return exit code 2.

    The read-side subcommands (``list`` / ``diff`` / ``diff-json`` /
    ``comment``) sit on top of the SQLite history, the run-JSON loader, and
    the delta loader — all of which raise data-layer exceptions
    (``ValueError`` / ``KeyError`` / ``FileNotFoundError`` / ``JSONDecodeError``)
    on bad input. Letting those escape as a raw traceback is a poor operator
    experience and breaks the CLI's ``0 = clean / 1 = findings|regression /
    2 = I/O or usage error`` exit contract — the same contract ``validate``
    (missing-file → 2) and ``run`` (``EmptyTagFilterError`` → 2) already honor.
    Translate them here so every subcommand fails uniformly (#104).
    """
    print(f"::error::{message}", file=sys.stderr)
    return 2


def _unencodable_judge_model(flag: str | None) -> str | None:
    """The #344 refusal for the judge model *as the backend will resolve it* (#407).

    #344 checked `run --model` only. The backend also takes its model from
    ``EVAL_HARNESS_JUDGE_MODEL`` when the flag is absent, and ``calibrate``
    had no check at all, so an argv or environment byte with no UTF-8
    encoding reached the SDK, which raised ``UnicodeEncodeError`` while
    encoding the first request -- a traceback at exit 1, the code both
    commands reserve for a finding. *flag* is the ``--model`` the operator
    passed (``None`` when absent). Resolved by `resolve_judge_model`, the
    backend's own rule, without building the backend: nothing is written
    and no optional extra is needed before the refusal.
    """
    model = resolve_judge_model(flag)
    bad = find_unencodable(model)
    if bad is None:
        return None
    source = "--model" if flag else "EVAL_HARNESS_JUDGE_MODEL"
    return (
        f"{source} {model!r} contains {bad[0]!r} at index {bad[1]}, which has no "
        "UTF-8 encoding; the judge request cannot send it"
    )


def _write_output(path: str, rendered: str) -> int | None:
    """Write ``rendered`` to ``path`` atomically, translating an ``OSError``
    to the clean ``::error::`` + exit-2 contract. Returns ``2`` on failure and
    ``None`` on success so callers can ``if (rc := _write_output(...)) is not
    None: return rc``.

    This is the write-seam sibling of ``_fail`` / #104: the read seams already
    translate I/O errors to exit 2, but every ``--out`` write site
    (``calibrate`` / ``run`` / ``diff`` / ``diff-json`` / ``list`` /
    ``validate``) called ``atomic_write_text`` bare, so an unwritable ``--out``
    (a directory, a read-only path, an unwritable parent) escaped as a raw
    ``OSError`` traceback at exit 1 — a poor operator experience that breaks the
    documented ``2 = I/O or usage error`` contract exactly as #104 describes.

    ``atomic_write_text`` raises exactly two things, and for a while this
    translated one of them (#217). ``UnicodeEncodeError`` is a ``ValueError``,
    *not* an ``OSError``, so content the target encoding cannot represent — a
    lone surrogate reaching a renderer — still escaped as a raw traceback at
    exit 1. That is the same asymmetry ``_run_validate`` already names on the
    **read** side ("a ``ValueError`` subclass, NOT an ``OSError``, which the
    narrow catches above miss"); the write side never got the matching arm.

    Reachable with no judge and no API key: ``load_run_result_from_json`` reads
    the run-JSON artifact the Action uploads and downloads, and nothing on that
    path checks representability. Measured on two pure-ASCII run files whose
    ``example_id`` carries ``\\ud800``::

        diff-json --format markdown --out o.md   -> exit 1, UnicodeEncodeError
        diff-json --format ascii    --out o.txt  -> exit 1, UnicodeEncodeError
        diff-json --format json     --out o.json -> exit 1, clean (json.dumps
                                                    escapes it) — the *legitimate*
                                                    regression exit

    Two of three formats crashed, and the third exited 1 for the real reason, so
    from CI the crash and the regression were the same signal.

    This is the backstop, not the fix: the loaders (``dataset``, ``calibration``,
    ``drift``) reject unrepresentable input at the door, and this arm catches
    whatever reaches a writer by a road no loader guards.
    """
    try:
        atomic_write_text(path, rendered)
    except OSError as e:
        return _fail(f"failed to write {path}: {e}")
    except UnicodeEncodeError as e:
        # `e.object[e.start:e.end]` is itself unencodable, so it is reported via
        # `ascii()` — interpolating it verbatim would make this error path die
        # the same way the write just did, on the way to stderr. Same reasoning
        # as `io_utils._safe_path_segment`.
        offender = ascii(e.object[e.start : e.end])
        return _fail(
            f"failed to write {path}: rendered output is not encodable as UTF-8 "
            f"({offender} at position {e.start}); a lone surrogate is legal JSON "
            "escape syntax but has no UTF-8 encoding, so it survives every load "
            "and fails at the write"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. A stdout its consumer has closed is exit 2, for every subcommand (#485)."""
    return run_guarding_stdout(lambda: _main(argv))


def _main(argv: list[str] | None) -> int:
    # `judge calibrate ...` is a backwards-compat alias for `calibrate ...`.
    # Rewrite the argv before argparse sees it so the alias resolves to the
    # canonical subcommand without registering a visible `judge` subparser
    # (which would clutter `eval-harness --help` and contradict the issue
    # #7 contract of `run / list / calibrate / diff` as the public surface).
    # Older scripts that already invoke `eval-harness judge calibrate ...`
    # keep working unchanged.
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) >= 2 and argv[0] == "judge" and argv[1] == "calibrate":
        argv = ["calibrate", *argv[2:]]

    parser = _build_parser()
    args = parser.parse_args(argv)
    # The `judge calibrate` legacy alias is normalized to `calibrate` by the
    # argv-rewrite above, so `args.command` is never "judge" (no `judge`
    # subparser is registered under dest="command"). The dispatch falls
    # through to the canonical `calibrate` branch below — see #105.
    if args.command == "calibrate":
        return _run_calibrate(args)
    if args.command == "run":
        return _run_run(args)
    if args.command == "list":
        return _run_list(args)
    if args.command == "diff":
        return _run_diff(args)
    if args.command == "diff-json":
        return _run_diff_json(args)
    if args.command == "comment":
        return _run_comment(args)
    if args.command == "drift":
        return _run_drift(args)
    if args.command == "validate":
        return _run_validate(args)
    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-harness", description="Reusable LLM eval framework."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Top-level `calibrate` — equivalent to `judge calibrate`. The judge-
    # nested form stays as a hidden alias for backwards compat with scripts
    # that already invoke it. Issue #7 asks for `run/list/calibrate/diff`
    # as the public surface; this brings the CLI tree in line.
    calibrate_p = sub.add_parser(
        "calibrate", help="Run the judge over the calibration set and write the report."
    )
    _add_calibrate_args(calibrate_p)

    # List recent runs from the SQLite history (#7).
    list_p = sub.add_parser("list", help="Show the most recent runs from the SQLite history.")
    list_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite path for run history.")
    list_p.add_argument(
        "--limit", type=int, default=20, help="Maximum number of runs to show (default 20)."
    )
    list_p.add_argument("--suite", default=None, help="Filter by suite name (default: all suites).")
    list_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a JSON array instead of the human-readable text table.",
    )
    list_p.add_argument(
        "--out",
        default=None,
        help=(
            "Write the rendered output to this path instead of stdout. Parent dirs "
            "are auto-created. Parity with `run --out`, `diff --out`, `diff-json --out`."
        ),
    )

    run_p = sub.add_parser(
        "run", help="Score a dataset, persist the run, optionally diff a baseline."
    )
    run_p.add_argument("--suite", required=True, help="Suite name used to group runs.")
    run_p.add_argument("--dataset", required=True, help="Path to a JSONL dataset.")
    run_p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite path for run history.")
    run_p.add_argument("--model", default=None, help="Override the judge model id.")
    run_p.add_argument("--answer-source", choices=["dataset_echo"], default="dataset_echo")
    run_p.add_argument(
        "--baseline",
        default=None,
        help="Baseline run_id to diff against (default: latest run of the same suite).",
    )
    run_p.add_argument("--threshold-drop", type=float, default=DEFAULT_THRESHOLD_DROP)
    run_p.add_argument("--out", default=None, help="Write the JSON run result to this path.")
    run_p.add_argument(
        "--no-diff", action="store_true", help="Skip the baseline diff even if a prior run exists."
    )
    run_p.add_argument(
        "--tags",
        default=None,
        help=(
            "Comma-separated tag filter (any-of / set-union semantics). "
            "Example: `--tags geography,history`. Default: score every row."
        ),
    )

    diff_p = sub.add_parser("diff", help="Show the delta between two stored runs.")
    diff_p.add_argument("--current", required=True)
    diff_p.add_argument("--baseline", required=True)
    diff_p.add_argument("--db", default=str(DEFAULT_DB_PATH))
    diff_p.add_argument("--threshold-drop", type=float, default=DEFAULT_THRESHOLD_DROP)
    diff_p.add_argument("--format", choices=["ascii", "json", "markdown"], default="ascii")
    diff_p.add_argument(
        "--out", default=None, help="Write the rendered delta to this path (otherwise stdout)."
    )

    # `diff-json` is SQLite-free: takes two RunResult JSON files (the format
    # `eval-harness run --out` writes) and emits a DeltaReport JSON, ascii
    # table, or markdown. Used by CI where the action runner is ephemeral.
    diff_json_p = sub.add_parser(
        "diff-json", help="Diff two RunResult JSON files; no SQLite needed."
    )
    diff_json_p.add_argument("--current", required=True, help="Path to current RunResult JSON.")
    diff_json_p.add_argument("--baseline", required=True, help="Path to baseline RunResult JSON.")
    diff_json_p.add_argument("--threshold-drop", type=float, default=DEFAULT_THRESHOLD_DROP)
    diff_json_p.add_argument("--format", choices=["ascii", "json", "markdown"], default="json")
    diff_json_p.add_argument(
        "--out", default=None, help="Write the rendered delta to this path (otherwise stdout)."
    )

    # `comment` upserts a sticky comment on a PR. `--delta-json` is the
    # output of `diff-json --format json`.
    comment_p = sub.add_parser("comment", help="Upsert a sticky PR comment from a delta JSON.")
    comment_p.add_argument("--repo", required=True, help='GitHub repo in "owner/name" form.')
    comment_p.add_argument("--pr", required=True, type=int, help="PR number to comment on.")
    comment_p.add_argument("--delta-json", required=True, help="Path to a DeltaReport JSON.")
    comment_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Render and print the markdown without calling the GitHub API.",
    )

    # `validate` lints a JSONL golden dataset without spending judge
    # tokens (#56). `--calibration` routes to the calibration-schema
    # validator (#58) — same ValidationReport shape so JSON consumers and
    # CI exit codes are uniform across kinds.
    validate_p = sub.add_parser(
        "validate",
        help="Lint a JSONL golden dataset (or --calibration set); report every malformed row in one pass.",
    )
    validate_p.add_argument("dataset", help="Path to a JSONL dataset.")
    validate_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the report as JSON instead of the human-readable summary.",
    )
    validate_p.add_argument(
        "--calibration",
        action="store_true",
        help="Treat the file as a calibration JSONL (human_score/prompt/response/rubric schema).",
    )
    validate_p.add_argument(
        "--out",
        default=None,
        help=(
            "Write the rendered output to this path instead of stdout. Parent dirs "
            "are auto-created. Parity with `run --out`, `list --out`, `diff --out`, "
            "`diff-json --out`. Findings still print to stderr in human-readable mode "
            "even when --out is set, so the operator's diagnostic channel is preserved."
        ),
    )

    # `drift` measures distribution drift between a golden set and a
    # candidate sample of production inputs (#4).
    drift_p = sub.add_parser(
        "drift",
        help="Measure distribution drift on length / embedding / judge axes; write an HTML report.",
    )
    drift_p.add_argument("--golden", required=True, help="Path to golden JSONL of inputs.")
    drift_p.add_argument("--candidate", required=True, help="Path to candidate JSONL of inputs.")
    drift_p.add_argument("--output", required=True, help="Output HTML report path.")
    drift_p.add_argument(
        "--judge-stub",
        action="store_true",
        help="Use the deterministic word-count judge stub (hermetic CI / smoke).",
    )
    drift_p.add_argument(
        "--cluster-k", type=int, default=8, help="K-means cluster count (default: 8)."
    )

    return parser


def _run_drift(args: argparse.Namespace) -> int:
    """Delegate to the drift module's CLI implementation."""
    from eval_harness.drift import cli as drift_cli

    drift_argv = [
        "--golden",
        args.golden,
        "--candidate",
        args.candidate,
        "--output",
        args.output,
        "--cluster-k",
        str(args.cluster_k),
    ]
    if args.judge_stub:
        drift_argv.append("--judge-stub")
    return drift_cli(drift_argv)


def _add_calibrate_args(parser: argparse.ArgumentParser) -> None:
    """Shared `--calibration / --report / --model / --threshold-kappa` set.

    Used by both `judge calibrate` (legacy nested form) and the top-level
    `calibrate` subcommand (#7) so the two surfaces stay in sync.
    """
    parser.add_argument("--calibration", default="fixtures/calibration.jsonl")
    parser.add_argument("--report", default="docs/calibration_report.md")
    parser.add_argument("--model", default=None)
    parser.add_argument("--threshold-kappa", type=float, default=0.6)


def _run_calibrate(args: argparse.Namespace) -> int:
    # `load_calibration` runs before the judge backend is constructed, and it
    # raises on bad input: FileNotFoundError/OSError (missing/unreadable file)
    # and CalibrationLoadError (a ValueError subclass — blank line, malformed
    # JSON, duplicate id, schema violation). Left untranslated those escaped as
    # a raw traceback at exit 1, breaking the `0 = clean / 1 = findings /
    # 2 = I/O or usage error` contract the sibling subcommands honor — calibrate
    # was the last subcommand left out of the #104/#110/#116/#122/#124 sweep.
    # Map them to exit 2 here. Note exit 1 is reserved for the legitimate
    # "Cohen's κ < threshold" findings outcome below, so a load/usage failure
    # must be 2, not 1. Scope is the load seam only, mirroring `_run_validate`.
    try:
        rows = load_calibration(args.calibration)
    except (FileNotFoundError, OSError) as e:
        return _fail(f"calibration not found: {e}")
    except ValueError as e:
        return _fail(str(e))
    # Empty-but-valid file (#128): load_calibration returns [] cleanly, so the
    # catch above does not fire. Downstream, `calibrate(judge, [])` raises
    # ValueError("no rows to calibrate against") (exit 1, raw traceback), and in
    # a minimal install AnthropicBackend(...) raises ImportError first — both
    # break the `2 = usage error` contract. Treat a zero-row set as a usage
    # error here, before the backend is built, so it stays hermetic (no `judge`
    # extra / API key needed) and reports exit 2 with a clean ::error:: line.
    if not rows:
        return _fail(f"no rows to calibrate against in {args.calibration}")
    # The gate, before any judge call (#342): it was checked only by
    # `render_report`, after every row had been scored, and its ValueError
    # escaped at exit 1 -- this command's "kappa below threshold" code.
    try:
        # The checked value replaces the parsed one: it is `-0` read as `0`,
        # which the report and the `::error::` annotation below both print (#416).
        args.threshold_kappa = checked_threshold_kappa(args.threshold_kappa)
    except ValueError as e:
        return _fail(f"--threshold-kappa: {e}")
    # The judge model as the backend will resolve it, before any judge call
    # (#407): `--model` or `EVAL_HARNESS_JUDGE_MODEL` with no UTF-8 encoding
    # crashed the SDK's request encoder at exit 1, the "kappa below" code.
    if (message := _unencodable_judge_model(args.model)) is not None:
        return _fail(message)
    # `--report` is written after the judge has scored every row; an unwritable
    # path used to cost the whole calibration run and then fail (#287).
    try:
        check_writable(args.report)
    except OSError as e:
        return _fail(f"failed to write {args.report}: {e}")
    # `AnthropicBackend.__init__` imports `anthropic`, so in a minimal install
    # (CI installs `.[dev]`, not `[judge]`) it raises `ImportError` right here.
    # The zero-row guard above already argues that this "breaks the `2 = usage
    # error` contract" — and then only sidestepped it for the one path where
    # the backend is never built. With rows present the same `ImportError`
    # escaped as a raw traceback at exit 1 (#218). A missing optional extra is
    # the definition of a usage error; translate it at the construction site.
    try:
        backend = AnthropicBackend(model=args.model)
    except (ImportError, JudgeAuthError) as e:
        # JudgeAuthError: the SDK client could not be built (#338).
        return _fail(str(e))
    judge = Judge(backend=backend)
    try:
        result = calibrate(judge, rows)
    except JudgeAuthError as e:
        # The SDK resolves credentials lazily, so a missing/invalid key does
        # not surface until the first judge call — as a bare `TypeError` from
        # header-building, which is not a `ValueError` and so escaped every
        # translation above as a raw traceback at exit 1 (#194). Same seam,
        # same treatment as `run` below.
        return _fail(str(e))
    except JudgeParseError as e:
        # A judge that answered in the wrong format took no measurement. Exit 1
        # here means "Cohen's κ below threshold", so leaking this as a
        # traceback reported a *format* failure to CI as a *calibration*
        # failure — the one outcome an operator would act on by retraining the
        # judge rather than fixing the response shape (#218). `JudgeAuthError`
        # was the only judge-layer exception either seam translated; being a
        # `ValueError` subclass never routed anything here, because neither
        # seam has an `except ValueError` arm.
        return _fail(f"judge did not return a usable verdict: {e}")
    except JudgeBackendError as e:
        # The last judge-layer class still escaping this seam (#220, D-020).
        # Exit 1 here means "Cohen's κ below threshold" — a *measured*
        # calibration result — so a 400 or a retry-exhausted 429 landing there
        # told CI the judge disagrees with the human labels when in fact no
        # labels were compared at all. `JudgeBackendError` already carries the
        # retryable/not distinction in its message, so this arm adds no prefix
        # of its own.
        return _fail(str(e))

    report = render_report(result, judge_model=backend.model, threshold_kappa=args.threshold_kappa)
    if (rc := _write_output(args.report, report)) is not None:
        return rc

    # With `--report /dev/stdout` the report is on stdout, so these two lines
    # would be appended to it (#483); they go to stderr in that case only.
    status = sys.stderr if names_stdout(args.report) else sys.stdout
    print(
        f"calibration: n={result.n} kappa={result.cohens_kappa:.3f} "
        f"pearson_r={result.pearson_r:.3f}",
        file=status,
    )
    print(f"report written to {args.report}", file=status)

    if result.cohens_kappa < args.threshold_kappa:
        # `.3f` on κ against an *unformatted* threshold made this annotation read
        # as false rather than merely ambiguous: at κ=0.5996 against a threshold
        # of 0.6 it printed "Cohen's κ 0.600 < threshold 0.6", and `0.600 < 0.6`
        # is False as written. Mixed precision is the worse half of #252's class,
        # and this string is a `::error::` annotation on the PR check -- the
        # surface this repo's CI story is built on.
        # `exact_other` because the threshold here is `--threshold-kappa` as the
        # operator typed it. Without it this annotation names a threshold the
        # run was not gated at (#257).
        rendered_kappa, rendered_threshold = render_comparison(
            result.cohens_kappa, args.threshold_kappa, exact_other=True
        )
        print(
            f"::error::Cohen's κ {rendered_kappa} < threshold {rendered_threshold}; "
            "judge is no longer calibrated to the human-labeled set",
            file=sys.stderr,
        )
        return 1
    return 0


def _make_answer_source(name: str):
    if name == "dataset_echo":
        return DatasetEchoSource()
    raise ValueError(f"unknown answer source: {name}")  # pragma: no cover - argparse rejects first


def _parse_tags_arg(raw: str | None) -> tuple[str, ...]:
    """Parse `--tags a,b,c` into a tuple. Whitespace tolerated; empty tokens dropped.

    Returns `()` when the flag is absent or only whitespace/commas — the runner
    treats `()` as "no filter", which is the default behavior.
    """
    if raw is None:
        return ()
    parts = [t.strip() for t in raw.split(",")]
    return tuple(t for t in parts if t)


def _run_run(args: argparse.Namespace) -> int:
    from eval_harness.runner import EmptyTagFilterError

    # Validate the operator-supplied --dataset BEFORE constructing the judge
    # backend, so a missing/unreadable/malformed dataset reports exit 2
    # hermetically — matching the `validate` sibling and the `0 = clean /
    # 1 = findings / 2 = I/O or usage error` contract `_fail` documents. `run`
    # was the one input seam the #104/#110/#116/#122/#124 exit-code sweep left
    # with only the EmptyTagFilterError guard, so a bad dataset escaped as a raw
    # traceback at exit 1. Order matters: AnthropicBackend imports `anthropic`
    # at construction, so building it first would mask the dataset error with an
    # ImportError in a minimal (no `judge` extra) install — hence the
    # load-before-backend ordering `_run_calibrate` also uses. `load_jsonl` is
    # the same loader `run_suite` uses downstream (runner._load).
    #
    # `--suite` and `--model` are stored in the run record, and a non-UTF-8
    # argv byte arrives as a lone surrogate (`\xff` -> '\udcff') that the
    # SQLite insert refuses -- after every row had been judged, as a traceback
    # at exit 1 (#344). Refused first, by the #215 helper.
    for flag, value in (("--suite", args.suite), ("--model", args.model)):
        bad = find_unencodable(value) if isinstance(value, str) else None
        if bad is not None:
            return _fail(
                f"{flag} {value!r} contains {bad[0]!r} at index {bad[1]}, which has no "
                "UTF-8 encoding; the run record cannot store it"
            )
    # That loop reads the flag; the backend falls back to
    # `EVAL_HARNESS_JUDGE_MODEL`, which reached the SDK unchecked (#407).
    if (message := _unencodable_judge_model(args.model)) is not None:
        return _fail(message)
    try:
        list(load_jsonl(args.dataset))
    except FileNotFoundError as e:
        return _fail(f"dataset not found: {e}")
    except OSError as e:
        return _fail(f"failed to read dataset {args.dataset}: {e}")
    except UnicodeDecodeError as e:
        # load_jsonl decodes lazily while iterating the file handle, outside the
        # per-row json.loads try. A non-UTF-8 byte raises UnicodeDecodeError (a
        # ValueError subclass, NOT an OSError and NOT a DatasetLoadError), which
        # the catches here miss — so it escaped as a raw traceback at exit 1.
        return _fail(f"failed to read dataset {args.dataset}: not valid UTF-8: {e}")
    except DatasetLoadError as e:
        return _fail(str(e))

    # The database too, and before the backend (#275): `run_suite` opened it
    # only after scoring every row, so a bad `--db` cost a judge call per row
    # and then crashed at exit 1. `run_suite` now checks it first as well; this
    # one is what turns the failure into the CLI's exit-2 line.
    try:
        check_db(args.db)
    except (sqlite3.Error, OSError) as e:
        return _db_fail(args.db, e)
    # The other output written after the paid loop (#287): the scores reach the
    # database, but the run JSON the Action's comment step reads did not, and
    # the command exited 2 having paid for every row.
    if args.out:
        try:
            check_writable(args.out)
        except OSError as e:
            return _fail(f"failed to write {args.out}: {e}")

    # And the two INPUTS the post-run diff reads (#301). #275 and #287 moved
    # the outputs ahead of the paid loop; `--threshold-drop` and `--baseline`
    # were still checked only inside the diff, after every row was scored and
    # the run SAVED. The command exited 2, but the saved run became the suite's
    # latest -- the next run's default baseline -- so after fixing a typo'd
    # `--threshold-drop -0.1`, a 0.9 -> 0.2 drop diffed against the rejected
    # 0.2 run and passed the gate at exit 0. The value's domain is checked even
    # under --no-diff: a usage error does not depend on whether it is used.
    try:
        _checked_threshold_drop(args.threshold_drop)
    except ValueError as e:
        return _fail(str(e))
    if args.baseline is not None and not args.no_diff:
        try:
            with connect(args.db) as conn:
                init_db_on(conn)
                stored_baseline = read_run(conn, args.baseline)
        except KeyError as e:
            return _fail(e.args[0] if e.args else str(e))
        except (sqlite3.Error, OSError) as e:
            return _db_fail(args.db, e)
        # An id that exists but belongs to another suite (#346) is the same
        # trap: `diff_runs` refuses it only after the run is paid for and
        # saved. `list` shows every suite's runs in one table, so pasting the
        # wrong suite's id is the likely slip. Same wording as `diff_runs`.
        if stored_baseline.suite != args.suite:
            return _fail(
                f"cannot diff across suites: current={args.suite} baseline={stored_baseline.suite}"
            )

    # Same construction-time `ImportError` as `_run_calibrate`. The comment on
    # the dataset-load seam above already reasons about this exception — it is
    # why the dataset is validated *first* — and then let it escape once the
    # dataset was valid (#218).
    try:
        backend = AnthropicBackend(model=args.model)
    except (ImportError, JudgeAuthError) as e:
        # JudgeAuthError: the SDK client could not be built (#338).
        return _fail(str(e))
    judge = Judge(backend=backend)
    spec = RunSpec(
        suite=args.suite,
        dataset_path=args.dataset,
        judge=judge,
        answer_source=_make_answer_source(args.answer_source),
        judge_model=backend.model,
        tags=_parse_tags_arg(args.tags),
    )
    try:
        result = run_suite(spec, db_path=args.db)
    except JudgeAuthError as e:
        # Every other operator misconfiguration `run` can hit already exits 2
        # with a clean ::error:: line — missing dataset, unreadable dataset,
        # non-UTF-8 bytes, a malformed row, a zero-match --tags filter. A
        # missing or invalid API key was the sole exception, and the most
        # likely one: the SDK resolves credentials lazily, so it surfaced four
        # frames deep on the first row as a bare `TypeError` — not a
        # `ValueError`, so past every catch here — at exit 1 (#194).
        return _fail(str(e))
    except JudgeParseError as e:
        # Sibling of the `calibrate` arm (#218). On this path exit 1 means "a
        # row regressed past --threshold-drop", so an unparseable judge
        # response was reported to CI as a quality regression. `run_suite`
        # names the failing example id, which the parser cannot.
        return _fail(f"judge did not return a usable verdict: {e}")
    except JudgeBackendError as e:
        # Sibling of the `calibrate` arm (#220, D-020). Exit 1 on this path
        # means "a row regressed past --threshold-drop", so an outage was
        # reported as a quality regression — the one reading that sends an
        # operator to look at their prompts instead of at the API status page.
        return _fail(str(e))
    except EmptyTagFilterError as e:
        # Silent-empty-run is the worst failure mode; surface the requested
        # tags and the dataset's tag inventory so the operator can self-correct.
        print(
            f"::error::--tags {list(e.requested)} matched zero rows in "
            f"{e.dataset_path}. Available tags: {e.inventory}",
            file=sys.stderr,
        )
        return 2
    json_text = render_run_json(result)
    if args.out:
        if (rc := _write_output(args.out, json_text)) is not None:
            return rc
    else:
        print(json_text)

    print(
        f"run {result.run_id} suite={result.suite} n={result.n_rows} mean={result.mean_score:.3f}",
        file=sys.stderr,
    )

    if args.no_diff:
        return 0
    try:
        with connect(args.db) as conn:
            init_db_on(conn)
            baseline = load_baseline(conn, args.suite, args.baseline, exclude_run_id=result.run_id)
            if baseline is None:
                return 0
            current_stored = read_run(conn, result.run_id)
            report = diff_runs(current_stored, baseline, threshold_drop=args.threshold_drop)
    except KeyError as e:
        # An explicit --baseline that doesn't exist routes through load_baseline
        # -> read_run, which raises KeyError("no run with id 'x'"). The sibling
        # `diff` already translates this to exit 2; `run` must honor the same
        # contract instead of leaking a traceback — the KeyError half of the
        # #110 exit-code fix on this path. read_run's message is already specific.
        return _fail(e.args[0] if e.args else str(e))
    except ValueError as e:
        # An invalid --threshold-drop (negative/NaN/Inf) is a usage error, not a
        # crash: diff_runs is the single-source validator and `_run_diff` /
        # `_run_diff_json` already translate its ValueError to exit 2 via _fail.
        # `run` must honor the same contract instead of leaking a traceback (#110).
        return _fail(str(e))
    except (sqlite3.Error, OSError) as e:
        return _db_fail(args.db, e)
    print(render_delta_ascii(report), file=sys.stderr)
    return 1 if report.summary["n_flagged"] > 0 else 0


def _run_diff(args: argparse.Namespace) -> int:
    # `diff` only reads, so a `--db` that does not exist has no runs to diff.
    # `connect` would `mkdir -p` the parent and `init_db_on` would write the
    # schema, so a typo'd path left a new empty database behind before
    # "no run with id" was reported (#323). `list` already refuses to create
    # one; this is the same rule for `diff`.
    if not Path(args.db).exists():
        return _fail(f"cannot use --db {args.db}: no database at that path")
    try:
        with connect(args.db) as conn:
            init_db_on(conn)
            # `read_run` raises KeyError on an unknown run id; `diff_runs` raises
            # ValueError on a cross-suite diff or a non-finite/negative threshold.
            current = read_run(conn, args.current)
            baseline = read_run(conn, args.baseline)
            report = diff_runs(current, baseline, threshold_drop=args.threshold_drop)
    except (sqlite3.Error, OSError) as e:
        return _db_fail(args.db, e)
    except KeyError as e:
        # read_run's KeyError message is already specific ("no run with id 'x'").
        return _fail(e.args[0] if e.args else str(e))
    except ValueError as e:
        return _fail(str(e))
    if args.format == "json":
        rendered = json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n"
    elif args.format == "markdown":
        rendered = render_delta_markdown(report)
    else:
        rendered = render_delta_ascii(report) + "\n"
    if args.out:
        if (rc := _write_output(args.out, rendered)) is not None:
            return rc
    else:
        print(rendered, end="")
    return 1 if report.summary["n_flagged"] > 0 else 0


def _run_diff_json(args: argparse.Namespace) -> int:
    try:
        # load_run_result_from_json: FileNotFoundError/OSError (missing/unreadable
        # file), json.JSONDecodeError (malformed JSON), ValueError (corrupt
        # payload — non-finite score, n_rows mismatch, missing mean_score),
        # KeyError (missing required per-row field). diff_runs: ValueError
        # (cross-suite / bad threshold).
        current = load_run_result_from_json(args.current)
        baseline = load_run_result_from_json(args.baseline)
        report = diff_runs(current, baseline, threshold_drop=args.threshold_drop)
    except (FileNotFoundError, OSError) as e:
        return _fail(f"could not read run JSON: {e}")
    except json.JSONDecodeError as e:
        return _fail(f"invalid run JSON: {e}")
    except KeyError as e:
        return _fail(f"run JSON missing required field: {e.args[0] if e.args else e}")
    except ValueError as e:
        return _fail(str(e))
    if args.format == "json":
        rendered = json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n"
    elif args.format == "markdown":
        rendered = render_delta_markdown(report)
    else:
        rendered = render_delta_ascii(report)
    if args.out:
        if (rc := _write_output(args.out, rendered)) is not None:
            return rc
    else:
        print(rendered, end="")
    return 1 if report.summary["n_flagged"] > 0 else 0


def _run_comment(args: argparse.Namespace) -> int:
    # Before the delta JSON is read: a malformed `--repo` is a usage error,
    # not the InvalidURL/UnicodeEncodeError traceback at exit 1 that
    # http.client raised while building the request line (#394).
    try:
        check_repo(args.repo)
    except ValueError as e:
        return _fail(str(e))
    # The delta JSON written by `diff-json --format json` is the
    # DeltaReport.to_json() shape; DeltaReport.from_json (#68) is the
    # inverse — same defaulting semantics the prior SimpleNamespace
    # shim used, now expressed on the dataclass itself so the renderer
    # gets a properly-typed instance.
    try:
        # read_text: FileNotFoundError/OSError; json.loads: JSONDecodeError;
        # DeltaReport.from_json: ValueError (non-finite threshold/mean_delta) and
        # KeyError (per-row example_id/status missing).
        raw = Path(args.delta_json).read_text(encoding="utf-8")
        payload = loads_json(raw)
        report = DeltaReport.from_json(payload)
    except (FileNotFoundError, OSError) as e:
        return _fail(f"could not read delta JSON: {e}")
    except json.JSONDecodeError as e:
        return _fail(f"invalid delta JSON: {e}")
    except KeyError as e:
        return _fail(f"delta JSON missing required field: {e.args[0] if e.args else e}")
    except ValueError as e:
        return _fail(str(e))
    # Capped to what GitHub will accept (#312); `--dry-run` prints the same
    # body that would be posted.
    body = render_delta_markdown(report, max_bytes=COMMENT_BODY_BUDGET)
    if args.dry_run:
        print(body, end="")
        return 0
    try:
        # One comment per suite (#455). A comment posted before the marker named
        # its suite is taken over by the first suite to post, not left stale.
        comment_id = upsert_sticky_comment(
            args.repo,
            args.pr,
            body,
            marker=sticky_marker(report.suite),
            legacy_marker=STICKY_MARKER,
        )
    except RuntimeError as e:
        # A missing GITHUB_TOKEN/GH_TOKEN (_resolve_token) and any failed GitHub
        # API request (_do_request: an HTTP error, a connection error or timeout,
        # or a body that is not JSON -- #303) all raise RuntimeError — pure usage / I-O
        # failures, not crashes. This call sits outside the delta-load try above,
        # so the RuntimeError otherwise escaped as a raw traceback at exit 1,
        # breaking the `0 = clean / 1 = findings / 2 = I/O or usage error`
        # contract that the read-side subcommands already honor (#104/#110/#116/
        # #122). Translate it here, same as the delta-load catch (#124).
        return _fail(str(e))
    print(f"upserted sticky comment id={comment_id} on {args.repo}#{args.pr}", file=sys.stderr)
    return 0


def _run_list(args: argparse.Namespace) -> int:
    """List recent runs from the SQLite history.

    Default output is a fixed-width text table sized to the longest
    run_id present; ``--json`` emits a JSON array instead. An empty DB
    is not an error — emits "no runs" (text) or "[]" (json) and exits 0.

    ``--out PATH`` writes the rendered output to a file (parent dirs
    auto-created) and prints nothing to stdout — parity with ``run``,
    ``diff``, ``diff-json``.
    """
    db_path = Path(args.db)
    # Before the missing-database answer below, which never reaches
    # `list_runs`: a bad `--limit` exited 0 with "no runs" there and 2 only
    # once a database existed (#325).
    try:
        check_limit(args.limit)
    except ValueError as e:
        return _fail(str(e))
    if not db_path.exists():
        # No DB on disk yet — equivalent to no runs. Don't auto-create
        # here (init_db is what `run` does); avoid the side effect.
        rendered = "[]\n" if args.as_json else f"# no runs (no database at {db_path})\n"
        if (rc := _emit_list_output(rendered, args.out)) is not None:
            return rc
        return 0

    try:
        with connect(db_path) as conn:
            init_db_on(conn)  # idempotent; safe even if the file already has the schema
            # list_runs raises ValueError on a non-positive / non-int --limit.
            runs = list_runs(conn, limit=args.limit, suite=args.suite)
    except ValueError as e:
        return _fail(str(e))
    except (sqlite3.Error, OSError) as e:
        return _db_fail(db_path, e)

    if args.as_json:
        rendered = json.dumps([_run_summary_to_json(r) for r in runs], indent=2) + "\n"
        if (rc := _emit_list_output(rendered, args.out)) is not None:
            return rc
        return 0

    if not runs:
        if args.suite is not None:
            rendered = f"# no runs for suite {args.suite!r}\n"
        else:
            rendered = "# no runs\n"
        if (rc := _emit_list_output(rendered, args.out)) is not None:
            return rc
        return 0

    if (rc := _emit_list_output(_render_runs_table(runs) + "\n", args.out)) is not None:
        return rc
    return 0


def _emit_list_output(rendered: str, out: str | None) -> int | None:
    """Write a `list`-rendered string to ``out`` (with mkdir -p) or stdout.

    Mirrors the sink-decision shape of ``_run_diff`` / ``_run_diff_json``
    so all four subcommands route output identically. ``--out`` is silent
    on stdout; stdout-only mode prints without the trailing newline since
    the renderer already adds one. Returns the exit-2 code from
    ``_write_output`` if the write fails, else ``None``.
    """
    if out:
        return _write_output(out, rendered)
    print(rendered, end="")
    return None


def _run_summary_to_json(r: RunSummary) -> dict[str, object]:
    return {
        "run_id": r.run_id,
        "started_at": r.started_at,
        "suite": r.suite,
        "dataset_version": r.dataset_version,
        "judge_model": r.judge_model,
        "judge_kappa": r.judge_kappa,
        "mean_score": r.mean_score,
        "n_rows": r.n_rows,
        "git_sha": r.git_sha,
    }


def _render_runs_table(runs: list[RunSummary]) -> str:
    """Fixed-width text table for `eval-harness list` default output.

    Columns: started_at, run_id, suite, mean_score, n_rows, judge_model.
    Widths sized from the widest cell so the table fits whatever the actual
    history looks like.

    The run_id is printed whole (#348). It was cut to 12 characters plus
    an ellipsis, and `diff --current/--baseline` and `run --baseline` match
    an id exactly, so an id copied from this table was refused with
    "no run with id".
    """
    rows = [
        [
            r.started_at,
            r.run_id,
            r.suite,
            f"{r.mean_score:.3f}",
            str(r.n_rows),
            r.judge_model or "-",
        ]
        for r in runs
    ]
    header = ["started_at", "run_id", "suite", "mean", "rows", "judge_model"]
    widths = [
        max(len(header[i]), max((len(row[i]) for row in rows), default=0))
        for i in range(len(header))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*header)]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def _run_validate(args: argparse.Namespace) -> int:
    """Lint a JSONL golden (or --calibration) dataset; exit 0 clean / 1 findings / 2 I/O error.

    The exit-code shape matches ``scripts/audit_phase_a.py`` in
    portfolio-ops so consumers can chain validators uniformly. The
    human-readable summary prints one line per finding followed by a
    one-line totals row; ``--json`` emits the full ``ValidationReport``
    dict for machine consumption. ``--calibration`` swaps the validator
    to ``validate_calibration`` so the calibration-side schema is the
    one being checked.
    """
    validator = validate_calibration if args.calibration else validate_dataset
    kind = "calibration" if args.calibration else "dataset"
    try:
        report = validator(args.dataset)
    except FileNotFoundError as e:
        print(f"::error::{kind} not found: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"::error::failed to read {kind} {args.dataset}: {e}", file=sys.stderr)
        return 2
    except UnicodeDecodeError as e:
        # The validators decode lazily while iterating the file handle, outside
        # the per-row json.loads try. A non-UTF-8 byte raises UnicodeDecodeError
        # (a ValueError subclass, NOT an OSError), which the narrow catches above
        # miss — so it escaped as a raw traceback at exit 1, breaking the
        # documented "0 clean / 1 findings / 2 I/O error" contract. A whole-file
        # decode failure is an I/O error (exit 2), not a per-row finding.
        print(
            f"::error::failed to read {kind} {args.dataset}: not valid UTF-8: {e}", file=sys.stderr
        )
        return 2

    if args.as_json:
        rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
    else:
        # Findings go to stderr regardless of --out so the operator's diagnostic
        # channel is preserved even when stdout is captured to a file. Same shape
        # as `list / diff / diff-json` --out behavior.
        for finding in report.findings:
            line_label = f"line {finding.line_no}" if finding.line_no else "file"
            print(f"{line_label} [{finding.code}]: {finding.reason}", file=sys.stderr)
        status = "ok" if report.ok else "fail"
        # Calibration has no `dataset_version`; show kind instead so the
        # totals row stays informative without the "(no valid rows)" noise.
        version = (
            "calibration" if args.calibration else (report.dataset_version or "(no valid rows)")
        )
        rendered = (
            f"{status}: {args.dataset} rows={report.n_rows} valid={report.n_valid} "
            f"findings={len(report.findings)} version={version}\n"
        )
    if args.out:
        if (rc := _write_output(args.out, rendered)) is not None:
            return rc
    else:
        print(rendered, end="")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())


# Re-export the sticky marker for tests that want to assert on it
# without importing the inner `comment` module path.
__all__ = ["main", "STICKY_MARKER"]
