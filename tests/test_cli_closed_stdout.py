"""A consumer that closed stdout early is one `::error::` line and exit 2 (#485).

`eval-harness diff-json ... | head -1` ended in a `BrokenPipeError`
traceback at exit 1, the code these commands reserve for a finding, while
the same bytes sent with `--out /dev/stdout` were an `::error::` line at
exit 2. Output small enough to sit in Python's buffer did not raise in the
command at all: the interpreter's flush at exit printed "Exception ignored"
and the process exited 120.

Each row below runs a command in a child process whose stdout is the write
end of a pipe with the read end ALREADY closed before the child starts. Every
write to such a pipe fails with `EPIPE` whatever its size, so no row depends
on how many bytes the host's pipe buffer holds. The two sizes of output still
take the two different paths inside Python (a `print` that raises, and a
buffer that fails only when it is flushed), because that boundary is Python's
own stream buffer and not the pipe's.

`run` and `calibrate` need a judge backend; the child swaps in one that
answers a fixed score, the way the in-process tests in this suite do.
"""

from __future__ import annotations

import argparse
import errno
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eval_harness import cli, io_utils

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures"
DATASET = FIXTURES / "sample_factuality_v1.jsonl"

CHILD_TIMEOUT = 120.0
STDOUT_ERROR = b"::error::failed to write to stdout"

FIXED_BACKEND_PROGRAM = """
import sys
from unittest.mock import patch
from eval_harness.cli import main


class FixedBackend:
    def __init__(self, model=None, max_tokens=512):
        self.model = model or "fixed"

    def complete(self, system, user):
        return "SCORE: 1.0\\nREASONING: ok\\n"


with patch("eval_harness.cli.AnthropicBackend", FixedBackend):
    raise SystemExit(main(sys.argv[1:]))
"""

PLAIN = [sys.executable, "-m", "eval_harness.cli"]
WITH_FIXED_BACKEND = [sys.executable, "-c", FIXED_BACKEND_PROGRAM]

child_process = pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")


def _run(argv: list[str], *, stdout: int = subprocess.PIPE) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        argv, stdout=stdout, stderr=subprocess.PIPE, timeout=CHILD_TIMEOUT, cwd=str(ROOT)
    )


def _run_with_stdout_closed(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Run *argv* with stdout on a pipe nobody can read from."""
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        return _run(argv, stdout=write_end)
    finally:
        os.close(write_end)


def _write_run_json(path: Path, n_rows: int) -> None:
    payload = json.loads((FIXTURES / "demo_baseline.json").read_text(encoding="utf-8"))
    payload["rows"] = [
        {"example_id": f"ex-{i:04d}", "score": 0.5, "reasoning": "r" * 40} for i in range(n_rows)
    ]
    payload["n_rows"] = n_rows
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[list[str], int]]:
    """name -> (argv, the exit code with a healthy stdout)."""
    tmp = tmp_path_factory.mktemp("closed-stdout")
    db = tmp / "history.db"
    run_argv = [*WITH_FIXED_BACKEND, "run", "--suite", "s", "--dataset", str(DATASET)]
    run_argv += ["--db", str(db)]

    run_ids = []
    for name in ("first", "second"):
        out = tmp / f"{name}.json"
        done = _run([*run_argv, "--out", str(out)])
        assert done.returncode == 0, done.stderr.decode()
        run_ids.append(json.loads(out.read_text(encoding="utf-8"))["run_id"])

    demo = ["--current", str(FIXTURES / "demo_current.json")]
    demo += ["--baseline", str(FIXTURES / "demo_baseline.json")]
    delta = tmp / "delta.json"
    done = _run([*PLAIN, "diff-json", *demo, "--out", str(delta)])
    assert done.returncode == 1, done.stderr.decode()  # the demo pair has a flagged row

    big = tmp / "big.json"
    _write_run_json(big, 600)

    drift_args = ["--golden", str(FIXTURES / "drift" / "golden_inputs.jsonl")]
    drift_args += ["--candidate", str(FIXTURES / "drift" / "shifted.jsonl"), "--judge-stub"]
    drift_args += ["--output", str(tmp / "drift.html")]

    return {
        "help": ([*PLAIN, "--help"], 0),
        "run": (run_argv, 0),
        "list": ([*PLAIN, "list", "--db", str(db)], 0),
        "diff": (
            [*PLAIN, "diff", "--db", str(db), "--current", run_ids[1], "--baseline", run_ids[0]],
            0,
        ),
        "diff-json": ([*PLAIN, "diff-json", *demo], 1),
        "diff-json-large": (
            [*PLAIN, "diff-json", "--current", str(big), "--baseline", str(big)],
            0,
        ),
        "comment": (
            [*PLAIN, "comment", "--repo", "o/n", "--pr", "1", "--delta-json", str(delta)]
            + ["--dry-run"],
            0,
        ),
        "validate": ([*PLAIN, "validate", str(DATASET)], 0),
        "calibrate": (
            [*WITH_FIXED_BACKEND, "calibrate", "--calibration", str(FIXTURES / "calibration.jsonl")]
            + ["--threshold-kappa=-1", "--report", str(tmp / "calibration.md")],
            0,
        ),
        "drift": ([*PLAIN, "drift", *drift_args], 0),
        "drift-module": ([sys.executable, "-m", "eval_harness.drift", *drift_args], 0),
    }


CASE_NAMES = [
    "help",
    "run",
    "list",
    "diff",
    "diff-json",
    "diff-json-large",
    "comment",
    "validate",
    "calibrate",
    "drift",
    "drift-module",
]


def test_the_case_table_matches_its_names(cases: dict[str, tuple[list[str], int]]) -> None:
    assert sorted(cases) == sorted(CASE_NAMES)


# --- the consumer closed stdout: one error line, exit 2, no traceback ---


@child_process
@pytest.mark.parametrize("name", CASE_NAMES)
def test_closed_stdout_is_one_error_line_and_exit_2(
    name: str, cases: dict[str, tuple[list[str], int]]
) -> None:
    argv, _ = cases[name]
    done = _run_with_stdout_closed(argv)
    assert b"Traceback" not in done.stderr, done.stderr.decode()
    assert b"Exception ignored" not in done.stderr, done.stderr.decode()
    assert done.stderr.count(STDOUT_ERROR) == 1, done.stderr.decode()
    assert done.returncode == 2


@child_process
def test_flagged_rows_with_a_closed_stdout_are_exit_2_not_1(
    cases: dict[str, tuple[list[str], int]],
) -> None:
    """The report was not delivered, so the finding code would claim too much."""
    argv, healthy_code = cases["diff-json"]
    assert healthy_code == 1
    assert _run(argv).returncode == 1
    assert _run_with_stdout_closed(argv).returncode == 2


# --- controls: a stdout that takes the output keeps each command's own code ---


@child_process
@pytest.mark.parametrize("name", CASE_NAMES)
def test_healthy_stdout_keeps_the_exit_code(
    name: str, cases: dict[str, tuple[list[str], int]]
) -> None:
    argv, healthy_code = cases[name]
    done = _run(argv)
    assert done.returncode == healthy_code, done.stderr.decode()
    assert done.stdout
    assert STDOUT_ERROR not in done.stderr


@child_process
def test_the_two_output_sizes_straddle_pythons_stream_buffer(
    cases: dict[str, tuple[list[str], int]],
) -> None:
    """One case fails inside `print`, the other only at the final flush."""
    small = len(_run(cases["diff-json"][0]).stdout)
    large = len(_run(cases["diff-json-large"][0]).stdout)
    assert small < io.DEFAULT_BUFFER_SIZE < large


@child_process
def test_stdout_to_dev_null_is_unaffected(cases: dict[str, tuple[list[str], int]]) -> None:
    with open(os.devnull, "wb") as sink:
        done = _run(cases["diff-json-large"][0], stdout=sink.fileno())
    assert done.returncode == 0, done.stderr.decode()
    assert done.stderr == b""


# --- every subcommand is covered, including one added later ---


def _subcommands() -> set[str]:
    parser = cli._build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    raise AssertionError("the parser has no subcommands")


def test_every_subcommand_has_a_closed_stdout_case() -> None:
    assert _subcommands() <= set(CASE_NAMES)


# --- run_guarding_stdout, in process, against a stand-in stream ---


class _Stream(io.StringIO):
    """A stdout with no descriptor whose flush can be made to fail."""

    def __init__(self, flush_error: OSError | None = None) -> None:
        super().__init__()
        self.flush_error = flush_error

    def flush(self) -> None:
        if self.flush_error is not None:
            raise self.flush_error


def _guard(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    body: object,
    stream: object,
) -> tuple[int, str]:
    # Always a stand-in: the guard points a real stdout descriptor at the
    # null device when it fails, which must not happen to the test runner's.
    capsys.readouterr()
    monkeypatch.setattr(sys, "stdout", stream)
    code = io_utils.run_guarding_stdout(body)  # type: ignore[arg-type]
    monkeypatch.undo()
    return code, capsys.readouterr().err


def test_guard_returns_the_bodys_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for code in (0, 1, 2):
        assert _guard(monkeypatch, capsys, lambda code=code: code, _Stream()) == (code, "")


def test_guard_turns_a_broken_pipe_in_the_body_into_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def body() -> int:
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    code, err = _guard(monkeypatch, capsys, body, _Stream())
    assert code == 2
    assert err == "::error::failed to write to stdout: [Errno 32] Broken pipe\n"


@pytest.mark.parametrize("body_code", [0, 1])
@pytest.mark.parametrize(
    "flush_error",
    [BrokenPipeError(errno.EPIPE, "Broken pipe"), OSError(errno.ENOSPC, "No space left")],
)
def test_guard_turns_a_failed_final_flush_into_exit_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    body_code: int,
    flush_error: OSError,
) -> None:
    code, err = _guard(monkeypatch, capsys, lambda: body_code, _Stream(flush_error))
    assert code == 2
    assert err == f"::error::failed to write to stdout: {flush_error}\n"


def test_guard_flushes_when_the_body_leaves_through_system_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--help` prints to stdout and then argparse raises `SystemExit(0)`."""

    def body() -> int:
        raise SystemExit(0)

    stream = _Stream(BrokenPipeError(errno.EPIPE, "Broken pipe"))
    code, err = _guard(monkeypatch, capsys, body, stream)
    assert code == 2
    assert err.startswith("::error::failed to write to stdout: ")


def test_guard_lets_system_exit_through_when_stdout_is_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def body() -> int:
        raise SystemExit(7)

    monkeypatch.setattr(sys, "stdout", _Stream())
    with pytest.raises(SystemExit) as raised:
        io_utils.run_guarding_stdout(body)
    assert raised.value.code == 7


@pytest.mark.parametrize(
    "error", [ValueError("a bug"), OSError(errno.ENOENT, "No such file"), KeyError("k")]
)
def test_guard_leaves_every_other_exception_alone(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Only `BrokenPipeError` is translated; a bug keeps its traceback (D-020)."""

    def body() -> int:
        raise error

    monkeypatch.setattr(sys, "stdout", _Stream())
    with pytest.raises(type(error)) as raised:
        io_utils.run_guarding_stdout(body)
    assert raised.value is error


def test_guard_with_no_stdout_at_all_returns_the_bodys_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sys.stdout` is `None` when the process starts with descriptor 1 closed."""
    assert _guard(monkeypatch, capsys, lambda: 1, None) == (1, "")
