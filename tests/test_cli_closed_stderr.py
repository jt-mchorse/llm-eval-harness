"""With no stderr, diagnostics are dropped and stdout carries only the artifact (#488).

Python sets `sys.stderr` to `None` when descriptor 2 is closed at startup
(`2>&-`), and `print(..., file=None)` writes to stdout. Every line the
commands meant for stderr was written to stdout instead: `drift --output
/dev/stdout 2>&- > drift.html` left the status line after `</html>` at exit
0, and a mistyped subcommand put argparse's usage text there.

Each child-process row runs one command twice, once with descriptor 2 on the
null device and once with descriptor 2 really closed, and compares the two
stdouts byte for byte and the two exit codes. `subprocess` has no way to say
"closed" for a standard stream, so the child closes descriptor 2 itself
between `fork` and `exec`.

`run` and `calibrate` need a judge backend; the child swaps in the fixed
answer one `tests/test_cli_closed_stdout.py` uses.
"""

from __future__ import annotations

import errno
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eval_harness import cli, io_utils
from tests.test_cli_closed_stdout import (
    CHILD_TIMEOUT,
    DATASET,
    FIXTURES,
    PLAIN,
    ROOT,
    WITH_FIXED_BACKEND,
)

DRIFT_MODULE = [sys.executable, "-m", "eval_harness.drift"]
DEMO = ["--current", str(FIXTURES / "demo_current.json")]
DEMO += ["--baseline", str(FIXTURES / "demo_baseline.json")]
DRIFT = ["--golden", str(FIXTURES / "drift" / "golden_inputs.jsonl")]
DRIFT += ["--candidate", str(FIXTURES / "drift" / "shifted.jsonl"), "--judge-stub"]
CALIBRATE = ["calibrate", "--calibration", str(FIXTURES / "calibration.jsonl")]
CALIBRATE += ["--threshold-kappa=-1"]

child_process = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors")


def _close_descriptors(*fds: int) -> None:
    for fd in fds:
        os.close(fd)


def _run(
    argv: list[str], *, closed: tuple[int, ...] = (), stderr: int = subprocess.DEVNULL
) -> subprocess.CompletedProcess[bytes]:
    """Run *argv*; the descriptors in *closed* are closed in the child before it starts."""
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=stderr,
        timeout=CHILD_TIMEOUT,
        cwd=str(ROOT),
        preexec_fn=(lambda: _close_descriptors(*closed)) if closed else None,
    )


def _both(argv: list[str]) -> tuple[subprocess.CompletedProcess[bytes], ...]:
    """The same command with stderr on the null device, then with no stderr."""
    return _run(argv), _run(argv, closed=(2,))


# name -> (argv, exit code, whether the command writes anything to stdout)
CASES: dict[str, tuple[list[str], int, bool]] = {
    "help": ([*PLAIN, "--help"], 0, True),
    "usage-error": ([*PLAIN, "bogus"], 2, False),
    "no-subcommand": ([*PLAIN], 2, False),
    "drift-to-stdout": ([*PLAIN, "drift", *DRIFT, "--output", "/dev/stdout"], 0, True),
    "drift-module-to-stdout": ([*DRIFT_MODULE, *DRIFT, "--output", "/dev/stdout"], 0, True),
    "drift-module-usage-error": ([*DRIFT_MODULE, "--bogus"], 2, False),
    "drift-missing-input": (
        [*PLAIN, "drift", "--golden", "nope", "--candidate", "nope", "--output", "/dev/stdout"],
        2,
        False,
    ),
    "diff-json-missing-input": (
        [*PLAIN, "diff-json", "--current", "nope", "--baseline", "nope"],
        2,
        False,
    ),
    "diff-json-flagged-rows": ([*PLAIN, "diff-json", *DEMO], 1, True),
    "validate-broken": ([*PLAIN, "validate", str(FIXTURES / "broken.jsonl")], 1, True),
    "validate-clean": ([*PLAIN, "validate", str(DATASET)], 0, True),
    "calibrate-to-stdout": ([*WITH_FIXED_BACKEND, *CALIBRATE, "--report", "/dev/stdout"], 0, True),
}

# Rows whose stdout was already the same before the fix: nothing they print
# is meant for stderr. They pin that the fix leaves an ordinary stdout alone.
CONTROLS = {"help", "diff-json-flagged-rows", "validate-clean"}


@child_process
def test_the_child_really_starts_without_a_stderr() -> None:
    """The helper is what every row rests on: check it does what it says."""
    program = "import os, sys\nprint(sys.stderr is None)\nos.fstat(2)\n"
    with_stderr, without = _both([sys.executable, "-c", program])
    assert (with_stderr.stdout, with_stderr.returncode) == (b"False\n", 0)
    assert without.stdout == b"True\n"
    assert without.returncode == 1  # `os.fstat(2)` raised: the descriptor is closed


@child_process
@pytest.mark.parametrize("name", sorted(CASES))
def test_stdout_and_exit_code_are_the_same_with_no_stderr(name: str) -> None:
    argv, code, writes_stdout = CASES[name]
    with_stderr, without = _both(argv)
    assert with_stderr.returncode == code
    assert bool(with_stderr.stdout) is writes_stdout
    assert without.returncode == code
    assert without.stdout == with_stderr.stdout


@child_process
def test_the_drift_report_ends_at_the_closing_tag() -> None:
    """The measured case: the status line followed `</html>` in the redirected file."""
    done = _run(CASES["drift-to-stdout"][0], closed=(2,))
    assert done.stdout.rstrip().endswith(b"</html>")
    assert b"wrote /dev/stdout" not in done.stdout


@child_process
def test_the_diagnostics_still_reach_a_stderr_that_exists() -> None:
    """Control: the lines are dropped only when there is nowhere to send them."""
    done = _run(CASES["diff-json-missing-input"][0], stderr=subprocess.PIPE)
    assert done.stderr.startswith(b"::error::could not read run JSON")
    usage = _run(CASES["usage-error"][0], stderr=subprocess.PIPE)
    assert usage.stderr.startswith(b"usage: ")


@child_process
def test_run_json_on_stdout_is_one_document_with_no_stderr(tmp_path: Path) -> None:
    """`run` prints its delta table to stderr; it followed the JSON on stdout.

    Two runs differ in their id and timestamps, so this row cannot compare
    bytes: the whole of stdout has to parse as one JSON document.
    """
    argv = [*WITH_FIXED_BACKEND, "run", "--suite", "s", "--dataset", str(DATASET)]
    argv += ["--db", str(tmp_path / "history.db")]
    first = _run(argv)
    assert first.returncode == 0
    second = _run(argv, closed=(2,))  # has a baseline, so there is a delta table
    assert second.returncode == 0
    assert set(json.loads(second.stdout)) == set(json.loads(first.stdout))


# --- descriptor 2 is not handed to a file the command opens ---

DESCRIPTOR_PROGRAM = """
import json, os, sys, tempfile
from eval_harness import io_utils

seen = {}


def is_null_device(fd):
    try:
        return os.path.samestat(os.fstat(fd), os.stat(os.devnull))
    except OSError:
        return None  # closed


def body():
    with tempfile.TemporaryFile() as opened:
        seen["opened_on"] = opened.fileno()
    seen["during"] = is_null_device(2)
    seen["stderr_during"] = type(sys.stderr).__name__
    return 7


seen["code"] = io_utils.run_guarding_stdout(body)
seen["after"] = is_null_device(2)
seen["stderr_after"] = type(sys.stderr).__name__
seen["stdin_after"] = is_null_device(0)
print(json.dumps(seen))
"""


@child_process
def test_a_closed_descriptor_2_is_on_the_null_device_while_the_command_runs() -> None:
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], closed=(2,))
    seen = json.loads(done.stdout)
    assert seen["opened_on"] != 2
    assert seen["during"] is True
    assert seen["stderr_during"] == "_DiscardingStream"
    assert seen["code"] == 7
    # ...and both are put back, for a program that calls `cli.main` in process.
    assert seen["after"] is None
    assert seen["stderr_after"] == "NoneType"


@child_process
def test_closed_descriptors_0_and_2_leave_0_closed_afterwards() -> None:
    """`os.open` returns 0 here, so the null device is moved to 2 and 0 is closed again."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], closed=(0, 2))
    seen = json.loads(done.stdout)
    assert seen["during"] is True
    assert seen["opened_on"] == 0  # still the lowest free number, and not 2
    assert (seen["after"], seen["stdin_after"]) == (None, None)


@child_process
def test_an_open_descriptor_2_is_left_alone() -> None:
    """Control: a stderr that exists is not replaced by anything."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM])
    seen = json.loads(done.stdout)
    assert seen["stderr_during"] == seen["stderr_after"] == "TextIOWrapper"
    assert (seen["during"], seen["after"]) == (True, True)  # `_run` put it on the null device


REPOINTED_PROGRAM = """
import os, sys
from eval_harness import io_utils


def body():
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT, 0o600)
    os.dup2(fd, 2)
    os.close(fd)
    return 0


io_utils.run_guarding_stdout(body)
print(os.path.samestat(os.fstat(2), os.stat(sys.argv[1])))
"""


@child_process
def test_a_descriptor_2_the_command_pointed_elsewhere_is_not_closed(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.log"
    done = _run([sys.executable, "-c", REPOINTED_PROGRAM, str(target)], closed=(2,))
    assert done.stdout == b"True\n"


RECORDING_PROGRAM = """
import json, os, sys
from eval_harness.cli import main

on_descriptor_2 = []
real_open = os.open


def recording_open(path, *args, **kwargs):
    fd = real_open(path, *args, **kwargs)
    if fd == 2:
        on_descriptor_2.append(os.fspath(path))
    return fd


os.open = recording_open
code = main(sys.argv[1:])
print(json.dumps({"code": code, "on_descriptor_2": on_descriptor_2, "devnull": os.devnull}))
"""


@child_process
def test_the_report_temp_file_is_not_opened_on_descriptor_2(tmp_path: Path) -> None:
    """Measured before the fix: `.drift.html.<random>.tmp` was descriptor 2."""
    argv = [sys.executable, "-c", RECORDING_PROGRAM, "drift", *DRIFT]
    argv += ["--output", str(tmp_path / "drift.html")]
    done = _run(argv, closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["code"] == 0
    assert seen["on_descriptor_2"] == [seen["devnull"]]
    assert (tmp_path / "drift.html").read_bytes().rstrip().endswith(b"</html>")


# --- in process: a caller of `cli.main` whose `sys.stderr` is `None` ---


def test_main_in_process_keeps_an_error_line_off_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    code = cli.main(["diff-json", "--current", "nope", "--baseline", "nope"])
    assert sys.stderr is None  # the caller's own setting is put back
    monkeypatch.undo()
    assert code == 2
    assert capsys.readouterr().out == ""


def test_main_in_process_keeps_argparse_usage_off_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as raised:
        cli.main(["bogus"])
    assert sys.stderr is None
    monkeypatch.undo()
    assert raised.value.code == 2
    assert capsys.readouterr().out == ""


def test_main_in_process_still_prints_the_artifact(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control: stdout is untouched; the findings summary is all that is left on it."""
    monkeypatch.setattr(sys, "stderr", None)
    code = cli.main(["validate", str(FIXTURES / "broken.jsonl")])
    monkeypatch.undo()
    out = capsys.readouterr().out
    assert code == 1
    assert out.count("\n") == 1
    assert "[" not in out  # the per-line findings carry a `[code]` and belong to stderr


def test_guard_leaves_an_existing_stderr_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    mine = io.StringIO()
    monkeypatch.setattr(sys, "stderr", mine)
    seen: list[object] = []

    def body() -> int:
        seen.append(sys.stderr)
        print("to stderr", file=sys.stderr)
        return 0

    assert io_utils.run_guarding_stdout(body) == 0
    assert seen == [mine]
    assert sys.stderr is mine
    assert mine.getvalue() == "to stderr\n"


def test_guard_puts_none_back_when_the_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)

    def body() -> int:
        assert sys.stderr is not None
        raise ValueError("a bug")

    with pytest.raises(ValueError, match="a bug"):
        io_utils.run_guarding_stdout(body)
    assert sys.stderr is None


def test_a_guard_inside_a_guard_restores_once_at_the_outer_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)

    def outer() -> int:
        code = io_utils.run_guarding_stdout(lambda: 3)
        assert sys.stderr is not None  # the inner guard did not take it away
        return code

    assert io_utils.run_guarding_stdout(outer) == 3
    assert sys.stderr is None


def test_the_guards_own_error_line_is_not_written_to_the_failed_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No stdout that works and no stderr: a silent exit 2."""

    class FailingFlush(io.StringIO):
        def flush(self) -> None:
            raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    stdout = FailingFlush()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", None)
    code = io_utils.run_guarding_stdout(lambda: 0)
    monkeypatch.undo()
    assert code == 2
    assert stdout.getvalue() == ""
