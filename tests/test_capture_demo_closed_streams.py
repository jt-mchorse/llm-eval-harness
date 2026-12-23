"""`scripts/capture_demo.py` handles a missing stderr and a closed stdout as the CLI does (#490).

The script's `_fail` says it owes the operator the subcommands' exit-code
contract. #488 (no stderr) and #485 (a consumer that closed stdout early) both
landed in `cli.main` alone, so here a `2>&-` run still wrote its `::error::`
lines and argparse's usage text to stdout, and `capture_demo.py | head -1`
still ended in "Exception ignored ... BrokenPipeError" at exit 120.

Each no-stderr row runs one command twice, once with descriptor 2 on the null
device and once with descriptor 2 really closed, and compares stdout byte for
byte and the exit code.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_capture_demo_smoke import _load_capture_module
from tests.test_cli_closed_stderr import _both, _run, child_process
from tests.test_cli_closed_stdout import ROOT, _run_with_stdout_closed

SCRIPT = [sys.executable, str(ROOT / "scripts" / "capture_demo.py")]
QUIET = ["--no-open", "--pause-seconds", "0", "--skip-sticky-cheatsheet"]


@pytest.fixture(autouse=True)
def _children_import_this_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """The script imports `eval_harness` and `examples`; point the child at this checkout."""
    monkeypatch.setenv("PYTHONPATH", str(ROOT))


def _cases(tmp_path: Path) -> dict[str, tuple[list[str], int, bool]]:
    # name -> (argv, exit code, whether the command writes anything to stdout)
    return {
        "usage-error": ([*SCRIPT, "--bogus"], 2, False),
        "bad-pause": ([*SCRIPT, "--no-open", "--pause-seconds=-1"], 2, False),
        "unusable-output-dir": (
            [*SCRIPT, *QUIET, "--output-dir", str(tmp_path / "a-file" / "x")],
            2,
            False,
        ),
        "help": ([*SCRIPT, "--help"], 0, True),
    }


# Rows that write nothing to stderr, so they were the same before the fix.
CONTROLS = {"help"}


@child_process
@pytest.mark.parametrize("name", ["usage-error", "bad-pause", "unusable-output-dir", "help"])
def test_stdout_and_exit_code_are_the_same_with_no_stderr(name: str, tmp_path: Path) -> None:
    (tmp_path / "a-file").write_text("not a directory", encoding="utf-8")
    argv, code, writes_stdout = _cases(tmp_path)[name]
    with_stderr, without = _both(argv)
    assert with_stderr.returncode == code
    assert bool(with_stderr.stdout) is writes_stdout
    assert without.returncode == code
    assert without.stdout == with_stderr.stdout


def test_the_case_table_matches_the_parametrize_list(tmp_path: Path) -> None:
    names = set(_cases(tmp_path))
    assert names == {"usage-error", "bad-pause", "unusable-output-dir", "help"}
    assert names > CONTROLS


@child_process
def test_a_whole_capture_is_the_same_with_no_stderr(tmp_path: Path) -> None:
    """Control: a successful capture writes nothing to stderr.

    The drift example names a fresh temp file on one line, so the two runs are
    compared with that line's path removed.
    """

    def comparable(out: bytes) -> list[bytes]:
        return [
            line.split(b"written to:")[0] if b"written to:" in line else line
            for line in out.splitlines()
        ]

    # One output directory for both runs: its path is printed, and a re-run
    # overwrites the copy.
    argv = [*SCRIPT, *QUIET, "--output-dir", str(tmp_path)]
    report = tmp_path / "drift_report.html"
    with_stderr = _run(argv)
    first = report.read_bytes()
    report.unlink()
    without = _run(argv, closed=(2,))
    assert (with_stderr.returncode, without.returncode) == (0, 0)
    assert b"STAGE 2" in with_stderr.stdout
    assert comparable(without.stdout) == comparable(with_stderr.stdout)
    assert first.rstrip().endswith(b"</html>")
    assert report.read_bytes().rstrip().endswith(b"</html>")


@child_process
def test_the_diagnostics_still_reach_a_stderr_that_exists(tmp_path: Path) -> None:
    """Control: the lines are dropped only when there is nowhere to send them."""
    done = _run([*SCRIPT, "--no-open", "--pause-seconds=-1"], stderr=subprocess.PIPE)
    assert done.stderr.startswith(b"::error::--pause-seconds must be >= 0")
    assert done.stdout == b""
    usage = _run([*SCRIPT, "--bogus"], stderr=subprocess.PIPE)
    assert usage.stderr.startswith(b"usage: ")


@child_process
def test_a_closed_stdout_is_one_error_line_and_exit_2(tmp_path: Path) -> None:
    """`capture_demo.py | head -1` after the reader has gone: exit 2, as `eval-harness` (#485)."""
    done = _run_with_stdout_closed([*SCRIPT, *QUIET, "--output-dir", str(tmp_path)])
    assert done.returncode == 2
    assert done.stderr.startswith(b"::error::failed to write to stdout")
    assert b"Traceback" not in done.stderr
    assert b"Exception ignored" not in done.stderr


@child_process
def test_help_into_a_closed_stdout_is_exit_2(tmp_path: Path) -> None:
    done = _run_with_stdout_closed([*SCRIPT, "--help"])
    assert done.returncode == 2
    assert b"Exception ignored" not in done.stderr


# --- in process: a caller of `main` whose `sys.stderr` is `None` ---


def test_main_in_process_keeps_an_error_line_off_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture_demo = _load_capture_module()
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", None)
    assert capture_demo.main(["--no-open", "--pause-seconds=-1"]) == 2
    assert out.getvalue() == ""
    assert sys.stderr is None  # the caller's own setting is put back


def test_main_in_process_keeps_argparse_usage_off_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture_demo = _load_capture_module()
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as raised:
        capture_demo.main(["--bogus"])
    assert raised.value.code == 2
    assert out.getvalue() == ""
    assert sys.stderr is None


def test_main_in_process_still_writes_to_a_stderr_that_exists(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Control: nothing about a healthy stderr changes."""
    capture_demo = _load_capture_module()
    assert capture_demo.main(["--no-open", "--pause-seconds=-1"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "::error::--pause-seconds must be >= 0; got -1.0\n"
