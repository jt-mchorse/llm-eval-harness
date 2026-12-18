"""`drift --output /dev/stdout` and `calibrate --report /dev/stdout` put only the report on stdout (#483).

Both commands write their report and then print a status line. With the
report sent to `/dev/stdout` the two shared a stream, so a redirected file
held the report followed by the line: `</html>wrote /dev/stdout: length=...`
at exit 0, measured on de73b22. `list`, `diff`, `diff-json`, `validate` and
`run` already put on stdout exactly what they write to a file.

The status lines now go to stderr when the destination names this process's
stdout, and stay on stdout for every other destination. Each row below runs
the command in a child process, because the question is what reaches the
real descriptors, and compares against the bytes the same command writes to
an ordinary file.

`calibrate` needs a judge backend; the child swaps in one that answers a
fixed score, the way the in-process tests in this suite do.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from eval_harness.io_utils import names_stdout

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor paths")

ROOT = Path(__file__).resolve().parent.parent
DRIFT = ROOT / "fixtures" / "drift"
CALIBRATION = ROOT / "fixtures" / "calibration.jsonl"

CHILD_TIMEOUT = 120.0

CLI_PROGRAM = (
    "import sys\nfrom eval_harness.cli import main\nraise SystemExit(main(sys.argv[1:]))\n"
)

# `calibrate` with the Anthropic backend replaced by a fixed answer. The
# threshold of -1 keeps the exit code at 0 whatever kappa the fixed answer
# gives, so the rows below are about the streams and nothing else.
CALIBRATE_PROGRAM = """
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

DRIFT_ARGS = [
    *["--golden", str(DRIFT / "golden_inputs.jsonl")],
    *["--candidate", str(DRIFT / "shifted.jsonl")],
    "--judge-stub",
]

# name -> (argv up to the destination flag, status lines with `{dest}` for the path)
COMMANDS: dict[str, tuple[list[str], list[str]]] = {
    "drift": (
        [sys.executable, "-c", CLI_PROGRAM, "drift", *DRIFT_ARGS, "--output"],
        ["wrote {dest}: length="],
    ),
    "drift-module": (
        [sys.executable, "-m", "eval_harness.drift", *DRIFT_ARGS, "--output"],
        ["wrote {dest}: length="],
    ),
    "calibrate": (
        [
            *[sys.executable, "-c", CALIBRATE_PROGRAM, "calibrate"],
            *["--calibration", str(CALIBRATION), "--threshold-kappa=-1", "--report"],
        ],
        ["calibration: n=", "report written to {dest}"],
    ),
}


def _run(
    command: str, dest: str, *, stdout: object = subprocess.PIPE, pass_fds: tuple[int, ...] = ()
) -> subprocess.CompletedProcess[bytes]:
    argv, _ = COMMANDS[command]
    return subprocess.run(
        [*argv, dest],
        stdout=stdout,
        stderr=subprocess.PIPE,
        timeout=CHILD_TIMEOUT,
        cwd=str(ROOT),
        pass_fds=pass_fds,
    )


def _status_lines(command: str, dest: str) -> list[str]:
    return [line.format(dest=dest) for line in COMMANDS[command][1]]


def _assert_no_status_line_on_stderr(
    command: str, dest: str, done: subprocess.CompletedProcess[bytes]
) -> None:
    """Not `stderr == b""`: `python -m eval_harness.drift` has a runpy warning there."""
    err = done.stderr.decode()
    for line in _status_lines(command, dest):
        assert line not in err


def _report_written_to_a_file(command: str, tmp_path: Path) -> bytes:
    """The bytes `--output FILE` writes: what a stdout destination must match."""
    target = tmp_path / "report-to-file"
    done = _run(command, str(target))
    assert done.returncode == 0, done.stderr.decode()
    report = target.read_bytes()
    assert report
    return report


def _stdout_aliases(tmp_path: Path) -> list[str]:
    link = tmp_path / "link-to-stdout"
    link.symlink_to("/dev/stdout")
    aliases = ["/dev/stdout", "/dev/fd/1", str(link)]
    if os.path.exists("/proc/self/fd/1"):  # Linux only; macOS has no /proc
        aliases.append("/proc/self/fd/1")
    return aliases


# --- the destination is stdout: the report alone, the status line on stderr ---


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_stdout_destination_redirected_to_a_file_holds_exactly_the_report(
    command: str, tmp_path: Path
) -> None:
    report = _report_written_to_a_file(command, tmp_path)
    for alias in _stdout_aliases(tmp_path):
        redirected = tmp_path / "redirected"
        with open(redirected, "wb") as sink:
            done = _run(command, alias, stdout=sink)
        assert done.returncode == 0, done.stderr.decode()
        assert redirected.read_bytes() == report, alias
        for line in _status_lines(command, alias):
            assert line in done.stderr.decode(), alias


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_stdout_destination_piped_holds_exactly_the_report(command: str, tmp_path: Path) -> None:
    report = _report_written_to_a_file(command, tmp_path)
    for alias in _stdout_aliases(tmp_path):
        done = _run(command, alias)
        assert done.returncode == 0, done.stderr.decode()
        assert done.stdout == report, alias
        for line in _status_lines(command, alias):
            assert line in done.stderr.decode(), alias


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_stdout_destination_appended_to_a_log_adds_only_the_report(
    command: str, tmp_path: Path
) -> None:
    report = _report_written_to_a_file(command, tmp_path)
    log = tmp_path / "log"
    log.write_bytes(b"earlier line\n")
    with open(log, "ab") as sink:
        done = _run(command, "/dev/stdout", stdout=sink)
    assert done.returncode == 0, done.stderr.decode()
    assert log.read_bytes() == b"earlier line\n" + report


# --- controls: every other destination keeps the status line on stdout -------


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_file_destination_keeps_the_status_line_on_stdout(command: str, tmp_path: Path) -> None:
    target = tmp_path / "report"
    done = _run(command, str(target))
    assert done.returncode == 0, done.stderr.decode()
    out = done.stdout.decode()
    lines = _status_lines(command, str(target))
    assert len(out.splitlines()) == len(lines)
    for line in lines:
        assert line in out
    _assert_no_status_line_on_stderr(command, str(target), done)
    assert target.read_bytes()


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_stderr_destination_keeps_the_status_line_on_stdout(command: str, tmp_path: Path) -> None:
    """The report is on stderr here, so stdout is the stream that is free."""
    report = _report_written_to_a_file(command, tmp_path)
    done = _run(command, "/dev/stderr")
    assert done.returncode == 0, done.stderr.decode()
    assert done.stderr.endswith(report)
    out = done.stdout.decode()
    for line in _status_lines(command, "/dev/stderr"):
        assert line in out
    _assert_no_status_line_on_stderr(command, "/dev/stderr", done)


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_another_descriptor_keeps_the_status_line_on_stdout(command: str, tmp_path: Path) -> None:
    report = _report_written_to_a_file(command, tmp_path)
    target = tmp_path / "fd-target"
    fd = os.open(target, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        done = _run(command, f"/dev/fd/{fd}", pass_fds=(fd,))
    finally:
        os.close(fd)
    assert done.returncode == 0, done.stderr.decode()
    assert target.read_bytes() == report
    out = done.stdout.decode()
    for line in _status_lines(command, f"/dev/fd/{fd}"):
        assert line in out
    _assert_no_status_line_on_stderr(command, f"/dev/fd/{fd}", done)


# --- the rule itself -----------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["/dev/stdout", "/dev/fd/1", "/proc/self/fd/1", "/proc/thread-self/fd/1", "/dev//stdout"],
)
def test_paths_that_name_descriptor_1_are_stdout(path: str) -> None:
    assert names_stdout(path) is True
    assert names_stdout(Path(path)) is True


def test_own_pid_under_proc_names_stdout_and_another_pid_does_not() -> None:
    assert names_stdout(f"/proc/{os.getpid()}/fd/1") is True
    assert names_stdout(f"/proc/{os.getpid() + 1}/fd/1") is False


@pytest.mark.parametrize(
    "path",
    [
        "/dev/stderr",
        "/dev/stdin",
        "/dev/fd/0",
        "/dev/fd/2",
        "/dev/fd/3",
        "/dev/fd/10",
        "/dev/fd/11",
        "/proc/self/fd/2",
        "/dev/null",
        "/dev/stdout/x",
        "/dev/../dev/stdout",
        "stdout",
        "report.html",
        "-",
    ],
)
def test_other_paths_are_not_stdout(path: str) -> None:
    assert names_stdout(path) is False


def test_symlink_names_stdout_only_when_it_leads_to_descriptor_1(tmp_path: Path) -> None:
    to_stdout = tmp_path / "out"
    to_stdout.symlink_to("/dev/stdout")
    chained = tmp_path / "chained"
    chained.symlink_to(to_stdout)
    to_stderr = tmp_path / "err"
    to_stderr.symlink_to("/dev/stderr")
    to_file = tmp_path / "file-link"
    to_file.symlink_to(tmp_path / "plain")
    assert names_stdout(to_stdout) is True
    assert names_stdout(chained) is True
    assert names_stdout(to_stderr) is False
    assert names_stdout(to_file) is False
