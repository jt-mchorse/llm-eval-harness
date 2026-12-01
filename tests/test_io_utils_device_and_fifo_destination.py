"""A device or a FIFO destination is written straight through (#461).

`atomic_write_text` writes a temp file beside the target and renames it over
the target. For a target that is not a regular file that is wrong twice:
``--out /dev/null`` failed with ``EPERM`` on a temp file in ``/dev`` the
operator never named, and a named pipe was renamed over, so it became a regular
file and the process reading the pipe waited forever. `Path.write_text`, the
call the helper replaced, opens such a target and writes into it. The symlink
fix (#327) and the read-only fix (#457) each restored `write_text` behaviour
for one kind of existing target; this is the kind neither covered.

`check_writable` has to agree, or `run --out /dev/null` and
`calibrate --report /dev/null` are refused before the judge is called. It must
not open the node: opening a FIFO with no reader blocks.

Every FIFO arm runs its reader and its writer on daemon threads joined with a
timeout, so a regression fails the arm instead of hanging the suite.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from eval_harness import io_utils
from eval_harness.cli import main
from eval_harness.io_utils import atomic_write_text, check_writable

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX device nodes and FIFOs")

needs_mkfifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is not available")
not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses file permission bits",
)

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION = ROOT / "fixtures" / "calibration.jsonl"
DATASET = ROOT / "fixtures" / "sample_factuality_v1.jsonl"

TIMEOUT = 10.0


def _write(writer: str, path: Path, text: str) -> None:
    if writer == "atomic":
        atomic_write_text(path, text)
    else:
        path.write_text(text, encoding="utf-8")


def _call(call: str, path: Path) -> None:
    if call == "atomic":
        atomic_write_text(path, "new\n")
    else:
        check_writable(path)


def _is_char_device(path: str | Path) -> bool:
    return stat.S_ISCHR(os.stat(path).st_mode)


def _is_fifo(path: Path) -> bool:
    return stat.S_ISFIFO(os.lstat(path).st_mode)


def _run_with_timeout(fn: Callable[[], None]) -> BaseException | None:
    """Run *fn* on a daemon thread; fail the test if it has not returned in time."""
    raised: list[BaseException] = []

    def body() -> None:
        try:
            fn()
        except BaseException as e:  # reported to the test thread
            raised.append(e)

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(TIMEOUT)
    assert not thread.is_alive(), "the call did not return within the timeout"
    return raised[0] if raised else None


def _write_to_fifo(fifo: Path, write: Callable[[], None]) -> bytes:
    """Run *write* against *fifo* with a reader attached; return what the reader got."""
    received: list[bytes] = []

    def reader() -> None:
        with open(fifo, "rb") as f:
            received.append(f.read())

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()
    error = _run_with_timeout(write)
    reader_thread.join(TIMEOUT)
    if error is not None:
        raise error
    assert not reader_thread.is_alive(), "the reader never saw the writer close the FIFO"
    return received[0]


# --- /dev/null ---------------------------------------------------------------


@pytest.mark.parametrize("writer", ["atomic", "write_text"])
def test_dev_null_is_written_through(writer: str) -> None:
    _write(writer, Path(os.devnull), "x\n")
    assert _is_char_device(os.devnull)


@pytest.mark.parametrize("writer", ["atomic", "write_text"])
def test_symlink_to_dev_null_is_written_through(tmp_path: Path, writer: str) -> None:
    # The check runs on the RESOLVED target (#327), and the link survives.
    link = tmp_path / "out.json"
    link.symlink_to(os.devnull)
    _write(writer, link, "x\n")
    assert link.is_symlink()
    assert os.readlink(link) == os.devnull
    assert _is_char_device(os.devnull)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


def test_dev_null_makes_no_temp_file_and_no_rename() -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a device target must not take the temp-file path")

    with (
        patch.object(io_utils, "_open_temp", refuse),
        patch.object(io_utils.os, "replace", refuse),
        patch.object(io_utils.os, "fsync", refuse),
        patch.object(io_utils.os, "chmod", refuse),
    ):
        atomic_write_text(os.devnull, "x\n")
        check_writable(os.devnull)


def test_check_writable_accepts_dev_null_and_a_symlink_to_it(tmp_path: Path) -> None:
    check_writable(os.devnull)
    link = tmp_path / "out.json"
    link.symlink_to(os.devnull)
    check_writable(link)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


# --- FIFO --------------------------------------------------------------------


@needs_mkfifo
@pytest.mark.parametrize("writer", ["atomic", "write_text"])
def test_fifo_reader_receives_the_bytes_and_the_fifo_survives(tmp_path: Path, writer: str) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    text = "héllo\nsecond line\n"
    received = _write_to_fifo(fifo, lambda: _write(writer, fifo, text))
    assert received == text.encode("utf-8")
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@needs_mkfifo
def test_fifo_behind_a_symlink_is_written_through(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "out.json"
    link.symlink_to(fifo)
    received = _write_to_fifo(fifo, lambda: atomic_write_text(link, "data\n"))
    assert received == b"data\n"
    assert _is_fifo(fifo)
    assert link.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json", "pipe"]


@needs_mkfifo
def test_fifo_write_uses_the_requested_encoding(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    received = _write_to_fifo(fifo, lambda: atomic_write_text(fifo, "é\n", encoding="latin-1"))
    assert received == b"\xe9\n"


@needs_mkfifo
def test_check_writable_on_a_fifo_with_no_reader_returns_without_opening_it(
    tmp_path: Path,
) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    assert _run_with_timeout(lambda: check_writable(fifo)) is None
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@needs_mkfifo
@not_root
@pytest.mark.parametrize("call", ["atomic", "check_writable"])
def test_unwritable_fifo_is_refused_with_eacces_naming_it(tmp_path: Path, call: str) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    fifo.chmod(0o400)
    error = _run_with_timeout(lambda: _call(call, fifo))
    assert isinstance(error, PermissionError)
    assert error.errno == errno.EACCES
    assert error.filename == str(fifo)
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@needs_mkfifo
def test_check_writable_on_a_fifo_does_not_consult_the_parent(tmp_path: Path) -> None:
    # The writer makes no temp file for a FIFO, so a parent that cannot hold
    # one is no reason to refuse: same answer as for /dev/null in /dev.
    parent = tmp_path / "ro"
    parent.mkdir()
    fifo = parent / "pipe"
    os.mkfifo(fifo)
    parent.chmod(0o555)
    try:
        assert _run_with_timeout(lambda: check_writable(fifo)) is None
        received = _write_to_fifo(fifo, lambda: atomic_write_text(fifo, "data\n"))
        assert received == b"data\n"
        assert sorted(p.name for p in parent.iterdir()) == ["pipe"]
    finally:
        parent.chmod(0o755)


# --- controls: every other kind of target behaves as before -------------------


@pytest.mark.parametrize("writer", ["atomic", "write_text"])
def test_regular_file_is_still_replaced(tmp_path: Path, writer: str) -> None:
    target = tmp_path / "out.json"
    target.write_text("old\n")
    check_writable(target)
    _write(writer, target, "new\n")
    assert target.read_text() == "new\n"
    assert stat.S_ISREG(os.lstat(target).st_mode)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


def test_regular_file_still_goes_through_the_rename(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    target.write_text("old\n")
    inode_before = os.stat(target).st_ino
    atomic_write_text(target, "new\n")
    assert os.stat(target).st_ino != inode_before


def test_missing_target_in_a_missing_parent_is_still_created(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "out.json"
    check_writable(target)
    atomic_write_text(target, "new\n")
    assert target.read_text() == "new\n"


@not_root
@pytest.mark.parametrize("call", ["atomic", "check_writable"])
def test_readonly_file_is_still_refused(tmp_path: Path, call: str) -> None:
    target = tmp_path / "out.json"
    target.write_text("old\n")
    target.chmod(0o444)
    try:
        with pytest.raises(PermissionError) as excinfo:
            _call(call, target)
        assert excinfo.value.errno == errno.EACCES
        assert target.read_text() == "old\n"
    finally:
        target.chmod(0o644)


@pytest.mark.parametrize("call", ["atomic", "check_writable"])
def test_directory_is_still_refused(tmp_path: Path, call: str) -> None:
    target = tmp_path / "adir"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        _call(call, target)
    assert target.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["adir"]


# --- CLI write seams ---------------------------------------------------------


class _CountingBackend:
    calls = 0

    def __init__(self, model: str | None = None, max_tokens: int = 512) -> None:
        self.model = model or "fake"

    def complete(self, system: str, user: str) -> str:
        type(self).calls += 1
        return "SCORE: 1.0\nREASONING: ok\n"


def test_validate_out_dev_null_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["validate", str(DATASET), "--out", os.devnull])
    assert rc == 0
    assert "failed to write" not in capsys.readouterr().err
    assert _is_char_device(os.devnull)


def test_run_out_dev_null_passes_the_preflight_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _CountingBackend.calls = 0
    with patch("eval_harness.cli.AnthropicBackend", _CountingBackend):
        rc = main(
            [
                *["run", "--suite", "s", "--dataset", str(DATASET)],
                *["--db", str(tmp_path / "runs.db"), "--no-diff", "--out", os.devnull],
            ]
        )
    assert rc == 0
    assert _CountingBackend.calls > 0
    assert "failed to write" not in capsys.readouterr().err


def test_drift_output_dev_null_exits_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inputs = tmp_path / "in.jsonl"
    inputs.write_text('"a quick brown fox"\n"the lazy dog sleeps here"\n', encoding="utf-8")
    rc = main(
        [
            *["drift", "--golden", str(inputs), "--candidate", str(inputs)],
            *["--output", os.devnull, "--judge-stub"],
        ]
    )
    assert rc == 0
    assert "failed to write" not in capsys.readouterr().err


@needs_mkfifo
def test_validate_out_to_a_fifo_reaches_the_reader(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    codes: list[int] = []
    received = _write_to_fifo(
        fifo, lambda: codes.append(main(["validate", str(DATASET), "--out", str(fifo)]))
    )
    assert codes == [0]
    assert received
    assert _is_fifo(fifo)
