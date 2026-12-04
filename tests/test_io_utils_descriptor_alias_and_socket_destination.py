"""A descriptor alias is written to its descriptor; a unix socket is refused up front (#469).

Two destinations the device/FIFO fix (#461) left wrong, measured on 6e2bc5a.

``/dev/stdout`` worked when stdout was a pipe and failed with ``ENOENT`` on a
temp file in ``/dev/fd/`` when the same command was run with ``> o.txt``. On
macOS the path is a character device whose ``stat`` reports whatever
descriptor 1 is open on, so a redirected stdout looked like a regular file. On
Linux it is a symlink into ``/proc/self/fd``, which ``realpath`` resolves to
the redirected file, and renaming a new file over that takes the path away
from the descriptor the shell is holding. The fix decides on the path as given
and writes to a duplicate of the descriptor, so every assertion below holds on
both platforms without knowing which of the two it is running on.

A unix socket passed ``check_writable`` (which asked ``os.access`` only) and
then failed in the writer's ``open()``, after the paid work the pre-flight
exists to protect. Both now raise the same error.

Every child process has a timeout, every in-process call that touches a
socket or a pipe runs on a daemon thread joined with a timeout, and sockets
are bound under a short directory in ``/tmp``: macOS limits a socket path to
about 104 bytes and a pytest ``tmp_path`` can exceed it.
"""

from __future__ import annotations

import errno
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from eval_harness import io_utils
from eval_harness.cli import main
from eval_harness.io_utils import atomic_write_text, check_writable

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors and sockets")

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "fixtures" / "sample_factuality_v1.jsonl"

TIMEOUT = 10.0
CHILD_TIMEOUT = 60.0

WRITE = "atomic_write_text(sys.argv[1], 'new\\n')"
CHECK = "check_writable(sys.argv[1])"


def _child(
    statement: str, path: str, *extra: str, **kwargs: object
) -> subprocess.CompletedProcess[bytes]:
    """Run one `io_utils` call in a fresh interpreter, with a hard timeout."""
    code = (
        "import os, sys\n"
        "from eval_harness.io_utils import atomic_write_text, check_writable\n"
        f"{statement}\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code, path, *extra],
        stderr=subprocess.PIPE,
        timeout=CHILD_TIMEOUT,
        cwd=str(ROOT),
        **kwargs,
    )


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


def _call(call: str, path: str | Path) -> BaseException | None:
    if call == "atomic":
        return _run_with_timeout(lambda: atomic_write_text(path, "new\n"))
    return _run_with_timeout(lambda: check_writable(path))


def _temp_files(directory: Path) -> list[str]:
    return [name for name in os.listdir(directory) if name.endswith(".tmp")]


# --- /dev/stdout in a child process: piped, redirected, appended -------------


def test_dev_stdout_piped_reaches_the_pipe() -> None:
    done = _child(WRITE, "/dev/stdout", stdout=subprocess.PIPE)
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout == b"new\n"


def test_dev_stdout_redirected_to_a_file_lands_in_that_file(tmp_path: Path) -> None:
    out = tmp_path / "o.txt"
    with open(out, "wb") as stdout:
        inode = os.fstat(stdout.fileno()).st_ino
        done = _child(WRITE, "/dev/stdout", stdout=stdout)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == b"new\n"
    # The file the shell opened is the file that was written: not renamed over.
    assert os.stat(out).st_ino == inode
    assert _temp_files(tmp_path) == []


def test_dev_stdout_appended_keeps_the_line_already_in_the_log(tmp_path: Path) -> None:
    log = tmp_path / "log.txt"
    log.write_bytes(b"first\n")
    inode = os.stat(log).st_ino
    with open(log, "ab") as stdout:
        done = _child(WRITE, "/dev/stdout", stdout=stdout)
    assert done.returncode == 0, done.stderr.decode()
    assert log.read_bytes() == b"first\nnew\n"
    assert os.stat(log).st_ino == inode
    assert _temp_files(tmp_path) == []


def test_dev_stdout_text_follows_what_the_process_already_printed(tmp_path: Path) -> None:
    out = tmp_path / "o.txt"
    statement = f"print('before')\n{WRITE}\nprint('after')"
    with open(out, "wb") as stdout:
        done = _child(statement, "/dev/stdout", stdout=stdout)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == b"before\nnew\nafter\n"


def test_dev_stderr_redirected_to_a_file_lands_in_that_file(tmp_path: Path) -> None:
    err = tmp_path / "e.txt"
    with open(err, "wb") as stderr:
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                "from eval_harness.io_utils import atomic_write_text\n"
                "atomic_write_text('/dev/stderr', 'new\\n')\n",
            ],
            stderr=stderr,
            timeout=CHILD_TIMEOUT,
            cwd=str(ROOT),
        )
    assert done.returncode == 0
    assert err.read_bytes() == b"new\n"


def test_symlink_to_dev_stdout_redirected_lands_in_the_file(tmp_path: Path) -> None:
    out = tmp_path / "o.txt"
    link = tmp_path / "link"
    link.symlink_to("/dev/stdout")
    with open(out, "wb") as stdout:
        done = _child(WRITE, str(link), stdout=stdout)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == b"new\n"
    assert link.is_symlink()
    assert _temp_files(tmp_path) == []


@pytest.mark.parametrize("mode", ["piped", "redirected", "appended"])
def test_check_writable_accepts_dev_stdout_and_writes_nothing(tmp_path: Path, mode: str) -> None:
    log = tmp_path / "log.txt"
    log.write_bytes(b"first\n")
    inode = os.stat(log).st_ino
    if mode == "piped":
        done = _child(CHECK, "/dev/stdout", stdout=subprocess.PIPE)
        assert done.stdout == b""
    else:
        # "redirected" opens without truncating, so the line doubles as the
        # proof that the pre-flight wrote nothing over it.
        with open(log, "r+b" if mode == "redirected" else "ab") as stdout:
            done = _child(CHECK, "/dev/stdout", stdout=stdout)
    assert done.returncode == 0, done.stderr.decode()
    assert log.read_bytes() == b"first\n"
    assert os.stat(log).st_ino == inode
    assert _temp_files(tmp_path) == []


# --- /dev/fd/3 ---------------------------------------------------------------

# The child moves the inherited descriptor to 3 itself, so the path is the
# literal `/dev/fd/3` whatever number the parent's descriptor had.
ON_FD_3 = "os.dup2(int(sys.argv[2]), 3)\n"


@pytest.mark.parametrize("statement", [WRITE, CHECK], ids=["atomic", "check"])
def test_dev_fd_3_on_a_regular_file(tmp_path: Path, statement: str) -> None:
    out = tmp_path / "fd3.txt"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        inode = os.fstat(fd).st_ino
        done = _child(ON_FD_3 + statement, "/dev/fd/3", str(fd), pass_fds=(fd,))
    finally:
        os.close(fd)
    assert done.returncode == 0, done.stderr.decode()
    assert out.read_bytes() == (b"new\n" if statement == WRITE else b"")
    assert os.stat(out).st_ino == inode
    assert _temp_files(tmp_path) == []


def test_dev_fd_3_on_a_pipe() -> None:
    read_end, write_end = os.pipe()
    try:
        done = _child(ON_FD_3 + WRITE, "/dev/fd/3", str(write_end), pass_fds=(write_end,))
    finally:
        os.close(write_end)
    try:
        assert done.returncode == 0, done.stderr.decode()
        # Every writer is closed, so this read returns the bytes and never blocks.
        assert os.read(read_end, 64) == b"new\n"
    finally:
        os.close(read_end)


# --- /dev/fd/N in this process -----------------------------------------------


def test_dev_fd_n_on_a_connected_socket_reaches_the_peer_and_stays_open() -> None:
    ours, peer = socket.socketpair()
    try:
        peer.settimeout(TIMEOUT)
        path = f"/dev/fd/{ours.fileno()}"
        assert _call("check", path) is None
        assert _call("atomic", path) is None
        assert peer.recv(64) == b"new\n"
        # Only the duplicate was closed: the descriptor is still usable.
        ours.sendall(b"again")
        assert peer.recv(64) == b"again"
    finally:
        ours.close()
        peer.close()


def test_descriptor_write_makes_no_temp_file_and_no_rename() -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a descriptor alias must not go through temp-file-plus-rename")

    read_end, write_end = os.pipe()
    try:
        with (
            patch.object(io_utils, "_open_temp", refuse),
            patch.object(io_utils.os, "replace", refuse),
        ):
            assert _call("atomic", f"/dev/fd/{write_end}") is None
        os.close(write_end)
        write_end = -1
        assert os.read(read_end, 64) == b"new\n"
    finally:
        os.close(read_end)
        if write_end != -1:
            os.close(write_end)


def test_descriptor_write_uses_the_requested_encoding(tmp_path: Path) -> None:
    out = tmp_path / "o.bin"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        atomic_write_text(f"/dev/fd/{fd}", "é\n", encoding="utf-16")
    finally:
        os.close(fd)
    assert out.read_bytes() == "é\n".encode("utf-16")


@pytest.mark.parametrize("call", ["atomic", "check"])
def test_descriptor_that_is_not_open_is_refused_with_ebadf_naming_the_path(call: str) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)
    os.close(write_end)
    path = f"/dev/fd/{write_end}"
    error = _call(call, path)
    assert isinstance(error, OSError)
    assert error.errno == errno.EBADF
    assert error.filename == path


@pytest.mark.parametrize("call", ["atomic", "check"])
@pytest.mark.parametrize("text", ["new\n", ""])
def test_read_only_descriptor_is_refused_by_both_even_for_empty_text(
    tmp_path: Path, call: str, text: str
) -> None:
    """The pre-flight and the writer ask one question, so neither is the stricter."""
    source = tmp_path / "in.txt"
    source.write_bytes(b"keep\n")
    fd = os.open(source, os.O_RDONLY)
    path = f"/dev/fd/{fd}"
    try:
        if call == "atomic":
            error = _run_with_timeout(lambda: atomic_write_text(path, text))
        else:
            error = _run_with_timeout(lambda: check_writable(path))
    finally:
        os.close(fd)
    assert isinstance(error, OSError)
    assert error.errno == errno.EBADF
    assert error.filename == path
    assert source.read_bytes() == b"keep\n"


# --- which paths count as a descriptor alias ---------------------------------


@pytest.mark.parametrize(
    ("path", "fd"),
    [
        ("/dev/stdin", 0),
        ("/dev/stdout", 1),
        ("/dev/stderr", 2),
        ("/dev/fd/3", 3),
        ("/dev/fd/17", 17),
        ("/proc/self/fd/1", 1),
        ("/proc/thread-self/fd/4", 4),
        ("/dev//stdout", 1),
        ("/dev/./fd/5", 5),
    ],
)
def test_descriptor_alias_is_recognised_from_the_path_alone(path: str, fd: int) -> None:
    assert io_utils._descriptor_alias(path) == fd
    assert io_utils._descriptor_alias(Path(path)) == fd


def test_own_pid_under_proc_is_an_alias_and_another_pid_is_not() -> None:
    assert io_utils._descriptor_alias(f"/proc/{os.getpid()}/fd/6") == 6
    # A pid no live process can have alongside ours: ours plus one may exist,
    # but it is not us, which is the only thing the rule asks.
    assert io_utils._descriptor_alias(f"/proc/{os.getpid() + 1}/fd/6") is None


@pytest.mark.parametrize(
    "path",
    [
        "/dev/null",
        "/dev/stdout.txt",
        "/dev/fd",
        "/dev/fd/",
        "/dev/fd/x",
        "/dev/fd/-1",
        "/dev/fd/1/more",
        "/dev/fd/1234567890",
        "/dev/fd/../stdout",
        "/tmp/dev/stdout",
        "dev/stdout",
        "/proc/self/fd",
        "/proc/self/fdinfo/1",
    ],
)
def test_other_paths_are_not_descriptor_aliases(path: str) -> None:
    assert io_utils._descriptor_alias(path) is None


def test_symlink_chain_reaching_an_alias_is_an_alias(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    second.symlink_to("/dev/fd/7")
    first.symlink_to("second")  # relative, resolved against the link's directory
    assert io_utils._descriptor_alias(first) == 7


def test_symlink_to_a_regular_file_and_a_link_loop_are_not_aliases(tmp_path: Path) -> None:
    target = tmp_path / "t.txt"
    target.write_text("old\n", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(target)
    assert io_utils._descriptor_alias(link) is None
    assert io_utils._descriptor_alias(target) is None
    assert io_utils._descriptor_alias(tmp_path / "missing") is None
    a, b = tmp_path / "a", tmp_path / "b"
    a.symlink_to(b)
    b.symlink_to(a)
    assert _run_with_timeout(lambda: io_utils._descriptor_alias(a)) is None
    assert io_utils._descriptor_alias(a) is None


# --- a unix socket -----------------------------------------------------------


@pytest.fixture
def bound_socket() -> Iterator[Path]:
    """A listening unix socket under a short path (macOS allows about 104 bytes)."""
    directory = Path(tempfile.mkdtemp(prefix="s469", dir="/tmp"))
    path = directory / "s.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(path))
        server.listen(1)
        yield path
    finally:
        server.close()
        shutil.rmtree(directory, ignore_errors=True)


def _is_socket(path: Path) -> bool:
    return stat.S_ISSOCK(os.lstat(path).st_mode)


@pytest.mark.parametrize("call", ["atomic", "check"])
def test_socket_is_refused_by_the_writer_and_the_preflight_alike(
    bound_socket: Path, call: str
) -> None:
    error = _call(call, bound_socket)
    assert isinstance(error, OSError)
    assert error.errno == errno.EOPNOTSUPP
    assert error.filename == str(bound_socket)
    assert "unix socket" in str(error)
    assert _is_socket(bound_socket)
    assert os.listdir(bound_socket.parent) == ["s.sock"]


@pytest.mark.parametrize("call", ["atomic", "check"])
def test_symlink_to_a_socket_is_refused_naming_the_socket(bound_socket: Path, call: str) -> None:
    link = bound_socket.parent / "link"
    link.symlink_to(bound_socket)
    error = _call(call, link)
    assert isinstance(error, OSError)
    assert error.errno == errno.EOPNOTSUPP
    assert error.filename == os.path.realpath(bound_socket)
    assert link.is_symlink()
    assert _is_socket(bound_socket)


def test_write_text_cannot_open_a_socket_either(bound_socket: Path) -> None:
    """Control: the refusal is not stricter than the call this helper replaced."""
    error = _run_with_timeout(lambda: bound_socket.write_text("new\n", encoding="utf-8"))
    assert isinstance(error, OSError)
    # ENXIO on Linux, EOPNOTSUPP on macOS.
    assert error.errno in (errno.ENXIO, errno.EOPNOTSUPP)
    assert _is_socket(bound_socket)


# --- CLI write seams ---------------------------------------------------------


class _CountingBackend:
    calls = 0

    def __init__(self, model: str | None = None, max_tokens: int = 512) -> None:
        self.model = model or "fake"

    def complete(self, system: str, user: str) -> str:
        type(self).calls += 1
        return "SCORE: 1.0\nREASONING: ok\n"


def test_validate_out_to_a_socket_exits_2(
    bound_socket: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    codes: list[int] = []
    error = _run_with_timeout(
        lambda: codes.append(main(["validate", str(DATASET), "--out", str(bound_socket)]))
    )
    assert error is None
    assert codes == [2]
    err = capsys.readouterr().err
    assert "failed to write" in err
    assert "unix socket" in err
    assert _is_socket(bound_socket)


def test_run_out_to_a_socket_is_refused_before_any_judge_call(
    tmp_path: Path, bound_socket: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _CountingBackend.calls = 0
    codes: list[int] = []

    def run() -> None:
        with patch("eval_harness.cli.AnthropicBackend", _CountingBackend):
            codes.append(
                main(
                    [
                        *["run", "--suite", "s", "--dataset", str(DATASET)],
                        *["--db", str(tmp_path / "runs.db"), "--no-diff"],
                        *["--out", str(bound_socket)],
                    ]
                )
            )

    assert _run_with_timeout(run) is None
    assert codes == [2]
    assert _CountingBackend.calls == 0
    assert "unix socket" in capsys.readouterr().err
    assert _is_socket(bound_socket)


def test_validate_out_dev_stdout_redirected_matches_out_to_a_file(tmp_path: Path) -> None:
    """`validate --out /dev/stdout > o.txt` puts in o.txt what `--out file` writes."""
    program = (
        "import sys\nfrom eval_harness.cli import main\nraise SystemExit(main(sys.argv[1:]))\n"
    )
    direct = tmp_path / "direct.txt"
    redirected = tmp_path / "o.txt"

    def validate(out: str, stdout: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [sys.executable, "-c", program, "validate", str(DATASET), "--out", out],
            stdout=stdout,
            stderr=subprocess.PIPE,
            timeout=CHILD_TIMEOUT,
            cwd=str(ROOT),
        )

    first = validate(str(direct), subprocess.DEVNULL)
    assert first.returncode == 0, first.stderr.decode()
    with open(redirected, "wb") as stdout:
        second = validate("/dev/stdout", stdout)
    assert second.returncode == 0, second.stderr.decode()
    assert b"failed to write" not in second.stderr
    written = direct.read_bytes()
    assert written
    assert written in redirected.read_bytes()
    assert _temp_files(tmp_path) == []
