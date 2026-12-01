"""A lone surrogate in a delta JSON is refused at exit 2, not a crash (#460).

`diff-json` refuses to write one (#217), but a delta JSON is hand-editable and
``\\ud800`` is a legal JSON escape. On origin/main 2852e06, `comment` (with or
without `--dry-run`) on the demo delta with ``"suite": "demo\\ud800"`` crashed in
`sticky_marker`'s `quote()`, and with ``example_id = "ex\\ud800"`` in the size
cap's `.encode("utf-8")`: a `UnicodeEncodeError` traceback at exit 1, the code
`eval.yml` reads as a regression.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_harness import comment
from eval_harness.cli import main as cli_main
from eval_harness.runner import DeltaReport, RowDelta
from tests.test_comment_suite_marker import _report

LONE = chr(0xD800)
_FIELDS = ["suite", "current_run_id", "baseline_run_id", "example_id"]


def _payload(field: str, value: str) -> dict:
    payload = _report("demo", 0.9, 0.3).to_json()
    if field == "example_id":
        payload["rows"][0]["example_id"] = value
    else:
        payload[field] = value
    return payload


def _run(tmp_path: Path, payload: dict, *extra: str) -> int:
    path = tmp_path / "delta.json"
    # `json.dumps` writes the surrogate as the `\ud800` escape a hand edit would.
    path.write_text(json.dumps(payload), encoding="utf-8")
    return cli_main(["comment", "--repo", "o/r", "--pr", "1", "--delta-json", str(path), *extra])


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("dry_run", [True, False])
def test_comment_refuses_a_surrogate_at_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, field: str, dry_run: bool
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")

    def _no_network(*args: object, **kwargs: object) -> int:
        raise AssertionError("upsert reached")

    monkeypatch.setattr("eval_harness.cli.upsert_sticky_comment", _no_network)
    extra = ("--dry-run",) if dry_run else ()
    rc = _run(tmp_path, _payload(field, f"x{LONE}"), *extra)
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err.startswith(f"::error::{field} ")
    assert "not encodable as UTF-8" in captured.err


@pytest.mark.parametrize("field", _FIELDS)
def test_from_json_refuses_a_surrogate(field: str) -> None:
    with pytest.raises(ValueError, match=f"^{field} .*not encodable as UTF-8"):
        DeltaReport.from_json(_payload(field, f"x{chr(0xDCFF)}"))


def test_the_constructors_refuse_one_too() -> None:
    # The reader and the constructors share their rules (#266), so a report
    # `from_json` would refuse cannot be built by hand or by `diff_runs` either.
    good = _report("demo", 0.9, 0.3)
    with pytest.raises(ValueError, match="^example_id .*not encodable as UTF-8"):
        RowDelta(f"x{LONE}", 0.9, 0.3, -0.6, "regressed", True)
    for args in (
        (f"c{LONE}", "b", "s"),
        ("c", f"b{LONE}", "s"),
        ("c", "b", f"s{LONE}"),
    ):
        with pytest.raises(ValueError, match="not encodable as UTF-8"):
            DeltaReport(*args, good.threshold_drop, good.rows, good.summary)


def _run_file(path: Path, suite: str, score: float) -> Path:
    payload = {
        "run_id": path.stem,
        "started_at": "2026-08-27T00:00:00Z",
        "suite": suite,
        "dataset_version": "v1",
        "judge_model": "m",
        "judge_kappa": 0.8,
        "mean_score": score,
        "n_rows": 1,
        "git_sha": None,
        "rows": [{"example_id": "a", "score": score, "reasoning": "x"}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("fmt", ["json", "markdown", "ascii"])
@pytest.mark.parametrize("to_file", [True, False])
def test_diff_json_refuses_a_surrogate_suite_at_exit_2(
    tmp_path: Path, capsys, fmt: str, to_file: bool
) -> None:
    # A run JSON carries the same escape. On 2852e06 the markdown format
    # crashed in `sticky_marker`'s `quote()`, outside every try block, at exit
    # 1; the score drop here (0.9 -> 0.3) makes exit 1 the regression code.
    cur = _run_file(tmp_path / "cur.json", f"s{LONE}", 0.3)
    base = _run_file(tmp_path / "base.json", f"s{LONE}", 0.9)
    out = tmp_path / "out.txt"
    argv = ["diff-json", "--current", str(cur), "--baseline", str(base), "--format", fmt]
    rc = cli_main(argv + (["--out", str(out)] if to_file else []))
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err.startswith("::error::suite ")
    assert not out.exists()


def test_diff_json_on_an_encodable_suite_still_exits_1_for_the_regression(
    tmp_path: Path, capsys
) -> None:
    # Control for the arm above: same files, an encodable suite.
    cur = _run_file(tmp_path / "cur.json", "s\u00e9", 0.3)
    base = _run_file(tmp_path / "base.json", "s\u00e9", 0.9)
    rc = cli_main(["diff-json", "--current", str(cur), "--baseline", str(base), "--format", "json"])
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["summary"]["n_flagged"] == 1


@pytest.mark.parametrize("value", ["démo", "x\U0001f600", "\u2028"])
def test_encodable_non_ascii_still_posts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, value: str
) -> None:
    # Control: the rule is "has a UTF-8 encoding", not "is ASCII".
    for field in _FIELDS:
        rc = _run(tmp_path, _payload(field, value), "--dry-run")
        out = capsys.readouterr().out
        assert rc == 0
        assert out.startswith(comment.sticky_marker(value if field == "suite" else "demo"))
