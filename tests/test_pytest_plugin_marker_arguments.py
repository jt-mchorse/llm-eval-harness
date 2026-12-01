"""`@pytest.mark.eval` refuses arguments it does not read (issue #462).

`_read_marker` looked up six names in `mark.kwargs` and never examined the
rest, nor `mark.args`. A misspelt `treshold=0.9`, the CLI's flag name
`threshold_drop=0.9`, or stray positional arguments all collected cleanly and
gated every row at the default 0.6, so the author believed they had a stricter
gate than the one that ran.

Every refusal here is asserted through `pytester`, because the point is *when*
the error arrives: at collection, with no test run and no judge call, not as a
late per-row failure.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from eval_harness.pytest_plugin import _read_marker

pytest_plugins = ["pytester"]

_REPO = Path(__file__).resolve().parent.parent

_ROWS = [
    {
        "id": f"qa_{n:03d}",
        "input": f"question {n}",
        "expected_outputs": [{"kind": "exact", "value": f"answer {n}"}],
        "tags": [],
        "dataset_version": "demo-v0.1",
        "provenance": {"source": "self", "added_on": "2026-05-16"},
    }
    for n in (1, 2)
]

# The judge scores every row 0.7: above the default threshold 0.6, below 0.9.
# So "gated at the default" and "gated at 0.9" are different outcomes, and each
# judge call leaves a line in `calls.log` so a test can assert none was made.
_PRELUDE = """
import pathlib
import pytest
from eval_harness.runner import DatasetEchoSource

CALLS = pathlib.Path(r"{calls}")

class _Judge:
    def complete(self, system, user):
        with CALLS.open("a") as fh:
            fh.write("call\\n")
        return "SCORE: 0.7\\nREASONING: partly right."

DS = r"{dataset}"
"""


def _make(pytester: pytest.Pytester, body: str) -> Path:
    dataset = pytester.path / "sample.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n")
    calls = pytester.path / "calls.log"
    pytester.makepyfile(_PRELUDE.format(calls=calls, dataset=dataset) + body)
    return calls


def _assert_collection_error(result: pytest.RunResult, calls: Path, *needles: str) -> None:
    assert result.ret == pytest.ExitCode.INTERRUPTED, result.stdout.str()
    result.assert_outcomes(errors=1)
    out = result.stdout.str()
    assert "error during collection" in out
    for needle in needles:
        assert needle in out, f"missing {needle!r} in:\n{out}"
    # The accepted names are always listed, so the reader can fix it in place.
    assert "Required: suite, dataset, answer_source, judge_backend." in out
    assert "Optional: threshold (default 0.6), rubric" in out
    assert not calls.exists(), "the judge was called for a test that must not collect"


_FOUR = "suite='s', dataset=DS, answer_source=DatasetEchoSource(), judge_backend=_Judge()"


@pytest.mark.parametrize(
    ("marker_args", "needles"),
    [
        # The issue's headline: one transposed letter, gate silently 0.6.
        (f"{_FOUR}, treshold=0.9", ["unknown kwarg(s): 'treshold' (did you mean 'threshold'?)"]),
        # The CLI's flag name plus a guess; sorted, hint only where one is close.
        (
            f"{_FOUR}, threshold_drop=0.9, min_score=0.9",
            ["unknown kwarg(s): 'min_score', 'threshold_drop' (did you mean 'threshold'?)"],
        ),
        # An unknown kwarg next to a correctly spelt threshold is still refused.
        (f"{_FOUR}, threshold=0.9, model='m'", ["unknown kwarg(s): 'model'."]),
        # The name docs/architecture.md used to give for `judge_backend`.
        (
            "suite='s', dataset=DS, answer_source=DatasetEchoSource(), judge=_Judge()",
            ["unknown kwarg(s): 'judge'."],
        ),
        # A misspelt REQUIRED kwarg is named as a typo, not only as an absence.
        (
            "suite='s', datset=DS, answer_source=DatasetEchoSource(), judge_backend=_Judge()",
            ["unknown kwarg(s): 'datset' (did you mean 'dataset'?)"],
        ),
        (f"{_FOUR}, Threshold=0.9", ["'Threshold' (did you mean 'threshold'?)"]),
    ],
    ids=["treshold", "cli-flag-and-guess", "beside-valid-threshold", "judge", "datset", "case"],
)
def test_unknown_kwarg_is_a_collection_error(
    pytester: pytest.Pytester, marker_args: str, needles: list[str]
) -> None:
    calls = _make(
        pytester,
        f"""
@pytest.mark.eval({marker_args})
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    _assert_collection_error(result, calls, *needles)


@pytest.mark.parametrize(
    ("marker_args", "needles"),
    [
        (f"'s', {_FOUR}", ["keyword arguments only; got 1 positional argument(s): ['s']"]),
        (f"'s', DS, {_FOUR}", ["keyword arguments only; got 2 positional argument(s)"]),
        # A bare threshold is the positional most likely to be meant as a gate.
        (f"0.9, {_FOUR}", ["keyword arguments only; got 1 positional argument(s): [0.9]"]),
        # Positional-only use: reported as positional, with the accepted names.
        ("'s', DS", ["keyword arguments only; got 2 positional argument(s)"]),
    ],
    ids=["one", "two", "bare-threshold", "positional-only"],
)
def test_positional_argument_is_a_collection_error(
    pytester: pytest.Pytester, marker_args: str, needles: list[str]
) -> None:
    calls = _make(
        pytester,
        f"""
@pytest.mark.eval({marker_args})
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    _assert_collection_error(result, calls, *needles)


def test_class_level_marker_with_unknown_kwarg_is_a_collection_error(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(
        pytester,
        f"""
@pytest.mark.eval({_FOUR}, treshold=0.9)
class TestSuite:
    def test_demo(self, eval_row):
        pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    _assert_collection_error(result, calls, "'treshold' (did you mean 'threshold'?)")


def test_module_level_marker_with_unknown_kwarg_is_a_collection_error(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(
        pytester,
        f"""
pytestmark = pytest.mark.eval({_FOUR}, treshold=0.9)

def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    _assert_collection_error(result, calls, "'treshold' (did you mean 'threshold'?)")


def test_collect_only_reports_the_same_error(pytester: pytest.Pytester) -> None:
    """`--collect-only` is how a reviewer checks a suite without paying for it."""
    calls = _make(
        pytester,
        f"""
@pytest.mark.eval({_FOUR}, treshold=0.9)
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness", "--collect-only", "-q")
    assert result.ret == pytest.ExitCode.INTERRUPTED
    assert "'treshold' (did you mean 'threshold'?)" in result.stdout.str()
    assert not calls.exists()


# --- controls: green before and after the fix -------------------------------


def test_all_six_kwargs_collect_and_gate_at_the_written_threshold(
    pytester: pytest.Pytester,
) -> None:
    """Control: the full valid marker is untouched, and 0.9 really gates at 0.9."""
    calls = _make(
        pytester,
        f"""
@pytest.mark.eval({_FOUR}, threshold=0.9, rubric="Score the answer.")
def test_strict(eval_row):
    pass

@pytest.mark.eval({_FOUR}, threshold=0.5, rubric="Score the answer.")
def test_lenient(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    result.assert_outcomes(failed=2, passed=2)
    assert "score=0.700 < threshold=0.900" in result.stdout.str()
    assert calls.read_text().count("call") == 4


def test_four_required_kwargs_alone_gate_at_the_default(pytester: pytest.Pytester) -> None:
    """Control: omitting both optional kwargs is still the documented default."""
    _make(
        pytester,
        f"""
@pytest.mark.eval({_FOUR})
def test_demo(eval_row):
    pass
""",
    )
    pytester.runpytest("-p", "eval_harness").assert_outcomes(passed=2)


def test_missing_required_kwarg_is_still_reported_as_missing(
    pytester: pytest.Pytester,
) -> None:
    """Control: with nothing unknown, the older missing-kwarg message is unchanged."""
    calls = _make(
        pytester,
        """
@pytest.mark.eval(suite='s', dataset=DS)
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    _assert_collection_error(
        result, calls, "missing required kwargs: ['answer_source', 'judge_backend']"
    )


# --- the function itself -----------------------------------------------------


def _mark(*args: object, **kwargs: object) -> pytest.Mark:
    return pytest.mark.eval(*args, **kwargs).mark


def test_positional_is_reported_before_unknown_and_missing() -> None:
    with pytest.raises(ValueError, match="keyword arguments only; got 1 positional"):
        _read_marker(_mark("s", treshold=0.9))


def test_unknown_is_reported_before_missing() -> None:
    with pytest.raises(ValueError, match="unknown kwarg") as excinfo:
        _read_marker(_mark(treshold=0.9))
    message = str(excinfo.value)
    assert "unknown kwarg(s): 'treshold'" in message
    assert "missing required" not in message


def test_bare_marker_is_reported_as_missing_everything() -> None:
    """Control: `@pytest.mark.eval` with no call has neither args nor kwargs."""
    with pytest.raises(ValueError, match="missing required kwargs"):
        _read_marker(pytest.mark.eval.mark)


# --- what the docs tell a user to write --------------------------------------


def _readme_marker_example() -> str:
    readme = (_REPO / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    examples = [b for b in blocks if "@pytest.mark.eval(" in b]
    assert len(examples) == 1, "expected exactly one @pytest.mark.eval example in README.md"
    return examples[0]


def test_readme_example_runs_as_documented(pytester: pytest.Pytester) -> None:
    """The README's marker example collects and passes, changed only where it must be.

    Two substitutions keep it hermetic: the real `AnthropicBackend()` becomes a
    stub (the README's own comment says stubs work in CI), and the dataset path
    becomes absolute because `pytester` runs in a temporary directory. Every
    kwarg name, and the test function, are the README's.
    """
    example = _readme_marker_example()
    assert "judge_backend=AnthropicBackend()," in example
    relative = 'dataset="fixtures/sample_factuality_v1.jsonl"'
    assert relative in example
    dataset = _REPO / "fixtures" / "sample_factuality_v1.jsonl"
    rows = sum(1 for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip())
    source = (
        example.replace("judge_backend=AnthropicBackend(),", "judge_backend=_Stub(),")
        .replace(relative, f'dataset=r"{dataset}"')
        .replace(
            "@pytest.mark.eval(",
            "class _Stub:\n"
            "    def complete(self, system, user):\n"
            '        return "SCORE: 1.0\\nREASONING: ok."\n\n'
            "@pytest.mark.eval(",
        )
    )
    pytester.makepyfile(source)
    result = pytester.runpytest("-p", "eval_harness")
    result.assert_outcomes(passed=rows)


def test_markers_help_states_keyword_only(pytester: pytest.Pytester) -> None:
    result = pytester.runpytest("-p", "eval_harness", "--markers")
    out = result.stdout.str()
    assert "@pytest.mark.eval(*, suite, dataset, answer_source, judge_backend" in out
    assert "Keyword arguments only" in out


def test_architecture_doc_names_only_accepted_kwargs() -> None:
    """The Layer 5 line used to write `judge=...`, a kwarg the marker never read."""
    text = (_REPO / "docs" / "architecture.md").read_text(encoding="utf-8")
    calls = re.findall(r"@pytest\.mark\.eval\(([^)]*)\)", text)
    named = {name for call in calls for name in re.findall(r"(\w+)=", call)}
    assert named, "expected docs/architecture.md to show the marker's kwargs"
    assert named <= {"suite", "dataset", "answer_source", "judge_backend", "threshold", "rubric"}
