"""An eval marker on `pytest.param(..., marks=...)` is a collection error (issue #471).

`pytest_generate_tests` reads the eval marker from the test's definition node,
and a mark given to `pytest.param` is not on that node: pytest attaches it to
each item when the item is built. So none of the collection checks (#462, #465,
#467) ever saw it. Beside a marker on the function it was ignored whole, and on
its own it gave one unparametrized item that failed in setup with
`fixture 'eval_row' not found`.

It is refused now, at collection, with no judge call. The controls at the
bottom pin what must keep working: `pytest.param` with other marks on an eval
test, and plain parametrization.

The last test covers issue #472 through the same fixture file: an int too large
for a float as `threshold` gets the marker's own threshold error.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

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

# The judge scores every row 0.7 and logs each call, so a test can assert both
# which threshold gated and that a refused file never reached the judge.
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

BASE = dict(
    suite="s", dataset=r"{dataset}", answer_source=DatasetEchoSource(), judge_backend=_Judge()
)
"""


def _make(pytester: pytest.Pytester, body: str) -> Path:
    dataset = pytester.path / "sample.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n")
    calls = pytester.path / "calls.log"
    pytester.makepyfile(_PRELUDE.format(calls=calls, dataset=dataset) + body)
    return calls


def _flat(text: str) -> str:
    """The terminal wraps long `E` lines; compare on the unwrapped text."""
    return re.sub(r"\s+", " ", text.replace("\nE   ", " "))


def _judge_calls(calls: Path) -> int:
    return len(calls.read_text().splitlines()) if calls.exists() else 0


_ONLY_ON_PARAM = "fail in setup with \"fixture 'eval_row' not found\""
_BESIDE_ANOTHER = "A marker there is never read"

_REFUSED = {
    # The issue's headline: four mistakes on the param marker, none reported,
    # and the function's marker gated.
    "beside-a-function-marker": (
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.parametrize(
    "model",
    [
        pytest.param(
            "small",
            marks=pytest.mark.eval("positional", treshold=0.9, judge_backend=None, threshold="x"),
        )
    ],
)
def test_demo(model):
    pass
""",
        "::test_demo[qa_001-small] carries one",
        _BESIDE_ANOTHER,
    ),
    # A well-formed param marker beside a function marker was dropped too: the
    # 0.9 gate written on the parameter never ran.
    "well-formed-beside-a-function-marker": (
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.parametrize(
    "model", [pytest.param("small", marks=pytest.mark.eval(**BASE, threshold=0.9))]
)
def test_demo(model):
    pass
""",
        "::test_demo[qa_001-small] carries one",
        _BESIDE_ANOTHER,
    ),
    "beside-a-class-marker": (
        """
@pytest.mark.eval(**BASE, threshold=0.1)
class TestDemo:
    @pytest.mark.parametrize(
        "model", [pytest.param("small", marks=pytest.mark.eval(**BASE, threshold=0.9))]
    )
    def test_demo(self, model):
        pass
""",
        "::TestDemo::test_demo[qa_001-small] carries one",
        _BESIDE_ANOTHER,
    ),
    "beside-a-module-marker": (
        """
pytestmark = pytest.mark.eval(**BASE, threshold=0.1)

@pytest.mark.parametrize(
    "model", [pytest.param("small", marks=pytest.mark.eval(**BASE, threshold=0.9))]
)
def test_demo(model):
    pass
""",
        "::test_demo[qa_001-small] carries one",
        _BESIDE_ANOTHER,
    ),
    # The marker only on the param: one item, no rows, a setup error.
    "only-on-the-param": (
        """
@pytest.mark.parametrize(
    "model", [pytest.param("small", marks=pytest.mark.eval(**BASE, threshold=0.1))]
)
def test_demo(model, eval_row):
    pass
""",
        "::test_demo[small] carries one",
        _ONLY_ON_PARAM,
    ),
    "only-on-the-param-body-without-eval-row": (
        """
@pytest.mark.parametrize(
    "model", [pytest.param("small", marks=pytest.mark.eval(**BASE, threshold=0.1))]
)
def test_demo(model):
    pass
""",
        "::test_demo[small] carries one",
        _ONLY_ON_PARAM,
    ),
    # One marked parameter among unmarked ones: the first item is fine, the
    # second is named.
    "second-of-three-params": (
        """
@pytest.mark.parametrize(
    "model",
    ["small", pytest.param("medium", marks=pytest.mark.eval(**BASE, threshold=0.1)), "large"],
)
def test_demo(model):
    pass
""",
        "::test_demo[medium] carries one",
        _ONLY_ON_PARAM,
    ),
    # A list of marks with the eval marker after another mark.
    "in-a-list-of-marks": (
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.parametrize(
    "model",
    [
        pytest.param(
            "small", marks=[pytest.mark.slow_ish, pytest.mark.eval(**BASE, threshold=0.9)]
        )
    ],
)
def test_demo(model):
    pass
""",
        "::test_demo[qa_001-small] carries one",
        _BESIDE_ANOTHER,
    ),
    # Two parametrize decorators; the marker rides on the outer one.
    "on-the-second-parametrize": (
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.parametrize("size", [pytest.param(1, marks=pytest.mark.eval(**BASE))])
@pytest.mark.parametrize("model", ["small"])
def test_demo(model, size):
    pass
""",
        "::test_demo[qa_001-small-1] carries one",
        _BESIDE_ANOTHER,
    ),
    # Parametrized from a conftest-style hook rather than a decorator.
    "from-metafunc-parametrize": (
        """
def pytest_generate_tests(metafunc):
    if "model" in metafunc.fixturenames:
        metafunc.parametrize(
            "model", [pytest.param("small", marks=pytest.mark.eval(**BASE, threshold=0.1))]
        )

def test_demo(model):
    pass
""",
        "::test_demo[small] carries one",
        _ONLY_ON_PARAM,
    ),
}


@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_param_level_eval_marker_is_a_collection_error(
    pytester: pytest.Pytester, case: str
) -> None:
    body, names_item, consequence = _REFUSED[case]
    calls = _make(pytester, body)
    result = pytester.runpytest(
        "-p", "no:cacheprovider", "-W", "ignore::pytest.PytestUnknownMarkWarning"
    )
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    result.assert_outcomes(errors=1)
    assert "error during collection" in out
    assert (
        "ValueError: @pytest.mark.eval cannot be given through pytest.param(..., marks=...)" in out
    )
    assert names_item in out
    assert consequence in out
    assert "Put the eval marker on the function, class or module" in out
    assert "fixture 'eval_row' not found" not in out.replace(_ONLY_ON_PARAM, "")
    assert _judge_calls(calls) == 0, "the judge was called for a test that must not collect"


def test_collect_only_reports_the_refusal_too(pytester: pytest.Pytester) -> None:
    body, names_item, _ = _REFUSED["only-on-the-param"]
    calls = _make(pytester, body)
    result = pytester.runpytest("--collect-only", "-q")
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    assert "cannot be given through pytest.param(..., marks=...)" in out
    assert names_item in out
    assert _judge_calls(calls) == 0


def test_a_function_marker_mistake_is_reported_before_the_param_marker(
    pytester: pytest.Pytester,
) -> None:
    # The function's marker is read first (it is what generates the rows), so
    # its own mistake is the error shown; the param marker is not reached.
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, treshold=0.9)
@pytest.mark.parametrize("model", [pytest.param("small", marks=pytest.mark.eval(**BASE))])
def test_demo(model):
    pass
""",
    )
    result = pytester.runpytest()
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    assert "unknown kwarg(s): 'treshold'" in out
    assert _judge_calls(calls) == 0


# --- controls: what must keep collecting -----------------------------------


def test_control_other_marks_on_pytest_param_still_collect(pytester: pytest.Pytester) -> None:
    # 2 rows x 3 params. `skip` skips its two items before any fixture runs;
    # the strict xfail body raises, so its two items are xfailed (the judge is
    # still called for them, in setup); the plain param passes.
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.parametrize(
    "model",
    [
        "small",
        pytest.param("medium", marks=pytest.mark.skip(reason="not today")),
        pytest.param("large", marks=pytest.mark.xfail(strict=True, reason="known")),
    ],
)
def test_demo(model, eval_row):
    assert model != "large"
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=2, skipped=2, xfailed=2)
    assert _judge_calls(calls) == 4


def test_control_param_marks_do_not_change_the_gate(pytester: pytest.Pytester) -> None:
    # The function's 0.9 gate fails both rows of the unskipped param (the
    # judge scores 0.7): a pytest.param with a non-eval mark changes nothing.
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.parametrize(
    "model", ["small", pytest.param("medium", marks=pytest.mark.skip(reason="not today"))]
)
def test_demo(model):
    pass
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=2, skipped=2)
    assert _judge_calls(calls) == 2


def test_control_plain_parametrize_on_an_eval_test(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.parametrize("model", ["small", pytest.param("large", id="big")])
def test_demo(model):
    pass
""",
    )
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=4)
    result.stdout.fnmatch_lines(
        ["*::test_demo?qa_001-small? PASSED*", "*::test_demo?qa_002-big? PASSED*"]
    )
    assert _judge_calls(calls) == 4


def test_control_param_marks_on_a_test_without_any_eval_marker(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
@pytest.mark.parametrize(
    "model", ["small", pytest.param("large", marks=pytest.mark.skip(reason="not today"))]
)
def test_demo(model):
    pass

class TestPlain:
    def test_method(self):
        pass
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=2, skipped=1)
    assert _judge_calls(calls) == 0


# --- issue #472: an int too large for a float as the threshold --------------

_THRESHOLDS = {
    "huge-int": "10**400",
    "huge-negative-int": "-(10**400)",
    "just-past-float-max": "2**1024",
    # Controls: already refused with the same message before #472.
    "largest-float-sized-int": "2**1023",
    "string": '"0.9"',
    "bool": "True",
    "nan": 'float("nan")',
    "too-high": "1.5",
    "negative": "-1",
}


@pytest.mark.parametrize("case", sorted(_THRESHOLDS))
def test_unusable_threshold_is_the_markers_own_collection_error(
    pytester: pytest.Pytester, case: str
) -> None:
    calls = _make(
        pytester,
        f"""
@pytest.mark.eval(**BASE, threshold={_THRESHOLDS[case]})
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest()
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    result.assert_outcomes(errors=1)
    assert "ValueError: @pytest.mark.eval threshold must be a finite number in [0, 1]; got" in out
    assert "OverflowError" not in out
    assert _judge_calls(calls) == 0


def test_huge_int_threshold_message_is_short_and_says_why(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=10**400)
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest()
    out = _flat(result.stdout.str())
    assert "got 1" + "0" * 56 + "... (int), which is too large to be a float" in out
    assert "0" * 100 not in out
    assert _judge_calls(calls) == 0
