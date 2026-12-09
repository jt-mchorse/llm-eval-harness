"""An eval marker that gates a `unittest.TestCase` test is a collection error (issue #475).

pytest collects `unittest.TestCase` methods through its unittest integration,
which never calls `pytest_generate_tests`, so the plugin's dataset rows are not
generated for them. The run-time fixtures still find the marker and ask for
`eval_row`: each such test was collected and then failed in setup with
`fixture 'eval_row' not found`, with no judge call.

It is refused now when the class is collected, in the same style as the
refusals of #462, #465, #467 and #471. The controls at the bottom pin what must
keep collecting: an unmarked `TestCase`, a plain eval-marked class, an
eval-marked function beside an unmarked `TestCase`, and a marked `TestCase`
that has no test methods.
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

# The judge scores every row 0.7 and logs each call, so a test can assert that
# a refused file never reached the judge.
_PRELUDE = """
import pathlib
import unittest
import pytest
from eval_harness.runner import DatasetEchoSource

CALLS = pathlib.Path(r"{calls}")

class _Judge:
    def complete(self, system, user):
        with CALLS.open("a") as fh:
            fh.write("call\\n")
        return "SCORE: 0.7\\nREASONING: partly right."

BASE = dict(
    suite="s",
    dataset=r"{dataset}",
    answer_source=DatasetEchoSource(),
    judge_backend=_Judge(),
    threshold=0.1,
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


_CONSEQUENCE = "fail in setup with \"fixture 'eval_row' not found\""

# case -> (module body, the test the error names, the level it names)
_REFUSED = {
    # The issue's example.
    "on-the-class": (
        """
@pytest.mark.eval(**BASE)
class TestThing(unittest.TestCase):
    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on class TestThing.",
    ),
    "on-the-class-two-methods": (
        """
@pytest.mark.eval(**BASE)
class TestThing(unittest.TestCase):
    def test_one(self):
        pass

    def test_two(self):
        pass
""",
        "::TestThing::test_one is gated by the one on class TestThing "
        "(1 more test method(s) of TestThing are gated by one too).",
    ),
    "class-pytestmark-attribute": (
        """
class TestThing(unittest.TestCase):
    pytestmark = pytest.mark.eval(**BASE)

    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on class TestThing.",
    ),
    # Only the marked method is gated; its unmarked sibling is not counted.
    "on-one-method": (
        """
class TestThing(unittest.TestCase):
    def test_a_plain(self):
        pass

    @pytest.mark.eval(**BASE)
    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on method TestThing.test_one.",
    ),
    "module-pytestmark": (
        """
pytestmark = pytest.mark.eval(**BASE)

class TestThing(unittest.TestCase):
    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on module test_module_pytestmark.py.",
    ),
    # The module marker works for the function beside the TestCase (it ran its
    # two rows before this check); the TestCase method is what is refused.
    "module-pytestmark-beside-a-function": (
        """
pytestmark = pytest.mark.eval(**BASE)

def test_fn():
    pass

class TestThing(unittest.TestCase):
    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on module "
        "test_module_pytestmark_beside_a_function.py.",
    ),
    # pytest attaches a base class's marker to the subclass's node.
    "inherited-from-a-plain-base": (
        """
@pytest.mark.eval(**BASE)
class Base:
    pass

class TestThing(Base, unittest.TestCase):
    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on class TestThing (a base class's "
        "marker counts as the class's own; these come from Base).",
    ),
    # A method marker is closer than the class's, so it is the one named, and
    # the sibling is gated by the class's.
    "on-the-class-and-a-method": (
        """
@pytest.mark.eval(**BASE)
class TestThing(unittest.TestCase):
    @pytest.mark.eval(**BASE)
    def test_one(self):
        pass

    def test_two(self):
        pass
""",
        "::TestThing::test_one is gated by the one on method TestThing.test_one "
        "(1 more test method(s) of TestThing are gated by one too).",
    ),
    # unittest's own fallback: a TestCase with only `runTest`.
    "runtest-only": (
        """
@pytest.mark.eval(**BASE)
class TestThing(unittest.TestCase):
    def runTest(self):
        pass
""",
        "::TestThing::runTest is gated by the one on class TestThing.",
    ),
    # The marker itself is not read: the class cannot use any eval marker, so
    # a misspelt kwarg on it gets this error, not the kwarg's.
    "with-a-misspelt-kwarg": (
        """
@pytest.mark.eval(**BASE, treshold=0.9)
class TestThing(unittest.TestCase):
    def test_one(self):
        pass
""",
        "::TestThing::test_one is gated by the one on class TestThing.",
    ),
}


@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_eval_marker_on_a_unittest_testcase_is_a_collection_error(
    pytester: pytest.Pytester, case: str
) -> None:
    body, names_test = _REFUSED[case]
    dataset = pytester.path / "sample.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n")
    calls = pytester.path / "calls.log"
    module = "test_" + case.replace("-", "_")
    pytester.makepyfile(**{module: _PRELUDE.format(calls=calls, dataset=dataset) + body})
    result = pytester.runpytest("-p", "no:cacheprovider")
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    result.assert_outcomes(errors=1)
    assert "error during collection" in out
    assert "ValueError: @pytest.mark.eval is not supported on unittest.TestCase tests; " in out
    assert f"{module}.py{names_test}" in out
    assert _CONSEQUENCE in out
    assert "does not inherit from unittest.TestCase" in out
    assert "fixture 'eval_row' not found" not in out.replace(_CONSEQUENCE, "")
    assert _judge_calls(calls) == 0, "the judge was called for a file that must not collect"


def test_collect_only_reports_the_refusal_too(pytester: pytest.Pytester) -> None:
    calls = _make(pytester, _REFUSED["on-the-class"][0])
    result = pytester.runpytest("--collect-only", "-q")
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    assert "is not supported on unittest.TestCase tests" in out
    assert "::TestThing::test_one is gated by the one on class TestThing." in out
    assert _judge_calls(calls) == 0


def test_a_skipped_testcase_is_refused_like_any_other(pytester: pytest.Pytester) -> None:
    # Collection checks do not look at skips: an eval-marked plain function
    # under `@pytest.mark.skip` is still read, and refused for a bad kwarg, at
    # collection (the control below). A skipped TestCase is treated the same
    # way. Before this check it was collected and reported as 1 skipped.
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE)
@unittest.skip("not today")
class TestThing(unittest.TestCase):
    def test_one(self):
        pass
""",
    )
    result = pytester.runpytest()
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    assert "is not supported on unittest.TestCase tests" in out
    assert _judge_calls(calls) == 0


# --- controls: what must keep collecting -----------------------------------


def test_control_a_skipped_plain_function_is_still_checked_at_collection(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(
        pytester,
        """
@pytest.mark.skip(reason="not today")
@pytest.mark.eval(**BASE, treshold=0.9)
def test_demo():
    pass
""",
    )
    result = pytester.runpytest()
    out = _flat(result.stdout.str())
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    assert "unknown kwarg(s): 'treshold'" in out
    assert _judge_calls(calls) == 0


def test_control_unmarked_testcase_runs(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
class TestThing(unittest.TestCase):
    def test_one(self):
        self.assertTrue(True)

    def test_two(self):
        self.assertEqual(1, 2)

    @unittest.skip("not today")
    def test_three(self):
        pass
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1, failed=1, skipped=1)
    assert _judge_calls(calls) == 0


def test_control_eval_function_beside_an_unmarked_testcase(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
class TestThing(unittest.TestCase):
    def test_one(self):
        pass

@pytest.mark.eval(**BASE)
def test_demo():
    pass
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=3)
    assert _judge_calls(calls) == 2


def test_control_eval_marker_on_a_plain_class(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE)
class TestThing:
    def test_one(self):
        pass

    def test_two(self, eval_row):
        pass
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=4)
    assert _judge_calls(calls) == 4


def test_control_other_marks_on_a_testcase(pytester: pytest.Pytester) -> None:
    calls = _make(
        pytester,
        """
@pytest.mark.slow_ish
class TestThing(unittest.TestCase):
    @pytest.mark.xfail(strict=True, reason="known")
    def test_one(self):
        self.fail("known")

    def test_two(self):
        pass
""",
    )
    result = pytester.runpytest("-W", "ignore::pytest.PytestUnknownMarkWarning")
    result.assert_outcomes(passed=1, xfailed=1)
    assert _judge_calls(calls) == 0


def test_control_marked_testcase_without_test_methods_collects(
    pytester: pytest.Pytester,
) -> None:
    # Nothing is collected from the class, so nothing failed before and
    # nothing is refused now; the function beside it runs.
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE)
class TestThing(unittest.TestCase):
    def helper(self):
        pass

@pytest.mark.eval(**BASE)
class TestHidden(unittest.TestCase):
    __test__ = False

    def test_one(self):
        pass

def test_plain():
    pass
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1)
    assert _judge_calls(calls) == 0
