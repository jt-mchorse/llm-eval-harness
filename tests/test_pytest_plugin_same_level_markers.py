"""Two `@pytest.mark.eval` markers at one level are a collection error (issue #465).

The plugin read `get_closest_marker("eval")` and nothing else, so a second
marker on the same test was dropped without a word. Stacked on one function the
bottom decorator won, so a `threshold=0.9` written on top never gated; a
`pytestmark` list used its first entry; and a marked class inheriting from a
marked base class used the base's marker, because pytest attaches the markers
of every class in the MRO to the one class node.

The rule now: the closest level that carries an eval marker (the function, else
its class, else its module) must carry exactly one. A marker on a closer level
still overrides one on a farther level, which is ordinary pytest behaviour and
is pinned by the controls at the bottom of this file.

As in tests/test_pytest_plugin_marker_arguments.py, every refusal is asserted
through `pytester`, because the point is that it arrives at collection with no
judge call.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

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

# The judge scores every row 0.7, so a 0.9 gate fails both rows and a 0.1 gate
# passes both: which marker gated is visible in the outcome. Each judge call
# leaves a line in `calls.log` so a test can assert none was made.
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


def _assert_same_level_error(result: pytest.RunResult, calls: Path, *needles: str) -> None:
    assert result.ret == pytest.ExitCode.INTERRUPTED, result.stdout.str()
    result.assert_outcomes(errors=1)
    out = _flat(result.stdout.str())
    assert "error during collection" in out
    assert "ValueError: @pytest.mark.eval is applied" in out
    for needle in needles:
        assert needle in out, f"missing {needle!r} in:\n{out}"
    # The message always says what to do and what is still allowed.
    assert "Keep one eval marker per function, per class" in out
    assert "a marker on a function still overrides one on its class" in out
    assert not calls.exists(), "the judge was called for a test that must not collect"


_REFUSED = {
    # The issue's headline: the strict threshold on top never gated.
    "stacked-top-strict": (
        """
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row):
    pass
""",
        [
            "applied 2 times at one level, on function test_demo,",
            "can gate test_stacked_top_strict.py::test_demo.",
            "They differ in: threshold=0.1 vs threshold=0.9.",
        ],
    ),
    # Swapped, the bottom decorator is the strict one; still two gates written.
    "stacked-top-lenient": (
        """
@pytest.mark.eval(**BASE, threshold=0.1)
@pytest.mark.eval(**BASE, threshold=0.9)
def test_demo(eval_row):
    pass
""",
        ["on function test_demo,", "They differ in: threshold=0.9 vs threshold=0.1."],
    ),
    "three-on-a-function": (
        """
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.5)
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row):
    pass
""",
        [
            "applied 3 times at one level, on function test_demo,",
            "threshold=0.1 vs threshold=0.5 vs threshold=0.9.",
        ],
    ),
    # A kwarg present on one marker and absent on the other is a difference.
    "one-omits-a-kwarg": (
        """
@pytest.mark.eval(**BASE, threshold=0.9, rubric="Score it.")
@pytest.mark.eval(**BASE, threshold=0.9)
def test_demo(eval_row):
    pass
""",
        ["They differ in: rubric not given vs rubric='Score it.'."],
    ),
    # The same decorator applied twice is still two markers on one function.
    "identical": (
        """
strict = pytest.mark.eval(**BASE, threshold=0.9)

@strict
@strict
def test_demo(eval_row):
    pass
""",
        ["on function test_demo,", "Their arguments are identical."],
    ),
    "two-decorators-on-a-class": (
        """
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.1)
class TestSuite:
    def test_demo(self, eval_row):
        pass
""",
        [
            "on class TestSuite,",
            "::TestSuite::test_demo.",
            "They differ in: threshold=0.1 vs threshold=0.9.",
        ],
    ),
    "class-pytestmark-list": (
        """
class TestSuite:
    pytestmark = [
        pytest.mark.eval(**BASE, threshold=0.9),
        pytest.mark.eval(**BASE, threshold=0.1),
    ]

    def test_demo(self, eval_row):
        pass
""",
        ["on class TestSuite,", "They differ in: threshold=0.9 vs threshold=0.1."],
    ),
    "module-pytestmark-list": (
        """
pytestmark = [
    pytest.mark.eval(**BASE, threshold=0.9),
    pytest.mark.eval(**BASE, threshold=0.1),
]

def test_demo(eval_row):
    pass
""",
        [
            "on module test_module_pytestmark_list.py,",
            "They differ in: threshold=0.9 vs threshold=0.1.",
        ],
    ),
    # pytest puts a base class's marker and the subclass's on the same class
    # node, and the base's came first: the subclass's 0.1 was the one ignored.
    "marked-subclass-of-a-marked-base": (
        """
@pytest.mark.eval(**BASE, threshold=0.9)
class Base:
    def test_demo(self, eval_row):
        pass

@pytest.mark.eval(**BASE, threshold=0.1)
class TestSub(Base):
    pass
""",
        [
            "on class TestSub (a base class's marker counts as the class's own; "
            "these come from Base, TestSub),",
            "::TestSub::test_demo.",
            "threshold=0.9",
            "threshold=0.1",
        ],
    ),
    # Neither marker is written on the collected class itself.
    "two-marked-bases": (
        """
@pytest.mark.eval(**BASE, threshold=0.9)
class Base:
    def test_demo(self, eval_row):
        pass

@pytest.mark.eval(**BASE, threshold=0.1)
class Mixin:
    pass

class TestSub(Mixin, Base):
    pass
""",
        ["on class TestSub (a base class's marker counts as the class's own; these come from"],
    ),
    # The function is the closest level, so its pair is what is refused even
    # though a class marker sits above it.
    "stacked-method-under-a-class-marker": (
        """
@pytest.mark.eval(**BASE, threshold=0.5)
class TestSuite:
    @pytest.mark.eval(**BASE, threshold=0.9)
    @pytest.mark.eval(**BASE, threshold=0.1)
    def test_demo(self, eval_row):
        pass
""",
        ["on function test_demo,", "They differ in: threshold=0.1 vs threshold=0.9."],
    ),
    # A parametrized function is still one function: one error, not one per case.
    "stacked-and-parametrized": (
        """
@pytest.mark.parametrize("case", ["a", "b"])
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row, case):
    pass
""",
        ["on function test_demo,", "They differ in: threshold=0.1 vs threshold=0.9."],
    ),
    # Two markers are reported as two markers even when one also has a typo;
    # the typo shows up as the difference between them.
    "one-of-the-two-is-misspelt": (
        """
@pytest.mark.eval(**BASE, treshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row):
    pass
""",
        ["threshold=0.1 vs threshold not given; treshold not given vs treshold=0.9."],
    ),
}


@pytest.mark.parametrize("name", list(_REFUSED))
def test_two_markers_at_one_level_are_a_collection_error(
    pytester: pytest.Pytester, name: str
) -> None:
    body, needles = _REFUSED[name]
    # The module is named after the case so the nodeid in the message is checkable.
    dataset = pytester.path / "sample.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n")
    calls = pytester.path / "calls.log"
    module = "test_" + name.replace("-", "_")
    pytester.makepyfile(**{module: _PRELUDE.format(calls=calls, dataset=dataset) + body})
    result = pytester.runpytest("-p", "eval_harness")
    _assert_same_level_error(result, calls, *needles)


def test_collect_only_reports_the_same_error(pytester: pytest.Pytester) -> None:
    """`--collect-only` is how a reviewer checks a suite without paying for it."""
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness", "--collect-only", "-q")
    assert result.ret == pytest.ExitCode.INTERRUPTED
    assert "They differ in: threshold=0.1 vs threshold=0.9." in _flat(result.stdout.str())
    assert not calls.exists()


def test_the_message_says_which_marker_was_being_used(pytester: pytest.Pytester) -> None:
    """The first value listed is the one that gated before the check existed."""
    calls = _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness")
    _assert_same_level_error(
        result,
        calls,
        "They differ in: threshold=0.1 vs threshold=0.9. Until now only the first-listed "
        "marker's values were used; the rest were ignored.",
    )


# --- the difference renderer -------------------------------------------------


def test_a_long_value_is_truncated_in_the_message() -> None:
    from eval_harness.pytest_plugin import _describe_differences

    long_rubric = "Score the answer. " * 20
    text = _describe_differences(
        [pytest.mark.eval(rubric=long_rubric).mark, pytest.mark.eval(rubric="short").mark]
    )
    assert text.startswith("They differ in: rubric='Score the answer. ")
    assert "... vs rubric='short'." in text
    assert len(text) < 120


def test_a_value_whose_equality_raises_counts_as_a_difference() -> None:
    from eval_harness.pytest_plugin import _describe_differences

    class _Awkward:
        def __eq__(self, other: object) -> bool:
            raise RuntimeError("no comparison")

        def __repr__(self) -> str:
            return "<awkward>"

    shared = _Awkward()
    same = _describe_differences(
        [pytest.mark.eval(judge_backend=shared).mark, pytest.mark.eval(judge_backend=shared).mark]
    )
    assert same == "Their arguments are identical."
    different = _describe_differences(
        [
            pytest.mark.eval(judge_backend=_Awkward()).mark,
            pytest.mark.eval(judge_backend=_Awkward()).mark,
        ]
    )
    assert different == "They differ in: judge_backend=<awkward> vs judge_backend=<awkward>."


# --- controls: green before and after the fix -------------------------------


def test_a_closer_level_still_overrides_a_farther_one(pytester: pytest.Pytester) -> None:
    """Control: function over class over module, one marker at each level."""
    calls = _make(
        pytester,
        """
pytestmark = pytest.mark.eval(**BASE, threshold=0.9)

def test_module_gate(eval_row):
    pass

@pytest.mark.eval(**BASE, threshold=0.1)
def test_function_over_module(eval_row):
    pass

@pytest.mark.eval(**BASE, threshold=0.1)
class TestClassOverModule:
    def test_class_gate(self, eval_row):
        pass

    @pytest.mark.eval(**BASE, threshold=0.9)
    def test_function_over_class(self, eval_row):
        pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness", "-rA")
    result.assert_outcomes(passed=4, failed=4)
    out = result.stdout.str()
    for test, outcome in [
        ("test_module_gate", "FAILED"),
        ("test_function_over_module", "PASSED"),
        ("TestClassOverModule::test_class_gate", "PASSED"),
        ("TestClassOverModule::test_function_over_class", "FAILED"),
    ]:
        assert len(re.findall(rf"{outcome} \S+::{test}\[", out)) == 2, (test, out)
    assert calls.read_text().count("call") == 8


def test_one_marker_on_a_parametrized_function_is_one_marker(
    pytester: pytest.Pytester,
) -> None:
    """Control: every parametrized case sees the function's single marker."""
    _make(
        pytester,
        """
@pytest.mark.parametrize("case", ["a", "b", "c"])
@pytest.mark.eval(**BASE, threshold=0.1)
def test_demo(eval_row, case):
    pass
""",
    )
    pytester.runpytest("-p", "eval_harness").assert_outcomes(passed=6)


def test_an_unmarked_subclass_inherits_the_base_class_marker(
    pytester: pytest.Pytester,
) -> None:
    """Control: one marker on a base class reaches the subclass and gates it."""
    _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.9)
class Base:
    def test_inherited(self, eval_row):
        pass

    @pytest.mark.eval(**BASE, threshold=0.1)
    def test_own_marker(self, eval_row):
        pass

class TestSub(Base):
    pass
""",
    )
    result = pytester.runpytest("-p", "eval_harness", "-rA")
    result.assert_outcomes(passed=2, failed=2)
    out = result.stdout.str()
    assert len(re.findall(r"FAILED \S+::TestSub::test_inherited\[", out)) == 2
    assert len(re.findall(r"PASSED \S+::TestSub::test_own_marker\[", out)) == 2


def test_a_marker_reaching_a_class_twice_through_a_diamond_is_one_marker(
    pytester: pytest.Pytester,
) -> None:
    """Control: the MRO lists a shared base once, so its marker arrives once."""
    _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.9)
class Root:
    def test_demo(self, eval_row):
        pass

class Left(Root):
    pass

class Right(Root):
    pass

class TestDiamond(Left, Right):
    pass
""",
    )
    pytester.runpytest("-p", "eval_harness").assert_outcomes(failed=2)


def test_a_doubled_marker_on_a_farther_level_is_overridden_whole(
    pytester: pytest.Pytester,
) -> None:
    """Control: only the level that gates the test is examined.

    The module's pair and the class's pair decide nothing for these two tests,
    because each has its own marker, so they collect and gate at their own
    thresholds as they did before.
    """
    _make(
        pytester,
        """
pytestmark = [
    pytest.mark.eval(**BASE, threshold=0.9),
    pytest.mark.eval(**BASE, threshold=0.8),
]

@pytest.mark.eval(**BASE, threshold=0.1)
def test_under_a_doubled_module(eval_row):
    pass

@pytest.mark.eval(**BASE, threshold=0.9)
@pytest.mark.eval(**BASE, threshold=0.8)
class TestSuite:
    @pytest.mark.eval(**BASE, threshold=0.1)
    def test_under_a_doubled_class(self, eval_row):
        pass
""",
    )
    pytester.runpytest("-p", "eval_harness").assert_outcomes(passed=4)


def test_one_marker_per_test_in_one_module_is_untouched(pytester: pytest.Pytester) -> None:
    """Control: several marked tests side by side are not "the same level"."""
    _make(
        pytester,
        """
@pytest.mark.eval(**BASE, threshold=0.9)
def test_strict(eval_row):
    pass

@pytest.mark.eval(**BASE, threshold=0.1)
def test_lenient(eval_row):
    pass
""",
    )
    pytester.runpytest("-p", "eval_harness").assert_outcomes(passed=2, failed=2)


# --- what the docs tell a user -----------------------------------------------


def test_readme_states_the_rule() -> None:
    readme = re.sub(r"\s+", " ", (_REPO / "README.md").read_text(encoding="utf-8"))
    assert "One eval marker per level" in readme
    assert "overrides one on its class" in readme
    assert "(#465)" in readme
