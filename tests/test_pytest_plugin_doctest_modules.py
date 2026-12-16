"""A doctest in an eval-marked module runs as a plain doctest (issue #480).

Under `--doctest-modules`, pytest collects a module's doctests as items that
inherit the module's `pytestmark`. The plugin's autouse fixture looked up the
closest eval marker on every item and asked for `judge_score`, which needs
`eval_row`; only test functions are parametrized with it. So each doctest in a
module whose `pytestmark` carried the eval marker failed in setup with
`fixture 'eval_row' not found`. On main, for a module with two doctests and
one eval test over two rows: 2 passed, 2 errors.

The fixture now leaves anything that is not a test function alone. The
controls at the bottom pin what already worked: a marker on the function or on
a class, a marked module without `--doctest-modules`, and a doctest text file
beside a marked module.
"""

from __future__ import annotations

import json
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

# The module docstring carries one doctest and `helper` carries another. The
# judge scores every row 0.7 and logs each call, so a test can assert that a
# doctest never reached the judge and that every row still did.
_PRELUDE = '''
"""Module doc.

>>> 1 + 1
{module_doctest_result}
"""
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
    suite="s",
    dataset=r"{dataset}",
    answer_source=DatasetEchoSource(),
    judge_backend=_Judge(),
    threshold={threshold},
)

def helper():
    """
    >>> helper()
    3
    """
    return 3
'''

_MODULE_MARK = """
pytestmark = pytest.mark.eval(**BASE)

def test_a():
    pass
"""

_MODULE_MARK_LIST = """
pytestmark = [pytest.mark.eval(**BASE)]

def test_a():
    pass
"""

_MODULE_MARK_WITH_FIXTURE_DOCTEST = """
pytestmark = pytest.mark.eval(**BASE)

def uses_a_fixture():
    '''
    >>> getfixture("tmp_path").is_dir()
    True
    '''

def test_a():
    pass
"""

_FUNCTION_MARK = """
@pytest.mark.eval(**BASE)
def test_a():
    pass
"""

_CLASS_MARK = """
@pytest.mark.eval(**BASE)
class TestThing:
    def test_a(self):
        '''
        >>> 2 + 2
        4
        '''
"""


def _make(
    pytester: pytest.Pytester,
    body: str,
    *,
    threshold: float = 0.1,
    module_doctest_result: str = "2",
) -> Path:
    dataset = pytester.path / "sample.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n")
    calls = pytester.path / "calls.log"
    prelude = _PRELUDE.format(
        calls=calls,
        dataset=dataset,
        threshold=threshold,
        module_doctest_result=module_doctest_result,
    )
    pytester.makepyfile(test_mod=prelude.lstrip("\n") + body)
    return calls


def _judge_calls(calls: Path) -> int:
    return len(calls.read_text().splitlines()) if calls.exists() else 0


# ------------------------------------------------------------------ the bug


@pytest.mark.parametrize("body", [_MODULE_MARK, _MODULE_MARK_LIST], ids=["single", "list"])
def test_doctests_in_a_module_with_an_eval_pytestmark_pass(
    pytester: pytest.Pytester, body: str
) -> None:
    calls = _make(pytester, body)
    result = pytester.runpytest("--doctest-modules", "-v")
    # Two doctests and one eval test over two rows.
    result.assert_outcomes(passed=4)
    result.stdout.no_fnmatch_line("*fixture 'eval_row' not found*")
    result.stdout.fnmatch_lines(
        [
            "*test_mod.py::test_mod PASSED*",
            "*test_mod.py::test_mod.helper PASSED*",
            "*test_mod.py::test_a?qa_001? PASSED*",
            "*test_mod.py::test_a?qa_002? PASSED*",
        ]
    )
    # One judge call per dataset row, none for a doctest.
    assert _judge_calls(calls) == len(_ROWS)


def test_a_failing_doctest_in_an_eval_marked_module_fails_as_a_doctest(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(pytester, _MODULE_MARK, module_doctest_result="3")
    result = pytester.runpytest("--doctest-modules")
    result.assert_outcomes(passed=3, failed=1)
    result.stdout.no_fnmatch_line("*fixture 'eval_row' not found*")
    result.stdout.fnmatch_lines(["*[[]doctest[]] test_mod*", "Expected:", "    3", "Got:", "    2"])
    assert _judge_calls(calls) == len(_ROWS)


def test_the_eval_rows_still_gate_beside_doctests(pytester: pytest.Pytester) -> None:
    # The judge scores 0.7; a 0.9 threshold fails every row and no doctest.
    calls = _make(pytester, _MODULE_MARK, threshold=0.9)
    result = pytester.runpytest("--doctest-modules")
    result.assert_outcomes(passed=2, failed=2)
    result.stdout.fnmatch_lines(["*eval_row.id='qa_001' score=0.7* < threshold=0.9*"])
    assert _judge_calls(calls) == len(_ROWS)


def test_a_doctest_in_an_eval_marked_module_can_use_a_fixture(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(pytester, _MODULE_MARK_WITH_FIXTURE_DOCTEST)
    result = pytester.runpytest("--doctest-modules")
    result.assert_outcomes(passed=5)
    assert _judge_calls(calls) == len(_ROWS)


def test_only_the_doctests_of_an_eval_marked_module_can_be_selected(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(pytester, _MODULE_MARK)
    result = pytester.runpytest("--doctest-modules", "test_mod.py::test_mod.helper")
    result.assert_outcomes(passed=1)
    assert _judge_calls(calls) == 0


# ------------------------------------------------------------------ controls


def test_a_function_level_marker_beside_doctests_passes(pytester: pytest.Pytester) -> None:
    calls = _make(pytester, _FUNCTION_MARK)
    result = pytester.runpytest("--doctest-modules")
    result.assert_outcomes(passed=4)
    assert _judge_calls(calls) == len(_ROWS)


def test_a_class_level_marker_does_not_reach_a_method_doctest(
    pytester: pytest.Pytester,
) -> None:
    # The module doctest, `helper`, the method's doctest and two eval rows.
    calls = _make(pytester, _CLASS_MARK)
    result = pytester.runpytest("--doctest-modules")
    result.assert_outcomes(passed=5)
    assert _judge_calls(calls) == len(_ROWS)


def test_an_eval_marked_module_without_doctest_modules_runs_its_rows(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(pytester, _MODULE_MARK)
    result = pytester.runpytest()
    result.assert_outcomes(passed=2)
    assert _judge_calls(calls) == len(_ROWS)


def test_a_doctest_text_file_beside_an_eval_marked_module_passes(
    pytester: pytest.Pytester,
) -> None:
    calls = _make(pytester, _MODULE_MARK)
    pytester.maketxtfile(test_notes=">>> 1 + 2\n3\n")
    result = pytester.runpytest("test_notes.txt", "test_mod.py")
    result.assert_outcomes(passed=3)
    assert _judge_calls(calls) == len(_ROWS)
