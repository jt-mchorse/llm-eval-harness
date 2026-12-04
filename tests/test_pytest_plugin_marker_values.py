"""`@pytest.mark.eval` refuses argument values it cannot use (issue #467).

#462 made the marker refuse argument *names* it does not read. The values of
four of the six it does read were still unchecked: `suite` and `dataset` went
through `str()`, a non-string `rubric` went through `str()` and was handed to
the judge as rubric text, and `answer_source` / `judge_backend` were not looked
at until the first row's setup, so `judge_backend=None` collected every row
and then reported one `AttributeError` per row about `.complete`.

The table below is the whole matrix: each of those five kwargs (`threshold`
was already checked) against the same seven wrong-typed values, with what the
marker must now do. It is asserted against `_read_marker` cell by cell, and the
cells the issue names are also driven through `pytester`, because the point is
*when* the error arrives: once, at collection, with no judge call.

The refusals are deliberately narrow. A cell says "accept" wherever the value
works today: an empty `suite` (the plugin never reads the name), and for the
two objects anything with the one method the plugin calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from eval_harness.judge import FAITHFULNESS_RUBRIC
from eval_harness.pytest_plugin import _read_marker
from eval_harness.runner import DatasetEchoSource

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

# Every judge call appends the rubric line it was given to `calls.log`, so a
# test can assert both that no call was made and which rubric a call carried.
_PRELUDE = """
import pathlib
from unittest import mock
import pytest
from eval_harness.runner import DatasetEchoSource

CALLS = pathlib.Path(r"{calls}")

class _Judge:
    def complete(self, system, user):
        with CALLS.open("a") as fh:
            fh.write(user.splitlines()[0] + "\\n")
        return "SCORE: 0.7\\nREASONING: partly right."

class _ClassmethodSource:
    @classmethod
    def answer(cls, example):
        return "an answer"

DS = r"{dataset}"
GOOD = dict(suite="s", dataset=DS, answer_source=DatasetEchoSource(), judge_backend=_Judge())
"""


def _make(pytester: pytest.Pytester, override: str) -> Path:
    dataset = pytester.path / "sample.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in _ROWS) + "\n")
    calls = pytester.path / "calls.log"
    pytester.makepyfile(
        _PRELUDE.format(calls=calls, dataset=dataset)
        + f"""
@pytest.mark.eval(**{{**GOOD, **dict({override})}})
def test_demo(eval_row):
    pass
"""
    )
    return calls


# --- the matrix, against the function ----------------------------------------


class _Backend:
    def complete(self, system: str, user: str) -> str:
        return "SCORE: 0.7\nREASONING: ok."


def _good() -> dict[str, Any]:
    return {
        "suite": "s",
        "dataset": "fixtures/sample.jsonl",
        "answer_source": DatasetEchoSource(),
        "judge_backend": _Backend(),
    }


def _mark(**kwargs: Any) -> pytest.Mark:
    return pytest.mark.eval(**kwargs).mark


_WRONG_VALUES: dict[str, Any] = {
    "None": None,
    "int": 7,
    "bool": True,
    "empty": "",
    "whitespace": "   ",
    "object": object(),
    "list": ["a"],
}

# kwarg -> the wrong-typed values that are NOT refused, with the reason.
_ACCEPTED_CELLS: dict[str, set[str]] = {
    # A string is a string: the plugin never reads the suite name, so an empty
    # one changes no gate and fails nothing.
    "suite": {"empty", "whitespace"},
    "dataset": set(),
    "answer_source": set(),
    "judge_backend": set(),
    # `rubric=None` is the documented way to ask for the default rubric. The
    # two empty strings were already refused (#75), by a different message.
    "rubric": {"None"},
}

_NEEDLE = {
    "suite": "suite must be a string naming the suite",
    "dataset": "dataset must be the path of a JSONL dataset",
    "answer_source": "answer_source must be an object with a callable `answer(example) -> str`",
    "judge_backend": "judge_backend must be an object with a callable `complete(system, user) -> str`",
    "rubric": "rubric must be a string of rubric text when provided",
}

_REFUSED = [
    (kwarg, label)
    for kwarg, accepted in _ACCEPTED_CELLS.items()
    for label in _WRONG_VALUES
    if label not in accepted
]


@pytest.mark.parametrize(("kwarg", "label"), _REFUSED, ids=[f"{k}-{v}" for k, v in _REFUSED])
def test_wrong_typed_value_is_refused_naming_the_kwarg(kwarg: str, label: str) -> None:
    value = _WRONG_VALUES[label]
    with pytest.raises(ValueError, match="@pytest.mark.eval") as excinfo:
        _read_marker(_mark(**{**_good(), kwarg: value}))
    message = str(excinfo.value)
    if kwarg == "rubric" and label in ("empty", "whitespace"):
        # Control: refused since #75, and still by that message.
        assert "rubric must be a non-empty string when provided" in message
        return
    assert _NEEDLE[kwarg] in message
    # The value is shown with its type, so `'7'` and `7` cannot be confused.
    assert f"got {value!r} ({type(value).__name__})" in message


def test_the_matrix_refuses_32_of_35_cells() -> None:
    """Pin the size of the table, so a cell cannot move without this changing."""
    assert len(_ACCEPTED_CELLS) * len(_WRONG_VALUES) == 35
    assert len(_REFUSED) == 32
    assert sum(len(cells) for cells in _ACCEPTED_CELLS.values()) == 3


@pytest.mark.parametrize("suite", ["", "   "], ids=["empty", "whitespace"])
def test_control_an_empty_suite_string_is_still_accepted(suite: str) -> None:
    assert _read_marker(_mark(**{**_good(), "suite": suite})).suite == suite


def test_control_rubric_none_is_still_the_default() -> None:
    assert _read_marker(_mark(**{**_good(), "rubric": None})).rubric == FAITHFULNESS_RUBRIC
    assert _read_marker(_mark(**_good())).rubric == FAITHFULNESS_RUBRIC


def test_control_a_rubric_string_is_passed_through_unchanged() -> None:
    text = "  Score 1.0 only if polite.\n"
    assert _read_marker(_mark(**{**_good(), "rubric": text})).rubric == text


def test_control_a_path_dataset_is_still_accepted_and_stored_as_its_string() -> None:
    spec = _read_marker(_mark(**{**_good(), "dataset": Path("fixtures") / "sample.jsonl"}))
    assert spec.dataset_path == str(Path("fixtures") / "sample.jsonl")


def test_a_bytes_dataset_is_refused() -> None:
    """`str(b"x.jsonl")` is the text `b'x.jsonl'`, a path nobody wrote."""
    with pytest.raises(ValueError, match="dataset must be the path") as excinfo:
        _read_marker(_mark(**{**_good(), "dataset": b"x.jsonl"}))
    assert "got b'x.jsonl' (bytes)" in str(excinfo.value)


def test_a_non_callable_method_attribute_is_refused() -> None:
    class _Source:
        answer = "not a method"

    with pytest.raises(ValueError, match="which has no callable `answer`"):
        _read_marker(_mark(**{**_good(), "answer_source": _Source()}))


@pytest.mark.parametrize(
    "source",
    [
        DatasetEchoSource(),
        mock.Mock(**{"answer.return_value": "x"}),
        type("_Static", (), {"answer": staticmethod(lambda example: "x")}),
    ],
    ids=["instance", "mock", "class-with-staticmethod"],
)
def test_control_anything_with_a_callable_answer_is_accepted(source: Any) -> None:
    assert _read_marker(_mark(**{**_good(), "answer_source": source})).answer_source is source


def test_control_a_mock_backend_is_accepted() -> None:
    backend = mock.Mock()
    assert _read_marker(_mark(**{**_good(), "judge_backend": backend})).judge_backend is backend


def test_a_long_value_is_shortened_in_the_message() -> None:
    with pytest.raises(ValueError, match="suite must be a string") as excinfo:
        _read_marker(_mark(**{**_good(), "suite": list(range(200))}))
    message = str(excinfo.value)
    assert "... (list)" in message
    assert len(message) < 200


def test_name_checks_still_come_first() -> None:
    """Control: an unknown kwarg beside a bad value is reported as the unknown kwarg."""
    with pytest.raises(ValueError, match="unknown kwarg"):
        _read_marker(_mark(**{**_good(), "suite": None, "treshold": 0.9}))


# --- when the error arrives ---------------------------------------------------


@pytest.mark.parametrize(
    ("override", "needle"),
    [
        ("suite=None", "suite must be a string naming the suite; got None (NoneType)."),
        ("rubric=123", "rubric must be a string of rubric text when provided; got 123 (int)."),
        ("answer_source=object()", "answer_source must be an object with a callable"),
        ("judge_backend=None", "judge_backend must be an object with a callable"),
        ("dataset=None", "dataset must be the path of a JSONL dataset"),
        ("dataset=''", "dataset must be the path of a JSONL dataset"),
    ],
    ids=[
        "suite-None",
        "rubric-123",
        "answer_source-object",
        "judge_backend-None",
        "dataset-None",
        "dataset-empty",
    ],
)
def test_bad_value_is_one_collection_error_and_no_judge_call(
    pytester: pytest.Pytester, override: str, needle: str
) -> None:
    calls = _make(pytester, override)
    result = pytester.runpytest("-p", "eval_harness")
    out = result.stdout.str()
    assert result.ret == pytest.ExitCode.INTERRUPTED, out
    # One error for the test function, not one per dataset row.
    result.assert_outcomes(errors=1)
    assert "error during collection" in out
    assert "ValueError: @pytest.mark.eval" in out
    assert needle in out, out
    # Not the plugin's internals, and not a path the author never wrote.
    assert "AttributeError" not in out
    assert "FileNotFoundError" not in out
    assert "IsADirectoryError" not in out
    assert not calls.exists(), "the judge was called for a test that must not collect"


@pytest.mark.parametrize(
    "override",
    [
        "dataset=pathlib.Path(DS)",
        "answer_source=_ClassmethodSource",
        "answer_source=mock.Mock(**{'answer.return_value': 'x'})",
        "suite=''",
        "rubric=None",
    ],
    ids=["path-dataset", "classmethod-source-class", "mock-source", "empty-suite", "rubric-None"],
)
def test_control_values_that_work_today_still_run_every_row(
    pytester: pytest.Pytester, override: str
) -> None:
    calls = _make(pytester, override)
    result = pytester.runpytest("-p", "eval_harness")
    result.assert_outcomes(passed=len(_ROWS))
    assert len(calls.read_text().splitlines()) == len(_ROWS)


def test_control_a_rubric_string_reaches_the_judge(pytester: pytest.Pytester) -> None:
    calls = _make(pytester, "rubric='Score 1.0 only if polite.'")
    result = pytester.runpytest("-p", "eval_harness")
    result.assert_outcomes(passed=len(_ROWS))
    assert calls.read_text().splitlines() == ["RUBRIC: Score 1.0 only if polite."] * len(_ROWS)
