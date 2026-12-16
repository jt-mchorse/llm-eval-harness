"""Pytest plugin: register eval suites as test items (issue #5).

Usage::

    from eval_harness.dataset import load_jsonl
    from eval_harness.judge import AnthropicBackend
    from eval_harness.runner import DatasetEchoSource

    @pytest.mark.eval(
        suite="faithfulness",
        dataset="fixtures/sample.jsonl",
        answer_source=DatasetEchoSource(),
        judge_backend=AnthropicBackend(),   # or a stub for hermetic runs
        threshold=0.6,
        rubric=None,                         # defaults to FAITHFULNESS_RUBRIC
    )
    def test_faithfulness_eval(eval_row, judge_score):
        # body is optional; the plugin asserts threshold automatically. A
        # body can run extra checks if needed.
        pass

The plugin parametrizes the marked test once per row in the dataset (so
`pytest -v` shows one item per example, with row id as the parametrize
label). This holds for *any* body signature — including one that takes no
arguments at all — because the plugin widens the item's fixture closure to
include `eval_row` before parametrizing it (#223, D-019). For each row it:

1. Calls the configured ``answer_source.answer(example)`` to get the
   candidate response.
2. Calls ``judge.score(prompt, response, rubric)`` to get a score.
3. Asserts ``score >= threshold``.
4. On failure, attaches a structured block to the test's failure output
   containing the row id, expected output(s), actual response, the
   judge's score, and the judge's reasoning so reviewers don't have to
   dig through stdout.

Why parametrize over `pytest_collection_modifyitems`: the parametrize
seam plays well with `pytest -k`, `--collect-only`, parallel runners
(pytest-xdist), and pytest's per-item caching. Synthesizing items in
`modifyitems` would have given us more control but at the cost of
breaking those integrations.
"""

from __future__ import annotations

import difflib
import os
import sys
from dataclasses import dataclass
from typing import Any, cast

import pytest

from eval_harness.comparison import render_comparison
from eval_harness.dataset import Example, load_jsonl
from eval_harness.judge import FAITHFULNESS_RUBRIC, Backend, Judge, JudgeScore


def pytest_configure(config: pytest.Config) -> None:
    """Register the `eval` marker so users don't see PytestUnknownMarkWarning."""
    config.addinivalue_line(
        "markers",
        "eval(*, suite, dataset, answer_source, judge_backend, threshold=0.6, "
        "rubric=None): run the marked test as one item per dataset row, "
        "scored by the judge_backend against the rubric, asserting score >= threshold. "
        "Keyword arguments only; any other argument is a collection error.",
    )


@dataclass(frozen=True)
class _EvalSpec:
    """Resolved kwargs from a `@pytest.mark.eval(...)` decorator."""

    suite: str
    dataset_path: str
    answer_source: Any
    judge_backend: Backend
    threshold: float
    rubric: str


_REQUIRED_KWARGS = ("suite", "dataset", "answer_source", "judge_backend")
_OPTIONAL_KWARGS = ("threshold", "rubric")
_ACCEPTED_KWARGS = _REQUIRED_KWARGS + _OPTIONAL_KWARGS
_ACCEPTED_KWARGS_TEXT = (
    "Required: suite, dataset, answer_source, judge_backend. "
    "Optional: threshold (default 0.6), rubric (default FAITHFULNESS_RUBRIC)."
)


def _show(value: Any) -> str:
    """`repr` of a refused marker value with its type, shortened to fit one line."""
    text = repr(value)
    if len(text) > 60:
        text = text[:57] + "..."
    return f"{text} ({type(value).__name__})"


# The four value checks below (#467) sit beside the name checks of #462 for the
# same reason: the marker is read at collection, so a value it cannot use
# should stop collection once, naming the kwarg, with no judge call. Before
# them `suite` and `dataset` went through `str()`, and `answer_source` and
# `judge_backend` were not looked at until the first row's setup, so
# `judge_backend=None` collected every row and then reported one
# `AttributeError: 'NoneType' object has no attribute 'complete'` per row.
#
# Each refuses only what fails or is silently replaced today. In particular a
# `pathlib.Path` dataset, and any object that has the one method the plugin
# calls (a stub, a mock, a class whose method is a classmethod), keep working.


def _checked_suite(value: Any) -> str:
    # `str(None)` named the suite "None". Empty and whitespace-only strings are
    # left alone: the plugin never reads the name, so they change no gate, and
    # `runner._check_delta_suite` draws the same line (a string, any string).
    if not isinstance(value, str):
        raise ValueError(
            f"@pytest.mark.eval suite must be a string naming the suite; got {_show(value)}."
        )
    return value


def _checked_dataset(value: Any) -> str:
    # `str()` turned `None` into the path "None" and `""` into the current
    # directory, so the refusal was a `FileNotFoundError: None` or an
    # `IsADirectoryError: '.'` that names neither the marker nor the kwarg.
    # A `pathlib.Path` (any `os.PathLike`) is a documented way to spell a path
    # in the rest of the package (`load_jsonl(path: str | Path)`) and stays.
    if isinstance(value, (str, os.PathLike)):
        text = str(value)
        if text.strip():
            return text
    raise ValueError(
        "@pytest.mark.eval dataset must be the path of a JSONL dataset, as a non-empty "
        f"string or a pathlib.Path; got {_show(value)}."
    )


def _check_has_method(kwarg: str, value: Any, method: str, signature: str) -> None:
    # Only the presence of a callable attribute is checked, not its signature:
    # that is the whole of what `runner.AnswerSource` and `judge.Backend`
    # (both Protocols) ask for, and a stub or a `Mock` satisfies it.
    if not callable(getattr(value, method, None)):
        raise ValueError(
            f"@pytest.mark.eval {kwarg} must be an object with a callable "
            f"`{signature}` method; got {_show(value)}, which has no callable `{method}`."
        )


def _read_marker(mark: pytest.Mark) -> _EvalSpec:
    kw = dict(mark.kwargs)
    # Refuse anything the marker does not read (#462). Every name below was
    # looked up by key and the rest of `mark.kwargs`, and all of `mark.args`,
    # were never examined, so `treshold=0.9` or `threshold_drop=0.9` (the CLI's
    # flag name) collected cleanly and gated every row at the default 0.6: the
    # test author believed they had a stricter gate than the one that ran.
    # Both checks come before the missing-kwarg check so that a misspelt
    # *required* kwarg (`datset=`) is named as the typo it is, not only
    # reported as an absence.
    if mark.args:
        raise ValueError(
            f"@pytest.mark.eval takes keyword arguments only; got {len(mark.args)} "
            f"positional argument(s): {list(mark.args)!r}. " + _ACCEPTED_KWARGS_TEXT
        )
    unknown = sorted(set(kw) - set(_ACCEPTED_KWARGS))
    if unknown:
        hints = []
        for name in unknown:
            close = difflib.get_close_matches(name, _ACCEPTED_KWARGS, n=1)
            if close:
                hints.append(f"{name!r} (did you mean {close[0]!r}?)")
            else:
                hints.append(repr(name))
        raise ValueError(
            f"@pytest.mark.eval got unknown kwarg(s): {', '.join(hints)}. " + _ACCEPTED_KWARGS_TEXT
        )
    missing = [k for k in _REQUIRED_KWARGS if k not in kw]
    if missing:
        raise ValueError(
            f"@pytest.mark.eval is missing required kwargs: {missing}. " + _ACCEPTED_KWARGS_TEXT
        )
    suite, dataset_path = _checked_suite(kw["suite"]), _checked_dataset(kw["dataset"])
    _check_has_method("answer_source", kw["answer_source"], "answer", "answer(example) -> str")
    _check_has_method(
        "judge_backend", kw["judge_backend"], "complete", "complete(system, user) -> str"
    )
    # Rubric is optional: an *absent* rubric defaults to FAITHFULNESS_RUBRIC.
    # But an explicitly-provided empty/whitespace rubric is a mistake, not a
    # request for the default — `kw.get("rubric") or DEFAULT` silently swallowed
    # it (#75). Distinguish None (default) from "" (raise).
    #
    # A rubric that is not a string at all was passed through `str()` (#467):
    # `rubric=123` gave the judge the rubric text "123" and `rubric=["be
    # polite"]` gave it the list's repr, and the rows were scored and gated
    # against that. Refuse it before the emptiness check.
    raw_rubric = kw.get("rubric")
    if raw_rubric is None:
        rubric = FAITHFULNESS_RUBRIC
    else:
        if not isinstance(raw_rubric, str):
            raise ValueError(
                "@pytest.mark.eval rubric must be a string of rubric text when provided; "
                f"got {_show(raw_rubric)}. Omit the kwarg (or pass None) to use the "
                "default FAITHFULNESS_RUBRIC."
            )
        rubric = raw_rubric
        if not rubric.strip():
            raise ValueError(
                "@pytest.mark.eval rubric must be a non-empty string when provided; "
                "omit the kwarg to use the default FAITHFULNESS_RUBRIC."
            )
    # Validate `threshold` at collection time. A non-finite (`nan`/`±inf`) or
    # out-of-[0,1] threshold reached the gate `score.score < spec.threshold`
    # unchecked: a `nan`/`-inf` threshold makes that comparison always False, so
    # the assertion never fires and a broken judge scoring 0.0 passes green — the
    # worst failure mode for an eval gate. `1.5` silently makes every eval
    # impossible to pass. The bounds check catches nan/±inf/out-of-range (all
    # `nan` comparisons are False) — but ONLY after the type is nailed down:
    # `bool` is an `int` subclass, so `float(True)==1.0` / `float(False)==0.0`
    # slip through the bounds check silently, `threshold=False` disabling the gate
    # exactly like `-inf`. The sibling guards this comment claims to mirror
    # (`calibration.py`, `judge.py`) reject `bool` and non-numerics explicitly for
    # this reason ("`bool` was silently coerced to 0/1"); do the same here before
    # coercing so `@pytest.mark.eval(threshold=True/False)` — a plausible operator
    # typo — is a loud collection-time error, not a silently mis-set gate.
    raw_threshold = kw.get("threshold", 0.6)
    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
        raise ValueError(
            f"@pytest.mark.eval threshold must be a finite number in [0, 1]; got {raw_threshold!r}"
        )
    # An int too large for a double (`10**400`) is a number, so it passes the
    # type check above, and `float()` then raised a bare `OverflowError` that
    # named neither the marker nor the kwarg (#472). `calibration.py`,
    # `judge.py` and `runner.py` catch it at their threshold checks; this one
    # did not. Same refusal as every other out-of-range threshold.
    try:
        threshold = float(raw_threshold)
    except OverflowError:
        raise ValueError(
            "@pytest.mark.eval threshold must be a finite number in [0, 1]; "
            f"got {_show(raw_threshold)}, which is too large to be a float"
        ) from None
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"@pytest.mark.eval threshold must be a finite number in [0, 1]; got {threshold!r}"
        )
    return _EvalSpec(
        suite=suite,
        dataset_path=dataset_path,
        answer_source=kw["answer_source"],
        judge_backend=kw["judge_backend"],
        threshold=threshold,
        rubric=rubric,
    )


def _gating_marker(node: pytest.Item) -> pytest.Mark | None:
    """Return the eval marker that gates `node`, refusing two at one level (#465).

    Every site in this module reads `get_closest_marker("eval")`, which returns
    one marker and says nothing about any other. Across levels that is the
    ordinary pytest override and it is kept: a marker on a function replaces
    one on its class, which replaces one on its module. Within one level it has
    no such reading. Two decorators stacked on one function resolved to the
    bottom one, so a `threshold=0.9` written above a `threshold=0.1` never
    gated; a list in `pytestmark` resolved to its first entry; and a marked
    class inheriting from a marked base class resolved to the *base's* marker,
    because pytest attaches the markers of every class in the MRO to the one
    class node, base first. In each case the author wrote a gate that did not
    run.

    "Level" is therefore the node pytest says owns the marker, which is what
    `iter_markers_with_node` yields, closest node first. Only the closest
    level that has an eval marker is examined: it is the one that decides this
    test's gate, and a doubled marker on a farther level is overridden whole,
    exactly as a single one would be.

    Called from `pytest_generate_tests`, so the refusal arrives at collection
    like the argument checks in `_read_marker` (#462): no item is created and
    the judge is never called.
    """
    owner: Any = None
    marks: list[pytest.Mark] = []
    for mark_node, mark in node.iter_markers_with_node("eval"):
        if owner is None:
            owner = mark_node
        elif mark_node is not owner:
            break
        marks.append(mark)
    if not marks:
        return None
    if len(marks) > 1:
        raise ValueError(_same_level_message(node, owner, marks))
    return marks[0]


def _same_level_message(node: pytest.Item, owner: Any, marks: list[pytest.Mark]) -> str:
    return (
        f"@pytest.mark.eval is applied {len(marks)} times at one level, on "
        f"{_describe_level(owner, marks)}, and only one of them can gate {node.nodeid}. "
        f"{_describe_differences(marks)} "
        "Until now only the first-listed marker's values were used; the rest were ignored. "
        "Keep one eval marker per function, per class (its base classes included) "
        "and per module; a marker on a function still overrides one on its class, "
        "and a class's overrides its module's."
    )


def _describe_level(owner: Any, marks: list[pytest.Mark]) -> str:
    if isinstance(owner, pytest.Function):
        return f"function {owner.name}"
    if isinstance(owner, pytest.Class):
        # pytest flattens the MRO's markers onto the class node, so name the
        # classes they were written on (base first) when that is not just
        # this class.
        wanted = {id(mark) for mark in marks}
        sources = []
        for klass in reversed(owner.obj.__mro__):
            own = klass.__dict__.get("pytestmark", [])
            own = own if isinstance(own, list) else [own]
            if any(id(getattr(entry, "mark", entry)) in wanted for entry in own):
                sources.append(klass.__name__)
        if sources and sources != [owner.obj.__name__]:
            return (
                f"class {owner.name} (a base class's marker counts as the class's own; "
                f"these come from {', '.join(sources)})"
            )
        return f"class {owner.name}"
    if isinstance(owner, pytest.Module):
        return f"module {owner.nodeid}"
    return f"{type(owner).__name__} {owner.nodeid}"


def _describe_differences(marks: list[pytest.Mark]) -> str:
    """Name each kwarg whose value is not the same on every marker, in pytest's order."""

    def same(a: Any, b: Any) -> bool:
        if a is b:
            return True
        try:
            return bool(a == b)
        except Exception:
            return False

    def show(mark: pytest.Mark, name: str) -> str:
        if name not in mark.kwargs:
            return f"{name} not given"
        text = repr(mark.kwargs[name])
        return f"{name}={text if len(text) <= 60 else text[:57] + '...'}"

    absent = object()
    names: list[str] = []
    for mark in marks:
        names.extend(name for name in mark.kwargs if name not in names)
    differing = [
        " vs ".join(show(mark, name) for mark in marks)
        for name in names
        if not all(
            same(mark.kwargs.get(name, absent), marks[0].kwargs.get(name, absent)) for mark in marks
        )
    ]
    if any(mark.args != marks[0].args for mark in marks):
        differing.append(" vs ".join(f"positional {list(mark.args)!r}" for mark in marks))
    if not differing:
        return "Their arguments are identical."
    return "They differ in: " + "; ".join(differing) + "."


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """If a test has `@pytest.mark.eval(...)`, parametrize it with one row per dataset entry."""
    marker = _gating_marker(metafunc.definition)
    if marker is None:
        return
    spec = _read_marker(marker)
    dataset = load_jsonl(spec.dataset_path)
    examples = list(dataset.examples)
    if not examples:
        # An empty dataset is a real problem worth surfacing — fail
        # collection rather than passing zero tests silently.
        raise pytest.UsageError(
            f"@pytest.mark.eval points at an empty dataset: {spec.dataset_path}"
        )

    # Parametrize unconditionally, widening the fixture closure first if the
    # body does not already pull `eval_row` in (#223, D-019). The guard used to
    # be `if "eval_row" in metafunc.fixturenames`, which made the marker's
    # documented contract — one item per dataset row, "regardless of body
    # signature" — hold only for bodies that happen to name the row. It is not
    # just the empty body: `def t()`, `def t(tmp_path)` and `def t(**kw)` all
    # collected ONE unparametrized item and then died in setup with
    # `fixture 'eval_row' not found`, because `_ensure_judge_score_runs` is
    # autouse and pulls `judge_score`, which declares `eval_row` — and nothing
    # ever *defines* an `eval_row` fixture; it exists only as a parametrized
    # value. `def t(judge_score)` escaped only because that declaration puts
    # `eval_row` in the closure for it. So the real predicate was never "the
    # body is empty", it was "`eval_row` reached the closure".
    #
    # `metafunc.parametrize` refuses an argname absent from `fixturenames`
    # ("uses no argument 'eval_row'"), so the name is appended first.
    # `fixturenames` *is* the item's closure list, so appending both satisfies
    # that check and makes the value resolvable by the autouse fixture's
    # `getfixturevalue("judge_score")`. Verified against pytest 8.4.2 and 9.0.3
    # — the two ends of the `pytest>=8.0` dev floor — in
    # tests/test_pytest_plugin_body_signatures.py, which drives every shape
    # through `pytester` rather than reasoning about the closure.
    #
    # A body that does not accept the argument is unaffected at call time:
    # pytest passes only the funcargs named in the function's signature.
    if "eval_row" not in metafunc.fixturenames:
        metafunc.fixturenames.append("eval_row")
    metafunc.parametrize("eval_row", examples, ids=[ex.id for ex in examples], scope="function")


@pytest.hookimpl(wrapper=True)
def pytest_pycollect_makeitem(collector: Any, name: str, obj: object):
    """Refuse an eval marker given through `pytest.param(..., marks=...)` (#471).

    `pytest_generate_tests` reads the marker from the test's definition node,
    which carries the marks of the function, its class and its module. A mark
    passed to `pytest.param` is not there: pytest attaches it to each item only
    when the item is built, after the dataset rows have been generated (D-012).
    So every collection check in this module skipped such a marker. Beside a
    marker on the function it was never read at all (a positional argument, a
    misspelt `treshold=`, `judge_backend=None` and a string threshold on it all
    collected and the function's marker gated); on its own it produced one
    unparametrized item that died in setup with `fixture 'eval_row' not found`,
    because the run-time sites use `get_closest_marker("eval")` on the real
    item, which does see it.

    The items exist once the built-in implementation of this hook returns, and
    each one keeps the marks of its own parameter sets apart from the
    function's in `callspec.marks`, so a parameter-level eval marker can be
    told from a function-level one without guessing. Raising here is a
    collection error for the module, like the other refusals: nothing runs and
    the judge is never called.

    A `unittest.TestCase` class comes back from the hook as a collector, not as
    items, and has no `callspec`; `_refuse_unittest_testcase` handles it (#475).
    """
    result = yield
    made = result if isinstance(result, list) else [result]
    for item in made:
        _refuse_unittest_testcase(item, obj)
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        if any(mark.name == "eval" for mark in callspec.marks):
            raise ValueError(_param_marker_message(item))
    return result


def _param_marker_message(item: Any) -> str:
    # `eval_row` is a parameter only when `pytest_generate_tests` found an eval
    # marker on the function, class or module and parametrized the rows from it.
    if "eval_row" in item.callspec.params:
        consequence = (
            "A marker there is never read: none of its arguments would be checked, "
            "and the eval marker on the function, class or module would gate the test instead."
        )
    else:
        consequence = (
            "A marker there is read too late: the test would be collected without its "
            "dataset rows and fail in setup with \"fixture 'eval_row' not found\"."
        )
    return (
        f"@pytest.mark.eval cannot be given through pytest.param(..., marks=...); "
        f"{item.nodeid} carries one on a parameter set. The dataset rows are generated "
        "from the eval marker on the test function, its class or its module, before "
        f"parameter marks are attached. {consequence} "
        "Put the eval marker on the function, class or module; other marks "
        "(skip, xfail, ...) are still accepted on pytest.param."
    )


def _refuse_unittest_testcase(collector: Any, obj: object) -> None:
    """Refuse an eval marker that gates a `unittest.TestCase` test method (#475).

    pytest collects the methods of a `unittest.TestCase` subclass through its
    unittest integration, which builds one item per method and never calls
    `pytest_generate_tests` for them, so the dataset rows (D-012) are not
    generated. The run-time fixtures still find the marker with
    `get_closest_marker("eval")` and ask for `eval_row`: every such test was
    collected and then failed in setup with `fixture 'eval_row' not found`,
    with no judge call, whether the marker sat on the class, on one method or
    in the module's `pytestmark`.

    It is a collection error instead, raised when the class is collected. That
    is before its methods become items, so the methods are listed the way
    pytest's unittest collector lists them (`TestLoader.getTestCaseNames`,
    minus `__test__ = False`, with `runTest` as the fallback). A marked
    `TestCase` with no test methods fails nothing today and still collects.
    """
    # Same test pytest's own unittest plugin uses, so `unittest` is not
    # imported into a session that does not otherwise use it.
    unittest = sys.modules.get("unittest")
    if unittest is None or not isinstance(collector, pytest.Class):
        return
    if not (isinstance(obj, type) and issubclass(obj, unittest.TestCase)):
        return
    if not getattr(obj, "__test__", True):
        return
    names = [
        name
        for name in unittest.TestLoader().getTestCaseNames(obj)
        if getattr(getattr(obj, name), "__test__", True)
    ]
    if not names and getattr(obj, "runTest", None) is not None:
        names = ["runTest"]

    # A marker on the class or the module gates every method; one on a method
    # gates that method (and is the closest, so it is the one named).
    # The class node takes on its own marks the first time `obj` is read, which
    # has not happened yet when the collector has only just been built.
    inherited: str | None = None
    _ = collector.obj
    for owner, mark in collector.iter_markers_with_node("eval"):
        inherited = _describe_level(owner, [mark])
        break
    gated: list[tuple[str, str]] = []
    for name in names:
        own = getattr(getattr(obj, name), "pytestmark", [])
        own = own if isinstance(own, list) else [own]
        if any(getattr(entry, "name", None) == "eval" for entry in own):
            gated.append((name, f"method {obj.__name__}.{name}"))
        elif inherited is not None:
            gated.append((name, inherited))
    if not gated:
        return
    name, level = gated[0]
    others = (
        f" ({len(gated) - 1} more test method(s) of {obj.__name__} are gated by one too)"
        if len(gated) > 1
        else ""
    )
    raise ValueError(
        "@pytest.mark.eval is not supported on unittest.TestCase tests; "
        f"{collector.nodeid}::{name} is gated by the one on {level}{others}. "
        "The dataset rows are generated by parametrizing the test, and pytest does not "
        "parametrize unittest.TestCase methods, so the test would be collected without "
        "its dataset rows and fail in setup with \"fixture 'eval_row' not found\". "
        "Write the eval test as a plain function or as a method of a class that does "
        "not inherit from unittest.TestCase, and keep the eval marker off TestCase tests."
    )


@pytest.fixture
def _eval_spec(request: pytest.FixtureRequest) -> _EvalSpec:
    marker = request.node.get_closest_marker("eval")
    if marker is None:
        raise pytest.UsageError("_eval_spec fixture used without @pytest.mark.eval on the test")
    return _read_marker(marker)


@pytest.fixture
def judge_score(
    request: pytest.FixtureRequest, _eval_spec: _EvalSpec, eval_row: Example
) -> JudgeScore:
    """Score the current row via the judge configured on the marker.

    Cached on the request node so the test body and the autouse assertion
    fixture see the same score (and the same call cost). The score is
    attached to the node so `pytest_runtest_makereport` can surface it on
    failure.
    """
    judge = Judge(backend=_eval_spec.judge_backend)
    # Stash each datum at the moment it becomes known, not all three at the
    # end (#222). All three assignments used to sit below both calls, so an
    # answer-source failure reported nothing and a judge failure reported
    # nothing *even though the response existed* — and the response is the
    # single most useful datum when a judge fails to parse. `pytest_runtest_
    # makereport` renders whatever subset is present.
    request.node._eval_row = eval_row
    response = _eval_spec.answer_source.answer(eval_row)
    request.node._eval_response = response
    score = judge.score(eval_row.input, response, _eval_spec.rubric)
    request.node._eval_judge_score = score
    return score


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function):
    """Wrap each eval-marked test call to add the threshold assertion.

    Using ``pytest_pyfunc_call`` (instead of an autouse fixture's
    teardown) keeps the threshold check inside the test's "call" phase,
    so a violation surfaces as a ``failed`` outcome rather than an
    ``error`` (which is what a fixture-teardown AssertionError counts as).

    This is a **new-style** wrapper (``wrapper=True``): ``result = yield``
    re-raises a body failure directly, and a threshold ``raise`` here
    propagates as an ordinary call-phase exception. The earlier
    ``hookwrapper=True`` (old-style) form raised the ``AssertionError``
    *after* ``yield``, i.e. during the wrapper's teardown — which modern
    pluggy (>= 1.6, bundled with pytest 8/9) reports as a
    ``PluggyTeardownRaisedWarning`` on every violation, and under
    ``-W error`` / ``filterwarnings = error`` re-surfaces the failure as
    that warning class, burying the structured row/score/reasoning block
    the plugin exists to deliver (#152). New-style keeps the failure a
    clean ``AssertionError`` on all warning configs.
    """
    marker = pyfuncitem.get_closest_marker("eval")
    if marker is None:
        # Not an eval test — pass through unchanged.
        return (yield)

    # Run the user's test body. In a new-style wrapper, ``yield`` re-raises
    # a body failure directly, so the body-failure path needs no explicit
    # re-raise: the row + score context stashed by the judge_score fixture
    # is surfaced by pytest's normal failure rendering.
    result = yield

    # Body passed (or was empty). Run the threshold check now, inside
    # the call phase, so a violation is a `failed` outcome.
    # `funcargs` is typed `dict[str, object]`; the `judge_score` fixture
    # yields a `JudgeScore` (or is absent, hence the `| None`).
    score = cast(
        "JudgeScore | None",
        pyfuncitem.funcargs.get("judge_score") or getattr(pyfuncitem, "_eval_judge_score", None),
    )
    if score is None:
        return result  # judge_score fixture wasn't triggered (e.g., no body referenced it)
    spec: _EvalSpec = getattr(pyfuncitem, "_eval_spec_cached", None) or _read_marker(marker)
    if score.score < spec.threshold:
        row = getattr(pyfuncitem, "_eval_row", None)
        response = getattr(pyfuncitem, "_eval_response", None)
        expected = [eo.value for eo in row.expected_outputs] if row is not None else []
        row_id = row.id if row is not None else None
        # The message below already carries id / score / expected / actual /
        # reasoning, so `pytest_runtest_makereport` must not append a second
        # copy of the same fields (#222). Flag the item rather than matching on
        # the message text or on `AssertionError` — a user's own `assert` in
        # the body is also an AssertionError and *should* get the block.
        #
        # (The flag is also why this comment avoids naming the section header:
        # these source lines are rendered inside the failing test's traceback,
        # so a header spelled here would defeat any test asserting the header
        # is absent.)
        pyfuncitem._eval_threshold_reported = True  # type: ignore[attr-defined]
        # Both sides through `render_comparison` (#252). The gate above is
        # `score.score < spec.threshold` at full precision while this message was
        # a fixed `.3f`, so a near-threshold result asserted `score=0.600 <
        # threshold=0.600` -- a failure explanation that contradicts itself, in
        # the one string a developer reads when CI goes red.
        # `exact_other` because `spec.threshold` is the `@pytest.mark.eval`
        # threshold the test author wrote; a failure message that names a
        # different one sends the reader to the wrong number (#257).
        rendered_score, rendered_threshold = render_comparison(
            score.score, spec.threshold, exact_other=True
        )
        raise AssertionError(
            f"eval_row.id={row_id!r} score={rendered_score} "
            f"< threshold={rendered_threshold}\n"
            f"  expected outputs: {expected}\n"
            f"  actual response:  {response!r}\n"
            f"  judge reasoning:  {score.reasoning!r}"
        )
    return result


@pytest.fixture(autouse=True)
def _ensure_judge_score_runs(request: pytest.FixtureRequest):
    """For eval tests whose body doesn't reference `judge_score`, trigger it.

    Without this, the user could write ``def test_demo(eval_row): pass`` and
    skip the judge entirely — the marker would be inert. Triggering the
    fixture via ``getfixturevalue`` makes the scoring run for every
    eval-marked test regardless of body signature.

    "Regardless of body signature" was aspirational until #223: this fixture
    resolves ``judge_score``, which declares ``eval_row``, and ``eval_row`` was
    only ever *supplied* to bodies that named it (directly or through
    ``judge_score``). Every other shape — no arguments, an unrelated fixture,
    ``**kwargs`` — reached this line and raised ``fixture 'eval_row' not
    found``, naming the plugin's internals rather than anything the user wrote.
    ``pytest_generate_tests`` now widens the closure before parametrizing, so
    the claim holds for every shape; see
    tests/test_pytest_plugin_body_signatures.py.

    Only test functions are eval tests (#480). Under ``--doctest-modules`` a
    doctest item inherits its module's ``pytestmark``, so the marker lookup
    below finds an eval marker on it, but ``pytest_generate_tests`` is never
    called for a doctest and it has no ``eval_row``: every doctest in an
    eval-marked module errored in setup with that same ``fixture 'eval_row'
    not found``. A doctest is left to run as a plain doctest.
    """
    if not isinstance(request.node, pytest.Function):
        return
    marker = request.node.get_closest_marker("eval")
    if marker is None:
        return
    # The marker is present; force the score (its fixture handles caching).
    request.getfixturevalue("judge_score")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]):
    """Attach the eval context to a failing eval test's report.

    This hook exists for the failure paths the threshold assertion does *not*
    cover — a raising answer source, a judge timeout, a `JudgeParseError`, a
    plain `assert` in the user's own body. Before #222 it surfaced nothing on
    any of them, for three independent reasons, each sufficient on its own:

    - It returned unless ``call.when == "call"``. But ``_ensure_judge_score_runs``
      is autouse and pulls ``judge_score`` via ``getfixturevalue``, so the
      answer source and the judge always run in **setup** — the hook returned
      before doing anything on precisely the paths it was written for. Both
      phases are handled now; teardown still isn't, because nothing
      eval-specific runs there.
    - The row / response / score were stashed only *after* both calls returned,
      so the failure paths had nothing to read. The fixture now stashes each
      value at the moment it becomes known.
    - The block it built was assigned to ``item._eval_failure_extra`` and read
      by nothing: the ``pytest_runtest_logreport`` consumer its comment pointed
      at had an empty body. (A mypy pass had even hung a
      ``# type: ignore[attr-defined]`` on that assignment — the attribute was
      type-checked but never read.) Both the stash and the empty consumer are
      gone; the block goes straight onto the report.

    ``longrepr.addsection`` rather than ``report.sections``: the latter is the
    captured-output channel and the terminal reporter filters it by
    ``--show-capture``, so ``--show-capture=no`` (or ``=stdout``) would drop
    this block and quietly restore the bug. ``ExceptionRepr.toterminal`` writes
    its own sections unconditionally, right under the traceback.
    """
    report = yield
    if call.when not in ("setup", "call"):
        return report
    if call.excinfo is None or not hasattr(item, "_eval_row"):
        return report
    # The threshold assertion renders these same fields in its own message.
    if getattr(item, "_eval_threshold_reported", False):
        return report
    # `longrepr` is a plain string for some outcomes (and None for passes);
    # only the exception-repr forms carry `addsection`.
    add_section = getattr(report.longrepr, "addsection", None)
    if add_section is None:
        return report
    add_section("Eval context", _eval_context_block(item))
    return report


def _eval_context_block(item: pytest.Item) -> str:
    """Render whatever eval context the item has reached, one field per line.

    Deliberately partial: an answer-source failure has a row and no response, a
    judge failure has a row and a response and no score. Reporting the subset
    that exists is the whole point — the caller knows which stage it died in
    from the traceback, and needs the inputs that got it there.
    """
    # `_eval_row` is checked by the caller, not here, so it still needs the
    # escape hatch; the two below do not — mypy narrows `item` through the
    # `hasattr` guards and flags a redundant ignore under `warn_unused_ignores`.
    row = item._eval_row  # type: ignore[attr-defined]
    lines = [
        f"row_id:           {row.id}",
        f"input:            {row.input!r}",
        f"expected outputs: {[eo.value for eo in row.expected_outputs]}",
    ]
    if hasattr(item, "_eval_response"):
        lines.append(f"actual response:  {item._eval_response!r}")
    if hasattr(item, "_eval_judge_score"):
        score = item._eval_judge_score
        lines.append(f"judge score:      {score.score:.3f}")
        lines.append(f"judge reasoning:  {score.reasoning!r}")
    return "\n".join(lines)
