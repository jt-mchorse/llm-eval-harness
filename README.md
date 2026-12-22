# llm-eval-harness
> Reusable LLM eval framework: versioned golden datasets, LLM-as-judge with calibration against human labels, regression runner, pytest plugin, and GitHub Action for PR-level eval diffs.

![CI](https://github.com/jt-mchorse/llm-eval-harness/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## What this is

A small, dep-disciplined Python package every other repo in this
portfolio (rag, agents, cost-optimizer) imports to express its evals as
code. Eleven closed issues map to eleven pieces of surface:

1. **Versioned golden datasets** (#1) — `fixtures/*.jsonl`. Each line
   carries `id`, `input`, `expected_outputs`, `tags`, `dataset_version`,
   `provenance`. Loader rejects malformed lines with a 1-indexed line
   number; round-trip identity guaranteed.
2. **LLM-as-judge wrapper with calibration** (#2) — `eval_harness.judge`
   and `eval_harness.calibration`. A `Judge` scores a model response
   against a rubric and returns a structured verdict
   (`{score, reasoning, raw}`); calibration is Cohen's κ on binarized
   scores + Pearson r on continuous scores against a 50-row
   human-labeled set committed to the repo. The κ ≥ 0.6 threshold is
   the CI gate (D-005).
3. **Regression runner with per-model diff** (#3) — `eval-harness run`
   stores each row's verdict in a SQLite history (D-008) and exits
   non-zero when any row regresses by more than `--threshold-drop`.
   `eval-harness diff` and `eval-harness list` exposed for ad-hoc
   comparison.
4. **Drift detection** (#4) — `eval-harness drift` scores three
   distribution-shift axes (length, embedding-cluster, judge) with
   Jensen-Shannon divergence (D-014) and renders a single-file HTML
   report.
5. **Pytest plugin** (#5) — `@pytest.mark.eval(...)` parametrizes a
   single test once per dataset row; thresholds assert in the call
   phase (D-013) so failures count as test failures, not test errors.
6. **GitHub Action** (#6) — `.github/workflows/eval.yml` posts a
   self-updating sticky comment with the per-row Δ between
   `fixtures/demo_current.json` and `fixtures/demo_baseline.json`.
   Downstream repos use `eval-harness diff-json` + `eval-harness
   comment` to do the same on their own PRs.
7. **CLI** (#7) — `eval-harness run | list | calibrate | diff |
   diff-json | comment | drift | validate` (plus `judge calibrate` as a
   hidden backwards-compat alias).
8. **--tags row-level subset filter** (#15) — set-union match over the
   dataset's per-row `tags`; exit code 2 with the dataset's tag
   inventory on stderr when the filter matches zero rows.
9. **Runnable examples** (#17) — `examples/` ships four self-contained
   scripts (judge + calibration stub; regression run + diff; drift
   report; pytest-eval pattern) each smoke-tested in CI so the
   snippets can't bitrot.
10. **Dataset validator** (#56) — `eval-harness validate <path>` walks
    a JSONL golden in *collecting* mode and surfaces every malformed
    row in one pass (parse errors, schema errors, duplicate ids,
    version-drift). Exits 0 clean / 1 findings / 2 I/O error so a CI
    step can gate `run` on a clean dataset without spending judge
    tokens to discover shape errors.
11. **Calibration validator** (#58) — `eval-harness validate
    --calibration <path>` runs the same collecting-mode walk against
    the calibration JSONL schema (`human_score` / `prompt` / `response`
    / `rubric`), with a calibration-specific `score_range` finding code
    for `human_score` outside `[0, 1]`. Returns the same
    `ValidationReport` JSON shape so CI consumers can route both kinds
    uniformly. Pre-flight gate for `eval-harness calibrate` (D-005),
    closing the same lint-without-tokens loop on the κ-gating set.

    That gate only holds if it catches everything `calibrate` will
    choke on, and for a while it missed one shape (#217). A string with
    **no UTF-8 encoding** — a lone surrogate, legal JSON escape syntax
    that `json.loads` decodes happily — passed as a valid row: the file
    reported `ok … findings=0`, the whole set was judged, and
    `calibrate --report` then died with a raw `UnicodeEncodeError` at
    exit 1, the code reserved for "κ below threshold". Both calibration
    roads now reject it under the existing `schema` code, at the one
    choke point they share, using the same detector the golden-dataset
    loader uses (#213) so the two validators cannot answer differently
    for the same string. A valid surrogate *pair* (`"🎉"`) is
    unaffected — the rule is "does this encode as UTF-8", not "does the
    source contain an escape above U+FFFF".

    The `--out` write seam is the backstop. `atomic_write_text` raises
    exactly two things, and `UnicodeEncodeError` is a `ValueError`, not
    an `OSError`, so unrepresentable *rendered output* used to escape
    the exit-2 translation and surface as a traceback at exit 1 — on
    `run` / `diff` / `diff-json` / `list` / `validate` alike. It is now
    one `::error::` line and exit 2, matching the read side's existing
    `UnicodeDecodeError` arm.

The framework is opinionated about two things. **No fabricated
benchmarks** — the calibration κ number lands in
`docs/calibration_report.md` only when the operator runs the real CLI
against the real API; the README never carries placeholder numbers.
**Honest disclosure of small-N limitations** — the calibration set is
self-labeled by a single labeler with the limitations spelled out in
[`docs/calibration_format.md`](docs/calibration_format.md), not
pretending to be a multi-rater gold standard.

## Architecture

See [`docs/architecture.md`](docs/architecture.md) for the integrated flow,
per-layer detail, and the design decisions behind each one (D-002…D-035).
The shape:

```mermaid
flowchart LR
  DS[("Golden dataset<br/>fixtures/*.jsonl")] --> RUN["Regression runner (#3)"]
  CAL[("Calibration set<br/>fixtures/calibration.jsonl")] --> JUDGE
  JUDGE["Judge wrapper (#2)"] --> CALOUT[("Calibration report<br/>docs/calibration_report.md")]
  RUN --> JUDGE
  RUN --> SQLITE[("Run history<br/>SQLite")]
  SQLITE --> LIST["eval-harness list (#7)"]
  SQLITE --> DIFF["eval-harness diff (#7)"]
  RUN --> JSON[("Run JSON<br/>--out flag")]
  JSON --> DIFFJSON["eval-harness diff-json (#7)"]
  DIFFJSON --> COMMENT["eval-harness comment (#7)"]
  COMMENT --> ACTION["GitHub Action (#6)<br/>sticky PR comment"]
  RUN --> TAGS["--tags filter (#15)"]
  DS --> DRIFT["Drift detector (#4)<br/>length + embedding + judge axes"]
  DRIFT --> HTML[("Drift report<br/>single-file HTML")]
  JUDGE -.->|"@pytest.mark.eval"| PYTEST["Pytest plugin (#5)"]
  DS --> EXAMPLES["examples/ (#17)<br/>four hermetic scripts"]
  DS --> VALIDATE["validate (#56)<br/>collecting-mode lint"]
  CAL --> VALIDATE_CAL["validate --calibration (#58)<br/>collecting-mode lint"]
```

## Quickstart

Hermetic flow (no API key):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
ruff check . && ruff format --check .
pytest                                # full hermetic suite (no API key)
```

Real-API calibration run:

```bash
pip install -e '.[judge]'             # adds the anthropic SDK
ANTHROPIC_API_KEY=sk-... eval-harness calibrate
# → writes docs/calibration_report.md
# → exits non-zero if Cohen's κ < 0.6
```

Every variable a live run reads is listed in [`.env.example`](.env.example):
the key, `EVAL_HARNESS_JUDGE_MODEL` (the model the judge scores with, default
`claude-haiku-4-5-20251001`), and the token `eval-harness comment` posts with.
Copy it to `.env` (gitignored) and `set -a; . ./.env; set +a`.

(Scripts that already invoke the legacy `eval-harness judge calibrate`
form still work — it's a hidden backwards-compat alias; canonical is
the top-level `calibrate` subcommand.)

Library use (in another repo):

```python
from eval_harness import Judge, calibrate, load_calibration
from eval_harness.judge import AnthropicBackend

judge = Judge(backend=AnthropicBackend())
result = calibrate(judge, load_calibration("fixtures/calibration.jsonl"))
print(result.cohens_kappa, result.pearson_r)
```

### Examples

Self-contained runnable examples live in [`examples/`](examples/). Each one
runs end-to-end on a fresh clone without an API key (stub backends and
`DatasetEchoSource` keep everything hermetic) and is smoke-tested in CI by
`tests/test_examples_smoke.py` so the snippets can't bitrot.

| File | Shows |
|------|-------|
| [`examples/judge_calibration_stub.py`](examples/judge_calibration_stub.py) | Wiring `Judge` + `calibrate` against a stub `Backend` over `fixtures/calibration.jsonl`; prints κ and Pearson r. |
| [`examples/regression_run_and_diff.py`](examples/regression_run_and_diff.py) | Two `run_suite` calls against the same dataset with deterministic backends, then `diff_runs` + `render_delta_ascii` to surface the regressed row. SQLite history lives in a tempdir. |
| [`examples/drift_report.py`](examples/drift_report.py) | `compute_drift` across length / embedding / judge axes on a synthetic golden vs. shifted input pair; writes the single-file HTML report to a tempfile. |
| [`examples/pytest_eval.py`](examples/pytest_eval.py) | `@pytest.mark.eval(...)` parametrizing over a dataset with stub backends — the same pattern a downstream repo wires into its own `pytest` run. |

Each example swaps cleanly to the live Anthropic backend by replacing the stub
with `AnthropicBackend()` (which requires the `judge` extra and an
`ANTHROPIC_API_KEY`); the rest of the wiring is identical.

### Dataset validator (#56)

Lint a JSONL dataset without spending judge tokens. Walks the file in
*collecting* mode so a single command reports every malformed row
rather than the first:

```bash
eval-harness validate fixtures/sample_factuality_v1.jsonl
# → stdout: ok: fixtures/sample_factuality_v1.jsonl rows=10 valid=10 findings=0 version=factuality-v0.1
# → exit 0
```

```bash
eval-harness validate fixtures/broken.jsonl --json
# → exit 1 (any findings); exit 2 (file missing / I/O error)
```

`fixtures/broken.jsonl` is a committed six-row fixture that carries one
of each non-`empty` finding code, so the output below is the real
payload rather than an illustration (`tests/test_readme_validator_fixture.py`
runs this exact command and locks it):

```json
{
  "dataset_version": "broken-v0.1",
  "findings": [
    {
      "code": "parse",
      "line_no": 2,
      "reason": "invalid JSON: Unterminated string starting at"
    },
    {
      "code": "schema",
      "line_no": 3,
      "reason": "missing required field(s): ['provenance']"
    },
    {
      "code": "duplicate_id",
      "line_no": 4,
      "reason": "duplicate id 'qa_001'; first seen at line 1; ids must be unique within a file"
    },
    {
      "code": "version_drift",
      "line_no": 5,
      "reason": "dataset_version 'broken-v0.2' does not match file version 'broken-v0.1'"
    }
  ],
  "n_rows": 6,
  "n_valid": 2,
  "ok": false,
  "path": "fixtures/broken.jsonl",
  "tag_counts": [
    { "count": 2, "tag": "factuality" },
    { "count": 1, "tag": "geography" },
    { "count": 1, "tag": "science" }
  ]
}
```

Note the two surviving rows: `duplicate_id` and `version_drift` rows are
rejected rather than counted, so `n_valid` (2) is not `n_rows` (6) minus
the number of *parse* failures. `empty` can't appear alongside the other
four — it only fires when a file yields zero valid rows and no other
finding — so it's covered in `tests/test_validate.py` instead.

Finding codes (`parse` / `schema` / `duplicate_id` / `version_drift` /
`empty`) are stable so CI consumers can route on shape without parsing
the human-readable reason. The library entry point is
`eval_harness.validate_dataset(path) -> ValidationReport`.

`--out PATH` writes the rendered output (text summary or `--json` payload)
atomically to a file instead of stdout (parity with
`run --out` / `list --out` / `diff --out` / `diff-json --out`).
Findings still print to stderr in human-readable mode even when `--out`
is set, so the operator's diagnostic channel is preserved when stdout
is captured to a file:

```bash
eval-harness validate fixtures/broken.jsonl --json --out /tmp/report.json
# → atomic-writes the report dict to /tmp/report.json; stdout silent
# → exit 1 (any findings); exit 2 leaves --out untouched
```

### Calibration validator (#58)

The calibration set (`fixtures/calibration.jsonl`) has its own schema
(`human_score` / `prompt` / `response` / `rubric` / `provenance` /
`id`). `--calibration` routes the same `validate` subcommand to a
calibration-aware walker so the κ-gating dataset gets the same
lint-without-tokens treatment as the golden datasets:

```bash
eval-harness validate --calibration fixtures/calibration.jsonl
# → stdout: ok: fixtures/calibration.jsonl rows=50 valid=50 findings=0 version=calibration
# → exit 0
```

Calibration-specific finding codes: `parse` / `schema` /
`duplicate_id` / `score_range` (for `human_score` outside `[0, 1]`) /
`empty`. The return type is the same `ValidationReport`, with
`dataset_version=None` and `tag_counts=()` (no equivalent fields on
the calibration schema). Library entry point:
`eval_harness.validate_calibration(path) -> ValidationReport`.

### Regression runner

Score a dataset, persist the run, and diff against the previous run for
the same suite. Exits non-zero when any row regresses by more than
`--threshold-drop` (default `0.1`):

```bash
# First run: store as the baseline.
ANTHROPIC_API_KEY=sk-... eval-harness run \
  --suite faithfulness \
  --dataset fixtures/sample_factuality_v1.jsonl \
  --no-diff

# Later run: same command without --no-diff prints a delta table.
ANTHROPIC_API_KEY=sk-... eval-harness run \
  --suite faithfulness \
  --dataset fixtures/sample_factuality_v1.jsonl
# → stdout: the run's JSON
# → stderr: an ASCII delta table; exit code 1 if any row drops > 0.1
```

Score a subset by tag with `--tags` (comma-separated, set-union match —
any row whose `tags` intersects the requested set is included):

```bash
ANTHROPIC_API_KEY=sk-... eval-harness run \
  --suite faithfulness \
  --dataset fixtures/sample_factuality_v1.jsonl \
  --tags geography,history \
  --no-diff
# → scores only the geography + history rows.
# → exits 2 with the dataset's tag inventory on stderr if --tags matches zero rows.
```

`run` and `calibrate` are the only subcommands that call the live judge,
so they're the only two that need a credential. Without one they exit 2
with a clean `::error::` line naming `ANTHROPIC_API_KEY` (#194) — no
traceback. Everything else in this README, and the whole test suite, is
hermetic.

Because exit 1 on those two paths is *not* a spare code — it means "a row
dropped past `--threshold-drop`" for `run` and "Cohen's κ below threshold"
for `calibrate` — a judge that fails *operationally* must not land there.
The seam's full contract (#218, #220), pinned in
`tests/test_cli_judge_seam_exit_codes.py`:

| judge-layer failure | `run` | `calibrate` |
| --- | --- | --- |
| missing/invalid credential (`JudgeAuthError`) | 2 | 2 |
| unparseable judge response (`JudgeParseError`) | 2 | 2 |
| no `judge` extra installed (`ImportError`) | 2 | 2 |
| remote rejected the request — 400, 404, a bad `--model` (`JudgeBackendError`) | 2 | 2 |
| remote unreachable past the retry budget — 429/5xx/connection (`JudgeBackendError`) | 2 | 2 |
| a bug in a caller's own `Backend` | traceback | traceback |
| judge answered cleanly | 0 / 1 by findings | 0 / 1 by κ |

The first five are translated by explicit `except` arms. Being a
`ValueError` subclass routes nothing on its own — neither seam catches the
broad `ValueError`, which is why `JudgeParseError` exited 1 with a
traceback for as long as it did. On a multi-row set the exit-2 line names
the failing `example`/`row` id, which the parser itself cannot: it quotes
the raw response but has no id in scope.

The two remote-failure rows share exit 2 by decision (**D-020**, #220), not
by accident. `_fail` documents exit 2 as "I/O **or** usage error" and those
are its two halves: a rejected request is the usage half, an exhausted
retry budget against a remote that is down is the I/O half. Neither is
findings, and exit 1 is the only *wrong* answer on these paths. What a
shared code would otherwise lose — whether to fix the invocation or just
run it again later — is carried in the message instead, which is where this
repo already carries every other exit-2 distinction (a missing file and a
malformed file are both 2):

```
::error::judge backend rejected the request (BadRequestError: status 400).
Check --model and the judge settings; re-running unchanged will fail the same way.

::error::judge backend unreachable after 4 attempts (RateLimitError: status 429).
This is a transient failure that outlasted the retry budget, not a result —
re-running may succeed.
```

The classifier behind it, `is_backend_failure`, is the third duck-typed,
import-free sibling of `is_transient_error` and `is_auth_error`, and it asks
a different *kind* of question: not "what sort of failure is this" but
"did it come from the remote at all". That is what keeps `except Exception`
out of the seam. The last row is unchanged and deliberate: a bare exception
from a caller's own `Backend` keeps its traceback, because swallowing it
into exit 2 would report a real bug as a usage error.

A stdout whose consumer has gone away is also exit 2, for every
subcommand (#485): `eval-harness diff-json ... | head -1` ends in one
`::error::failed to write to stdout` line on stderr, not a broken-pipe
traceback at exit 1. That holds when rows are flagged too, because the
report was not delivered and exit 1 would say it was.

Run history is stored in SQLite at `~/.eval-harness/runs.db` (override
with `--db`); two tables, `runs` and `rows`, with a foreign key from
`rows` to `runs`. `eval-harness diff --current <run_id> --baseline
<run_id>` is also exposed for comparing any two specific runs.

`eval-harness list` shows the most recent runs from the same DB:

```bash
$ eval-harness list --limit 5
started_at            run_id                            suite         mean   rows  judge_model
--------------------  --------------------------------  ------------  -----  ----  ----------------
2026-05-16T08:42:00Z  a1b2c3d4e5f60718293a4b5c6d7e8f90  faithfulness  0.910  8     claude-haiku-4-5
2026-05-15T19:15:00Z  9f8e7d6c5b4a39281706f5e4d3c2b1a0  faithfulness  0.895  8     claude-haiku-4-5
...
```

Pass `--suite <name>` to filter, `--json` for machine output.

A separate `AnswerSource` Protocol (D-007) is the *model under test* —
distinct from the judge model so the runner can score one model's
answers with another model's judge. The default `DatasetEchoSource`
emits the example's first `expected_outputs.value` so the runner can
be exercised hermetically before a real source is wired.

### Pytest plugin: evals as tests (#5)

`eval-harness` registers a pytest plugin via `pytest11`, so any project
that installs the package can mark a test with `@pytest.mark.eval(...)`
and the plugin will parametrize it once per row in the cited dataset.
Each row becomes its own pytest item (visible with the row id as the
parametrize label); the plugin asserts `score >= threshold` and on
failure surfaces the row id, expected outputs, the actual response, the
judge score, and the judge's reasoning.

```python
import pytest
from eval_harness.judge import AnthropicBackend
from eval_harness.runner import DatasetEchoSource

@pytest.mark.eval(
    suite="faithfulness",
    dataset="fixtures/sample_factuality_v1.jsonl",
    answer_source=DatasetEchoSource(),    # or your own model under test
    judge_backend=AnthropicBackend(),     # stub backends work in CI
    threshold=0.6,
)
def test_faithfulness_eval(eval_row, judge_score):
    # Body is optional — the plugin asserts the threshold automatically.
    # Reference `judge_score` (a `JudgeScore` dataclass) if you want
    # row-level invariants beyond the threshold.
    pass
```

The marker takes keyword arguments only: `suite`, `dataset`,
`answer_source` and `judge_backend` are required, `threshold` (default
0.6) and `rubric` are optional. A positional argument or any other
keyword, such as a misspelt `treshold=0.9`, stops collection with an
error that names it, instead of running the test at the default
threshold (#462).

The values are checked at collection too (#467). `suite` must be a
string; `dataset` a non-empty string or a `pathlib.Path`; `rubric` a
string when given (leave it out, or pass `None`, for the default);
`answer_source` any object with a callable `answer(example)`;
`judge_backend` any object with a callable `complete(system, user)`.
Anything else, such as `judge_backend=None` or `rubric=123`, is one
collection error naming the argument and the value, before any judge
call, instead of one setup error per dataset row or a run scored against
the rubric text `"123"`.

One eval marker per level. A marker on a function overrides one on its
class, and a class's marker overrides one in its module's `pytestmark`,
as with any pytest marker. Two eval markers at the same level have no
such reading, so they stop collection with an error that names the test
and the arguments the markers disagree on: two decorators stacked on one
function or one class, two entries in one `pytestmark` list, or a marked
class that inherits from a marked base class (pytest attaches both to
the subclass). Before this check one of the two was used and the other
was ignored, so a `threshold=0.9` stacked above a `threshold=0.1` never
gated (#465).

The eval marker goes on the test function, its class or its module, not
on a parameter set. `pytest.param(..., marks=pytest.mark.eval(...))`
stops collection with an error that names the test: the dataset rows are
generated before pytest attaches parameter marks, so such a marker was
either never read, with none of the checks above applied to it, or it
left the test without rows and failing in setup with `fixture 'eval_row'
not found` (#471). Other marks on `pytest.param`, such as `skip` and
`xfail`, work as usual on an eval test.

The eval marker is not supported on `unittest.TestCase` tests. pytest
does not parametrize `TestCase` methods, so they get no dataset rows; an
eval marker on such a method, on its class or in its module's
`pytestmark` stops collection with an error that names the test, instead
of the test failing in setup with `fixture 'eval_row' not found` (#475).
Write eval tests as plain functions or as methods of a class that does
not inherit from `unittest.TestCase`.

Under `--doctest-modules`, a doctest in a module whose `pytestmark`
carries the eval marker runs as a plain doctest: it gets no dataset rows
and no judge call, and the module's eval tests run and gate as usual.
Before, each such doctest failed in setup with `fixture 'eval_row' not
found` (#480).

The plugin parametrizes via `pytest_generate_tests`, so `pytest -k`,
`--collect-only`, and pytest-xdist all work unchanged.

### GitHub Action: sticky eval-delta comments on PRs (#6)

The `eval` workflow (`.github/workflows/eval.yml`) runs on every PR
and posts a single self-updating comment with the per-row Δ between
`fixtures/demo_current.json` and `fixtures/demo_baseline.json`. The
comment is identified by a hidden HTML marker on its first line,
`<!-- eval-harness:sticky-comment suite=demo-faithfulness -->`, so it's
edited in place on every push — no duplicates pile up across the PR's
lifetime (D-009). The marker names the suite (percent-encoded, so no
suite name can close the HTML comment), and a workflow that posts once
per suite keeps one comment per suite (#455). A comment posted before
the marker named its suite carries the bare
`<!-- eval-harness:sticky-comment -->`; the first suite to post after
an upgrade takes it over, and any other suite gets a new comment.

Downstream repos that import `eval-harness` use the same two CLI
steps in their own workflow:

```yaml
- name: Diff against the baseline
  id: diff
  run: |
    # diff-json exits 1 when a row is flagged and 2 on bad input. Post the
    # comment on a 1, which is the PR it matters for; fail now on anything else.
    rc=0
    eval-harness diff-json \
      --current  results/current.json \
      --baseline fixtures/main-baseline.json \
      --format json --out /tmp/delta.json || rc=$?
    echo "rc=$rc" >> "$GITHUB_OUTPUT"
    [ "$rc" -le 1 ] || exit "$rc"
- name: Post the sticky comment
  env:
    GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
  run: |
    eval-harness comment \
      --repo ${{ github.repository }} \
      --pr   ${{ github.event.pull_request.number }} \
      --delta-json /tmp/delta.json
- name: Fail the job on a flagged row
  if: steps.diff.outputs.rc == '1'
  run: exit 1
```

Each `run:` is a `|` block, so the line continuations reach bash
intact. Actions runs each step under `bash -e`, which is why the diff
step catches its own exit code: a bare `diff-json` that flags a row
would stop the job before the comment step, on exactly the PR the
comment is for. `tests/test_readme_workflow_snippet.py` parses this
block and runs each step against the demo fixtures (#309).

`diff-json` is SQLite-free (D-010) — it diffs two `RunResult` JSON
files produced by `eval-harness run --out`. Action runners are
ephemeral; making the diff a pure JSON operation matches that.

The comment stays under GitHub's 65,536-character limit (#312). A suite
too large to show every row keeps the flagged rows first, then the
other changed rows, then unchanged ones, and says how many of each it
left out. `diff-json --format markdown` always prints the full table.

### Drift detection on production traffic samples (#4)

```bash
eval-harness drift \
    --golden    fixtures/drift/golden_inputs.jsonl \
    --candidate fixtures/drift/shifted.jsonl \
    --output    /tmp/drift.html \
    --judge-stub
# stdout: wrote /tmp/drift.html: length=0.729 (drifted), embedding=0.147 (drifted), judge=0.896 (drifted)
```

With `--output /dev/stdout` the report is the only thing on stdout and that
line goes to stderr, so `drift ... --output /dev/stdout > drift.html` leaves
exactly the report in the file. `calibrate --report /dev/stdout` does the
same with its two status lines.

Three axes are scored:

- **Length** — char-count histogram of inputs. See the out-of-support
  note below: a large length change does not always move this axis.
- **Embedding cluster** — a dep-free hash embedder (lexical-overlap
  pattern, deterministic, no API key) builds k=8 cluster centroids
  from the golden set; each candidate input is assigned to its
  nearest centroid by cosine; cluster-id histograms are compared.
  Inputs with no alphanumeric tokens (`""`, `"!!!"`, an emoji run)
  embed to the zero vector, which has no angle to any centroid, so
  they are *excluded* from this axis and from the example list and
  counted in `DriftReport.n_uncomparable` instead — see D-017. They
  used to score the ceiling distance of `1.000` and evict every input
  with real content (#210). The same holds for an input whose tokens
  cancel: `"what refund"` has two tokens that hash to one bucket with
  opposite signs, so it also embeds to the zero vector (#426). Which
  tokens collide depends on the bucket count, so the split is taken at
  `compute_drift`'s `embedding_dim`: to pre-filter the same way, call
  `has_embeddable_content(text, dim=embedding_dim)`, not the default
  `dim=64` (#429).
- **Judge** — operator-supplied `judge_score_fn(input) -> float`. The
  axis is *skipped* (not scored) when no function is provided so the
  rest of the report still renders. `--judge-stub` is a deterministic
  word-count stub for hermetic CI / smoke testing.

Each axis returns a Jensen-Shannon divergence in `[0, 1]` and a status
(`ok` / `drifted`) against a per-axis threshold. JSD is bounded and
symmetric — the choice is recorded as D-014: KL is unbounded and
asymmetric; KS only works for ordered scalars (it doesn't generalize
to the cluster-id axis); JSD does both with one formula and one
threshold per axis.

**Read every axis with its out-of-support count** (D-023 #243, D-024
#246). JSD over a histogram is invariant to how candidate mass
redistributes among buckets the golden set never occupies: any such
bucket contributes exactly `q_i / 2` regardless of *which* one holds
the mass. So an input can move several buckets further from the golden
distribution and not move the axis by a single bit — measured on the
demo corpus, all 28 redistributions of its 6 out-of-support inputs give
the identical `0.5689626904850149`. Their total contribution is exactly
half the out-of-support fraction, which on that corpus is `0.375` of
the `0.5690`, about 66% of the score, frozen.

This is correct for a categorical divergence over unordered buckets, not
a defect — a bucket carries no order, so there is no "further outside
the support" for it to express, and that is the price of D-014's
choice. But it is the shape of drift a detector exists to catch:
traffic that has moved entirely off the golden support registers no
*additional* drift as it keeps moving. So `DriftReport` reports
`n_length_off_support`, `n_embedding_off_support` and
`n_judge_off_support` — the candidate inputs in that frozen regime,
`None` on the judge slot when the axis is skipped. Same posture as
`n_uncomparable` (D-017): what an axis cannot see is a first-class
count, not an implicit gap. All three are surfaced in the HTML report
when non-zero.

The counts say how much of the score is frozen, not how far the mass
has travelled — they are invariant to the same redistribution the JSD
is. What they do discriminate is two reports with the *same* score: a
candidate set fully inside the golden support and one with half its
mass outside can both score `0.311278`, with 0% and 80% of that
identical number frozen respectively.

D-023 originally excluded the embedding axis, on the grounds that it
assigns every comparable candidate to some golden centroid rather than
bucketing over a fixed domain. That premise is true and the conclusion
does not follow (D-024, #246): *the support* is the set of buckets the
golden histogram occupies, and `_kmeans` **retains** a centroid whose
cluster went empty instead of dropping it, so a cluster no golden input
occupies is reachable and a candidate can be assigned to it. Measured:
70 of 20,000 random corpora put candidate mass in such a cluster, and
on one of them 55.8% of the published score sat in the frozen regime.

The embedding count's denominator is the **clustered** candidate count
(`cluster_stats[1].n`), not `n_candidate` — this axis drops uncomparable
inputs, and the frozen fraction is taken over the histogram the JSD
actually normalizes. On a measured report with one uncomparable
candidate the true frozen contribution is `(1/2)/2 = 0.25` of a `0.5`
score, where an `n_candidate` base would claim `0.1667`.

The output HTML report is single-file (inline SVG, no external CDN)
and lists the most-distant candidate inputs from any cluster the golden
set *occupies* — the same population rule as the off-support count
above, applied to the ranking rather than the count (D-025, #248). A
centroid `_kmeans` retained after its cluster went empty is not a
golden cluster, and ranking against one understates exactly the
candidates assigned to it, because a candidate is assigned to the
centroid it is nearest. The list is truncated, so that decided
membership and not only order. The operator can eyeball what the drift
looks like from the rows that survive. When either
side contains inputs with nothing embeddable, the report names the
counts ("6 of 10 candidate inputs have no embeddable content") — that
is a drift finding in its own right, and often a more actionable one
than the JSD on the axis it was corrupting.

A golden set in which *nothing* is embeddable is rejected outright
rather than scored: every centroid would be the zero vector, every
candidate would land in cluster 0, and the axis could only report a
fabricated `0.000 / ok`. A golden set is authored and fixable; a
candidate sample is production traffic, so one emoji there is counted,
not fatal (D-017).

That leniency does not extend to an input with **no UTF-8 encoding** —
a lone surrogate such as `"\ud800"`, which is legal JSON escape syntax
but has no encoding at all, and reaches traffic samples from broken
UTF-16 handling upstream. Those are rejected on *both* sides, because
the HTML report cannot be written if one reaches it (D-018, #215). A
token-less input is representable and merely unembeddable; this one
cannot be written down. Before the check, the same byte either aborted
the run with a raw traceback at exit 1 or vanished with no diagnostic,
decided by where it happened to rank. `eval-harness drift` now exits
**2** with an `::error::` line naming the side, the index and the
offending codepoint, and leaves `--output` untouched. Emoji written as
a valid surrogate *pair* escape are unaffected — the rule is "does this
string encode as UTF-8", not "does the source contain an escape above
U+FFFF".

Library API (when wiring into a custom workflow):

```python
from pathlib import Path

from eval_harness import compute_drift, render_drift_html

report = compute_drift(
    golden_inputs=[...],     # list[str] from your golden dataset
    candidate_inputs=[...],  # list[str] sampled from production
    judge_score_fn=lambda s: my_judge.score(s, s).score,
)
Path("drift.html").write_text(render_drift_html(report))
```

## Calibration

The calibration set is **50 rows** of `(prompt, response, human_score)`
triples, intentionally distributed across the score axis (clear-positive,
verbose-positive, partial credit, clear-negative, honest refusal,
off-topic, mostly-faithful, subtle-error, edge-case empty). See
[`docs/calibration_format.md`](docs/calibration_format.md) for the
group breakdown and the honest disclosure of single-labeler limitations.

The calibration report itself
(`docs/calibration_report.md`) is written by `eval-harness judge
calibrate` and committed by the operator after the first successful
run — not before. Per the no-fabricated-benchmarks rule, this README
won't quote a κ number until the report exists.

## Benchmarks / Results

Calibration κ (faithfulness rubric): pending operator's first
`eval-harness calibrate` run; will land in
`docs/calibration_report.md` and be referenced here.

## Demo

Today's demo is two commands on a fresh clone — both run without an API
key against the stub backends, which is the same path CI exercises:

```bash
# Regression runner + diff (#3, #7).
python examples/regression_run_and_diff.py

# Single-file drift report (#4, #7).
python examples/drift_report.py
```

The first prints a delta table showing a deliberately regressed row;
the second writes an HTML drift report to a tempfile and prints its
path. A captured 60-second GIF/video walking through both plus the PR
sticky-comment flow (#6) is tracked in **#20**.

## Why these decisions

See [`MEMORY/core_decisions_human.md`](MEMORY/core_decisions_human.md). Notable:

- **D-002.** Dataset `expected_outputs` is a list of typed `{kind, value}` objects.
- **D-003.** `dataset_version` is opaque metadata; one version per file.
- **D-004.** Judge backend is a single-method Protocol so tests substitute a stub.
- **D-005.** Calibration target metric is Cohen's κ on binarized scores + Pearson r on continuous; only κ gates CI.
- **D-006.** Calibration set is self-labeled with explicit honest disclosure of single-labeler limitations.

## License

MIT
