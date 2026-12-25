# Session History (human-readable)

Chronological log of work sessions. Most recent first below the divider.

---

## 2026-05-19 — Issue #22: snapshot lock README numeric/identifier defaults to source
**Duration:** ~35 min · **Branch:** `session/2026-05-19-1910-issue-22` · **PR:** [#23](https://github.com/jt-mchorse/llm-eval-harness/pull/23) (ready)

- Added `tests/test_readme_defaults_snapshot.py` (6 tests) closing the orthogonal axis that `test_readme_snapshot.py` doesn't cover: numeric and identifier defaults the README quotes as if derived from source (calibration row count, pip extras keys, `--threshold-drop` default, kappa gate default, drift `cluster_k`, sticky-comment marker literal).
- Source is the truth — every failure message tells the operator to update the README quote to match the new live value (never the other way around). The kappa default is parsed by regex against `cli.py` source because argparse subparser defaults don't introspect cleanly without invoking `parse_args`; the regex-matched assertion fires first so a future refactor can't silently green this test.
- Tamper-verified 3 of 6 (`DEFAULT_THRESHOLD_DROP`, README "50 rows", `drift.compute_drift(cluster_k=...)` default) — each fires with the symbol referenced in the message; revert restores green. Full suite 155/155 (was 149); ruff check + format clean.

**Why this work, this session:** Phase A repo selection ran with all `priority:high` queues empty and the `priority:med`/`priority:low` issues either already had open PRs against them or required screen capture (the demo issues). Filing #22 + working it kept the portfolio's snapshot wave (eight sister PRs landed 2026-05-18..19) honest by closing the orthogonal numeric-defaults gap in the foundation repo.

**Open questions / blockers:** None.

**Next session:** Continues with whichever repo Phase A selection picks; the loop now expects more numeric-defaults snapshot opportunities across the other repos with README↔source default claims (likely candidates: `llm-cost-optimizer`, `agent-orchestration-platform`).

## 2026-05-19 — Issue #19: README + snapshot test
**Duration:** ~45 min · **Branch:** `session/2026-05-19-issue-19`

- Rewrote `What this is` from "Three pieces shipped today" to a nine-bullet landing-order picture covering every closed issue (#1–#7, #15, #17). Each bullet keeps the prior prose's tone and cites the D-NNN that drove the choice where relevant (D-005 κ gate, D-013 pytest assertion-in-call-phase, D-014 JSD drift metric).
- Architecture mermaid updated to show all shipped surface: run history → list/diff, run JSON → diff-json/comment → Action sticky comment, drift report, pytest plugin, examples directory.
- Demo section: replaced "pending until #3 lands" (closed weeks ago) with today's two-command hermetic demo path (`examples/regression_run_and_diff.py` + `examples/drift_report.py`). Captured-asset follow-up filed as #20.
- `tests/test_readme_snapshot.py` (4 tests) locks: nine `(#N)` refs in landing order, CLI bullet against `python -m eval_harness.cli --help`, every relative file reference resolves, and the Demo section invariant ("must name a follow-up issue, must not contain 'pending until ... lands'").

**Why this work, this session:** Issue #19 filed during this session after the autonomous loop noticed llm-eval-harness was the last portfolio repo whose README still carried session-specific framing from its earliest PR. Sister to nine other snapshot-test PRs the portfolio shipped 2026-05-18..19.

**Open questions / blockers:** None.

**Next session:** Continues with whichever repo Phase A selection picks; #20 is priority:low demo capture.

## 2026-05-11 — Issue #1: Golden dataset JSONL format

**Duration:** ~18 min · **Branch:** `session/2026-05-11-issue-01` · **PR:** [#8](https://github.com/jt-mchorse/llm-eval-harness/pull/8) (draft)

- Stood up the `eval_harness` package skeleton with PEP 621 / hatchling and a deliberately dependency-free dataset layer so it can be imported in CI sandboxes and downstream repos without dragging in API SDKs.
- Shipped `load_jsonl` + `Dataset.dump_jsonl` + `DatasetLoadError(line_no, reason)` plus a hand-rolled validator (no jsonschema dep). Canonical dump form (sorted keys, compact separators) gives byte-equal round trip on well-formed input.
- Documented the format in `docs/dataset-format.md`, shipped a 10-line factual-QA fixture with full provenance, and 15 pytest cases covering happy path, round-trip identity, and every malformed-line case the loader promises to catch.

**Why this work, this session:** Issue #1 is the foundational contract every other eval surface (#2 judge wrapper, #3 regression runner, #6 PR-comment Action) depends on, and it was the lowest unassigned `priority:high` in the repo at the start of the eval-spine build sequence.

**Open questions / blockers:** None — PR is draft pending JT review.

**Next session:** Start on #2 (LLM-as-judge wrapper) — natural consumer of `expected_outputs[i].kind == "semantic"`.

## 2026-05-15 — Issue #2: LLM-as-judge wrapper + calibration
**Duration:** ~80 min · **Branch:** `session/2026-05-15-1325-issue-02`

- Shipped `eval_harness/judge.py`: `Judge` class wrapping a single-method `Backend` Protocol (D-004), production binding `AnthropicBackend`, deterministic stub for tests. Strict `SCORE: ...\nREASONING: ...` parser with score-clamping.
- Shipped `eval_harness/calibration.py`: hand-rolled Cohen's κ + Pearson r (no scipy), tested against textbook examples; `calibrate(judge, rows)` runs every row through the judge and computes both metrics; `render_report()` formats the markdown with PASS/FAIL tag.
- Shipped 50-row `fixtures/calibration.jsonl` distributed across the score axis (clear-positive, partial credit, clear-negative, refusals, off-topic, subtle errors, edge cases). Honest single-labeler disclosure (D-006).
- Shipped `eval-harness judge calibrate` CLI: writes `docs/calibration_report.md`, exits non-zero if Cohen's κ < threshold (default 0.6).
- Wired up real CI: `ruff check` + `ruff format --check` + `pytest --cov` matrix on py3.11/3.12, replacing the stub `echo` jobs.
- Backfilled README "What this is" / "Calibration" / "Quickstart" sections; rewrote `docs/architecture.md` with the three-layer diagram and the calibration-flow diagram.
- Closed issue #1 with verification (PR #8 had merged the work yesterday but the issue stayed open because the PR body lacked `Closes #1`).

**Why this work, this session:** Every downstream eval (#3 regression runner, #5 pytest plugin, #6 PR-comment Action) depends on the judge layer; without calibration the judge is just a wrapper with no agreement-with-humans claim. Locking the four decisions (D-004 backend protocol, D-005 metric pair, D-006 self-labeled disclosure) prevents re-litigating in #3.

**Open questions / blockers:** Calibration κ measurement requires the operator to run `eval-harness judge calibrate` against a real Anthropic API once. The infrastructure is shipped; the report number itself is honestly marked pending in the README.

**Next session:** Issue #3 (regression runner with per-model diffing) — both `Dataset` and `Judge` are now shipped, so #3 is unblocked.

## 2026-05-15 — Issue #3: Regression runner with per-row diffing
**Duration:** ~60 min · **Branch:** `session/2026-05-15-1923-issue-3`

- Shipped `eval_harness/runs.py` (stdlib `sqlite3`, two tables `runs` + `rows` with a foreign key, idempotent `init_db`, `connect`/`write_run`/`read_run`/`latest_run_id_for_suite` helpers) and `eval_harness/runner.py` (`RunSpec`, `AnswerSource` Protocol with a `DatasetEchoSource` default, `run_suite`, `diff_runs`, `render_delta_ascii`, `render_run_json`). Two new core decisions: D-007 separates `AnswerSource` from the judge `Backend`, D-008 commits to SQLite for persistence.
- Extended `eval_harness/cli.py` with `eval-harness run --suite <name> --dataset <path> [--baseline <id>] [--threshold-drop X]` and `eval-harness diff --current <id> --baseline <id>`. The `run` command writes the per-run JSON to stdout (or `--out`) and the ASCII delta table to stderr when a baseline is available; it exits non-zero on any row dropping more than `--threshold-drop` (default `0.1`).
- 17 new hermetic tests across `tests/test_runs.py`, `tests/test_runner.py`, and `tests/test_cli_run.py`. The CLI smoke test against `fixtures/sample_factuality_v1.jsonl` finishes well under the issue's "<10s" acceptance criterion.
- Discovered + fixed an edge case during testing: two consecutive runs can share a 1-second-resolution `started_at`, so `latest_run_id_for_suite` now takes an `exclude_run_id` kwarg the runner uses after persisting the current run.
- 68/68 hermetic tests pass; ruff lint clean.

**Why this work, this session:** Every downstream consumer (#4 drift detection, #5 pytest plugin, #6 GitHub Action) needs the run + diff primitives. Locking the SQLite schema and the threshold-flag semantics now prevents re-litigating them in those issues.

**Open questions / blockers:** Real-Anthropic-API smoke runs require operator credentials; the hermetic suite covers the runner machinery itself. A real `AnthropicAnswerSource` is deferred until a consumer needs one — the Protocol is the contract.

**Next session:** Issue #4 (drift detection) or #6 (the GitHub Action that posts deltas on every PR) — both naturally follow from the run + diff layer.

## 2026-05-16 — Issue #6: GitHub Action posts sticky eval-delta PR comments
**Duration:** ~40 min · **Branch:** `session/2026-05-16-0400-issue-6`

- Shipped `eval_harness/comment.py`: `render_delta_markdown(report)` produces a GFM table with a hidden HTML marker (`<!-- eval-harness:sticky-comment -->`); `find_sticky_comment` and `upsert_sticky_comment` paginate the GitHub Issues API to find the bot's prior comment by marker and either PATCH it in place or POST a new one (D-009). HTTP plumbing is stdlib `urllib.request` — no pip dep.
- Two new CLI subcommands: `diff-json` (diffs two `RunResult` JSON files with no SQLite — D-010, picked because action runners are ephemeral) and `comment` (renders the delta JSON and upserts the sticky). `comment --dry-run` skips the API call entirely so local testing needs no token.
- Workflow `.github/workflows/eval.yml` runs on `pull_request`: installs the package, runs `diff-json` against committed `fixtures/demo_baseline.json` + `fixtures/demo_current.json` (chosen with one row in each of the five status categories — improved, unchanged, regressed-flagged, new, removed — so the comment table exercises every rendering path), then upserts the sticky comment with `permissions: pull-requests: write`.
- 19 new tests in `tests/test_comment.py`: 8 for the markdown renderer (marker placement, suite name, empty rows, table headers, flagged-row warning emoji, new/removed row em-dashes, run-id short rendering, headline-status switching); 7 drive `find_sticky_comment` / `upsert_sticky_comment` against an in-process stdlib `http.server` that mimics the GitHub API at the routes the bot uses (the helpers accept an `api_base` override designed for exactly this — no `unittest.mock` of urllib); 3 CLI end-to-end tests render the demo fixtures into markdown / JSON / dry-run output; 1 sanity test confirms there's no module-level token cache. Suite total now 87/87 green, ruff lint+format clean.
- README: new "GitHub Action: sticky eval-delta comments on PRs" section under Quickstart documenting the two-step CLI invocation downstream repos use.
- D-009 (sticky-marker identity, not author/title) and D-010 (`diff-json` JSON-pair operation, no SQLite) recorded.

**Why this work, this session:** #6 is the last load-bearing piece of llm-eval-harness's v0.1 — every downstream eval-consuming repo (rag-production-kit's #7, agent-orchestration-platform's #7, llm-cost-optimizer) needs a way to post eval deltas on PRs. Re-implementing the sticky-comment pattern in each repo would be exactly the duplication this package exists to prevent. With #6 shipped, those consumers just `pip install eval-harness` and add the two-step `diff-json` + `comment` workflow.

**Open questions / blockers:** None. The action runs on `pull_request` events; downstream consumers paste the two-step recipe from the README. A future "auto-update baseline on main-merge" workflow would close the loop but isn't on the v0.1 critical path — filing as `priority:med`.

**Next session:** All llm-eval-harness `priority:high` issues now closed. Move to a different repo — likely `llm-cost-optimizer` or `prompt-regression-suite`.

## 2026-05-16 — Issue #7: CLI run/list/calibrate/diff + macOS CI
**Duration:** ~30 min · **Branch:** `session/2026-05-16-1545-issue-7`

- Added `RunSummary` + `list_runs(conn, limit, suite)` in `eval_harness/runs.py`. Shipped the `eval-harness list` subcommand: default fixed-width text table sized from the longest cell, `--json` for machine output, `--suite` filter, `--limit` cap. Missing DB → "# no runs (no database at ...)"; empty DB → "# no runs"; suite-filter-no-match → "# no runs for suite '...'". All zero-exit.
- Promoted `calibrate` to a top-level subcommand (D-011). The pre-existing `judge calibrate` stays as a hidden alias so existing scripts/CI snippets don't break. Shared `_add_calibrate_args(parser)` helper keeps the two surfaces in sync.
- Extended `.github/workflows/ci.yml` test matrix to `os: [ubuntu-latest, macos-latest]` alongside the existing `python: ['3.11', '3.12']` axis (4 cells). Added a CLI smoke step that runs `--help` on the four public subcommands (`run / list / calibrate / diff`) per cell so the "console_script installed" + "complete --help" acceptance criteria are verified everywhere.
- 9 hermetic tests in `tests/test_cli_list.py` covering missing DB, empty DB, table-render order (most recent first), suite filter, suite-filter-no-match message, `--limit`, `--json` parseable + order-preserving, `--json` on empty, and top-level `calibrate` arg parsing. 105/105 tests pass; ruff lint + format clean.
- README quickstart gains a `list` example with the rendered table format. CLI module docstring rewritten to reflect the four public subcommands plus the two consumer-workflow subcommands (`diff-json / comment`).

**Why this work, this session:** This repo had zero `priority:high` open issues remaining after PR #11 (the comment workflow) merged. Issue #7 is the only `priority:med` that locks the CLI's public surface — getting it on `main` means downstream repos can document `eval-harness <subcommand>` without footnotes. The macOS CI cell is the smallest concrete miss that's pure additive coverage (the existing CI was ubuntu-only).

**Open questions / blockers:** None. Click/typer migration was considered and deferred — stdlib argparse meets the issue's acceptance criteria, and a click rewrite would be churn for no incremental capability.

**Next session:** `priority:med` issues remain (#4 drift detection, #5 pytest plugin). Either is a clean follow-up; both compose on the SQLite history.

## 2026-05-16 — Issue #5: Pytest plugin: evals as tests
**Duration:** ~40 min · **Branch:** `session/2026-05-16-1553-issue-5`

- Shipped `eval_harness/pytest_plugin.py` registered via `[project.entry-points.pytest11]` in `pyproject.toml`. The plugin parametrizes any test marked `@pytest.mark.eval(suite=..., dataset=..., answer_source=..., judge_backend=..., threshold=0.6, rubric=None)` with one row per dataset entry (D-012). Each generated item has the row id as its parametrize label, so `pytest -k qa_001` singles out a specific row and `pytest --collect-only` shows the full row list before running.
- `judge_score` fixture (depends on `eval_row` + `_eval_spec`) calls `answer_source.answer(example)` then `judge.score(prompt, response, rubric)` once per row and stashes the row, response, and `JudgeScore` on the test node so failure reporting has full context. An autouse `_ensure_judge_score_runs` fixture triggers the scoring even when the user's test body doesn't reference `judge_score` directly — the marker is never inert.
- The threshold assertion runs inside a `pytest_pyfunc_call` hookwrapper (D-013), not in a fixture teardown. This keeps a threshold violation in the test's `call` phase, so pytest reports it as `failed` rather than `error`. Failure messages carry row id, expected outputs, actual response, judge score, and judge reasoning so reviewers don't have to dig through stdout.
- 6 hermetic tests in `tests/test_pytest_plugin.py` use the `pytester` fixture to run synthetic test files in subprocesses: parametrize-per-row, threshold-failure context surfacing, missing-kwarg collection error, empty-dataset rejection, default threshold = 0.6, non-eval tests unaffected. Full suite is 102/102 pass; ruff lint + format clean.
- README "Quickstart" grows a "Pytest plugin: evals as tests (#5)" subsection with the marker example.

**Why this work, this session:** Issue #5 was the next `priority:med` unblocked (and one of the four acceptance lines in the §2 spec for this repo). Shipping the plugin means downstream repos can write `@pytest.mark.eval(...)` against their own datasets without rebuilding the parametrize / judge / score-threshold dance each time.

**Open questions / blockers:** None. Live Anthropic-backed plugin tests are out of CI scope (no API key budget); the plugin's own tests use stub backends. A future issue could ship a marker shortcut for `--allow-live` runs that pull from `ANTHROPIC_API_KEY`.

**Next session:** `priority:med` issues remain (#4 drift detection on production traffic samples). Or another repo per the multi-issue loop.

## 2026-05-16 — Issue #4: Drift detection on production traffic samples
**Duration:** ~18 min · **Branch:** `session/2026-05-16-1937-issue-4`

- Shipped `eval_harness/drift.py` — three drift axes scored independently and reported in one HTML page:
  1. **Length** — char-count histogram bucketed by `_LENGTH_BUCKETS`.
  2. **Embedding cluster** — a dep-free `hash_embed` (L2-normalized SHA-1 bucket hash, matching the `HashEmbedder` reference in `rag-production-kit`); k-means with stride-init for determinism builds k=8 centroids from the golden set; each candidate input is assigned to the nearest centroid by cosine; JSD between cluster-id histograms.
  3. **Judge-score** — operator-supplied `judge_score_fn(input) -> float`. Skipped (`judge=None`) when no scorer is provided so hermetic CI runs that don't pay for a judge still render the other two axes. `_judge_stub` is a deterministic word-count stub for hermetic tests.
- Recorded D-014: drift uses Jensen-Shannon divergence (base-2, bounded in `[0, 1]`) per axis. KL is unbounded and asymmetric; KS only works for ordered scalars (doesn't generalize to cluster ids); JSD does both with one formula and one threshold per axis. Default thresholds are 0.10 across all three axes — same scale, same semantics.
- HTML report renders three inline-SVG bar charts (golden vs candidate overlay), a per-axis status table (`drift_score`, `threshold`, `ok`/`drifted`, `detail`), and a representative-examples table listing the candidate inputs whose nearest-golden-centroid cosine distance is largest — the inputs that look least like anything in the golden set. Single-file output; no external CDN; mirrors the dashboard pattern in `rag-production-kit/scripts/telemetry_dashboard.py`.
- CLI wired as `eval-harness drift --golden <jsonl> --candidate <jsonl> --output <html> [--judge-stub] [--cluster-k N]`. The standalone `python -m eval_harness.drift` entry point also works for downstream wiring. Smoke-tested end-to-end on the in-repo fixtures.
- Smoke fixtures live in `fixtures/drift/`: `golden_inputs.jsonl` (20 RAG/Postgres/eval questions), `identical.jsonl` (same as golden — drift~0 across all axes), `shifted.jsonl` (20 short non-technical questions — drift > threshold on all axes including the judge stub). Tests assert the threshold posture against the defaults so an axis going slack will fail CI.
- 24 new hermetic tests (`tests/test_drift.py`): JSD identity / disjoint / partial-overlap / length-mismatch / zero-mass; `hash_embed` determinism / L2 normalization / blank input / dim validation; `compute_drift` identical / shifted / no-judge-fn / empty-input rejection / examples-furthest-first / cluster-k capping; `render_html` 3-svg vs 2-svg shape and `axis skipped` message; CLI exit-zero + output write; input-loader JSON validation. Full suite 126/126 pass, ruff clean.
- README: new "Drift detection on production traffic samples (#4)" subsection covering the CLI, the three axes, the JSD threshold posture (D-014), and the library API (`compute_drift` / `render_drift_html`).

**Why this work, this session:** #4 was the last unfilled `priority:med` open issue in this repo, and the harness's anchor v0.1 scope includes drift detection. The JSD decision (D-014) generalizes to any future axis we add (judge-confidence histograms, prompt-shape histograms, etc.) so threshold semantics stay consistent.

**Open questions / blockers:** None. Real-LLM judge runs require `ANTHROPIC_API_KEY` + budget — `--judge-stub` is the documented hermetic path; the library API takes any callable so an operator can wire a real judge in their own script.

**Next session:** All `priority:med` issues in this repo are now closed (in flight). Loop to a different portfolio repo per the multi-issue prompt.

## 2026-05-18 — Issue #15: `eval-harness run --tags` filter
**Duration:** ~30 min · **Branch:** `session/2026-05-18-1505-issue-15` · **PR:** [#16](https://github.com/jt-mchorse/llm-eval-harness/pull/16) (ready)

- Added set-union tag filtering to `eval-harness run`. The dataset format has carried per-row `tags` since #1 (D-002), but neither the runner nor the CLI exposed a way to score only a subset by tag — operators wanting to drill into one cluster after a regression had to slice the JSONL by hand.
- Pure dataset-layer helper (`filter_examples_by_tags`, `collect_tag_inventory`) keeps the matching logic at the schema layer; the runner threads it through `RunSpec.tags` and raises `EmptyTagFilterError` with the requested tags + on-disk tag inventory so the silent-zero-rows failure mode is structurally impossible.
- CLI parser tolerates whitespace and empty tokens (`--tags ' , '` is treated as no filter, not "match nothing"), exits 2 on unknown-tag with a stderr message naming what the dataset actually offers.
- 14 new tests (137/137 total); ruff clean; README quickstart updated.

**Why this work, this session:** Every original `priority:high` issue is closed. The repo is feature-complete per its §2 spec, so the next-most-leverage move was to extend an existing surface in a way the dataset schema already supported — the tags field was unused at the query layer.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Move to the next repo in the build sequence per the multi-issue loop; this repo only needs the calibration κ benchmark (operator action) and a 60-s demo recording before v0.1.

## 2026-05-18 — Issue #17: `examples/` directory with smoke-tested integration patterns
**Duration:** ~45 min · **Branch:** `session/2026-05-18-1913-issue-17`

- Added `examples/` with four self-contained Python files exercising each layer of the public API (calibration, regression run + diff, drift, pytest-marker). All four are hermetic — stub backends + `DatasetEchoSource` keep them runnable without an API key.
- New `tests/test_examples_smoke.py` (8 tests) imports each example fresh via `importlib`, captures stdout, and asserts the expected sentinels + on-disk artifacts. The pytest example is exercised through a subprocess so the outer suite and the inner parametrized items stay cleanly isolated. Full test count: 145/145.
- README gets a new `### Examples` subsection under Quickstart with a four-row table and a note that each example swaps cleanly to `AnthropicBackend()` for live runs. The stale "68 hermetic tests pass" line is replaced with `# full hermetic suite (no API key)` to avoid future bitrot.

**Why this work, this session:** The harness is feature-complete per §2 and is imported by other portfolio repos, but downstream-repo authors had only the README snippets + skimming `tests/` to learn the integration patterns. A smoke-tested examples directory is leverage — it documents the wire-up patterns, won't bitrot, and is the obvious next click after the Quickstart.

**Open questions / blockers:** None. PR opened ready for review; CI will exercise the smoke suite alongside the existing tests.

**Next session:** Move to the next repo in the build sequence (`llm-cost-optimizer`) and look for a similar leverage move.

## 2026-05-19 — Issue #24: Public-surface snapshot test
**Duration:** ~30 min · **Branch:** `session/2026-05-19-2317-issue-24` · **PR:** [#25](https://github.com/jt-mchorse/llm-eval-harness/pull/25) (ready, CI green, merging)

- Issue filed in-session: a portfolio-wide loop turn started with zero open `priority:high` or `priority:med` issues across all twelve repos and only demo-capture `priority:low` blockers; per Phase B step 5's escape, picked llm-eval-harness (first in build sequence) and filed a fresh actionable issue grounded in a real gap — coverage of `eval_harness/__init__.py` was 0%, meaning silent renames in any submodule could break the README's `from eval_harness import ...` example without any test failing.
- New `tests/test_public_surface.py` (5 axes, 10 test items) locks: (1) `__version__` is semver-ish, (2) every `__all__` entry is bound non-None, (3) `__all__` agrees bidirectionally with the AST-parsed `from eval_harness.X import` block, (4) README's quoted `Judge` / `calibrate` / `load_calibration` resolve at the top level, (5) one anchor per submodule (judge/calibration/dataset/drift/runner/runs) survives at the top level.
- Coverage trick: the `eval-harness` pytest plugin is loaded by entry points before pytest-cov instruments, so the package's top-level `__init__.py` always executed pre-instrumentation and showed 0% even with tests exercising every re-export. An `importlib.reload(eval_harness)` at the test module top forces the body to re-execute under the tracer; coverage of `__init__.py` jumps 0% → 100%.
- Also `.coverage` artifacts to `.gitignore` so a local `pytest --cov` doesn't appear as uncommitted state.

**Why this work, this session:** Same hygiene posture as the recent README snapshot tests across the portfolio (#19, #22 in this repo). Orthogonal axis — Python public surface vs. README text. A library that twelve other repos plan to import deserves a snapshot on its top-level surface; this is the cheapest way to catch a silent break.

**Open questions / blockers:** None.

**Next session:** Loop to another repo. This repo's open queue is now {#20 (demo capture)} — gated on human action.

## 2026-05-22 — Hide `judge calibrate` alias from top-level help (#27)

**Duration:** ~25 min. **Issue:** [#27](https://github.com/jt-mchorse/llm-eval-harness/issues/27). **PR:** TBD.

The CLI module docstring and README both said `judge calibrate` "remains as a hidden nested alias for backwards compat". The CLI did not actually hide it: the `judge` subparser was registered with `help="Judge-related subcommands."` and showed up in `eval-harness --help` exactly like the canonical `calibrate`. A new operator reading the help saw two ways to do the same thing, and the README's own quickstart used the legacy form.

First attempt was `help=argparse.SUPPRESS` on `add_parser("judge", ...)` — but argparse renders that as literal `==SUPPRESS==` in subparser listings, which is worse than not suppressing it. Switched to an argv rewrite at the top of `main()`: if argv starts with `["judge", "calibrate"]`, rewrite to `["calibrate", ...rest]` before constructing the parser. The `judge` subparser is then never registered, so `--help` only shows the issue #7 contract surface (`run / list / calibrate / diff / diff-json / comment / drift`), and legacy invocations still resolve via the rewrite.

Four tests pin the contract in `tests/test_cli_judge_alias.py`: top-level help omits `judge` (and includes the canonical four); `judge calibrate --help` and `calibrate --help` produce byte-identical output (proves the rewrite is faithful); `judge` alone fails at the parser; `judge unknown-subcommand` fails at the parser. The README quickstart's `eval-harness judge calibrate` is replaced with the canonical `eval-harness calibrate`, with a one-sentence note that the legacy form still works. The Benchmarks line at L321 gets the same fix.

Seventh post-v0.1 silent-drift fix today across the portfolio. The fix family is now well-established: every repo has had at least one "the README/contract claims X, the code does Y" gap, and closing them in this batch is bracing the portfolio against the rule §10 spends its longest entry on.

## 2026-05-22 — Issue #29: architecture doc reflects all nine shipped surfaces, not the judge-PR-only pre-shipping state

**Duration:** ~30 min. **Issue:** [#29](https://github.com/jt-mchorse/llm-eval-harness/issues/29). **PR:** [#30](https://github.com/jt-mchorse/llm-eval-harness/pull/30).

`docs/architecture.md` was committed alongside the judge + calibration PR (issue #2) and never reframed when issues #3 (regression runner), #4 (drift detection), #5 (pytest plugin), #6 (GitHub Action / sticky comment), #7 (CLI), #15 (`--tags` filter), and #17 (examples/) shipped over the following months. The directory diagram showed five modules (`dataset.py`, `judge.py`, `calibration.py`, `cli.py`, `__init__.py`); reality is ten (`runner.py`, `runs.py`, `drift.py`, `pytest_plugin.py`, `comment.py` are all on disk and exercised by CI). Two layer headers carried `(#2 · this PR)` framing. A "Pending downstream (open issues)" section listed five issues as future work that all closed long ago. Root README is already up to date and locked by `tests/test_readme_snapshot.py` + `tests/test_readme_defaults_snapshot.py`; only `docs/architecture.md` lagged.

Rewrote the doc with the full ten-module directory diagram (each line annotated with its origin issue) and added per-layer sections for #3 / #4 / #5 / #6 — the four downstream surfaces that had been "Pending". Added a "CLI surface" section enumerating the seven subcommands and explaining the D-007 backwards-compat alias plus #27's visibility regression guard. Added a "Cross-cutting surfaces" section covering #15 (`--tags`), #17 (examples), #24 (public surface lock), and the README hygiene patterns (#19, #22) — these aren't layers of their own but should appear somewhere in the architecture doc. Replaced "Pending downstream" with a "Where to look next" footer parallel to the embedding-model-shootout / vector-search-at-scale shape. The existing "What's deliberately not in the harness" block stayed — it was already honest steady-state framing.

Lock-against-drift: `tests/test_architecture_doc.py` is the third architecture-doc lock to land this session in a Python repo (after `embedding-model-shootout` PR #20 and `vector-search-at-scale` PR #22). Three invariants: every backtick-quoted `eval_harness/...`, `fixtures/...`, `examples/...`, `tests/...`, `docs/...`, `scripts/...`, `.github/...` token resolves on disk (placeholders containing `<...>`, `{...}`, or `*` are skipped — the `*` extension is new this strike, because the doc mentions `tests/test_cli_*.py` as a globbed file family rather than a literal); every issue in `KNOWN_SHIPPED_ISSUES = (1, 2, 3, 4, 5, 6, 7, 15, 17)` is referenced at least once (#19 README pivot, #20 demo capture, #22 README defaults, #24 public surface, #27 CLI alias are excluded — each is locked by its own dedicated snapshot/regression test); banned phrases (`this pr`, `pending downstream`, `(unfiled)`, `to-be-filed`) are absent. Three belt-and-braces hard-pin tests lock `BANNED_PHRASES`, `KNOWN_SHIPPED_ISSUES`, and `RESOLVABLE_PREFIXES` to their exact contents. Tamper-verified three ways. Full suite 176/176 (was 169; +7 new). `ruff check . && ruff format --check .` clean.

Fourteenth post-v0.1 drift fix in the portfolio pattern, fifth architecture-doc lock test in this session, third Python variant of the pattern. The portfolio now has eight repos with an architecture-doc lock test.

**Why this work, this session:** Loop iteration in a day session. Four architecture-doc fixes already landed today across other repos with the same shape; `llm-eval-harness` is the first repo in the build sequence and the natural target for the fifth strike. Issue #29 was filed mid-session as `priority:med` then closed in the same session per the session prompt's loop protocol.

**Open questions / blockers:** None — PR opened ready for review.

**Next session:** `prompt-regression-suite` is the remaining drift target in the portfolio (build sequence position 3, `docs/architecture.md` still says `## Shipped (this PR — issue #1)` + has `:::pending` mermaid nodes). Other repos either have clean docs already (rag-production-kit, agent-orchestration-platform, chunking-strategies-lab, python-async-llm-pipelines, llm-cost-optimizer) or have just landed the lock (cookbook, emb-shootout, vss, nextjs, ai-app, this one).

## 2026-05-23 — Architecture-doc active-decision-range axis + real-drift backfill (#31)

**Duration:** ~25 min. **Issue:** [#31](https://github.com/jt-mchorse/llm-eval-harness/issues/31). **PR:** [#32](https://github.com/jt-mchorse/llm-eval-harness/pull/32).

Fifth of twelve repos to land the active-decision-range upper-bound axis on its architecture-doc lock (sister to `rag-production-kit` PR #29, `llm-cost-optimizer` PR #27, `python-async-llm-pipelines` PR #24, `chunking-strategies-lab` PR #21). The axis parses `MEMORY/core_decisions_ai.md` for non-superseded `D-NNN` entries with id `>= MIN_ACTIVE_DECISION_ID` (2 — D-001 is the scope baseline) and fails loud when an active decision isn't cited anywhere in `docs/architecture.md`.

The new test caught **real drift** on first run — three omissions plus one outright mis-attribution: D-010 (`diff-json` SQLite-free posture, added to the Layer 6 paragraph), D-011 (top-level `calibrate` with `judge calibrate` as the hidden alias, added to the CLI Surface section), and D-012 (`pytest_generate_tests` vs `collection_modifyitems` for `pytest -k` / `pytest-xdist` compatibility, added to Layer 5). The CLI Surface paragraph also **incorrectly attributed** the `judge calibrate` alias to D-007 — fixed by replacing with D-011 there and adding the real D-007 reference (`AnswerSource` Protocol separation) to the Layer 2 Judge + Calibration section where it actually belongs.

Tamper-verified three axes: synthetic D-099 active block → per-D-NNN missing list fires; removing inline D-014 citation → same test fires with D-014 flagged; flipping `MIN_ACTIVE_DECISION_ID` → hard-pin fires. Pycache gotcha noted in next-session context: when changing a module-level constant, `tests/__pycache__` can serve the old compiled value across pytest runs; `rm -rf tests/__pycache__` clears it.

**Why this work, this session:** First in the multi-issue loop after Phase A merged seven open PRs. The active-decision-range axis is established as a portfolio pattern by four sister PRs and was missing in 8 of 12 repos; llm-eval-harness is §8 build-sequence #1 and starting here lets subsequent loop iterations cite it as the canonical template.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Apply the same pattern to the next four repos with arch-doc tests but no D-axis (`embedding-model-shootout`, `vector-search-at-scale`, `prompt-regression-suite`, `agent-orchestration-platform`).

## 2026-05-23 — 60-second demo capture script (#20, AC3 of 3)

**Duration:** ~35 min. **Issue:** [#20](https://github.com/jt-mchorse/llm-eval-harness/issues/20). **PR:** [#33](https://github.com/jt-mchorse/llm-eval-harness/pull/33).

First issue picked under the day-session "issue genuinely actionable by Claude" rule — the portfolio reached the quiet point where every open issue is a `[demo]` GIF/MP4 capture, the v0.1 quality bar's only outstanding row across all twelve repos. Of the three acceptance criteria on each demo issue, two are operator-only (record the GIF, embed it in README) and one is scriptable — "capture script committed under `scripts/` so the demo can be re-captured deterministically." This session lands that third row for `llm-eval-harness`.

`scripts/capture_demo.py` sequences `examples/regression_run_and_diff.py` and `examples/drift_report.py` in-process under explicit `STAGE N` banners with a `--pause-seconds` knob so the screen recorder has cue points to cut on. The drift example's tempfile-path HTML is copied into a stable destination (`docs/demo-artifacts/drift_report.html`, gitignored — regenerated artifact, not source) and the printed path is rewritten in the captured stdout so the recording shows the stable destination, not a random tempdir. The browser auto-opens unless `--no-open`. For flow #3 (the sticky-comment HTML marker), which needs real PR webhook events and can't be Python-driven, the script prints a numbered cheat-sheet of `gh fork → push → re-push` commands the operator runs on a throwaway fork.

`tests/test_capture_demo_smoke.py` adds four tests under the same hermetic contract as the existing examples-smoke suite (no API key, no live network). The architecture-doc lock landed in a prior session already excluded #20 from its closed-feature-issue coverage list with the note *"capture script shipped in a separate PR and locked by `tests/test_capture_demo_smoke.py`"* — so this PR's test file is exactly the lock that prior session anticipated. The `scripts/` resolvable-prefix slot was likewise pre-reserved in `RESOLVABLE_PREFIXES`.

**Why this work, this session:** Day-session selection rules said pick the highest-priority unblocked issue in the earliest build-sequence repo; with zero `priority:high` and `priority:med` across all twelve repos, the only `priority:low` issues were the seven demo-GIF captures. `llm-eval-harness` is build-sequence #1; AC3 was the only Claude-actionable row. Doing AC3 here gives the next six demo issues across the portfolio a worked example to mirror.

**Open questions / blockers:** AC1 + AC2 require operator action (screen recorder + README embed). The PR is ready for review on AC3 standalone — issue #20 stays open until JT records the capture.

**Next session:** Continue the day-session loop on the next demo-capture issue. `nextjs-streaming-ai-patterns` #16 and `ai-app-integration-tests` #16 already reference capture scripts in their titles (so the AC3 row is already done there — those are pure AC1/AC2 operator blockers). The four remaining options with AC3 still open are `llm-cost-optimizer` #18, `prompt-regression-suite` #15, `rag-production-kit` #25, `mcp-server-cookbook` #16; build-sequence picks `llm-cost-optimizer` #18 next.

## 2026-05-24 — Issue #34: `diff` gains `--format markdown` and `--out`

**Duration:** ~20 min. **Issue:** [#34](https://github.com/jt-mchorse/llm-eval-harness/issues/34). **Branch:** `session/2026-05-24-0311-issue-34`.

`eval-harness diff` (SQLite-backed) was missing `--format markdown` and `--out`, both of which `eval-harness diff-json` (JSON-file-based) already had. The renderers (`render_delta_markdown`) and the parent-dir-creating `--out` plumbing already shipped on `diff-json` under D-010 — so this was a pure surface-parity dispatch, no new renderer and no new tradeoff. The asymmetry forced anyone with SQLite run history to detour through `run --out` + `diff-json` to get a markdown table for a PR comment, instead of just diffing the runs they already had.

New `tests/test_cli_diff_format.py` seeds two runs (`HighBackend` baseline → `LowBackend` current, every row flagged), reads back the `run_id`s from SQLite in `started_at` order — the first use of that pattern in this repo — then exercises `diff` under `ascii` / `json` / `markdown`, plus `--out` writing to a nested tmpdir, plus `--format json --out` for completeness. The markdown test pins the GFM table by row lines starting with `| ` rather than exact column count, since that's the renderer's contract, not the CLI's.

**Why this work, this session:** Opportunistic post-PR-A pick after merging the five capture-demo PRs (including this repo's #33 for issue #20). With every `priority:high`/`med` issue closed across the portfolio and only operator-blocked GIF captures remaining, a CLI parity gap surfaced cleanly from reading `eval_harness/cli.py` — narrow, well-scoped, ships in one session.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the night-session loop on the next portfolio repo. Build-sequence #2 is `llm-cost-optimizer`; survey its CLI surface and README for similar narrow parity gaps.

## 2026-05-24 — Issue #36: `list` gains `--out` for parity with `run` / `diff` / `diff-json`

**Duration:** ~30 min. **Issue:** [#36](https://github.com/jt-mchorse/llm-eval-harness/issues/36). **Branch:** `session/2026-05-24-1512-issue-36`.

`list` was the last subcommand without `--out`. It already accepted `--json` (boolean → JSON array on stdout), but the only sink was stdout, so CI consumers wanting a JSON artifact had to shell-redirect — which can't auto-create missing parent dirs and gives no way for a Python-driven CI step to assert the artifact exists. After #35 brought `diff` in line this morning, `run` / `diff` / `diff-json` all already had `--out PATH` with the same `Path(args.out).parent.mkdir(parents=True, exist_ok=True)` plumbing. This PR finishes the four-subcommand parity.

`_run_list` refactored to build the rendered string up front — text table, JSON array, or one of the no-runs short-circuits — and dispatch through a single new `_emit_list_output` helper that mirrors the `_run_diff` / `_run_diff_json` sink decision. The missing-DB short-circuit routes through `--out` too, so a caller asserting `runs.json` exists after the step doesn't trip on absence when the DB hasn't been created yet. New `tests/test_cli_list_out.py` adds 5 tests: both formats happy-path with stdout silent under `--out`, nested parent dir auto-create, missing-DB `[]` artifact through `--out`, and a regression guard that the no-`--out` JSON and text stdout paths still emit unchanged.

Tail tally: 193 / 193 pass, ruff clean. Pre-#36 baseline was 188 — the prior PR (#35) description overstated its own post-merge total as 193 when it was actually 188; the #37 PR description was edited after the initial open to pin the accurate number rather than echo the prior PR's number.

**Why this work, this session:** First Phase B+C target of a 180-min day session, after Phase A merged 10 ready PRs across the portfolio in ~20 minutes. With every `priority:high` and `priority:med` issue closed across all twelve repos and only operator-blocked GIF captures remaining, narrow CLI parity gaps surfaced cleanly from reading the CLI surface. `list` was the obvious one in `llm-eval-harness` — well-scoped, ships in one session, finishes the `--out` axis.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the day-session loop. Build-sequence #2 (`llm-cost-optimizer`) and #3 (`prompt-regression-suite`) are the natural next pick-ups. Survey their CLI surfaces for the same shape of parity gap; if nothing surfaces, drop to the per-script `--dry`-style audit pattern that landed #31 this morning.

## 2026-05-24 — Issue #38: diff_runs rejects negative threshold_drop at the library boundary
**Duration:** ~25 min · **Branch:** `session/2026-05-24-issue-38`

- `_status_for(delta, threshold_drop)` flips the sign at `runner.py:282` as `delta < -threshold_drop`. A user typing `--threshold-drop=-0.05` got a silently corrupted regression report — passing PRs reported as failing and vice versa. The CLI exposes `--threshold-drop` three times (`run`, `diff`, `diff-json`) with no argparse-level validator.
- Added a single `if threshold_drop < 0.0: raise ValueError(...)` at the top of `diff_runs`. Library-boundary guard funnels every CLI path plus programmatic use through one canonical check; comment in source documents the sign-flip failure mode.
- Seven new tests in `tests/test_runner.py` under a `#38` block: negative raises with the offending value in the message; zero accepted (boundary — "flag any drop"); existing positive 0.05 still works (regression pin); parametrized sweep over `-1e-6, -0.001, -0.5, -1.0` all raise. A `_make_two_runs_for_diff` helper was hoisted from the existing `TestDelta` to keep the new tests dependency-free.

**Why this work, this session:** Sister to today's `llm-cost-optimizer` #32 (`UncertaintyRouter` validates signal names at construction). Same value-domain validation parity family — the rest of the eval-harness surface raises at boundaries (`_load` empty-dataset, `EmptyTagFilterError`, `JudgeScore.__post_init__` score-in-range, `comment.upsert_sticky_comment` marker check); `threshold_drop` was the one user-supplied magnitude flowing through to math layer unchecked.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the day-session loop. Build sequence #3 (`prompt-regression-suite`) and #4 (`rag-production-kit`) are the next viable hunting grounds; both have similar Protocol-or-CLI value-domain surfaces worth scanning.

## 2026-05-24 — Issue #40: compute_drift validates threshold range at boundary
**Duration:** ~20 min · **Branch:** `session/2026-05-24-issue-40`

- `compute_drift` exposes three thresholds (`length_threshold`, `embedding_threshold`, `judge_threshold`, each defaulting `0.10`) that gate `AxisReport.status` as `drift > threshold`. JSD is bounded `[0, 1]` per D-014, so any threshold outside that range silently breaks the gate: `threshold > 1.0` makes it un-trippable; `threshold < 0.0` makes it trip on every input including identical golden/candidate sets. The harm reaches every consumer of the public surface (`eval_harness/__init__.py:40,100`) including the `drift` CLI subcommand.
- Added a single-loop validator at function entry that raises `ValueError(f"{name} must be in [0.0, 1.0]; got {value}")` for any out-of-range threshold, mirroring the error shape at `drift.py:152,183` and the recent `runner.diff_runs` guard from PR #39. Validation runs before any histogram / hash-embed / k-means work so bad config fails fast.
- Two parametrized test blocks in `tests/test_drift.py` under a `#40` comment header: one over `(axis-name, bad-value)` proving each axis raises with its own parameter name in the message; one over `(axis-name, good-value)` proving the inclusive bounds `0.0` and `1.0` are accepted alongside `0.5`. Net 24 new collected cases.

**Why this work, this session:** Direct extension of the #38/#39 pattern that landed earlier today. Same harm class (numeric threshold, single comparison gate, no boundary validation), same fix shape, slightly broader (3 parameters × 1 function vs 1 parameter × 3 entrypoints). With every `priority:high`/`priority:med` issue closed across the portfolio, this kind of contract-tightening sweep is the right autonomous-session work.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the day-session loop. Build sequence #2 (`llm-cost-optimizer`) and #3 (`prompt-regression-suite`) are the natural next pickups after this one merges; scan their public-surface threshold/range parameters for the same shape of gap.

## 2026-05-25 — Issue #42: extend sign-only guards on diff_runs.threshold_drop and list_runs.limit to finiteness
**Duration:** ~25 min · **Branch:** `session/2026-05-24-issue-42`

- Two existing sign-only range checks let `NaN` and `+/-Infinity` through. `runner.diff_runs.threshold_drop` (#38-shipped guard at `runner.py:304`) accepted `NaN`; `_status_for` then computed `delta < -NaN` = always false, so every row was classified as non-flagged regression → the CI regression gate that `--threshold-drop` drives silently disabled. `+Infinity` had the inverse silent-degradation shape. `runs.list_runs.limit` accepted `NaN` (propagated into the SQLite `LIMIT` bind as a cryptic `sqlite3.InterfaceError`) and floats (`0.5` silently truncated to `0` in SQLite's integer coercion → zero rows returned).
- Tightened both: `threshold_drop` now requires `math.isfinite(x)`; `limit` now requires `isinstance(x, int) and not isinstance(x, bool) and x > 0` (the explicit `bool` exclusion exists because Python's `bool` subclasses `int`). Error messages updated from "must be >= 0.0" / "must be positive" to "must be a finite number >= 0.0" / "must be a positive integer" so callers can grep the new contract. Two pre-existing tests that pinned the old message strings updated in place.
- 14 new tests: `tests/test_runner.py` parametrized over `[NaN, +Infinity, -Infinity]` for `threshold_drop`; `tests/test_runs.py` new `TestListRunsLimitValidation` class parametrized over `[0, -1, 0.5, 1.5, NaN, +Inf, -Inf, "10", True, False]` plus boundary acceptance. Test count 238 (was 224 after #40). Ruff clean.

**Why this work, this session:** Sixth Phase B+C target in the 360-min night session. Brings llm-eval-harness's existing sign-only contract checks (from #38/#39/#40) into the same finiteness contract that landed across the portfolio tonight: `ai-app-integration-tests#24`, `nextjs-streaming-ai-patterns#24`, `mcp-server-cookbook#32`, `agent-orchestration-platform#29`, `prompt-regression-suite#35`. Second PR in this repo tonight; the first was via the Phase A fixup-merge of PR #41 (#40 D-014 `compute_drift` threshold validation).

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop. `llm-cost-optimizer` and `rag-production-kit` are natural next targets for a second iteration tonight — both already had a contract-tightening PR fixup-merge today but the deeper validation gap pattern (silent-clamp removal, finiteness extension) hasn't been swept through their cost dataclasses comprehensively.

## 2026-05-25 — Issue #44: `AnthropicBackend(max_tokens=...)` value-domain validation
**Duration:** ~25 min · **Branch:** `session/2026-05-25-issue-44`

- Hoisted a positive-integer validator above the lazy `import anthropic` in `AnthropicBackend.__init__`, matching the `runs.list_runs.limit` shape from #42 (`not isinstance(int) or isinstance(bool) or <= 0`). Construction now fails fast with `ValueError("max_tokens must be a positive integer; got ...")` regardless of whether the optional `judge` extra is installed.
- Closed three silent failure modes: `max_tokens=True` silently bound `1` and returned a 1-token judge response (surfaced far downstream as `JudgeParseError`); `0`/negative reached the Anthropic API as opaque 400s; `0.5`/`NaN`/`inf` slipped sign-only checks and either reached the API or behaved as `False` (NaN <= 0 is False).
- Added `tests/test_judge_max_tokens_validation.py`: 16-value reject matrix (bool/zero/negative/float/NaN/inf/None/str/list/tuple/dict), boundary acceptance for `1/2/256/512/100_000`, and a pinning test proving validator-runs-before-lazy-import (asserts `ValueError` rather than `ImportError` in an env without the extra). 23 new tests; full suite 238 → 261.

**Why this work, this session:** First Phase B+C target in today's 180-min DAY session after the Phase A pass squash-merged three ready PRs (`rag-production-kit#41`, `embedding-model-shootout#34`, `llm-cost-optimizer#39`) — all three were the same portfolio-wide positive-int contract sweep. Extending that same sweep into `judge.py` lands the first validator in the judge module and matches the construction-site pattern from `embedding-model-shootout#34` (validator above lazy import).

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the multi-issue loop. Deferred follow-ups from `rag-production-kit#41` (`generator.max_chunks`, `embedder.dim`, `streaming.PhaseTimings.percentile`) and `embedding-model-shootout#34` (`hash_embedder.dim/ngram`, `synthesize_queries n/min/max`) are the next natural targets — both repos explicitly named them in PR bodies, both fit the same active pattern.

## 2026-05-26 — Issue #46: Bounded-float validation on calibration thresholds
**Duration:** ~20 min · **Branch:** `session/2026-05-25-1900-issue-46`

- `binarize(threshold)` and `render_report(threshold_kappa)` now use the bounded-float validator shape established by `compute_drift` in #40: reject `NaN`/`inf`/`-inf`/`bool`/non-numeric, then enforce the explicit value-domain range (`[0, 1]` for `binarize.threshold` to match `JudgeScore.score`; `[-1, 1]` for `threshold_kappa` to match Cohen's κ).
- Closes two silent-failure modes documented in #45's deferred list: `threshold=NaN` silently produced κ=0 via the degenerate `pe == 1.0` branch in `cohens_kappa`; `threshold_kappa=NaN`/`-2` silently broke or disabled the CI gate.
- 47 new parametrize tests across both sites. Full suite 261 → 285. Ruff clean.

**Why this work, this session:** Fourth Phase B+C target in today's 180-min DAY session and second PR in this repo today. PR #45 (`AnthropicBackend.max_tokens`) explicitly named these two calibration boundaries as "Out of scope (file separately if needed)" — closing them in the same session keeps the deferred-list-closure narrative consistent across the day's PRs (`rag-production-kit#43`, `embedding-model-shootout#36`, and now this one).

**Open questions / blockers:** none — PR ready for review.

**Next session:** With four explicit deferred-lists now closed in one day (`llm-eval-harness#45` for judge max_tokens, `rag-production-kit#43` for three deferred sites, `embedding-model-shootout#36` for five deferred sites, and this PR for two calibration sites), the active validation-sweep arc has no remaining named follow-ups. Next sessions can pivot to discovery passes on repos not yet touched today (`prompt-regression-suite`, `chunking-strategies-lab`, `vector-search-at-scale`, `python-async-llm-pipelines`, `agent-orchestration-platform`, `mcp-server-cookbook`, `nextjs-streaming-ai-patterns`, `ai-app-integration-tests`) or pivot away from validation entirely.

## 2026-05-26 — Issue #48: Atomic `--out` writes (the first non-validation pivot)
**Duration:** ~25 min · **Branch:** `session/2026-05-26-1510-issue-48`

- All four `--out` write sites in `eval_harness/cli.py` used `Path(args.out).write_text(...)` directly — not atomic. SIGINT/SIGTERM/disk-full/OOM between the implicit `open(..., "w")` truncate and `close()` flush leaves the destination zero-length or partial. The blast radius traces through the GitHub Action (D-006): `run --out` → `diff-json --out` → `comment` consumes whichever JSON the prior step wrote. A workflow cancellation in any of the first two steps leaves a half-written file that the next step parses, and the sticky PR comment posts garbage (or the workflow fails with a misleading `json.JSONDecodeError`).
- Added a single `_atomic_write_text(path, text)` helper to `eval_harness/cli.py`: writes to a `tempfile.NamedTemporaryFile(dir=target.parent, delete=False)` sibling, `fsync`s, then `os.replace`s. Same-directory placement is load-bearing — guarantees same filesystem so the rename can't fall back to a copy. On any exception between temp write and rename, `contextlib.suppress(FileNotFoundError)` cleans up the temp leftover.
- Routed all four `--out` call sites through it: `_run_run` (cli.py:300), `_run_diff` (336), `_run_diff_json` (354), `_emit_list_output` (448 — used by all four `list --out` paths including the missing-DB short-circuit).
- 11 new tests in `tests/test_cli_atomic_out.py`: six unit tests on the helper itself (happy path; parent-dir create; overwrite; the load-bearing `os.replace`-raises destination-absent invariant; `os.replace`-raises temp-cleanup invariant; overwrite-fails destination-unchanged invariant — the property `Path.write_text` could never offer) and five integration tests (one per `--out` subcommand proving the routing through the helper survives a monkeypatched `os.replace` failure, plus an end-to-end happy-path covering all four `--out` surfaces in sequence with valid content assertions). Full suite 327 → 338. Lint and format green.

**Why this work, this session:** First Phase B+C target in today's 180-min DAY session and the first explicit pivot away from the validation arc. Prior session memory called out `portfolio_validation_arc_is_saturated_future_sessions_should_pivot_away_from_validation`. Output-layer atomicity is the natural next harm class: the prior arc closed input-rejection at function-entry boundaries; this closes corrupt outputs to disk at a single chokepoint with a portable, stdlib-only pattern.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Loop continues — multiple repos plausibly need the same atomic-write pattern wherever a CLI emits an artifact consumed by another step. `llm-cost-optimizer` (dashboard JSON), `prompt-regression-suite` (HTML diff reports), and `rag-production-kit` (cost telemetry rollup) are the natural deeper targets. Or pivot to a different harm class on a TypeScript repo — `mcp-server-cookbook` or `agent-orchestration-platform` may have analogous artifact writes.

## 2026-05-26 — Issue #50: Promote `atomic_write_text` to package-level, close remaining drift / dataset / calibrate sites
**Duration:** ~35 min · **Branch:** `session/2026-05-26-1910-issue-50`

- PR #49 landed a file-private `_atomic_write_text` in `cli.py` and called out `eval_harness/drift.py:679` as a deferred follow-up. This session promoted the helper to a public package-level symbol at `eval_harness/io_utils.py` and routed all five remaining non-atomic write sites through it: the explicit drift HTML deferred site, plus two uncovered sites — `dataset.py:145` (`Dataset.dump_jsonl` for canonical-form JSONL) and `cli.py:279` (`calibrate --report` HTML, which PR #49 missed because it's a different argument name from `--out`). The four existing `--out` sites in cli.py were refactored to import the public helper; the private `_atomic_write_text` was removed.
- Codified the portfolio-wide pattern that emerged from the 2026-05-26 atomic-write arc with D-015: atomic-write helpers live in package-level `io_utils` modules, not file-private. `rag-production-kit#44/#45` led with `rag_kit/io_utils.atomic_write_text`; `prompt-regression-suite#40` followed in `prompt_regression/io.py`; this issue promoted `llm-eval-harness` to match. Three other repos (`llm-cost-optimizer`, `mcp-server-cookbook`, `ai-app-integration-tests`) used a similar shape from the start. Only `cli.py`'s file-private placement was the outlier; that's now closed.
- Test churn: the 6 unit tests on the helper moved from `tests/test_cli_atomic_out.py` (where they imported `_atomic_write_text` from `cli`) to a new colocated home at `tests/test_io_utils_atomic_write.py` (where they import `atomic_write_text` from `io_utils`). Added 3 new integration tests for the three new call sites (drift, dataset, calibrate) plus 2 cross-cutting tests (dataset round-trip byte-stability survives the helper integration; `encoding` parameter is honored). The existing `test_cli_atomic_out.py` kept its 5 CLI `--out` integration tests, with imports updated to monkey-patch `eval_harness.io_utils.os.replace` (not `eval_harness.cli.os.replace`, which no longer exists since cli.py no longer imports `os`). Full suite went 313 → 324. Lint and format green.

**Why this work, this session:** First Phase B target of today's 180-min DAY session, after a six-PR squash-merge Phase A from the morning's atomic-write fanout. The deferred drift.py site from #49 was the most obviously named loose end; exploring it surfaced two additional non-atomic sites (`dataset.py` and `cli.py:279`) that #49 hadn't flagged. Promoting the helper to a public module made all three reachable with a single import and centralized the test-surface monkey-patch target, matching the pattern five other repos already use.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the multi-issue DAY loop — pick a different repo. Candidate harm classes the portfolio hasn't yet covered: (a) input-trust on external API responses (Anthropic, embeddings, etc. — what if the response is missing fields or has unexpected shape?), (b) resource leaks on error paths (file handles, sqlite connections, subprocess handles), (c) determinism guarantees in tests (pinned seeds, no clock-dependent fixtures), (d) extending the io_utils promotion to other repos that still have a file-private atomic-write helper. (d) is the lowest-friction next move since the pattern is identical and the value is portfolio-coherence.

## 2026-05-26 — Issue #52: README decision-range upper-bound lock
**Duration:** ~15 min · **Branch:** `session/2026-05-26-2319-issue-52`

- Added `test_decision_range_cites_latest_active` and `_max_active_decision_id` helper to `tests/test_readme_snapshot.py`. Sister lock to chunking-strategies-lab's same-named invariant, which caught real drift this session.
- Bumped README's architecture-section to cite `D-002…D-015` (D-015 = the io_utils package-level decision from #51).

**Why this work, this session:** Authoring this lock in chunking-strategies-lab this session caught D-011 → D-012 drift; propagating the invariant to the other 10 portfolio repos closes the same drift class portfolio-wide. llm-eval-harness was first because it had also just gained a new decision (D-015) without the README being updated — exactly the failure mode the test guards.

**Open questions / blockers:** none.

**Next session:** Continue propagating the lock to the remaining nine repos (llm-cost-optimizer next per build sequence).

## 2026-05-27 — Issue #54: CONTRIBUTING.md cadence-wording propagation
**Duration:** ~3 min · **Branch:** propagation branch · **PR:** #55

- Replaced pre-D-008 `~60-minute session cap` line with D-008 (180/360 min, multi-issue loop) and D-004 (Phase A PR auto-merge) wording, matching the bootstrap template post-portfolio-ops#3.

**Why this work, this session:** Iteration in the autonomous NIGHT session propagation arc for portfolio-ops#3.

**Open questions / blockers:** none.

**Next session:** continue portfolio propagation.

## 2026-05-27 — Issue #54: CONTRIBUTING.md cadence-wording propagation
**Duration:** ~3 min · **PR:** #55

- Replaced pre-D-008 `~60-minute session cap` line with D-008 (180/360 min, multi-issue loop) and D-004 (Phase A PR auto-merge) wording, matching the bootstrap template post-portfolio-ops#3.

**Why this work, this session:** Iteration in the autonomous NIGHT session propagation arc for portfolio-ops#3.

**Open questions / blockers:** none.

**Next session:** continue portfolio propagation.

## 2026-06-01 — Issue #56: `eval-harness validate` subcommand
**Duration:** ~60 min · **Branch:** `session/2026-06-01-1515-issue-56`

- Added `validate_dataset(path) -> ValidationReport` to `eval_harness/dataset.py`. Walks a JSONL golden in *collecting* mode (vs. `load_jsonl`'s fail-fast) so one command surfaces every malformed row instead of the operator running, fixing, re-running until clean. Five stable finding codes: `parse`, `schema`, `duplicate_id`, `version_drift`, `empty`. `ValidationReport` is a frozen dataclass with `n_rows`, `n_valid`, `dataset_version`, `tag_counts` (desc-by-count then alpha tiebreak), and a tuple of `ValidationFinding` entries. Duplicate-id and version-drift rows are excluded from the tag histogram so shadow rows don't skew coverage signal.
- Wired `eval-harness validate <path> [--json]` in `eval_harness/cli.py`. Exit codes 0/1/2 (clean / findings / I/O error) match the convention `scripts/audit_phase_a.py` set in portfolio-ops#19 — CI consumers can chain validators uniformly. Re-exported `validate_dataset`, `ValidationReport`, `ValidationFinding` from `eval_harness/__init__.py`.
- 14 tests in `tests/test_validate.py`: factuality fixture happy path (verifies tag histogram and dataset_version), accumulating-errors path (three different bad shapes interleaved with a valid row, findings reported in line-number order), duplicate-id detection with first-seen-line reference, version-drift, empty-file (single `empty` finding at line 0), missing file → `FileNotFoundError` → CLI exit 2, `to_dict` shape stability, frozen-dataclass round trip, and CLI end-to-end across clean / malformed / `--json` / missing-file paths.
- README "What this is" extended to a tenth bullet (#56) and CLI surface bullet (#7) extended to include `validate`. `docs/architecture.md` cross-cutting section gained the new surface. `tests/test_architecture_doc.py::KNOWN_SHIPPED_ISSUES` and its hard-pin assertion both updated to include 56; `tests/test_readme_snapshot.py` expected-sequence in `test_what_this_is_section_lists_nine_closed_issues_in_order` extended too (name of the test is now technically a misnomer — left as-is to preserve git blame; happy to rename in a follow-up).

**Why this work, this session:** First DAY-session iteration of 2026-06-01. All twelve portfolio repos at zero priority:high open issues at session start; per build-sequence rule and the "file an issue if none exists" fallback, `llm-eval-harness` was earliest in the sequence and the most natural gap was a pre-flight dataset linter — every other CLI surface costs API tokens to exercise.

**Open questions / blockers:** none — full pytest pass, ruff clean, live CLI smoke against `fixtures/sample_factuality_v1.jsonl` returns the expected `ok:` summary at exit 0.

**Next session:** the validator could grow a `--allow-tags '<a,b,c>'` flag that flags rows tagged with anything outside the allowlist — useful for repos that want to enforce a closed tag vocabulary. Not in scope for #56; would be a clean follow-up.

## 2026-06-01 — Issue #58: `eval-harness validate --calibration` subcommand
**Duration:** ~50 min · **Branch:** `session/2026-06-01-1914-issue-58`

- Added `validate_calibration(path) -> ValidationReport` in `eval_harness/calibration.py` mirroring `validate_dataset` (#56). Walks the calibration JSONL in *collecting* mode so one pre-flight surfaces every malformed row before `eval-harness calibrate` spends judge tokens up to the first bad one. Finding codes `parse | schema | duplicate_id | score_range | empty` — four shared with the golden-dataset validator plus the calibration-specific `score_range` (`human_score` outside `[0, 1]`). Same `ValidationReport` dataclass returned, with `dataset_version=None` and `tag_counts=()` (calibration schema has neither), so CI consumers can route both outputs through one parser.
- Wired `eval-harness validate --calibration <path>` into `eval_harness/cli.py`. Exit codes 0/1/2 unchanged; `--json` round-trip works identically; summary line shows `version=calibration` so the operator can tell the kind at a glance, and error messages say `calibration not found` instead of `dataset not found` when the flag is set.
- `CalibrationLoadError` grew an optional `.code` field (default `schema`, `score_range` for the range check). The collecting-mode walker reads `e.code` to route findings without re-parsing the reason text. Backwards-compatible — `load_calibration` callers only ever referenced `line_no` and `reason`.
- 14 new tests in `tests/test_validate.py` (appended to the existing file rather than creating a sibling — the unit of test is the shared `ValidationReport` contract, not the kind): ok path on the shipped 50-row `fixtures/calibration.jsonl`, accumulating bad rows in source order, duplicate-id with shadow-row exclusion, score_range out-of-range float, bool-as-number schema rejection (subtle isinstance(bool) check), missing required field, unknown top-level field, non-object row, empty file, missing file, ValidationReport JSON-shape parity, CLI ok/fail/exit-2 paths, `--json` round-trip, kind-aware error message.
- README bullet 11 cites #58; architecture mermaid grows a `validate --calibration` edge off the calibration node; `docs/architecture.md` invariants section gains a parallel paragraph. `tests/test_architecture_doc.py::KNOWN_SHIPPED_ISSUES` extends to `(..., 56, 58)`; `test_readme_snapshot.py` expected ordering does the same. Full suite 357/357 green; ruff check + format clean.

**Why this work, this session:** Phase A merged three clean PRs (eval-harness#57, prompt-regression-suite#48, cost-optimizer#51) and surfaced zero remaining priority:high issues across all twelve portfolio repos. The natural gap that pays for itself: calibration is the κ ≥ 0.6 CI gate (D-005), and `load_calibration` is still fail-fast on the first malformed row — exactly the operator pain `validate_dataset` (#56) was designed to eliminate for the golden datasets. Closing the symmetric loop on the calibration set was the cleanest, scoped Phase B unit for this DAY session.

**Open questions / blockers:** none — full pytest + ruff green; live CLI smoke against `fixtures/calibration.jsonl` returns the expected `ok:` summary at exit 0.

**Next session:** the validator could grow a `--strict-provenance` flag that checks for required provenance keys (e.g., `labeled_by`, `added_on`) — currently the loader accepts any dict. Not in scope for #58; would be a clean follow-up if the calibration set ever grows multi-labeler entries.

## 2026-06-17 — Issue #60: Workflow YAML-parseability lock
**Duration:** ~25 min · **Branch:** `session/2026-06-17-1909-issue-60`

Added `tests/test_workflows_yaml_parseable.py` and pulled `pyyaml>=6.0`
into `[project.optional-dependencies].dev`. The test parametrizes
`yaml.safe_load` plus a non-empty `jobs:` assertion over every `*.yml`
under `.github/workflows/` — today that's `ci.yml` and `eval.yml`, so
5 tests total (1 smoke + 2 parse + 2 jobs). It grows naturally as
workflow files are added.

**Why this work, this session:** `portfolio-ops#27` closed a 21-day
silent CI outage caused by a single unquoted colon-space in a `run:`
value. GitHub Actions silently completed the workflow with zero jobs
and `conclusion=failure`; `statusCheckRollup` stayed empty so Phase A
auto-merge couldn't tell. `portfolio-ops#30` shipped the lock for
`portfolio-ops` itself; the session memory explicitly called out the
remaining 12 repos as a propagation followup. This PR is the first
hop. `llm-eval-harness`'s workflows are safe today (they use the
`run: |` block-scalar form) — the lock makes that *cannot* drift.

**Open questions / blockers:** none — full pytest (358 → 363) + ruff
clean locally; PR #61 open and waiting for CI.

**Next session:** propagate the same lock to the other 11 portfolio
repos (one issue + one PR per repo).

## 2026-06-17 — Issue #62: timeout-minutes guard + lock test
**Duration:** ~30 min · **Branch:** `session/2026-06-17-2318-issue-62`

- Added `timeout-minutes: 15` to all three jobs in `.github/workflows/ci.yml` (lint, test matrix, memory-check) and `timeout-minutes: 10` to the eval-comment job in `.github/workflows/eval.yml`. GitHub Actions defaults to 360 min/job when `timeout-minutes` is missing — a hung job burns the full 6-hour ceiling before being killed.
- Added `tests/test_workflows_timeout_minutes.py` with 13 new tests: 1 discovery smoke + 3 parametrized (has-timeout, is-int with bool-subclass guard, in-band) × 4 jobs. Per-repo policy band `[1, 30]` with a comment naming what workload would justify bumping the max.
- Filed and worked the issue in the same session. Pre-existing backlog across the 12 portfolio repos was either operator-blocked (API keys, demo captures) or empty, so per the session-prompt fallback I filed a real-content issue and worked it.

**Why this work, this session:** Portfolio-wide survey today showed 1/17 workflows had `timeout-minutes` set. The other 16 ran unbounded. This is the canonical first hop in propagating the lock — same pattern as the YAML-parseability lock (#60 ← portfolio-ops#30/#31) that propagated this morning across the 12 repos. llm-eval-harness is first in the §8 build sequence, so the policy band gets calibrated here and per-repo overrides flow from there.

**Open questions / blockers:** none. 358 → 371 pytest passes, ruff clean. PR #63 open.

**Next session:** Propagate to the remaining 11 portfolio repos (one issue + one PR each, per-repo policy band override expected for the heavy-benchmark ones). After a few weekly cycles of the new audit-cron (portfolio-ops#34, this morning), consider adding a `missing-timeout` fingerprint to `scripts/audit_phase_a.py`.

## 2026-06-18 — Issue #64: concurrency guard + lock test
**Duration:** ~30 min · **Branch:** `session/2026-06-18-1515-issue-64`

- Added top-level `concurrency:` block to both `ci.yml` (group
  `ci-${{ github.ref }}`) and `eval.yml` (group `eval-${{ github.ref }}`,
  distinct so the two workflows don't cancel each other on the same ref).
  Both set `cancel-in-progress: true`.
- Added `tests/test_workflows_concurrency.py` — 7 new tests: 1 smoke +
  3 parametrized invariants × 2 workflows (`has_concurrency`,
  `group_is_nonempty_string`, `cancel_in_progress_is_true_bool`). Same
  PT018 split-assert pattern as the timeout-minutes lock so ruff stays
  clean while each invariant fails on its own line.

**Why this work, this session:** the audit-side fingerprint shipped in
portfolio-ops #41 (2026-06-18 night) surfaces every workflow missing a
top-level `concurrency:` group. Survey at the start of this session: only
`ai-app-integration-tests` had the lock (the template); 12 of 13 portfolio
repos with 19 workflows were unprotected. `llm-eval-harness` is the
canonical first hop for the propagation, mirroring the timeout-minutes
arc (#62 here → 11 follow-on per-repo PRs over the night session). Without
a concurrency group, a rapid push-on-push burns one full CI run per push
even when the in-flight run is immediately superseded.

**Open questions / blockers:** none. Test count 371 → 378. Full pytest
clean; ruff check + ruff format --check clean.

**Next session:** propagate the same lock pattern to the remaining 11
unprotected repos — separate issues filed through the multi-issue loop
this session and chained across day/night sessions.

## 2026-06-19 — Issue #66: validate --out for sink-parity
**Duration:** ~28 min · **Branch:** `session/2026-06-19-0318-issue-66`

- Added `--out PATH` to `eval-harness validate` so its output (human
  summary or `--json` payload) atomic-writes to disk instead of stdout.
- `_run_validate` builds the rendered string once, then routes through
  `atomic_write_text(args.out, rendered)` when `--out` is set, else
  `print(rendered, end="")`. Findings continue to print to stderr in
  human-readable mode regardless of `--out` so the operator's diagnostic
  channel survives stdout capture.
- Exit-2 (file-not-found) raises before any rendering, so `--out` leaves
  no zero-byte sentinel a CI step could mistake for "ran successfully".
- 6 new tests; README `Dataset validator` section gains a one-line
  `--out` example.

**Why this work, this session:** sibling-of-#36 propagation. After this
PR, all 5 output-producing subcommands (`run / list / diff / diff-json /
validate`) accept `--out` with identical atomic-write semantics.

**Open questions / blockers:** none. 378 → 384 pytest passes. PR #67
open and ready.

**Next session:** consider whether `drift --output` (positional-required
on a different shape) should be normalized to `--out` for symmetry —
separate consideration, behaviorally a breaking change to that CLI surface.

## 2026-06-19 — Issue #68: DeltaReport.from_json + RowDelta.from_json — drop the SimpleNamespace shim
**Duration:** ~25 min · **Branch:** `session/2026-06-19-issue-68`

- Filed issue #68 during this session's Phase A loop as a direct sibling-propagation of chunking-strategies-lab #47 (PR #48): same asymmetric `to_json` without inverse, but with a louder symptom — `cli._run_comment` carried a 30-line `SimpleNamespace` shim plus a `# type: ignore[arg-type]` silencer to make the renderer accept a duck-typed object pretending to be a `DeltaReport`. Worked immediately.
- Added `RowDelta.from_json(payload)` and `DeltaReport.from_json(payload)` classmethods, symmetric to the existing `to_json()`. Top-level `DeltaReport.from_json` defaults match exactly what the SimpleNamespace shim was applying (`current_run_id='current'`, `baseline_run_id='baseline'`, `suite='(unknown)'`, `threshold_drop=DEFAULT_THRESHOLD_DROP`) — that defaulting moves from the CLI into the dataclass classmethod so the CLI no longer needs a defensive `.get(...)` chain.
- `threshold_drop` is float-coerced (older operator-hand-written payloads may carry it as int/string). `summary` is dict-copied (not aliased) so caller mutations don't bleed into the frozen dataclass — locked by a dedicated test.
- `cli._run_comment` collapses from ~30 lines of shim construction plus the `types.SimpleNamespace` import plus the `# type: ignore[arg-type]` annotation to two lines: `report = DeltaReport.from_json(payload); body = render_delta_markdown(report)`. The renderer now gets a properly-typed instance.
- 9 new tests in `tests/test_comment.py`: row-level identity, optional-field defaults, missing-required-key raises (×2 fields), report-level populated + empty round-trips, default-fill matches prior shim, threshold_drop float coercion, summary-independent-copy invariant, and an end-to-end CLI `comment --dry-run` test verifying the markdown output is byte-identical to direct `render_delta_markdown` against a hand-built `DeltaReport`. The last test is the real safety net: it proves the swap is behavior-preserving on the production CLI path, not just on synthetic dataclass round-trips.

**Why this work, this session:** the portfolio is saturated and the chunking-strategies-lab #47 work I closed earlier this session named this exact pattern as a sibling-propagation candidate. The `# type: ignore[arg-type]` was an active piece of technical debt in production CLI code today, not just a missing API — strictly higher value than a synthetic API-completeness fill.

**Open questions / blockers:** none. 384 → 393 pytest passes. PR #69 merged.

**Next session:** the from_json propagation chain is now at two hops (chunking #47/#48 + this PR). The natural third hop is `rag-production-kit` — `PhaseTimings.to_dict()` + `Aggregate.to_dict()` shipped in earlier sessions without symmetric readers. Worth filing as a sibling issue if a future session needs substantive work in a saturated portfolio state. The `RunResult ↔ StoredRun` asymmetry in this repo's `load_run_result_from_json` is intentional (deliberate shape change for the diff path), not a from_json gap; not in scope.

## 2026-06-22 — Issue #71: judge parser — symmetric out-of-range score clamp
**Duration:** ~20 min · **Branch:** `session/2026-06-22-0310-issue-71`

- Found during Phase A code-reading: `parse_judge_output` clamped a too-high judge score (`SCORE: 1.05` → `1.0`) but the too-low side was unreachable — the SCORE regex had no optional sign, so `SCORE: -0.2` failed the SCORE-line match and raised a misleading `missing SCORE: line` error. The `max(0.0, ...)` half of the clamp was dead code for anything the regex could match.
- Fix: allow an optional leading sign in `_SCORE_RE` so a negative numeric score matches the SCORE line and reaches the existing `max(0.0, min(1.0, score))` clamp. Both ends now clamp symmetrically. A non-numeric SCORE line (`SCORE: high`) still raises `JudgeParseError` — the sign allowance doesn't loosen the match to non-numeric values.
- 4 new tests: clamp-below-zero, `-0.0` in-range, explicit `+` sign, and non-numeric-still-raises. Full suite 393 → 397, ruff clean. PR #72 open and ready.

**Why this work, this session:** the portfolio is saturated (almost every repo at zero open issues, no priority:high anywhere, only demo-capture tasks left). This was a real behavioral asymmetry plus dead code in the production judge path — strictly higher value than a synthetic API-completeness fill, found by reading `judge.py` directly during Phase A.

**Open questions / blockers:** none.

**Next session:** `AnthropicBackend.complete` makes a single API call with no retry/backoff — a transient rate-limit or 529 overloaded aborts a whole multi-row run. Worth filing as a meatier resilience issue if a future session needs substantive work here.

## 2026-06-22 — Issue #73: judge backend — retry transient API failures with capped backoff
**Duration:** ~35 min · **Branch:** `session/2026-06-22-1055-issue-73`

- Acted on the #71/#72 session's parked lead: `AnthropicBackend.complete` made a single `messages.create` call with no retry. Since `run_suite` calls the judge once per dataset row in a serial loop, a single transient `429`/`529`/connection blip aborted the entire multi-row run and discarded every row scored so far — a real, recurring failure mode that gets worse the longer the suite.
- Fix: added an import-free transient-error classifier (`is_transient_error`, keyed on duck-typed `status_code` and connection-error class names so it runs without the `anthropic` extra), a generic capped-exponential-backoff retry loop (`retry_call`, with an injectable sleep clock), and wired both into `complete`. Permanent 4xx errors re-raise immediately; only transient failures retry. Added validated retry knobs following the repo's existing positive-int / finite-number contract.
- 33 new hermetic tests (no `anthropic` install): classification, backoff sequence + capping, knob validation, and `complete()` end-to-end via a fake client built through `__new__`. Full suite 397 → 430, ruff clean. PR #74 ready.

**Why this work, this session:** the portfolio is still saturated (only 3 open issues, all binary demo-capture tasks not doable headless). This was a concrete, high-value resilience bug already documented as the next lead in the prior session's memory — strictly better than a synthetic fill.

**Open questions / blockers:** none.

**Next session:** the judge backend is now resilient, but the *answer source* model in the runner (`AnswerSource`/`run_suite`) has no equivalent retry seam — a real Anthropic-backed answer source would have the same single-call fragility. Worth filing as a sibling resilience issue if a future session needs substantive work here.

## 2026-06-22 — Issue #75: calibration/pytest-plugin — reject an empty rubric
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1549-issue-rubric-collapse`

- Found via a Phase A Explore sweep over calibration/drift/comment/dataset/runs/pytest_plugin (two `x or DEFAULT` falsy-collapses, same class as the cost-optimizer #73 `or 0.0` bug). `rubric` is a **required** calibration field, but `_validate` only checked `isinstance(str)` — it accepted `""`, and `calibrate()` then ran `row.rubric or FAITHFULNESS_RUBRIC`, silently judging the row against the *default* rubric and corrupting the κ/r calibration (the trust anchor) with no diagnostic. The pytest marker had the same `or`-collapse, where rubric is documented-optional (None → default is fine) but an explicit `rubric=""` also collapsed.
- Fix (principle: an empty rubric is malformed → fail loud; only an *absent* rubric defaults): `_validate` now rejects empty/whitespace rubric (same standard as `id`); `calibrate()` passes `row.rubric` verbatim (the `or` default is dead, removed with the now-unused import); `_read_marker` keeps None → default but raises on an explicit empty/whitespace rubric.
- 5 new tests (3 parametrized empty/whitespace load-rejects, a recording-judge test that calibrate passes each row's rubric verbatim, and a marker-explicit-empty-rubric collection error). Verified they fail pre-fix. Suite 430 → 435, ruff clean. PR ready.

**Why this work, this session:** the portfolio is saturated (only `priority:low` demo-capture issues open). This was a real silent-corruption bug in the calibration trust anchor, found by dogfooding — higher value than a synthetic fill.

**Open questions / blockers:** none for this issue. Separately filed mcp-server-cookbook#54 (postgres-readonly `sqlGuard.stripComments` ignores string-literal boundaries) for JT to assess — not auto-fixed because the Explore agent couldn't demonstrate a working exploit and a security-guard change on an unverified exploit needs a human call.

**Next session:** calibration/plugin are now hardened on the rubric path. drift/comment/dataset/runs scanned clean this session.

## 2026-06-22 — Issue #77: binarize — validate score, not just threshold
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1950-issue-77`

- Found via a Phase A Explore-subagent sweep over the eval-harness core (calibration/drift/judge/runner/comment/runs/dataset); llm-eval-harness picked as a priority-tier repo (build-seq pos 1) under the D-009 loop bias — the fifth dogfood fix this run. `binarize` thoroughly validates `threshold` (the #45 bounded-float guard) but left `score` unguarded, despite both sharing `JudgeScore.score`'s `[0, 1]` domain and the docstring documenting the exact NaN failure. So `binarize(NaN) → 0`, `binarize(inf) → 1`, `binarize(2.0) → 1` silently, which collapses a rater to a constant and corrupts Cohen's κ to a silent `0.0` — the same failure mode #45 closed for `threshold`.
- Fix: apply the identical bounded-float validator to `score`. Added parametrized score-rejection + in-range-acceptance tests next to the existing threshold ones; the rejection tests fail pre-fix. Suite 435 → 458, ruff clean. PR #78 ready.

**Why this work, this session:** the repo had zero open issues; a dogfood sweep of the foundational priority-tier repo surfaced a real silent-κ-corruption gap on a public, documented-contract function — completing the #40/#45 finiteness-guard arc.

**Open questions / blockers:** none.

**Next session:** `binarize` is now guarded on both arguments. A possible follow-on (deferred, not filed): pushing finiteness validation up into dataset `human_score` loading, so a malformed golden row is rejected at load rather than relying on `binarize`'s guard downstream.

## 2026-06-22 — Issue #79: runner — load_run_result_from_json silently dropped duplicate example_ids
**Duration:** ~15 min · **Branch:** `session/2026-06-22-2351-issue-79`

- Found via a Phase A dogfood Explore agent over the eval-harness core, then verified by reading + reproducing. `load_run_result_from_json` built `rows` as a dict keyed by `example_id` and read `n_rows` straight from the payload, so a duplicate `example_id` silently overwrote the earlier row, leaving `n_rows` disagreeing with `len(rows)`. `diff_runs` consumes `rows` as its source of truth, so a deduped run produced a wrong per-example delta and a wrong reported row count in the CI comment.
- This was inconsistent with the repo's own convention: `dataset.load_jsonl` already rejects duplicate ids loudly. Fix: the run-load path now raises on a duplicate `example_id` instead of silently overwriting. 2 tests (duplicate raises — fails pre-fix; clean payload round-trips with `n_rows == len(rows)`). Suite 458 → 460, ruff clean. PR #80 ready.

**Why this work, this session:** llm-eval-harness is the foundational priority-tier repo with no open issues; a dogfood sweep surfaced a silent-data-loss + state-inconsistency gap on the run-load path (which feeds the regression diff), and the fix aligns it with an explicit existing convention. Low reachability (needs an externally-produced/corrupted run JSON), filed priority:low.

**Open questions / blockers:** none.

**Next session:** the run-load path is now as strict as the dataset-load path on id uniqueness. The earlier deferred lead (pushing finiteness validation up into dataset `human_score` loading) remains open.

## 2026-06-23 — Issue #81: comment render crashed on null mean_delta
**Duration:** ~15 min · **Branch:** `session/2026-06-23-0351-issue-81`

- Fixed a crash in `render_delta_markdown`. It read `mean_delta = summary.get("mean_delta", 0.0)`, whose default only applies on a missing key. A present-but-null `mean_delta` (an undefined mean Δ serialized as JSON null, which `from_json` passes through verbatim) reached the `:+.3f` format and raised `TypeError`, aborting the entire comment render in CI.
- Coerced explicitly with `float(raw) if raw is not None else 0.0` (preserving a legitimate `0.0`). Added a null-mean_delta render test. Red pre-fix, green post-fix. Suite 460 → 461, ruff clean.

**Why this work, this session:** found by a second-pass deep read in the night session's Phase A dogfood wave (first pass on this repo was clean). Same reachability tier as the merged #79 fix — a hand-edited / externally-produced delta JSON crashes the GitHub-Action comment step.

**Open questions / blockers:** none.

**Next session:** the `int(summary.get("n_*", 0))` count fields would also raise on present-null, but counts are never null in a real summary; left out of scope.

## 2026-06-23 — Issue #83: load_run_result_from_json silently defaulted a missing mean_score to 0.0
**Duration:** ~25 min · **Branch:** `session/2026-06-23-1900-issue-83`

- A Phase A dogfood second-pass sweep of the loader path found that `load_run_result_from_json` read `mean_score` with a silent `float(payload.get("mean_score", 0.0))` default. Since `0.0` is a valid score, a payload missing the field (corrupt/truncated/incompatible) loaded indistinguishably from a genuine zero run.
- `diff_runs` computes `mean_delta = current.mean_score - baseline.mean_score`, so the corruption flowed straight into the headline regression metric — a +0.2 improvement reported as a −0.6 regression, gating CI (`--threshold-drop`) and rendering in the PR comment. Made `mean_score` required (descriptive `ValueError`), matching the #79 duplicate-id guard and the loader's other bracket-accessed required fields. Suite 461 → 462, ruff clean.

**Why this work, this session:** the only `priority:high` open issues elsewhere were operator-blocked (portfolio-ops #17) or deliberate `decision-revisit` security-guard work (mcp-server-cookbook #54/#55, skipped per D-007); a fresh dogfood find on a priority-tier repo was the highest-value autonomous work available.

**Open questions / blockers:** none.

**Next session:** the loader's remaining `.get(..., default)` reads are genuinely-optional metadata or sensibly derived (`n_rows` → `len(rows)`); not corruption-masking, left out of scope.

## 2026-06-23 — Issue #85: load_run_result_from_json accepted non-finite scores, silently disabling the regression gate
**Duration:** ~25 min · **Branch:** `session/2026-06-23-2311-issue-85`

- A Phase A dogfood code-read of the loader/diff path (immediately after the #83 required-`mean_score` fix merged) found that `load_run_result_from_json` checked presence (#83) and uniqueness (#79) of run-JSON fields but never that the numbers are *finite*. Python's `json.loads` parses the bare `NaN`/`Infinity` tokens by default, so an externally-produced or hand-edited run artifact can carry a non-finite `score`.
- Reproduced: a current run whose `q1` score is `NaN` loaded clean, then `diff_runs` classified the NaN delta as `unchanged`/not-flagged (the sign-only `_status_for` returns False for every comparison against NaN), so `n_flagged == 0` and `cli._run_diff_json` exits 0 — the CI regression gate silently passed a garbage run. Same failure mode as the #42 `threshold_drop` finiteness guard, on the data side.
- Added two fail-loud finiteness guards in the loader (per-row `score` naming the `example_id`, and top-level `mean_score`), matching the in-function duplicate-id and missing-mean_score guards. 5 new tests (NaN/+Inf/-Inf row score, NaN mean_score, end-to-end), red pre-fix / green post-fix. Suite 462 → 467, ruff clean.

**Why this work, this session:** priority-tier repo, earliest in build sequence; the only `priority:high` issues elsewhere were operator-blocked (portfolio-ops #17) or `decision-revisit` security work already deferred to JT (mcp-server-cookbook #54/#55). A fresh dogfood find continuing this repo's fail-loud loader-hardening arc (#42/#75/#77/#79/#83) was the highest-value autonomous work available.

**Open questions / blockers:** none.

**Next session:** the loader is the right choke point — `threshold_drop` finiteness is already guarded at the diff layer (#42), so no defensive NaN-delta guard was added in `diff_runs`. No reachable gap left on this path.

---
## 2026-06-24 — Issue #87: drift._clamp01 didn't reject non-finite judge scores
**Duration:** ~28 min · **Branch:** `session/2026-06-24-0320-issue-87`

- `_clamp01` (the choke point every operator-supplied `judge_score_fn` result passes through) did sign-only clamping with no finiteness check. A NaN judge score crashed `_judge_histogram` cryptically at `int(s*10)` ("cannot convert float NaN to integer"), and +Inf/-Inf silently clamped to 1.0/0.0, poisoning `mean_score` and the JSD histogram while the report rendered as if clean.
- Added a `math.isfinite` guard raising a descriptive ValueError, matching the runner #86 and calibration #45 finiteness guards. Finite out-of-range scores still clamp to [0,1].
- 6 new tests (parametrized NaN/±Inf on `_clamp01`, finite-clamp regression, NaN and +Inf end-to-end through `compute_drift`). Red via `git stash`, green after. Suite 467 → 473, ruff clean.

**Why this work, this session:** llm-eval-harness was the next priority-tier repo by the build-sequence tie-break; the loader/calibration paths were already saturated, so a parallel dogfood sweep of the less-hardened modules (drift/dataset/io_utils) surfaced this as the highest-confidence reachable bug.

**Open questions / blockers:** none.

**Next session:** with `_clamp01` guarding judge scores there's no reachable non-finite path into `jensen_shannon`; the dataset.py / io_utils.py / pytest_plugin.py modules are the next dogfood frontier if this repo is picked again.

---
## 2026-06-24 — Issue #89: non-finite values leaked into the posted PR comment
**Duration:** ~25 min · **Branch:** `session/2026-06-24-1513-issue-89`

- The `comment` command's JSON load path (`DeltaReport.from_json` / `RowDelta.from_json`) didn't validate finiteness, so a NaN/±Infinity in a delta artifact (parseable from a bare JSON token) rendered as `+nan`/`inf`/`nan` in the sticky PR comment the bot posts. The sibling run-data loader `load_run_result_from_json` was hardened against exactly this in #42; this session extended the same contract to the comment path.
- Added a `_finite_or_none` helper for the row score fields (None passes through) and non-finite rejection of `threshold_drop` + `summary["mean_delta"]` in `DeltaReport.from_json`; explicit `null` and absent mean_delta stay legal. 17 new tests, red-without-guard / green-with, full suite + ruff clean.

**Why this work, this session:** found via a Phase A dogfood sweep and reproduced end-to-end; mcp-server-cookbook was the stalest repo but its only priority:high issues are human-blocked `decision-revisit` security-guard items (D-007 fall-through), so selection landed on llm-eval-harness (priority tier, build-seq #1).

**Open questions / blockers:** none.

**Next session:** belt-and-suspenders renderer-side `:.3f` guards in `comment.py` are a low-priority follow-up (loader-side rejection already makes the renderer path unreachable from corrupt input).

---
## 2026-06-24 — Issue #91: jensen_shannon reported "no drift" (0.0) when one distribution was empty
**Duration:** ~30 min · **Branch:** `session/2026-06-24-2315-issue-91` · **PR:** #92 (ready)

- `drift.py`'s `jensen_shannon` is the exported primitive that scores every drift axis (length / embedding / judge) and gates the regression report. Its `if sp <= 0.0 or sq <= 0.0: return 0.0` guard conflated two opposite cases: two empty distributions (identical "nothing" → correctly 0.0) and *exactly one* empty distribution (the maximally-disjoint case → should be 1.0, the JSD upper bound the docstring already promised). Because a score of 0.0 reads as "no drift", an axis whose histogram collapses to all-zero on one side silently reported maximal drift as none — a false-negative bypassing the gate. Reproduced: `jensen_shannon([0,0,0],[1,2,3])` → 0.0, while the genuinely-disjoint `[1,0]`/`[0,1]` correctly returns 1.0.
- Split the guard (both empty → 0.0, exactly one empty → 1.0) and tightened the docstring. The existing `test_jsd_handles_zero_mass` had **locked in the buggy 0.0**, so I replaced it with three tests covering empty-vectors, both-sides-zero, and one-side-zero in each direction. Full suite green (492), ruff clean. Consistent with D-014 (JSD base-2 bounded [0,1]).

**Why this work, this session:** found via a Phase A dogfood Explore sweep of the numeric chokepoints and reproduced. mcp-server-cookbook was the stalest repo (~56h) but its only `priority:high` issues (#54/#55) are human-blocked `decision-revisit` security-guard items already skip-commented on 06-22/06-23 (D-007 fall-through), so selection landed on llm-eval-harness (priority tier, build-seq #1). Same dogfood→issue→PR shape as the recent finiteness sweep.

**Open questions / blockers:** none.

**Next session:** #93 — `_length_histogram` silently drops inputs ≥ 1M chars (the reachability mechanism for this bug), filed `priority:low`; make the top bucket open-ended or add an overflow bucket.

## 2026-06-24 — Issue #93: _length_histogram silently dropped inputs ≥ 1M chars
**Duration:** ~20 min · **Branch:** `session/2026-06-24-2318-issue-93` · **PR:** #94 (ready)

- `_length_histogram` bucketed by `(0, 32, …, 4096, 1_000_000)` with a strict `lower <= n < upper` check on every bucket, so an input of length ≥ 1,000,000 chars matched no bucket and was silently dropped. An all-huge candidate set then collapsed the histogram to all-zero, and the length drift axis reported "no drift" — the reachability mechanism for the `jensen_shannon` one-empty false-negative I fixed in #91 earlier this run. The `1_000_000` entry was already an ∞ sentinel (`render_html` labels the last bucket `4096-∞`); the histogram just wasn't honoring it.
- Made the final bucket open-ended (`n >= lower`, no upper bound), so every input at or above 4096 is counted there and nothing is dropped. 4 tests including an end-to-end `compute_drift` that an all-huge candidate set now registers as length-`drifted`. Red→green verified, full suite green, ruff clean.

**Why this work, this session:** second Phase B iteration of the same DAY run; #93 is the follow-up I filed during the #91 fix, completing the silent-drop story while context on `drift.py` was warm. Note this branch is based on `main` (which doesn't yet include #91's unmerged PR #92); the histogram fix is independent — once inputs are counted, neither histogram is all-zero, so the normal JSD path applies regardless of #91. #92 and #94 touch different functions and don't conflict.

**Open questions / blockers:** none.

**Next session:** the embedding/judge axes can't collapse to all-zero (every input is assigned to a cluster / scored into a bucket), so length was the only silently-droppable axis; no further histogram follow-up needed.

## 2026-06-25 — Issue #91 (landing): rebased and merged the jensen_shannon fix
**Duration:** ~20 min · **Branch:** `session/2026-06-24-2315-issue-91` (rebased) · **PR:** #92 (merged)

- NIGHT-session Phase A surfaced two ready PRs here: #94 (issue #93, the open-ended length histogram) was clean with green CI, so I merged it first; that made #92 (issue #91, the `jensen_shannon` one-empty-side fix) conflict, since both PRs had appended test blocks to the same region of `tests/test_drift.py` and both had appended MEMORY session entries.
- Picked #91 up as the Phase B work item (priority:med, in priority-tier llm-eval-harness, after D-007 fall-through skipped mcp-server-cookbook's human-blocked #54/#55 and portfolio-ops' operator-blocked #17). Rebased the branch onto current `main`: the `drift.py` fix applied cleanly (different function from #94), and the only conflicts were the two appended MEMORY entries — resolved by keeping both in chronological order (#91 @23:15 before #93 @23:18). Verified the merged tree (both fixes, both test sets, buggy test gone), full suite **496 passed**, ruff clean. Force-pushed, CI re-ran fully green, merged squash.

**Why this work, this session:** completing already-reviewed in-flight work beats inventing new work in a saturated portfolio; #92 was a real drift-gate false-negative fix blocked only by a mechanical rebase conflict its sibling merge created.

**Open questions / blockers:** none.

**Next session:** when two sibling PRs branch from the same `main` and both append to a shared test file + the MEMORY logs, merging one will create append-conflicts (not code conflicts) in the other — resolve by keeping both, chronologically.

---
## 2026-06-25 — Issue #96: validate compute_drift's cluster_k / n_representative_examples
**Duration:** ~25 min · **Branch:** `session/2026-06-25-1910-issue-96`

- Third instance of the documented drift false-negative class (after #91 jensen_shannon one-empty and #93 length-histogram open bucket). `compute_drift` validated its three thresholds at the boundary but not two other numeric params. `cluster_k <= 0` made `_kmeans` return empty centroids, so the embedding axis took the no-centroids branch and reported drift `0.0`/`ok` regardless of actual drift — a silent regression-gate bypass reachable from the CLI (`drift --cluster-k 0`). `n_representative_examples < 0` turned `examples[:n]` into a negative slice that silently returned a wrong-sized set (38 of 40 instead of the default 5).
- Added two guards in the same validation block as the existing threshold checks: `cluster_k >= 1` and `n_representative_examples >= 0`, failing loud at the choke point (matching `_clamp01`'s philosophy). 8 red-green tests; 6 fail without the fix, the two inclusive-boundary "accepts" tests pass in both versions. 496 → 504 suite green, ruff clean.

**Why this work, this session:** llm-eval-harness was the top priority-tier pick (earliest in build sequence, 6 days stale) with zero open issues; dogfooding the drift core surfaced a real, reachable instance of the exact false-negative class the module's own docstrings call out.

**Open questions / blockers:** none.

**Next session:** the CLI `--cluster-k` could grow an argparse range guard for an earlier, friendlier error, but the library-level `ValueError` already surfaces cleanly — low priority.

---
## 2026-06-25 — Issue #98: reject a present n_rows that disagrees with the row count
**Duration:** ~20 min · **Branch:** `session/2026-06-25-2316-issue-98`

- `load_run_result_from_json` already failed loud on duplicate ids, non-finite scores, and a missing/non-finite `mean_score`, but trusted the payload's `n_rows` field without checking it against the rows actually loaded. The duplicate-id guard's own comment names the hazard (`n_rows` disagreeing with `len(rows)` corrupts the per-example deltas `diff_runs` computes) yet only closed the dict-overwrite path to it — a plain payload with `n_rows: 3` and two non-duplicate rows still loaded silently inconsistent. Since `n_rows` is rendered as the run table's `n=` column and persisted to SQLite, the mismatch surfaces a count disagreeing with the `rows` dict downstream consumers iterate.
- Added a guard that rejects a *present* mismatched `n_rows`, preserving the `len(rows)` default for payloads that omit the field. Two tests (mismatch rejected, absent-field default path). 504 → 506 suite green, ruff clean.

**Why this work, this session:** mcp-server-cookbook (the only 36h-stale repo) had two `decision-revisit` security-guard issues blocked on JT, and portfolio-ops #17 is operator-blocked on a secret, so selection fell through to the priority-tier tie-break — llm-eval-harness, earliest in build sequence. Dogfooding the JSON loader surfaced the last unguarded integrity field in a function whose every other field is already validated.

**Open questions / blockers:** none.

**Next session:** the loader's integrity guards now cover every load-bearing field; future work here is more likely on the `diff_runs`/CLI side than the loader.

## 2026-06-26 — Issue #102: pearson_r now guards non-finite input
**Duration:** ~20 min · **Branch:** `session/2026-06-26-1525-issue-102`

- `binarize` guards finiteness on both arguments (#45) and `render_report` guards `threshold_kappa`, but the other public metric, `pearson_r`, had only empty/length/zero-variance guards. A non-finite element silently propagated to a `NaN` result (`den == 0` is False for NaN, so the zero-variance guard misses it), and `_interpret_pearson(NaN)` then rendered it as a confidently-wrong **"very strong"** correlation in the calibration report. Reproduced on main: `pearson_r([0.1, nan, 0.3], …) -> nan`, `_interpret_pearson(nan) -> "very strong"`.
- Added a `_require_finite_numbers` guard to `pearson_r` (both lists), mirroring `binarize`'s contract — reject non-number, `bool`, `NaN`, `±inf`; no range check, since Pearson is scale-invariant. The `calibrate()` path only shielded this incidentally (`binarize` runs first), but a public metric must hold its own contract. 8 new tests; full suite 508 → 516, ruff clean.

**Why this work, this session:** fourth issue of a multi-issue DAY run; llm-eval-harness is priority-tier with no open backlog, so per Phase A step 6 I filed a substantive issue from a code read. This is the same finiteness-guard pattern the module already applies elsewhere (#42, #45) — closing the one public metric that didn't hold it.

**Open questions / blockers:** none.

**Next session:** calibration metrics now all fail loud on degenerate/non-finite input; `_interpret_*` NaN-hardening is deliberately out of scope (no reachable NaN source remains from the metric path).

## 2026-06-26 — Issue #104: CLI read-side subcommands fail clean (::error:: + exit 2)
**Duration:** ~35 min · **Branch:** `session/2026-06-26-1925-issue-104`

- `run` and `validate` already translate their domain errors into a clean `::error::` stderr line plus a documented exit code, but the four read-side subcommands didn't: `diff` on an unknown run id leaked a `KeyError`, `diff-json`/`comment` on a missing or corrupt file leaked a `FileNotFoundError`/`ValueError`, and `list --limit 0` (or negative) leaked a `ValueError` — each as a raw traceback. That broke the CLI's `0 = clean / 1 = findings|regression / 2 = I/O or usage error` exit contract.
- Added a small `_fail(msg)` helper (prints `::error::{msg}`, returns 2) and routed `_run_list`, `_run_diff`, `_run_diff_json`, and `_run_comment` through it. `json.JSONDecodeError` is caught before `ValueError` (it's a subclass). Two success-path guards pin the unchanged exit-0 (identical runs) and exit-1 (real regression past the 0.1 threshold) behavior so the translation can't swallow a legitimate diff. Suite 516 → 525, ruff clean.

**Why this work, this session:** first issue of a DAY run after the Phase A merge pass (3 PRs merged). All 13 repos were touched in the overnight session, so no staleness floor tripped; mcp-server-cookbook's two `priority:high` issues are both `decision-revisit` security-guard items already skipped under D-007, so the rule-3 tie-break (priority-tier, earliest build sequence) landed on llm-eval-harness, which had no open backlog — I filed #104 from a code read. The prior session (#102) explicitly predicted the next gap was "more likely on the diff_runs/CLI side"; this closes it.

**Open questions / blockers:** none.

**Next session:** CLI error handling is now uniform across all subcommands; #105 (vestigial `judge`/`judge_command` dead branch in `main()`) is a low-priority cleanup left open.

## 2026-06-26 — Issue #105: Remove vestigial judge/judge_command dead branch in cli.main()
**Duration:** ~20 min · **Branch:** `session/2026-06-26-2310-issue-105`

- `cli.main()`'s dispatch began with `if args.command == "judge" and args.judge_command == "calibrate": return _run_calibrate(args)`. That branch was unreachable: no `judge` subparser is registered (`dest="command"`), so `args.command` is never `"judge"`, and the legacy `judge calibrate` form is already normalized to `calibrate` by the argv-rewrite at the top of `main()`. The branch survived only by short-circuit evaluation (`args.judge_command` is not a real namespace attribute). Removed it; dispatch now falls through to the canonical `calibrate` branch, with an explanatory comment.
- Added two dispatch-lock tests to `test_cli_judge_alias.py`: the `judge calibrate` alias actually reaches `_run_calibrate` via a monkeypatched sentinel (asserting `args.command == "calibrate"` and that no `judge_command` attribute exists), and the plain `calibrate` form shares the same branch. The existing alias tests already locked the `--help` surface and the argv-rewrite; these add the dispatch-layer proof so the dead-code removal can't silently break the alias. Suite 525 → 527, ruff clean.

**Why this work, this session:** second issue of a multi-issue DAY run (after the Phase A merge of 4 clean PRs). All repos were fresh and only `mcp-server-cookbook` had `priority:high` issues — both `decision-revisit` security-guard items already deferred under D-007, so I respected that skip and the tie-break landed on llm-eval-harness, whose sole open issue (#105) is this cleanup, filed as a followup by the prior session.

**Open questions / blockers:** none.

**Next session:** the dispatch is now a flat list of one-branch-per-command; the only remaining vestige is the harmless `return 2  # unreachable` after `parser.error(...)`, deliberately left out of scope.

## 2026-06-27 — Issue #108: Unicode-aware drift hash tokenizer
**Duration:** ~25 min · **Branch:** `session/2026-06-27-0318-issue-108`

- `_HASH_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")` (`drift.py`) matched only ASCII alphanumerics. On a module whose job is detecting drift on *production traffic samples* — inherently multilingual — any non-Latin input (CJK, Cyrillic, …) produced **zero tokens**, so `hash_embed` returned the all-zero vector, the exact sentinel reserved for *empty* input. Every semantically-distinct non-ASCII input therefore collapsed to identical "empty" content, and accented Latin text was mangled (`café` → `caf`). Reproduced on main: `hash_embed('天気は良い') == hash_embed('株価が下落')` returned `True`.
- Fixed with `re.compile(r"[^\W_]+")` — Unicode alphanumerics excluding underscore. This keeps ASCII tokenization **byte-identical** to the old regex (underscore stays a separator, so no existing ASCII test can break) and only changes non-ASCII behavior. Added 4 regression tests (accents preserved, CJK/Cyrillic non-empty, ASCII-unchanged incl. underscore-split, two distinct non-ASCII strings → distinct embeddings neither equal to the empty zero vector). Suite 527 → 531, ruff clean.

**Why this work, this session:** first issue of a multi-issue NIGHT run after merging 10 clean PRs in Phase A. All repos were fresh and the only `priority:high`/decision-revisit issues (mcp #54/#55, cost-optimizer #97) are JT-decision blockers (D-007), so I dogfooded the priority tier in build order; this was the one solid, reproducible bug surfaced (4 parallel hunters; the other 3 repos were honest declines).

**Open questions / blockers:** none.

**Next session:** drift embedding axis is now multilingual-safe; the dep-free hash embedder remains intentionally simple (no locale-aware tokenization).

## 2026-06-27 — Issue #110: `run` crashed on an invalid --threshold-drop
**Duration:** ~20 min · **Branch:** `session/2026-06-27-0428-issue-110`

- `diff_runs` validates `threshold_drop` and raises `ValueError` for negative/NaN/Inf (the #42 guard). `_run_diff` and `_run_diff_json` both catch it → `_fail` → exit 2, but `_run_run`'s `diff_runs` call was outside any try/except, so a bad `--threshold-drop` passed to `run` leaked a raw traceback (non-2 exit), breaking the CLI's documented "0 clean / 1 findings / 2 usage error" contract. The NaN case is the worst — the guard exists to stop NaN silently disabling the regression gate, but in `run` it crashed instead of erroring cleanly.
- Wrapped `_run_run`'s baseline-diff block in `except ValueError: return _fail(str(e))`, mirroring the sibling subcommands (single-source validation stays in `diff_runs`). Added 4 parametrized tests (nan/inf/-inf/-0.5) asserting exit 2 + the `::error::threshold_drop must be a finite number` line; the negative values are passed via the `=` form to dodge an argparse tokenization quirk. Suite 527 → 531, ruff clean.

**Why this work, this session:** thirteenth issue of a multi-issue NIGHT run; a high-confidence, clean CLI exit-code-contract fix surfaced by a second-pass dogfood of priority-tier llm-eval-harness.

**Open questions / blockers:** none.

**Next session:** all three diff-bearing subcommands now honor the exit-2 usage contract uniformly; validating `--threshold-drop` before the (expensive) eval runs/persists remains a possible follow-up.

## 2026-06-27 — Issue #112: `run --baseline <unknown-id>` leaked a KeyError traceback
**Duration:** ~15 min · **Branch:** `session/2026-06-27-1927-issue-112`

- `_run_run` caught only `ValueError` on the baseline-diff path, but an explicit unknown `--baseline` routes through `load_baseline` → `read_run`, which raises `KeyError("no run with id 'x'")`. The run JSON printed, then the uncaught traceback escaped — instead of the clean exit-2 usage error the sibling `diff` command honors. This is the `KeyError` half of #110 (which fixed the `ValueError` half on the same path).
- Fixed with an `except KeyError` clause mirroring `_run_diff`, translating the message via `_fail`. Added a lock test (reproduced firsthand via the fake-backend seam) that fails on the pre-fix code.

**Why this work, this session:** third issue of a multi-issue DAY run; this was the error-handling gap the Phase A dogfood flagged for priority-tier llm-eval-harness — a real exit-code-contract violation even though it wasn't a wrong-output bug.

**Open questions / blockers:** none.

**Next session:** continue the loop if time remains.

## 2026-06-28 — Issue #114: `validate_dataset` let a version-drifted row reserve its id
**Duration:** ~25 min · **Branch:** `session/2026-06-28-1533-issue-114`

- `validate_dataset` recorded each id in `seen_ids` *before* the version-drift check, so a version-drifted row — which is explicitly dropped from the valid set — still claimed its id. A later, fully-valid, correct-version row reusing that id was then reported as a spurious `duplicate_id` finding (its "first seen at line N" pointing at a discarded row) and wrongly excluded from `n_valid`, which can fail a `validate` gate on a clean dataset.
- The tell was an internal inconsistency: the schema-rejection path already `continue`s *before* the id is recorded (so it doesn't reserve an id), while the version-drift path did. Fixed by moving the `seen_ids` assignment to run only once a row becomes valid (just before `valid_examples.append`), making both rejection paths consistent. `load_jsonl` is intentionally untouched — it fails fast on the first drift and never continues, so the ordering never manifests there. Added a regression test for the id-reuse-after-drift repro; suite 536 → 537, ruff clean.

**Why this work, this session:** second substantive issue of a multi-issue DAY run (after landing the three mcp-server-cookbook rebase PRs in Phase A/B). Priority-tier llm-eval-harness had zero open issues, so this was filed from a Phase A dogfood sweep and fixed the same session — the saturated-portfolio dogfood→issue→PR pattern.

**Open questions / blockers:** none.

**Next session:** continue the loop if time remains.

## 2026-06-28 — Issue #116: null `run_id` / null summary count crashed the delta renderers with a raw TypeError
**Duration:** ~35 min · **Branch:** `session/2026-06-28-1914-issue-116`

- A delta or run JSON artifact carrying a JSON `null` where a string/int is assumed crashed the `diff-json` / `comment` CLI paths with an uncaught `TypeError` and exit 1, violating the documented `2 = I/O or usage error` exit contract (those handlers catch `ValueError`/`KeyError`/`OSError`/`JSONDecodeError`, but not `TypeError`). Same defect class as the finiteness guards (#42/#86/#89) and the present-null `mean_delta` coercion (#81/#100).
- Three concrete paths, all reproduced firsthand: (1) null `run_id` in a RunResult JSON → `render_delta_ascii` `run_id[:8]`; (2) null `current_run_id`/`baseline_run_id` in a delta JSON → `render_delta_markdown` `run_id[:8]` (the `.get` default only fires on a *missing* key, not a present null); (3) null summary count → `render_delta_markdown` `int(None)`, while `render_delta_ascii` silently rendered the literal string `None`. The `mean_delta` field on the adjacent line was already null-guarded — the count siblings were left bare.
- Fixed loader-side for run ids (`load_run_result_from_json` + `DeltaReport.from_json` reject a present-null/non-string id → `ValueError` → exit 2) and renderer-side for counts (both renderers coerce a present-null count to `0`, matching the `mean_delta` handling and bringing the two renderers to parity). 11 lock tests added to the #104 exit-code-contract file; suite 537 → 548, ruff check + format clean.

**Why this work, this session:** first substantive issue of a multi-issue DAY run. Phase A found no mergeable PRs (only protected demo-capture drafts) and a clean audit; priority-tier llm-eval-harness (first in build sequence) had zero open issues, so a Phase A dogfood sweep surfaced this latent bug family — the saturated-portfolio dogfood→issue→PR pattern. Left llm-cost-optimizer #97 (batch-idempotency decision-revisit) untouched: it is explicitly filed for JT confirmation.

**Open questions / blockers:** none.

**Next session:** continue the loop — rotate to another repo to avoid same-repo append-only MEMORY conflicts.

## 2026-06-29 — Issue #118: README validate examples showed stale rows=8
**Duration:** ~9 min · **Branch:** `session/2026-06-29-0355-readme-validate-rowcounts`

- The README's two `validate` examples claimed `rows=8 valid=8`, but the shipped CLI prints `rows=10` for the factuality fixture (10 lines) and `rows=50` for calibration (50 lines). The calibration `8` was doubly wrong — the README says "50 rows" three other places. Real counts are test-locked.
- README-only fix aligning both example outputs to the verified CLI output.

**Why this work, this session:** eighth issue of the night run, from the parallel doc-contract subagent sweep.

**Open questions / blockers:** none.

**Next session:** README validate examples match the shipped CLI output and the test-locked fixture sizes.

## 2026-06-29 — Issue #120: null/non-string `example_id` escaped the exit-2 contract on `diff-json` and `comment`
**Duration:** ~28 min · **Branch:** `session/2026-06-29-1912-issue-120`

- `example_id` is the load-bearing per-row join key, but the two JSON loaders read it by bare bracket access with no type check — the one remaining gap in a field family where `run_id`, `mean_score`, `n_rows`, and per-row `score` are all already guarded against present-but-invalid values. A `null` (or non-string) `example_id` in a corrupt/hand-edited artifact broke the CLI exit contract two ways, both reproduced firsthand.
- (1) `diff-json`: the `null` id became a `None` dict key, then `diff_runs`' `sorted(set(current.rows) | set(baseline.rows))` raised a raw `TypeError` (`'<' not supported between str and NoneType`), exit 1 — bypassing the documented exit-2 fail-clean contract (the catch blocks honor `ValueError`/`KeyError`/`FileNotFoundError`/`JSONDecodeError`, not `TypeError`). (2) `comment`: the `null` id flowed into `render_delta_markdown` and posted the literal string `None` as the row id into the PR comment, exit 0 — silently wrong. Same defect class as the #110/#116 null-`run_id` exit-2 fixes.
- Fixed loader-side in both `load_run_result_from_json` and `RowDelta.from_json`: reject a non-string/empty `example_id` with a `ValueError`, mirroring the existing `run_id` guard; `_run_diff_json` and `_run_comment` already translate it to a clean `::error::` line + exit 2. 4 lock tests added to the #104 exit-code-contract file (diff-json × ascii/markdown/json + comment dry-run), confirmed failing on pre-fix code via `git stash` before passing. Suite 548 → 552, ruff check + format clean.

**Why this work, this session:** first substantive issue of a multi-issue DAY run. Phase A found a clean merge queue (zero ready PRs across all 13 repos) and a clean audit (only the known operator-blocked `portfolio-ops` `trending-daily` stale-schedule finding). Priority-tier `llm-eval-harness` (first in build sequence) had zero open issues, so a dogfood hunter subagent surfaced this latent bug — the saturated-portfolio dogfood→issue→PR pattern. A parallel hunter on `rag-production-kit` found no genuine in-scope bug (that repo is unusually hardened), so the loop rotates elsewhere next.

**Open questions / blockers:** none.

**Next session:** continue the loop on another repo (avoid same-repo append-only MEMORY conflicts); the deferred `drift`-subcommand uncaught-traceback gap is filed separately as priority:med.

## 2026-06-29 — Issue #122: `drift` was the last subcommand outside the exit-2 fail-clean contract
**Duration:** ~30 min · **Branch:** `session/2026-06-29-2309-issue-122`

- `drift.cli` (`drift.py:715`) delegated straight to `_load_inputs_jsonl` / `compute_drift` with no exception translation — unlike `_run_diff_json` / `_run_comment` / `_run_validate`, which all catch their data-layer exceptions and fail clean. Reproduced all three paths firsthand on `main` first (acceptance criterion #1): a missing `--golden`/`--candidate` path leaked a raw `FileNotFoundError` (exit 1); an empty input / zero valid rows leaked a raw `ValueError: …no inputs loaded`; malformed JSON leaked a raw `ValueError` (already wrapped from `json.JSONDecodeError` by `_load_inputs_jsonl` — the issue had speculated a raw `JSONDecodeError`, corrected in the plan and test comments).
- Fixed by wrapping the input-loading block in `drift.cli` in a `try/except` translating `FileNotFoundError` / `OSError` / `ValueError` to a clean `::error::` line + exit 2, mirroring `_run_diff_json`'s catch shape. The guard lives in `drift.cli` (not `cli._run_drift`) so the contract holds on both the `eval-harness drift` path and the direct `python -m eval_harness.drift` entrypoint.
- **Scoping catch:** a first draft also wrapped `atomic_write_text(args.output, …)`, which broke the pre-existing `test_drift_output_routes_through_atomic_helper` — that test deliberately asserts an output-write `OSError` *propagates* (the atomic-write artifact guard: an aborted rename must leave no half-written report). The full suite caught it before push; `atomic_write_text` was moved outside the `try` so the artifact guard is preserved. 7 lock tests added (missing/empty/bad-JSON × golden+candidate + a valid-inputs exit-0 guard), all 6 error-path tests confirmed failing on pre-fix code. Suite 552 → 559, ruff clean.

**Why this work, this session:** first substantive issue of a multi-issue DAY run (Phase A merged 3 clean PRs across llm-eval-harness/llm-cost-optimizer/chunking, and the audit was clean bar the known operator-blocked portfolio-ops finding). #122 was the deferred follow-up filed during the earlier session that produced #120 — completing the exit-2 contract across every user-facing subcommand.

**Open questions / blockers:** none.

**Next session:** continue the loop on another repo to avoid same-repo append-only MEMORY conflicts; the portfolio is saturated (zero `priority:high` issues anywhere), so expect a dogfood→issue→PR pattern.

## 2026-06-30 — Issue #124: `comment` leaked a RuntimeError (exit 1) on missing GITHUB_TOKEN
**Duration:** ~20 min · **Branch:** `session/2026-06-30-0317-issue-124`

- `_run_comment` (`cli.py`) called `upsert_sticky_comment` **outside** its delta-load `try/except`. With no `GITHUB_TOKEN`/`GH_TOKEN`, `comment._resolve_token` raises `RuntimeError`, which escaped `main` as a raw exit-1 traceback — breaking the CLI's documented `0 = clean / 1 = findings / 2 = I/O or usage error` contract (the same one the read-side exit-2 sweeps #104/#110/#116/#122 uphold). A missing token is a pure usage/config error (forgetting `permissions: pull-requests: write` in Actions).
- Fixed by wrapping the `upsert` call in `try/except RuntimeError` → `_fail` (clean `::error::` line + exit 2). This also brings the GitHub-API HTTP-error `RuntimeError` from `_do_request` under the same contract. Scoped to `RuntimeError` only — the marker `ValueError` is always satisfied by `render_delta_markdown`, so a genuine internal bug there should still surface. The token path is network-free, so it's deterministically testable.
- Lock test: missing-token `comment` (non-dry-run) → exit 2 with `::error:: … token missing` and no traceback; companion asserts `--dry-run` still returns 0. Confirmed failing pre-fix via `git stash`. Suite 559 → 561, ruff clean.

**Why this work, this session:** second issue of a NIGHT multi-issue run; a dogfood hunter surfaced this exit-2-contract gap in priority-tier `llm-eval-harness`, reproduced firsthand before acting. Distinct from #123 (drift subcommand).

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop.

## 2026-06-30 — Issue #126: `calibrate` leaked a raw traceback (exit 1) on a missing/malformed calibration file
**Duration:** ~20 min · **Branch:** `session/2026-06-30-1511-issue-126`

- `_run_calibrate` (`cli.py:293`) called `load_calibration(args.calibration)` with no error translation — the one subcommand left out of the exit-code-contract sweep (#104 → #110/#116/#122/#124). A missing file (`FileNotFoundError`) or a malformed row (`CalibrationLoadError`, a `ValueError` subclass) escaped `cli.main` as a raw exit-1 traceback, breaking the documented `0 = clean / 1 = findings / 2 = I/O or usage error` contract that `validate` (missing-file → 2) and `run` already honor. Reproduced both firsthand before acting.
- Fixed by wrapping **only** the `load_calibration` call in `try/except` (mirroring how `_run_validate` wraps `validator(args.dataset)`): `FileNotFoundError`/`OSError` → `_fail("calibration not found: …")`, `ValueError` → `_fail(str(e))` — both exit 2. The load fires *before* the judge backend is constructed, so the fix is hermetic (no API key, no `judge` extra). calibrate's exit **1** stays reserved for the legitimate "Cohen's κ < threshold" findings outcome, so load/usage failures map to **2**.
- Three tests: missing-file → exit 2 and malformed-row → exit 2 (both confirmed failing pre-fix via `git stash`, inverse safety net), plus an over-rejection/scoping guard proving the load-only catch does not swallow a *downstream* `ValueError` (which would mask a real bug as a usage error). Suite 561 → 564, `ruff check` + `ruff format --check` clean.

**Why this work, this session:** first issue of a DAY multi-issue run. Portfolio is deeply saturated (zero `priority:high` issues; Phase A merged the four ready bug-fix PRs that closed the pre-filed backlog), so dogfood→issue→PR: read `cli.py` end-to-end and found `calibrate` was the last subcommand outside the exit-2 contract. Priority-tier `llm-eval-harness` chosen via D-009 tie-break (nextjs was the 18h-stale tier repo but its only issue #16 is operator-blocked binary-recording, so D-007 fall-through).

**Open questions / blockers:** none — ready for review. Filed #128 (low) for the adjacent empty-but-valid-file seam, deliberately out of this PR's scope.

**Next session:** continue the loop on another repo to avoid same-repo append-only MEMORY conflicts.

## 2026-06-30 — Issue #128: calibrate leaked a raw traceback on an empty-but-valid calibration file
**Duration:** ~15 min · **Branch:** `session/2026-06-30-1937-issue-128`

- Follow-up to #126 (landed via #127, merged in this run's Phase A). #126 brought the `calibrate` **load** seam into the exit-code contract (missing/malformed → 2). An empty-but-valid (0-row) file is downstream of that: `load_calibration` returns `[]` cleanly, so the catch doesn't fire. Then `calibrate(judge, [])` raised `ValueError` (exit 1 traceback), or in a minimal install `AnthropicBackend(...)` raised `ImportError` first — both broke the `2 = usage error` contract.
- Fixed with a zero-row check (`if not rows: return _fail(...)`) placed right after `load_calibration` returns and before the backend is constructed, so it reports exit 2 + a clean `::error::no rows to calibrate against in <path>` line, hermetically. Note: only a truly empty (0-byte) file reaches `[]` — `load_calibration` raises on blank/whitespace lines — so I dropped a blank-lines test whose message assertion would have been wrong. +2 hermetic tests (empty file → exit 2, `::error::` naming the path, no traceback; a guard that the backend is never constructed on the empty path), both failing pre-fix. Suite 564 → 566, ruff clean.

**Why this work, this session:** third issue of a DAY multi-issue run (after nextjs #70 and rag #108). Picked as the earliest priority-tier repo's lowest unblocked issue once its #126 upstream merged this run; `llm-cost-optimizer` #97 had fallen through earlier as a `decision-revisit` one-way blocker.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. The read-side `since()` swallow noted in rag #108 and chunking #93 (BOM/utf-8-sig) remain candidates.

## 2026-07-01 — Issue #130: a `|` in example_id broke the GFM sticky-comment table
**Duration:** ~25 min · **Branch:** `session/2026-07-01-0325-issue-130`

- `_row_to_md` wrapped `example_id` in backticks "so multi-word IDs don't break the column" — but backticks don't protect a literal `|`: GFM splits table cells on unescaped pipes *before* parsing inline code, so a piped id (`lang=py|framework=fastapi`) injected an extra column and corrupted the whole posted PR-comment table (confirmed: row had 8 unescaped pipes vs the header's 7). Fixed by escaping `|` → `\|`, which GitHub renders as a literal pipe inside a code span in a table. `render_delta_ascii` is unaffected (2-space separators) and must not escape — locked by a sibling test so a future `|`-delimited ascii refactor inherits the escaping need.
- +2 tests (`tests/test_comment.py`): markdown row keeps the header's unescaped-pipe count (fails pre-fix 8≠7); ascii renderer is pipe-free and renders a piped id verbatim. Suite 502 → 504, ruff + format clean.

**Why this work, this session:** portfolio is saturated — all remaining open issues are one-way `decision-revisit`s or non-headless `[demo]` captures. Ran a parallel dogfood bug-hunt across priority-tier repos (3 agents + 2 self-hunts); all came back NO_BUG_FOUND except this borderline finding, which empirical repro confirmed as a real output-corruption defect worth shipping (llm-eval-harness is priority-tier).

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. The deferred backtick-in-id case remains a low-severity follow-up if it proves reachable.

## 2026-07-01 — Issue #132: trailing-dot judge scores (`SCORE: 1.`) raised a misleading "missing SCORE:" error
**Duration:** ~25 min · **Branch:** `session/2026-07-01-2310-issue-132`

- `parse_judge_output`'s `_SCORE_RE` numeric group (`[+-]?[0-9]*\.?[0-9]+`) required a digit *after* the optional decimal point, so a trailing-dot integer like `SCORE: 1.` or `SCORE: 0.` failed the SCORE-line match entirely and surfaced as `JudgeParseError: missing SCORE: line` — the exact misleading class #71 fixed for out-of-range negatives. Since `float("1.") == 1.0` this is a plausible judge output, and the error aborts a whole multi-row `run_suite`/`calibrate`. Reproduced firsthand: `1.` failed while `1`, `.5`, `1.5`, `-0.2`, `+0.4` all parsed — a leading-dot/no-dot vs trailing-dot asymmetry.
- Fixed by widening the group to `[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)` (no-dot, leading-dot, trailing-dot) so the value reaches the existing symmetric clamp. Verified against 16 cases before editing: the widening still rejects `.`, sign-only `-`, `1.2.3`, and sci-notation `1e0` via the `\s*$` anchor. +5 tests (trailing-dot int→1.0, trailing-dot zero→0.0, negative trailing-dot→clamped 0.0, and a parametrized guard that malformed forms still raise). Suite 575 → 580, ruff + format clean.

**Why this work, this session:** first issue of a DAY multi-issue run; `llm-eval-harness` was the stalest priority-tier repo (~19h) and earliest in the build sequence among stale tier repos, with zero open issues → dogfood hunt. Read the full core surface (drift/calibration/runner/runs/judge/dataset/comment/io_utils/cli/pytest_plugin); the repo is exceptionally hardened and this was the single reproducible gap found.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. Scientific-notation scores remain a documented out-of-scope non-issue.

## 2026-07-02 — Issue #134: escape pipes in the calibration report table (~20 min)

**What got done.** `calibration.render_report` builds the per-row markdown table for the calibration report, interpolating each row's `id` and the judge's free-form `reasoning` into a GitHub-flavored table cell. Neither was escaping `|`, so a pipe in either field split the cell into extra columns and corrupted the table's alignment when GitHub rendered it — the same bug we already fixed in the PR-comment renderer (#130), just never applied here. Escaped `|` → `\|` in both fields and added a lock test that asserts the data row's unescaped-pipe count matches the header's (and that the literal pipes survive). Verified it fails before the fix and passes after; full suite (581 tests) green, ruff clean.

**Why prioritized.** The whole open-issue backlog is either JT-decision one-way blockers (llm-cost #97, vector-search #71) or operator-blocked demo captures (nextjs #16, etc.), and nextjs — the stale priority-tier repo — only had the operator-blocked demo. Fell through to llm-eval-harness (priority tier, zero open issues) and dogfooded the core surface; this pipe-escaping gap in the calibration report was the one reproducible defect found, and it mirrors an established in-repo fix.

**Open questions / blockers.** None for this issue. This closes the last GFM-table emitter that lacked pipe escaping (drift HTML uses `html.escape`; comment.py fixed in #130).

## 2026-07-02 — Issue #136: characterization test for drift.percentile (~15 min)

**What got done.** `drift.percentile` (a NIST type-7 linear-interp percentile) is public — exported in `drift.__all__` — and drives the length-drift report's `median` and `p95`, but had zero direct tests. Added 8 characterization tests to `tests/test_drift.py`, one per branch of the contract: empty→0.0, single element, q=0/q=1 on unsorted input, even-n median interpolation (`[1,2,3,4]`@0.5→2.5), the integral-index `lo==hi` branch (`[10,20,30,40,50]`@0.5→30.0), fractional interpolation (`[0,10]`@0.25→2.5, `[1..100]`@0.95→95.05), and q-out-of-range ValueError. Every expected value was verified firsthand against the real function first. No production code change; full suite green (584 passed), ruff clean.

**Why prioritized.** Second issue of the day run. Two parallel dogfood bug-hunts on the priority-tier zero-open-issue repos (rag-production-kit and llm-eval-harness) both came up empty after deep probing (kappa fuzz 200k, JS divergence 100k, percentile vs a NIST reference over 50k cases) — the portfolio is bug-saturated. Per the "stop after two empty hunts" rule I pivoted from bug-hunting to locking an untested public function the hunt had surfaced. Still issue-driven: filed #136, closed it same session.

**Open questions / blockers.** None. A property/fuzz test against a reference impl was deferred as a possible separate low-priority follow-up; the enumerated cases already cover every branch.

## 2026-07-03 — Issue #138: unhashable `expected_outputs.kind` leaked a raw TypeError instead of a clean DatasetLoadError
**Duration:** ~25 min · **Branch:** `session/2026-07-03-0317-issue-138`

- `ExpectedOutput.__post_init__` (`eval_harness/dataset.py:75`) validated `kind` with `self.kind not in VALID_KINDS`. `VALID_KINDS` is a `frozenset`, so an **unhashable** `kind` (a JSON array/object, e.g. `{"kind": []}`) raised a raw `TypeError` from the membership test — *before* the intended `ValueError`. `_validate_record`'s wrapping `except ValueError` didn't catch it, so `load_jsonl` leaked the traceback and `validate_dataset`'s collecting pass aborted entirely — exactly the failure collecting-mode exists to prevent. A hashable wrong kind (`123`) was already handled cleanly; only unhashable JSON types hit the gap.
- **Fix:** lead the guard with `not isinstance(self.kind, str)` so the existing `invalid expected_output kind` `ValueError` fires and is wrapped into `DatasetLoadError` like every other bad kind. +4 regression tests (load_jsonl on list/dict kind → `DatasetLoadError`; the `ExpectedOutput` unit check → `ValueError`; `validate_dataset` surfaces exactly one `schema` finding while surrounding rows still validate). Reproduced firsthand before and after; suite 584 → 588, ruff + format clean.

**Why this work, this session:** second issue of a NIGHT run, portfolio saturated. Ran two parallel dogfood hunts on the priority-tier zero-open-issue repos not yet hunted this cycle — `chunking-strategies-lab` came up clean after 2000+ fuzz cases per strategy; `llm-eval-harness` surfaced this. Verified the agent's finding firsthand before fixing (per the saturation guidance).

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. Remaining portfolio work is JT-blocked decision-revisits (llm-cost #97, vector-search #71) and operator-verification demos.

## 2026-07-03 — Issue #140: symbol-resolution doc-lock (propagates portfolio-ops #55) (~20 min)

**What got done.** `tests/test_architecture_doc.py` locked path tokens, issue/decision coverage, and banned phrases — but never checked that the symbols the doc *names* actually exist. That's the exact drift class portfolio-ops #55 catalogued across the portfolio (a doc naming a nonexistent `BatchAPIBackend` / `compute_frontier` passes CI). Added `test_doc_symbol_refs_resolve` for the two citation styles this doc uses: `<submodule>.<symbol>` attribute refs (e.g. `io_utils.atomic_write_text`) resolved via `importlib` + `hasattr`, and multi-word CamelCase public types (`RunResult`, `AnthropicBackend`, `ValidationReport`, `AnswerSource`) checked against the `eval_harness` public surface. Filename tokens (`cli.py`, `runs.sqlite`) and bare snake_case field names (`human_score`, `dataset_version`) are excluded so there are no false positives. The skip-extension set is hard-pinned. Inverse-verified by injecting drifted symbols of both styles into a doc copy — both flagged. Suite 588 → 590, ruff clean.

**Why this work, this session:** third worked issue of the DAY run. After shipping chunking-strategies-lab #102, the loop fell through two genuinely-saturated repos (python-async-llm-pipelines and ai-app-integration-tests — thorough two-hunter dogfood sweeps, no shippable bug; ai-app's one finding was `headersToObject` dropping multi-`Set-Cookie`, but that header is redacted before write so it's moot). A full portfolio open-issue sweep showed the only actionable, non-blocked, non-decision-revisit work was portfolio-ops #55/#56. Rather than only file meta-issues, executed #55's own remediation — filed the per-repo follow-up (#140) in a priority-tier repo and shipped the lock as the propagation template.

**Open questions / blockers:** none — ready for review. This doc adapts the lock to the bare-symbol + `submodule.symbol` styles here (not emb_shootout's fully-qualified `pkg.mod.sym`), so the propagation is per-repo, not copy-paste.

**Next session:** continue #55 propagation to the remaining repos (rag-production-kit, llm-cost-optimizer, chunking-strategies-lab, nextjs [TS: exported-name check], etc.), one small PR each. Remaining non-propagation work stays JT-blocked (decision-revisits llm-cost #97 / vector-search #71; operator secret config portfolio-ops #17).

## 2026-07-05 — Issue #142: GFM table emitters don't escape newlines in free-form id cells
**Duration:** ~35 min · **Branch:** `session/2026-07-05-1912-issue-142` · **PR:** #143

- Both markdown-table emitters (`comment._row_to_md`, `calibration.render_report`) escaped the GFM column delimiter `|` (per #130/#134) in free-form id cells but left the row delimiter `\r`/`\n` intact. A literal newline in `row.id` or `example_id` splits the row across two physical lines and corrupts the table exactly as an unescaped pipe corrupts columns. Both cells are reachable — `load_calibration` and `load_jsonl` accept any non-empty string id — and both were reproduced firsthand before the fix.
- The `|`-only escape was duplicated inline at three call sites, which is precisely why this class keeps recurring (a new emitter copies the pipe line and forgets the newline). Fixed by centralizing in a new internal `eval_harness/markdown.py` `md_table_cell()` that escapes `|` and collapses any CR/LF run to a single space, and routing all three sites through it. Added 7 tests (5 helper unit + 1 newline-lock per emitter). 590 → 597 passing, ruff clean.

**Why this work, this session:** portfolio is deeply saturated — Phase A merged three ready collision/parity-lens PRs and found nothing else auto-mergeable; the audit was clean; and rag-production-kit + nextjs dogfood hunts both came up empty. The one productive vein was the recurring GFM-table escaping class, which a targeted hunt surfaced (same class as #130/#134/#79) with two firsthand-reproduced findings.

**Open questions / blockers:** none — ready for review.

**Next session:** correctness surface is saturated; remaining open items are JT-gated decision-revisits (lco #97 draft #124 / D-013, vsas #71) and display-blocked demo captures. The productive lens remains collision/parity/GFM and re-examining hunter-dismissed "design choice" leads against objective invariants.

## 2026-07-06 — Drift example stdout was stale (issue #144, ~30 min)

A Phase-A dogfood doc-drift hunt (run-the-shipped-example lens) caught the README's Drift-detection example quoting stale stdout numbers: `length=0.4012 / embedding=0.2783 / judge=0.3094`. Running the exact documented `eval-harness drift ... --judge-stub` command against the committed fixtures on a fresh clone deterministically prints `length=0.729 / embedding=0.156 / judge=0.896` — the 4-decimal example predated the JSD/D-014 rework and nothing pinned it, so it drifted silently. Same class as the earlier #118/#119 stale-example fixes.

Fixed the README line to the real output (no fabricated numbers — copied from the shipped command) and added a 7th pairing to `test_readme_defaults_snapshot.py` that recomputes drift on the committed fixtures with the judge stub and asserts the README line, closing the lock gap. Full suite green, ruff clean. PR #145, ready.

**Why prioritized:** the static issue queue is still exhausted (all open issues are JT-gated decision-revisits or headless demo captures), so work came from a fresh-lens hunt; this was the only reproducible finding across three parallel hunts (encoding-unicode and numeric-boundary both came up empty, reconfirming saturation on those axes).

## 2026-07-06 — Issue #146: ship a PEP 561 `py.typed` marker for `eval_harness`
**Duration:** ~15 min · **Branch:** `session/2026-07-06-2321-issue-146` · **PR:** #147

- `eval_harness` is the flagship "imported by every repo" package (11 of 12 modules typed) with a real committed downstream consumer — `rag-production-kit` pins a git dep on `eval-harness` and its `evals/run_eval.py` mirrors `eval_harness.runner.RunResult`. But it shipped no PEP 561 `py.typed` marker, so downstream mypy/pyright saw `import eval_harness` as untyped. Added the marker, the `Typing :: Typed` classifier, and a two-axis regression test; verified firsthand the wheel ships the marker. 600 passing, ruff clean.

**Why this work, this session:** second issue of the DAY loop and the higher-value of the two `py.typed` fixes — this is the one repo whose gap concretely bites an in-portfolio consumer today. Correctness surface is saturated (five empty fresh-lens hunts this run), so the productive vein was an objective packaging-correctness sweep.

**Open questions / blockers:** none — ready for review.

**Next session:** the `py.typed` lens is now closed for the two repos that matter (lco, leh — the only two Python packages imported as libraries by siblings). Do NOT PR the marker for ems/vsas/prs/chunking — cosmetic there, not consumer-biting, would be sibling-churn.

## 2026-07-07 — Issue #148: Non-strict mypy gate for eval_harness
**Duration:** ~18 min · **Branch:** `session/2026-07-07-0308-issue-148`

- Added a non-strict `mypy` gate (`[tool.mypy]` in `pyproject.toml`, `mypy` in the `dev` extra, a step in the `ci.yml` lint job, and `tests/test_mypy_clean.py` locking it) so the annotations shipped via the #146 `py.typed` marker can't silently drift from the code.
- Triaged all 7 pre-existing errors with real fixes: renamed a k-means loop variable in `drift.py` reused for both a centroid vector and a cluster index; annotated the optional `judge_score` as `JudgeScore | None` and guarded `row.id` against a `None` row (removing a latent `AttributeError`) in `pytest_plugin.py`; `# type: ignore`'d the genuinely-dynamic `_eval_failure_extra` monkey-patch; and dropped a now-redundant import ignore in `judge.py`.
- Config declines a blanket `ignore_missing_imports` (so typo'd imports still surface) and scopes a per-module override to the optional `anthropic` SDK — verified clean both with and without it installed. Full suite: 601 passed.

**Why this work, this session:** Objective, pre-filed follow-up (#148) from the #146 py.typed work; the gate is the machine-checked half of the "annotations are honest" contract.

**Open questions / blockers:** none.

**Next session:** `llm-cost-optimizer#129` is the sibling gate — its 5 mypy errors are all the redis `ResponseT` sync/async union in `semantic_cache.py`.

## 2026-07-07 — Issue #150: Non-object JSON payloads break the CLI exit-2 contract
**Duration:** ~30 min · **Branch:** `session/2026-07-07-1514-issue-150`

- `load_run_result_from_json` and `DeltaReport.from_json`/`RowDelta.from_json` did `json.loads()` then `payload.get(...)`/`r["example_id"]` with no `isinstance(dict)` guard, so a valid-JSON-but-not-an-object input (bare list/number/string/null, or a non-object row) leaked a raw `AttributeError`/`TypeError` and exited **1** — the code reserved for findings/regression — instead of the documented exit **2** for malformed input. Reproduced firsthand via `diff-json` and `comment`.
- Added four `isinstance(payload, dict)` → `ValueError` guards (top-level + per-row in both loaders), mirroring `dataset._validate_record`; the CLI's existing `except ValueError → _fail` translates them to a clean `::error::` + exit 2.
- Parametrized regression test locks exit-2 for both subcommands on top-level and per-row non-object inputs. Full suite 601 passed; ruff clean.

**Why this work, this session:** Same isinstance-after-`json.loads` loader-parity vein as prs#108/chunking#110; the field-by-field guards (#120/#122/#124/#138) left the object-shape gap open. Found by a parallel dogfood hunt, verified firsthand.

**Open questions / blockers:** none.

**Next session:** judge/calibration/drift/dataset audited and saturated — this object-shape guard closes the last open loader-parity gap in the CLI read path.

## 2026-07-08 — Issue #152: pytest plugin threshold assertion tripped PluggyTeardownRaisedWarning
**Duration:** ~40 min · **Branch:** `session/2026-07-08-1517-issue-152`

- The plugin raised its threshold `AssertionError` **after `yield`** in an old-style `@pytest.hookimpl(hookwrapper=True)` hook (`pytest_pyfunc_call`) — i.e. in the wrapper's teardown. Modern pluggy (1.6, bundled with pytest 8/9) reports that as a `PluggyTeardownRaisedWarning` on every failing eval, and under `-W error` / `filterwarnings = error` (a common CI setting) it re-surfaced the failure **as** that warning class, burying the structured row/score/reasoning block the plugin exists to deliver. The outcome stayed `failed`, but the diagnostic delivery and failure attribution were broken — contradicting the module docstring's promise.
- Fixed by migrating the hook to the new-style `@pytest.hookimpl(wrapper=True)` form (supported since pluggy 1.2 / pytest 7.2; repo pins `pytest>=8.0`): `result = yield` re-raises body failures directly, and the threshold `raise` propagates as a normal call-phase failure — no teardown raise, no warning, clean `AssertionError` on all warning configs. Verified firsthand: default `1 failed, 1 warning` → `1 failed`; `-W error` failure-attribution flipped from the pluggy warning back to a clean `AssertionError`.
- Two regression tests added (fail pre-fix, pass on fix): `warnings=0` on a default run, and no `pluggy.PluggyTeardownRaisedWarning` crash under `-W error` with the structured block intact. Full suite 611 → 613, ruff/format/mypy clean.

**Why this work, this session:** leh was the stalest priority-tier repo (23h) and its static issue queue is empty; a 5-lens parallel dogfood hunt (calibration, drift, runner-diffing, comment-delta all empty) surfaced this in the pytest-plugin-lifecycle lens. Every finding verified firsthand on clean main before filing.

**Open questions / blockers:** none — ready for review.

**Next session:** the "old-style hookwrapper teardown-raise" lens is swept on leh — `pytest_pyfunc_call` was the only hook raising after `yield`; `pytest_runtest_makereport`/`logreport` don't raise. Test-authoring gotcha: the plugin docstring now literally contains `PluggyTeardownRaisedWarning`, which pytest renders in the failing inner test's traceback — assert on the warning *count* (`warnings=0`) or the dotted `pluggy.` crash prefix, not a bare substring scan of stdout.

---

## 2026-07-09 — Issue #154: pytest-plugin eval threshold unvalidated (nan/-inf bypasses the gate)
**Duration:** ~25 min · **Branch:** `session/2026-07-09-0359-issue-154` · **PR:** #155

- `@pytest.mark.eval(..., threshold=...)` was coerced with `float(...)` but never range-checked. A non-finite (nan/±inf) or out-of-[0,1] threshold reached the gate `score.score < threshold` unguarded; a nan/-inf threshold makes that comparison always False, so the assertion never fires and a broken judge scoring 0.0 passes green. 1.5 makes every eval impossible to pass.
- Fix: `if not 0.0 <= threshold <= 1.0: raise ValueError(...)` in `_read_marker` at collection time — one bounds check catches nan/±inf/out-of-range. Mirrors the sibling threshold guards (calibration.py, judge.py). Parametrized regression test over nan/-inf/inf/1.5/-0.1. Full suite + mypy gate + ruff green.
- Reproduced firsthand on clean main. Found by a parallel dogfood agent (threshold-boundary lens); I reset its working-tree changes and reimplemented cleanly.

**Why this work, this session:** llm-eval-harness is priority-tier with a globally-exhausted static queue. The finiteness/range threshold-guard sweep had reached every loader path but not the operator-written `@pytest.mark.eval` decorator kwarg — the one remaining entry point.

**Open questions / blockers:** none.

**Next session:** threshold-guard sweep is now complete in leh incl. the pytest marker; check operator-written *decorator kwargs* (not just loaders) for the same guard class in other repos.

## 2026-07-09 — Issue #156: run/delta loaders raise raw TypeError on nested container fields
**Duration:** ~25 min · **Branch:** `session/2026-07-09-1549-issue-156` · **PR:** #157

- #150 rejected a non-object top-level payload and non-object per-row in the run/delta JSON loaders, but left the nested `rows`/`summary` *fields* unguarded: a present-but-wrong-container value (`{"rows": 5}`, `{"summary": 5}`) reached `dict(...)` / `for r in ...` and raised a raw `TypeError` (exit 1), bypassing the documented exit-2 clean-failure contract.
- Guarded the nested `rows`/`summary` fields with a clean `ValueError` in both `DeltaReport.from_json` and `load_run_result_from_json` (and fixed the `dict(None)` crash on an explicit-null summary). 11 regression tests, all failing pre-fix. Full suite + ruff + mypy gate green.

**Why this work, this session:** found via the sibling-branch-incomplete-fix meta-lens (a prior fix that closed one case leaving a sibling exposed) — the third hit of this run via that lens (after aop#99 and nextjs#80); reproduced firsthand via the shipped CLI before fixing.

**Open questions / blockers:** none — ready for review.

**Next session:** the nested-container sibling of #150 is now closed on both loaders. The isinstance-after-json.loads container-parity vein is fully swept in leh.

## 2026-07-09 (PM) — Issue #158: CLI write-seam exit-code contract (the #104 sibling)
**Duration:** ~35 min · **Branch:** `session/2026-07-09-1927-issue-writeseam` · **PR:** #159

**What got done.** The eval-harness CLI documents a `0 = clean / 1 = findings / 2 = I/O or usage error` exit contract. #104 translated read/load I/O errors to a clean `::error::` line + exit 2 for every subcommand — but the write seam was left bare. All six cli.py write sites (`calibrate --report`, `run/diff/diff-json/list/validate --out`) called `atomic_write_text` directly, plus a seventh in `drift.cli`, so an unwritable destination (a directory, read-only path, unwritable parent) escaped as a raw `OSError` traceback at exit 1, breaking the contract. In `drift.cli` the write had been *explicitly* left outside the exit-2 try on the rationale that the OSError "must propagate to preserve the atomic-write artifact guard" — but that no-half-written-report guarantee is internal to `atomic_write_text` (temp + `os.replace` + cleanup) and holds regardless of whether the caller catches. Added a `_write_output` helper translating `OSError` → exit 2 and routed all six cli.py sites through it (plus `_emit_list_output`'s four branches); wrapped the drift write in the same translation. Migrated the five existing atomicity tests from `pytest.raises(OSError)` (which pinned the propagation *mechanism*) to `assert rc == 2` + destination-absent (both invariants hold), and added a hermetic `validate --out <dir>` test locking exit 2 + `::error::` line + no traceback. Full suite 630 pass, ruff clean.

**Why prioritized.** Found via the exit-code-contract lens — the same class as this run's ems#87, applied to a priority-tier repo. Reproduced firsthand on `validate`, `list`, and `drift` before filing.

**Open questions / blockers.** None — ready for review.

**Next session:** leh CLI exit-code contract is now complete on both axes (#104 read, #158 write) across all 7 write subcommands. Don't re-sweep this class in leh.

## 2026-07-10 — Issue #160: numeric-coercion exit-2 parity in the loaders (~30 min, night)

**What got done.** The run/delta JSON loaders coerced numeric fields with a bare `float()`/`int()`. A container- or null-typed value (which `json.loads` produces natively) raised a raw `TypeError`, which the CLI catch blocks (`KeyError`/`ValueError`/`OSError`/`JSONDecodeError`) don't translate — so it escaped as a traceback at exit 1, violating the documented exit-2 contract. #150/#156 guarded the container *shape* and #116 translated null ids/counts, but the scalar numeric coercions were left unguarded. Same field, same workflow: `score="abc"` already exited 2 via `ValueError`, but `score=[1,2]` exited 1 via an uncaught `TypeError`. Verified all six sites firsthand.

Added a `_require_number(value, field)` isinstance guard (mirroring the #150/#156 container guards) that rejects a non-numeric container/null with a clean `ValueError` before coercion; numbers and numeric strings pass through unchanged (a bad numeric string still raises the original `ValueError`, already exit-2, so no message regression). Applied it at all six sites (`_finite_or_none`, `threshold_drop`, `mean_delta` on the comment path; `score`, `n_rows`, `mean_score` on the diff-json path). CLI-level tests lock exit-2/no-traceback for a container/null numeric field on both subcommands; all fail pre-fix. Full suite + ruff + mypy (D-016) green.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens. The leh exit-2 data-layer contract is now complete across container shape (#150/#156), null scalars (#116), and numeric coercion (#160).

**Open questions / blockers.** None — PR ready for review.

## 2026-07-10 — Issue #162: exit-2 parity for malformed summary count fields (~25 min, night)

**What got done.** `comment.render_delta_markdown`'s `_count` helper rendered the summary count fields (`n_flagged`, `n_regressed`, `n_improved`, `n_new`, `n_removed`, `n_unchanged`) via a bare `int(v)`. #116 guarded only the present-null case; a present-but-non-numeric count — a JSON array/object (`int([1,2])` → `TypeError`) or a non-numeric string (`int("abc")` → `ValueError`) — still crashed the renderer, which runs *outside* `_run_comment`'s exit-2 `try`, so it escaped as a raw traceback at exit 1 (read as "regression found" in CI). This is the count sibling of the #160/#161 numeric-coercion fix, which hardened the loaders' scalar numerics but never the summary count fields the renderer reads.

Added a count-field validation loop to `DeltaReport.from_json` (after the `mean_delta` guard, the established parse boundary): each present-non-null count is checked via `int(_require_number(v, key))` — `_require_number` rejects containers, `int(...)` rejects non-numeric strings, both as a clean `ValueError` → exit 2. Missing/null counts still fall through to the renderer's null→0 coercion. 23 CLI-level test cases (6 count keys × 3 bad values → exit 2/no-traceback, plus 5 good values → exit 0); all fail pre-fix. Full suite (624) + ruff green. Verified the repro firsthand before and after.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens on the just-merged #161. The leh exit-2 contract is now complete across container shape (#150/#156), null scalars (#116), loader numeric coercion (#160/#161), and now the comment renderer's count fields (#162).

**Open questions / blockers.** None — PR ready for review.

## 2026-07-10 — Issue #164: escape pipe/newline in the status delta-row cell (~20 min, night)

**What got done.** `comment._row_to_md` interpolated the delta row's `status` field **raw** into the GFM table (`| {r.status} | ...`), while the adjacent `example_id` cell — and `row.id` + `js.reasoning` in `calibration.py` — all route through `md_table_cell`. `status` was the one free-form cell left unescaped after the #130/#134/#142 sweep that introduced `md_table_cell` and wired every other cell through it. A `status` carrying a literal `|` injected an extra column (7 cells against the 6-column header); a newline split the row across two physical lines — corrupting the posted sticky PR comment at exit 0. The field is reachable via the shipped `comment --delta-json` entry point (the delta JSON round-trips through `RowDelta.from_json` and, per the module docstring, is CI-generated or hand-editable — the same trust model as `example_id`).

A second seam: `RowDelta.from_json` read `status=payload["status"]` with a bare bracket access and no type guard, while its sibling required field `example_id` is validated to a non-empty string. A non-string status would reach `md_table_cell(...).replace` (AttributeError) or the ascii renderer's `f"{r.status:9}"` (TypeError) as a raw exit-1 traceback, breaking the comment path's exit-2 contract (#124).

Fix: route the status cell through `md_table_cell` in `_row_to_md`, and add an `isinstance(status, str)` guard in `RowDelta.from_json` mirroring the `example_id` guard (clean ValueError → exit 2). Three regression tests (pipe-in-status renders one column, newline-in-status stays one line, from_json rejects dict/list/int/None status); all fail pre-fix. Full suite green; ruff check + format clean. Reproduced firsthand before and after, with the escaped `example_id` cell as the control.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens (the recurring GFM-table pipe/newline-escaping class). This completes `md_table_cell` routing for every free-form GFM cell in the leh comment/calibration renderers.

**Open questions / blockers.** None — PR ready for review.
## 2026-07-11 — Issue #166: reject present-but-non-numeric judge score in drift._clamp01 (~18 min, night)

**What got done.** `drift._clamp01` is the choke point every operator-supplied `judge_score_fn` result passes through in `compute_drift` (a public seam), and its docstring promises to fail loud "matching calibration.binarize (#45)". But it guarded only the numeric-but-non-finite case: a present-but-non-numeric return (str/None/list off the BYO judge seam, or None on an abstain) hit the bare `math.isfinite(x)` and raised a raw `TypeError` instead of the clean `ValueError` the contract promises. `binarize` — cited by name — rejects both non-numeric and non-finite (and bool); `_clamp01` honored only half.

Broadened the guard to reject a non-real-number (and bool) the same as a non-finite one, keeping the exact `"judge score must be finite"` message so the existing NaN/Inf tests still match. Seven tests (str/None/list/dict/bool at `_clamp01`; non-numeric via `compute_drift`). Full suite + ruff green. Reproduced firsthand before/after.

**Why prioritized.** Static priority:high queue globally exhausted; found via a broad llm-eval-harness sweep + the sibling-incomplete-fix meta-lens (the docstring cites binarize as the model; binarize guards both, `_clamp01` guarded only non-finite). Scope note: no CLI exit-code path (the drift CLI only uses `_judge_stub`), so this is a documented-contract-parity gap at the `compute_drift` Python-API layer, not a silent-wrong-result.

**Open questions / blockers.** None — PR #167 ready for review.

## 2026-07-12 — Issue #168: run's missing/malformed --dataset exits 2, not a traceback (~15 min, night)

**What got done.** The `run` subcommand (`_run_run`, `eval_harness/cli.py`) wrapped `run_suite(...)` in a `try` that caught **only** `EmptyTagFilterError`. A missing/unreadable/malformed `--dataset` (read downstream via `runner._load → dataset.load_jsonl`, which raises `FileNotFoundError` / `DatasetLoadError`) escaped as a **raw traceback at exit 1**, breaking the CLI's `0 = clean / 1 = findings|regression / 2 = I/O or usage error` contract. `run` was the one input seam the #104/#110/#116/#122/#124 exit-code sweep skipped — and `_fail`'s own docstring *claims* `run` honors the contract.

Pre-load the dataset (`list(load_jsonl(args.dataset))`) and translate `FileNotFoundError` → `_fail("dataset not found: ...")`, `OSError` → `_fail("failed to read dataset ...")`, `DatasetLoadError` → `_fail(str(e))` **before** constructing the judge backend, mirroring `_run_calibrate`'s load-before-backend ordering. 2 tests. Full suite 675, ruff + mypy (D-016) clean. Reproduced both cases firsthand (missing → exit 2 `dataset not found`; malformed → exit 2 `line 1: invalid JSON`).

**CI caught a real subtlety.** My first attempt put the catch *after* `AnthropicBackend(model=...)`. But `AnthropicBackend.__init__` **imports `anthropic` at construction** (judge.py:163, not lazy), so in CI's minimal install (no `judge` extra) it raised `ModuleNotFoundError`/`ImportError` **before** the dataset catch → exit 1; the suite passed locally only because my `.venv` has `anthropic`. Fixed by validating the dataset **before** building the backend (exactly what `_run_calibrate` does); the two tests now `monkeypatch.setitem(sys.modules, "anthropic", None)` to lock hermeticity in any environment. Lesson: `run`-path tests must simulate the minimal install.

**Why prioritized.** Found via a cross-repo exit-code/missing-file hunt (the lens that yielded vsas #85/#87 this run). The other 4 repos (rag/chunking/ems/lco) came back EMPTY on this lens — their bench scripts are self-contained generators with no operator-file input, or no in-repo exit-2 contract to diverge from. Verified firsthand. Not JT-gated.

**Open questions / blockers.** None — PR #169 ready.

## 2026-07-13 (Night) — Issues #171 + #170: architecture-tree + README surface-count completeness
**Duration:** ~25 min · **Branch:** `session/2026-07-13-0525-issue-171` · **PR:** #172 (closes both)

- **#171 (new):** `docs/architecture.md`'s directory tree listed 11 of `eval_harness/`'s 12 modules — `markdown.py` (the cross-cutting GFM escaper `md_table_cell`, #130/#134/#142, sibling of the listed `io_utils.py`) was absent. Uncaught because the fenced tree's bare `foo.py` entries are neither backtick paths nor dotted symbols and nothing asserted completeness. Added it to the tree + a code-tied lock (every `eval_harness/*.py` basename must appear in the doc, inverse-verified). Left the "nine pieces of code" prose — it counts the 9 *feature* modules; `markdown.py` is cross-cutting.
- **#170 (filed, priority:low):** the README "What this is" intro said "Nine closed issues map to nine pieces" while the list had grown to 11 bullets (#56/#58 uncounted). Fixed the intro to "Eleven", de-staled the readme-snapshot lock test name/docstring/message, and added an assertion tying the intro's spelled-out count to the number of top-level numbered bullets.
- Both fixed in one PR (same repo, same drift class, same investigation, one MEMORY entry to avoid append-only sibling conflicts). Verified both new locks flag the pre-fix state. Full suite 678 pass; ruff format/check clean.

**Why this work, this session:** the "arch-doc drift beyond the lock lens" — directory-tree/count-completeness variant — ported from chunking-strategies-lab #122 and nextjs-streaming-ai-patterns #83 earlier the same night; third repo in a row this lens hit.

**Open questions / blockers:** none — ready for review.

**Next session:** check the remaining JS arch-doc repos (mcp-server-cookbook, ai-app-integration-tests) and the other Python repos (rag, lco, prs, ems, vsas, aop, pyasync) for the same directory-tree completeness gap — a fenced tree or module list stale vs the shipped package.

## Session 2026-07-13 (night) — issue #173: validate/run exit 2 on non-UTF-8 dataset

`eval-harness validate` (and `validate --calibration`) and `eval-harness run` leaked a raw `UnicodeDecodeError` traceback at exit 1 on a dataset/calibration JSONL that isn't valid UTF-8, breaking the documented "0 clean / 1 findings / 2 I/O error" contract. `load_jsonl`/`validate_dataset`/`validate_calibration` decode lazily while iterating the file handle, outside the per-row `json.loads` try, so a non-UTF-8 byte raises there. `UnicodeDecodeError` subclasses `ValueError` — not `OSError`, not `DatasetLoadError` — so it escaped `_run_validate`'s and `_run_run`'s narrow catches. `_run_calibrate` was already robust because it catches bare `ValueError`.

The fix adds `except UnicodeDecodeError` → exit 2 to both gap seams (the `_run_validate` fix covers both `validate` and `validate --calibration`, which route through the same handler). Verified all three seams firsthand before and after. Three lock tests; full suite green, ruff clean.

**Why this work, this session:** Eighth hit of the night run, and the second of a *second-order cross-repo* sweep: after shipping the prompt-regression-suite #125 `UnicodeDecodeError`-at-utf8-read-seam fix, the same lens surfaced this in embedding-model-shootout (#101) and here. The decode-failure mode is a `ValueError` subclass that slips past `OSError`/`DatasetLoadError`-only catches at seams with a documented exit-code contract that decode lazily while iterating the handle. Verified firsthand before filing.

**Open questions / blockers:** none — PR #174 ready for review.

**Next session:** Phase A merge PR for #173.

## 2026-07-14 (night) — Issue #175: atomic_write_text overflows NAME_MAX on a long basename
**Duration:** ~15 min · **Branch:** `session/2026-07-14-0734-issue-175` · **PR:** #176

`atomic_write_text` built its temp file name as `.<basename>.<random>.tmp`, so a destination basename near `NAME_MAX` (255 bytes) overflowed the limit and raised `OSError` ENAMETOOLONG — even though a plain `write_text` of that same path succeeds. Reachable from every operator-controlled `--out`/`--output` path and `Dataset.dump_jsonl`. This is the identical bug already fixed in `rag-production-kit#128` and `mcp-server-cookbook#96`; leh still carried the pre-fix construction. Verified firsthand: a 250-byte basename that `write_text` accepts failed via `atomic_write_text`.

Fixed by porting the rag#128 fix — cap the basename's contribution to the temp name to a 200-byte budget (`_cap_base_for_temp`, trimming on a char boundary since NAME_MAX is a byte limit and a multibyte codepoint must never be split). One regression test; full suite green, ruff clean.

**Why this work, this session:** Fifth hit of the night run, surfaced by a cross-repo `atomic_write_text` overflow hunt. The helper is copy-pasted (identically vulnerable) across every remaining Python repo (ems, prs, chunking, vsas, lco, pyasync) — a multi-repo sweep of a real bug already deemed worth fixing twice (rag, mcp), one PR per repo.

**Open questions / blockers:** none — PR #176 ready for review.

**Next session:** Phase A merge PR for #175.

## 2026-07-15 — Issue #178: bool threshold disables the eval gate (sibling of #154)

The #154 fix added range-validation to the `@pytest.mark.eval(threshold=...)`
marker, but used a bare `float(...)` + bounds check. Because `bool` is an `int`
subclass, `float(True)==1.0` and `float(False)==0.0` land inside `[0,1]` and slip
through — `threshold=False` silently disables the gate (a broken judge scoring 0.0
passes green), `threshold=True` makes every eval impossible to pass. The guard's own
comment claimed to mirror calibration.py/judge.py, which explicitly reject `bool` —
but this seam didn't. A comment that lies about parity is a strong incomplete-fix tell.

Fixed by rejecting `bool`/non-numerics before coercing, mirroring the siblings.
Verified firsthand; full suite green.

Why prioritized: sibling-incomplete-fix meta-lens (surfaced by a hunt agent, verified
firsthand) on a priority-tier repo.

## 2026-07-16 (night) — md_code_cell: backtick-safe code-span table cells (#180)

`comment.py` and `calibration.py` wrap `md_table_cell(id)` in an inline-code span (`` `{id}` ``). `md_table_cell` escapes the pipe and collapses newlines but never neutralizes a backtick *in the value* — so a backtick in `example_id`/`row.id` (both free-form external input) closes the wrapping span early, leaking the middle out as prose into the posted PR comment / calibration report. This is the second-order cross-repo sibling of this run's own chunking-strategies-lab #135.

Fixed by adding `md_code_cell(value)` to `markdown.py` — it applies the `md_table_cell` pipe/newline escaping, neutralizes interior backticks to a straight quote, and wraps the result in a single span — then routing both emitters through it (keeping the module's "single home for GFM-cell escaping" invariant). Verified firsthand; 6 tests added. The leh sibling-hunt agent had reported leh SATURATED but missed this — it checked the threshold/judge/cli angle, not the markdown code-span-backtick one. PR #181. Lens: the backtick-in-code-span class transfers across every repo whose emitters wrap free-form strings in `` ` ``.

## 2026-07-17 — Issue #182: backtick in non-table code spans

#180 fixed backtick-breaks-the-code-span for the markdown table cells (via
`md_code_cell`), but three non-table code spans that wrap free-form strings were
left raw: the eval-delta suite heading and the run-id summary line in
`comment.py`, and the judge-model list item in `calibration.py`. A backtick in
the suite name, a run id loaded from a hand-edited delta JSON, or the `--model`
value closes the span early and leaks the rest as prose. `md_code_cell` couldn't
be reused because its pipe-escaping is table-only (a `\|` renders a literal
backslash in a heading/list). Added `md_code_span` (backtick + newline
neutralization, no pipe escape) and routed all three sites through it — output is
byte-identical for clean values, so existing snapshots stay green. A firsthand
`grep` for backtick-wrapped interpolations found the two extra sites the hunt
agent missed. Shipped as PR #183 (ready).

## 2026-07-20 (night) — issue #184: boolean scores silently fabricated 1.0/0.0

`_require_number` in the run/delta JSON loaders guarded against list/dict/null
scalars but not `bool`. Since `bool` is an `int` subclass, a JSON `true`/`false`
at any numeric field (score, mean_score, n_rows, and five more) passed the guard
and the caller's `float()`/`int()` turned it into a fabricated perfect `1.0` or a
zero `0.0` — silently flipping the regression gate at exit 0 with no diagnostic.
This was the cross-repo twin of embedding-model-shootout #108, found by running
the sibling-incomplete-fix lens on the freshest merged surface. One-line fix at
the single numeric choke-point closes all eight fields; four tests added. PR #185.

## 2026-07-21 — judge_kappa run-JSON validation (#186, PR #187)

`load_run_result_from_json` validates every numeric field at the parse boundary
(`n_rows`, `mean_score` + finiteness, per-row `score`) via `_require_number` —
except `judge_kappa`, read by a bare `payload.get()`. #185 hardened the
`_require_number` choke-point against bool, but `judge_kappa` never called it, so a
JSON `true`/`false` loaded as a Python bool (violating `float | None`), a
string/list loaded mistyped, and a NaN token loaded as `nan` then re-emitted as an
invalid bare `NaN` token in the run JSON the dashboard reads (strict parsers reject
it — the same corruption the `mean_score` finiteness guard prevents). Routed the
optional field through `_require_number` + `math.isfinite` (null stays None),
mirroring the `mean_score` and `DeltaReport.from_json` `mean_delta` guards. Five
tests. Lesson: hardening a shared validation choke-point doesn't help a field that
never routes through it — audit every numeric assignment for a bare `.get()` that
skips the choke-point. Found via the sibling-incomplete-fix lens on #185.

## 2026-07-31 — ruff 0.16.1 started formatting Markdown (#188, PR)

CI installs ruff unpinned through `pip install -e '.[dev]'`, and ruff 0.16.1 —
released since the last green run — extended `ruff format` to Python code
blocks *inside Markdown*. Nothing in this repo changed; the tool's scope did.
Six portfolio repos broke the same way on the same day: rag-production-kit,
llm-eval-harness, chunking-strategies-lab and llm-cost-optimizer went red on the
morning's merges, while prompt-regression-suite and python-async-llm-pipelines
were latent, set to go red on their next push.

The trap is version skew. Local venvs still carry 0.15.13, so `ruff format
--check` passes locally and fails in CI; reproducing it at all meant installing
0.16.1 into a throwaway venv. I only found it because my own in-flight PR went
red on lint and `main` turned out to be red too.

Reformatting the Markdown would have been the wrong fix. The lint contract here
has always been "format Python source", and prose is not Python source. The
sharpest case is chunking-strategies-lab, where the same sweep wanted to rewrite
`data/corpus/05_async_pipelines.md` — a pinned benchmark corpus document.
Editing a code block inside it changes the text the chunkers run over and shifts
every canonical metric. A lint tool must never rewrite a benchmark input.

So: `extend-exclude = ["*.md"]`, which re-states the scope the config always
meant, plus a lock test so a future pyproject cleanup can't silently re-expand
it. The test asserts on the config rather than shelling out to ruff, because the
intent needs to be un-droppable and the assertion has to hold on any ruff
version — including ones predating the Markdown feature, which is the very skew
that let this land unnoticed. Amusingly, the lock test itself tripped a *second*
0.16.1 change: UP036 now flags the `sys.version_info >= (3, 11)` tomllib import
guard at `target-version = "py311"`. Lint rules drift on minor releases too, not
just formatter scope.

Pinning a ruff range in `.[dev]` is the deeper fix, but that is a dependency
policy call across six repos rather than a bug fix, so it is flagged for JT
rather than made unilaterally.

## 2026-08-04 — Issue #190: two things `int()` does that the guard in front of it didn't cover

`_require_number` is the one numeric choke-point for the run and delta JSON
loaders, and its docstring states the contract the CLI leans on: a bad value is
rejected "with a clean `ValueError`", which `cli` turns into the documented exit
2. Two callers coerced its result with `int(...)`, and `int()` has two failure
modes that guard says nothing about.

The first breaks the contract outright. `int(float("inf"))` raises
`OverflowError`, which is not a `ValueError` subclass, so it walked through
`_run_diff_json`'s and `_run_comment`'s `except ValueError` and out as a raw
traceback at exit 1. The reachability is the part worth noting: this needs no
bare `Infinity` token, because `json.loads("1e400")` is `inf`. A spec-valid JSON
number literal gets there, so a strict producer reaches it too.

The second is quieter and, I think, more interesting. `n_rows`'s guard exists
because "a mismatch signals a corrupt or incompatible payload" — its own comment
says so. But `"n_rows": 2.7` next to two rows became `int(2.7) == 2`, matched
`len(rows)`, and loaded clean. The coercion sitting *in front of* the guard
erased the very signal the guard was written to catch. The six summary counts
truncated the same way.

This is the cross-repo twin of llm-cost-optimizer#166 from 2026-07-31, which
found both halves at `_sdk_request_total`. Same shape, different choke-point.

`_require_int` rejects a non-finite and a non-integral float with a field-named
`ValueError` and otherwise defers to what `int()` already did correctly. That
deference is the part I spent the most care on: an int, an integral float
(`3.0`, which a JSON round-trip of an int can produce), and a numeric string
(`"3"`) all still load at exit 0, and `"abc"` still raises the `ValueError`
`int()` itself raises with the message another test already asserts. A fix like
this is only safe if it is narrow, so the behaviour-preservation tests carry as
much weight as the failure ones.

The lock scans for the *shape* — any `int(...)` wrapped directly around a
`_require_number(...)` call — instead of asserting that the two known sites use
the helper. Asserting the sites would go stale the moment a third whole-number
field is added, and that is precisely how this landed: `n_rows` and the summary
counts each grew their own bare coercion, independently, months apart. I
reverted both call sites and confirmed ten of the new tests fail, the lock among
them, before shipping.

One test does nothing but pin `int(float("inf"))` raising a non-`ValueError`. If
a future Python changes that, the guards become belt-and-braces rather than
load-bearing, and I would rather a test say so than leave the next reader to
re-derive the rationale from the docstring.

Swept the rest of the repo for the same shape and it is clean: `drift._clamp01`
already rejects non-finite scores before `_judge_histogram`'s `int(s * 10)`,
`percentile`'s `q` is range-checked, and `mean_score` / `mean_delta` /
`judge_kappa` all carry finiteness guards. The renderers' bare `int(v)` sits
downstream of the loader boundary, which is where the exit-2 contract is
documented and now enforced.

Full suite 732 passed, ruff 0.16.1 and mypy clean. Shipped as PR #191.

## 2026-08-05 — a degenerate judge scored a perfect 1.0 (#192)

`parse_judge_output` clamped its parsed score with a hand-rolled
`max(0.0, min(1.0, float(...)))`. `_SCORE_RE`'s numeric group is unbounded
(`[0-9]+`), and `float()` does not raise on a long digit run — `float("9" * 309)`
is `inf`. Clamped, that is exactly `1.0`.

So a judge model stuck in a degenerate repetition loop — the exact pathology an
eval harness exists to detect — scored full marks. That 1.0 flows into
`mean_score`, into `diff_runs`' `mean_delta`, and into the CI regression gate. A
degenerate judge made the gate *greener*, which is the worst possible direction
for a silent failure. A negative run scored 0.0 the same way.

The contract was already written down, one module over. `drift._clamp01`:

> Clamping is for finite-but-out-of-range values; a *non-finite* score (NaN/±Inf)
> is corruption, not something to clamp — NaN would later crash
> `_judge_histogram` cryptically at `int(s * 10)` and ±Inf would silently clamp
> to 1.0/0.0, poisoning `mean_score` and the JSD histogram.

Three judge-score seams enforced that — `_clamp01`, `load_run_result_from_json`
(#86), `binarize` (#45) — and the fourth, the one that actually parses the
model's output, did precisely what that docstring calls out as wrong.

I nearly talked myself out of this one. `SCORE: 100` also clamps to 1.0, and
that is deliberate, so "`inf` → 1.0" looked merely consistent. The test suite
settled it: `test_clamp01_rejects_non_finite` and
`test_clamp01_still_clamps_finite_out_of_range` sit side by side, so the repo had
already drawn the line between "finite out-of-range → clamp" and "non-finite →
reject". `parse_judge_output` just never got the second half. Worth remembering
that grepping the suite for a test naming the behavior can *confirm* a bug, not
only refute one — the usual use of that check is the other direction.

The fix extracts the rules as `judge.clamp_judge_score` and makes
`drift._clamp01` delegate to it. `judge.py` imports no local modules, so it is
the safe home and there is no cycle. `parse_judge_output` converts the resulting
`ValueError` into `JudgeParseError`, which already subclasses `ValueError`, so
the CLI's exit-2 translation needs no new arm — there is a test for that too.
The two seams previously agreed by accident and diverged on the half that
mattered; they are now literally the same callable, with a test asserting it.

Everything deliberate is preserved: `1.05` → `1.0`, `-0.1` → `0.0`, `+1.5`,
the trailing-dot and leading-dot forms from #132, and — the test that proves the
guard keys off *representability* rather than length — a 308-digit score, which
is representable, still clamps to `1.0` rather than raising. 309 is where a digit
run first exceeds float's range.

Two process notes. Reverting both source files for the anti-vacuous check only
produced an `ImportError` at collection, which proves the tests depend on the
change but never actually runs the assertions; patching *only* the clamp call
back to its old form, with the helper still present, gave exactly the six
expected failures. When a revert breaks collection, the check hasn't run — narrow
it. And ruff's `PT011`/`PT017` make the obvious ways of testing a subclass
relationship both fail lint; the clean form is
`pytest.raises(BroadType, match=…) as excinfo` followed by
`assert isinstance(excinfo.value, Subclass)`.

This came from asking where else the portfolio parses a number out of
*model-produced* text, after reading the `prompt-regression-suite#131` fix that
merged this morning — it closed the same "`int` raises loudly, `float` overflows
silently" asymmetry on its slot extractor. Here there was no `try` at all, and
only the silent half is reachable because no `int()` is involved.

Full suite 746 passed; ruff clean under 0.15.13 and 0.16.1.

## Session 2026-08-06 — the one misconfiguration that didn't exit 2 (#194)

Every operator mistake `eval-harness run` can make already ends in a
clean `::error::` line and exit 2: a missing dataset, an unreadable one,
non-UTF-8 bytes, a malformed row, a `--tags` filter that matches nothing.
Every one except the mistake an operator is most likely to make.

```
$ eval-harness run --suite faithfulness --dataset fixtures/sample_factuality_v1.jsonl \
    --tags geography,history --no-diff
Traceback (most recent call last):
  ...
TypeError: "Could not resolve authentication method. ..."
exit=1
```

That is the README's own `--tags` example, copy-pasted verbatim. (It was
the one `run` example without an `ANTHROPIC_API_KEY=sk-...` prefix; the
two above it have one.) `calibrate` had the identical gap.

### Why it escaped

`anthropic.Anthropic()` resolves credentials **lazily**. Construction
succeeds with `api_key=None`. The failure appears at the first
`messages.create` — while *building request headers*, before anything is
sent — as a bare **`TypeError`**. `TypeError` isn't a `ValueError`, so it
walked past every translation in `_run_run` and out through four frames
of `run_suite` → `Judge.score` → `retry_call` → `_once` as a raw
traceback, on the very first row.

An *invalid* key is the same story one layer over: `AuthenticationError`
(401) is correctly classified non-transient, re-raises out of
`retry_call`, and also lands at exit 1 with a traceback.

There's an irony in `AnthropicBackend.__init__`. It opens with a comment
saying it validates "before the lazy `import anthropic` so misconfig
fails fast," and it does — thoroughly — for `max_tokens`, `max_attempts`,
`base_retry_delay`, and `max_retry_delay`. The one piece of configuration
that is actually absent on a fresh clone was the one that failed slow.

And this repo is *built* to run without a key: `pytest # full hermetic
suite (no API key)`, `--judge-stub`, stub backends throughout. "No key"
isn't an exotic state here. It's the default one.

### The obvious fix is wrong

Reject at construction when `ANTHROPIC_API_KEY` is unset. It's one line
and it's a trap. `anthropic>=0.116` resolves credentials from four
channels: `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, a named
`ANTHROPIC_PROFILE`, and workload-identity federation. The `judge`
extra's floor is `>=0.32`, so this repo can't pin that list — a future
release can add a fifth.

An env check would tell a profile-authenticated operator that their key
is missing and refuse to run. That's a false positive that breaks a
*working* setup, which is worse than the traceback it replaces. The
general rule: when a dependency has more configuration channels than you
can enumerate, a pre-check risks false positives on valid setups while a
post-failure classifier risks none — it only ever runs on a request that
already failed. Pick the direction where the failure mode is "degrade to
the old behaviour," not "block a valid user."

### So: classify, don't predict

`is_auth_error(exc)` is a sibling of the existing `is_transient_error`,
with the same duck-typed, import-free design so it works (and is
testable) without the `judge` extra. Three handles, in decreasing
robustness: `status_code` 401/403; class name `AuthenticationError` /
`PermissionDeniedError`; and, for the no-credential case that has neither
a status code nor a dedicated class, a `TypeError` whose message names
credential resolution. `complete()` retags a classified failure as
`JudgeAuthError(ValueError)`; the CLI turns that into exit 2 at both
seams, naming `ANTHROPIC_API_KEY` and pointing at the hermetic stub path.

If a future SDK rewords that message, the sniff stops matching and
behaviour degrades to the pre-fix traceback — never to a false rejection.

### The tests are mostly about what it must *not* claim

Eighteen of the twenty-five: 400, 404, 429, 500, a connection error, a
genuine `TypeError` from our own code, a `ValueError` that quotes the
marker phrase (this module's own docstring does), a `bool` masquerading
as a status code. Over-claiming is the entire risk of a message sniff.

One test pins the marker against the **real** SDK, skipped without the
`judge` extra. It clears every `ANTHROPIC_*` variable first, and that is
load-bearing rather than hygiene: `Anthropic(api_key=None)` still
consults the environment, so the first draft made a live network call and
failed on a real 401 on a machine with a key exported.

`test_backend_complete_reraises_permanent_error_without_retry` used a
401, which this change reclassifies, so it now uses 400. Its subject is
the *no-retry* property, which 400 exercises identically, and the new
tests pin the same `calls == 1` / `sleeps == []` for 401/403. A 500 is
still transient and still exhausts the retry budget.

547 green, ruff clean, mypy clean. The anti-vacuous check reverted only
the two behavioural arms, leaving `is_auth_error` defined so collection
still works: 7 behavioural tests fail, 18 classification tests stay green.
The first attempt at that revert deleted `calibrate`'s whole `try` block,
left a bare `try:`, and produced a `SyntaxError` that broke collection in
ten files — a suite that never runs its assertions proves nothing.

### Found the same way, filed separately

Running every README command verbatim also turned up
`fixtures/broken.jsonl`: referenced twice by the validator section, never
committed, so `eval-harness validate fixtures/broken.jsonl --json` exits
2 on a fresh clone.

## 2026-08-07 — the README's validator examples ran against a file that wasn't there (#196)

The README's dataset-validator section documents two commands against
`fixtures/broken.jsonl`. That file was never committed, so on a fresh clone
both of them exited 2 with `dataset not found`. The cost wasn't just a dead
command: the section exists to show the *findings* output — the `--json`
payload shape, the stable code strings CI consumers route on — and none of
it was demonstrable. The `--out` example was worse still, documenting
"exit 2 leaves `--out` untouched" as a contrast with an exit-1 path it had
no way to show.

The fix commits a six-row fixture that carries exactly one of each
non-`empty` finding code, on a known line each, and pastes the real payload
into the README in place of the elision. `empty` can't join them — it only
fires when a file yields zero valid rows *and* no other finding — so it
stays covered by the unit tests, and the README now says so.

The more interesting part is why this survived. There is already a test
whose docstring promises that every path the README references resolves on
disk, and it has been green the whole time. Its pattern only matches paths
inside markdown-link parentheses. Every path in the README that a reader is
told to actually *type* sits inside a ```bash fence, and the lock had never
looked at a single one of them. A lock that enumerates the wrong entry
points is worse than no lock, because it makes the gap read as covered.

So the new sister test walks bash fences specifically, scoped to
`fixtures/` paths. That scoping is what keeps it quiet: output paths like
`report.json` are written *by* the command and must not pre-exist, and
`fixtures/main-baseline.json` appears only inside a YAML block explicitly
labelled as what *downstream* repos put in their own workflows — a
placeholder in someone else's tree. Restricting to bash fences excludes
both classes without needing a denylist to maintain.

One fixture-design note. The first draft used `{"kind": "contains"}` on the
row meant to trigger `version_drift`, and it reported `schema` instead: an
invalid kind is caught inside record validation, which `continue`s before
the version comparison ever runs. An earlier check masks a later one. That
took one command invocation to find and would have taken a long time to
spot by reading.

## 2026-08-12 — the entry point nobody's sweep ever listed (#198)

This repo has swept its exit-code contract six separate times (#104, #110,
#116, #122, #124, #128). Every one of those passes walked `eval_harness/`.
None of them walked `scripts/`. `scripts/capture_demo.py` has a
`main(argv) -> int` under `raise SystemExit(main())` — it is an entry point by
every structural definition the repo uses — and four of its own seams were
bare.

The `--pause-seconds` flag was `type=float` with nothing behind it, and it
failed in both directions. `inf` reached `time.sleep` and raised an
`OverflowError`, and because `_pause` is called *between* stages, it fired
only after STAGE 1 had already run: the operator gets a half-finished capture
and a traceback. The quiet half is worse. `_pause` guards `if seconds > 0`,
and `nan > 0` is `False`, so `--pause-seconds=nan` exited 0 having paused
nowhere. The pauses are the only reason this script exists — they're the cue
points the screen recorder cuts on — so that's a clean, successful-looking run
that produces an unusable recording, with no diagnostic anywhere.

The other two were writes, and it's worth noting they are genuinely two, not
one. `output_dir.mkdir(...)` catches the `--output-dir` that's a file, or
under a file parent. But a *read-only* directory already exists, so it sails
through `mkdir(exist_ok=True)` and dies at `shutil.copy2` instead — after both
hermetic examples have run. The hostile input that reaches the second seam is
precisely the one the first seam accepts.

What settled that this was an oversight rather than a deliberate "scripts
don't owe you an exit contract" call is an asymmetry inside the file itself.
`main` already hand-writes a failure path — but only for the examples it
drives: `if rc1 != 0: print("[capture] ...", file=sys.stderr); return rc1`. So
the script does have exit-code discipline. It just applied it to the one
failure source that wasn't its own. A file that guards the failures it
*imports* while leaving bare the ones it *originates* is worth a second look
anywhere in the portfolio.

Reverting the source and keeping the tests puts 9 of 10 in the red. The two
that stay green are meant to: one pins the `nan > 0 is False` mechanism (true
before and after — that's the point of it), and one asserts a valid run still
exits 0.

## 2026-08-13 — The judge parser could return a score and a reasoning from different blocks (#200)

**Duration:** ~45 min · **Issue:** #200 · **PR:** #201

`parse_judge_output` built its result from two independent searches — one for the `SCORE:` line, one for the `REASONING:` line — with nothing tying them to the same part of the response. Both patterns are line-anchored and have no notion of block context. Three ways to get a well-formed, confidently wrong score fell out of a fourteen-row variant table.

The sharpest is induced by the harness's own prompt. `SYSTEM_TEMPLATE` tells the judge to answer in exactly `SCORE: <number between 0 and 1>` / `REASONING: <one sentence>`, and restating an instruction before complying is about the most common thing a language model does. When it happens, the score skips the placeholder — it isn't numeric — and advances to the real answer, while the reasoning stays pinned to the echoed placeholder. The returned pair describes two different blocks. A prompt template that shows a literal format example is an input generator for its own parser, which is worth remembering.

The second is a direct transfer of the chunking bug shipped earlier in this same run: a `SCORE:` line inside a fenced code block won over the real one below it, so a judge quoting the rubric's worked example got scored at the example's value. The fence-span helper was ported across repos unchanged. The third: a judge explaining what 0.0 means was scored 0.0 for it, and now raises instead.

Rejecting loudly is the right direction here. #192 hardened this same function on the same principle — a wrong-but-plausible judge score is precisely the failure this harness exists to catch, so it is the one failure it must not manufacture itself.

One thing deliberately left alone: when a judge gives two scores, the first still wins. Whether a self-correcting judge's *last* score should win instead is a real design question and deserves its own issue rather than riding along in a correctness fix.

## 2026-08-14 — drift's two exported math primitives didn't enforce the domains they document (#202)

`eval_harness.drift` exports `jensen_shannon` and `percentile` in `__all__`.
Both docstrings state a value-domain precondition. Neither enforced it.

`jensen_shannon`'s docstring promises "non-negative weight vectors of equal
length". The length half raises; the non-negative half never existed. Feed it a
`NaN` and it returns `0.0` — which is this function's own encoding of *"the
distributions are identical"*. The mechanism is a chain of guards that each
individually look correct: `sum()` becomes `NaN`, `nan <= 0.0` is `False` so
both empty-side branches fall through, and `_kl`'s `if ai > 0.0 and bi > 0.0`
is `False` for every `NaN`, so the corrupt slots contribute nothing at all. The
divergence gets computed over whatever survived and lands on zero. Every drift
axis built on it reports `status="ok"`. That is the same false-negative shape
issues #91 and #93 fixed at other seams — this time reached through the value
domain rather than through an all-zero histogram.

Negative weights had two separate silent modes. `[10, -5]` sums to 5,
normalizes to `[2.0, -1.0]`, and `_kl` skips the negative slot, returning
`0.3475…` — inside `[0, 1]`, so it survives every bounds check downstream.
`[-1, -1]` sums to `-2`, trips the `sp <= 0.0` *empty* branch, and is reported
as **maximal drift** for a vector that isn't a distribution at all. That second
mode is why the new guard sits *above* the empty-side branches: a guard placed
below them would never have seen it. There's a test named for that placement.

`percentile`'s docstring was a single line: "matches the rag-kit pattern".
`rag_kit.telemetry.percentile` has rejected non-finite values since
rag-production-kit#80, and the two function bodies were otherwise identical —
so the parity claim was aspirational rather than true. The consequence is worth
stating precisely: the multiset `{1.0, 3.0, 4.0, NaN}` at `q=0.5` returned
`2.0`, `3.5`, or `nan` depending only on where the caller happened to put the
`NaN` in the list, because `sorted()` leaves it in an implementation-defined
slot.

Neither defect is reachable through `compute_drift` or `drift.cli` today. I
checked every internal feed firsthand and said so in the issue, the PR, and the
close comment: `_length_stats` passes `float(len(s))`, the three
`jensen_shannon` call sites pass non-negative integer histograms, `_clamp01`
already guards the judge seam, and the CLI reads JSONL of strings. So this is a
public-API contract gap, not a live corruption path — which is the same
argument rag-kit made when it guarded its own copy.

How it was found is worth recording. Grepping the repo for prose assertions
("never", "cannot", "mirrors", "matches", "in parity with") turned up a rich
vein, and `percentile`'s parity claim was the thread. Rather than read the two
functions and reason about them, I AST-extracted all five `percentile` copies
in the portfolio and ran one input table through all of them side by side. A
first attempt to import the real modules died on `rag_kit.db` requiring
`psycopg`; pulling the function *source* out with `ast.get_source_segment` and
exec'ing it in a stub namespace sidesteps every repo dependency, and is the
technique to reuse for any cross-repo pure-function differential. The matrix
showed the three-different-answers-for-one-multiset row immediately.

Two hunts came back empty and are recorded so they aren't repeated. A 19-case
differential between `validate_dataset` and `validate_calibration` — blank
lines, BOM, CRLF, NUL bytes, bad UTF-8, duplicate ids, `null`/list/bare-number
rows, and five malformed id shapes — found **full parity on all 19**, so that
prose assertion genuinely holds. Both validators do abort on undecodable bytes,
which looked like a live instance of the collecting-mode class fixed in
prompt-regression-suite#133, but `cli.py` already translates
`UnicodeDecodeError` to a clean exit 2 for both. Not a bug.

## 2026-08-19 — `cohens_kappa` validated length and nothing else (#204)

`eval_harness` exports three calibration metric entry points — `binarize`,
`pearson_r`, `cohens_kappa` — and two of the three validate their inputs.
`cohens_kappa` checked that the two rater lists were the same length and
non-empty, and then never looked at an element. `_require_finite_numbers`
sits one definition below it in the same file doing exactly that job for
`pearson_r`, and its docstring spells out the argument in words that are true
of κ verbatim: an unguarded non-finite value "renders it as a confidently-wrong
'very strong' correlation."

For κ the rendering is worse, because `_interpret_kappa` is a ladder of `<`
comparisons and every comparison against `NaN` is `False`. A `NaN` rating falls
all the way through to the final branch and comes out labelled **"almost
perfect"**. Rendered firsthand, the report reads:

```
- result: **FAIL**

| metric | value | interpretation |
|--------|-------|----------------|
| Cohen's κ (binarized at 0.5) | nan | almost perfect |
```

That is `docs/calibration_report.md`, the file D-005 gates CI on. A report
that says FAIL and "almost perfect" in the same table is worse than one that
refuses to render.

The docstring's "on a binary scale" turned out to be load-bearing rather than
decorative: `pe = a_pos*b_pos + (1-a_pos)*(1-b_pos)` is a chance-agreement
*probability* only when every element is in `{0, 1}`. Rather than hand-pick
variants, I brute-forced the element domain `{-1,0,1,2,3}` at n=2 and n=3 and
found 8088 input pairs whose κ is `NaN` or outside `[-1, 1]`. The extreme is
`cohens_kappa([3,3,0], [1,0,1]) == -9007199254740991.0`, but the dangerous set
is the quiet one — `[0,2,0,2]` vs `[0,1,0,1]` returns `0.0` and `[0.5,0.5]` vs
`[0,1]` returns `-1.0`. Both sit comfortably inside κ's real range and read as
ordinary calibration results. Nothing downstream could notice.

A second, sharper half fell out of the same reading. `render_report` computes
`result.cohens_kappa >= threshold_kappa` and has a five-line guard rejecting a
non-finite or out-of-range `threshold_kappa`, justified in its docstring by
"finite values outside that range cannot ever match ... so the gate is silently
broken." Every word of that is equally true of the *left* operand, which was
unvalidated — and since `CalibrationResult` is a public export, that is the
path the `NaN` report above was produced through. The general lens: when a
guard exists to protect a comparison, check whether it covers both sides.

One judgment call is worth flagging because it narrows working behaviour.
`cohens_kappa([True, False], [1, 0])` returned a correct `1.0` and now raises.
I took that anyway so the module holds one opinion about `True` instead of
three — `binarize` and `_require_finite_numbers` already reject it, and
`calibrate` feeds all three from the same rows. The error message names the fix
and the test is called `test_bool_is_rejected_even_though_it_returned_the_right_answer`,
so if JT disagrees the change is one line and obvious.

Neither gap is reachable from inside the repo today: `calibrate` feeds
`cohens_kappa` guarded `binarize` output. That is the same standing as the two
guards merged in #203, and the same reason applies — the names are in
`eval_harness.__all__`, other portfolio repos import this one as a library, and
`docs/architecture.md` names the math as the reusable part.

27 tests, every assertion anchored to a value measured on the pre-fix tree
rather than to an exception type. Reverting only the four behavioural lines —
keeping the new symbols so collection still works — turns 22 of them red.

## 2026-08-20 — the diff baseline followed insertion order (#206)

All four `ORDER BY` sites in `eval_harness/runs.py` sorted on `started_at`
alone. `utc_now_iso()` has one-second resolution, so the tie is not a corner
case — it is what consecutive runs normally produce. Measured: one distinct
value across 2000 back-to-back calls, and six consecutive real `run_suite()`
calls all landing on a single second. Among tied rows SQLite's order is
implementation-defined, and it tracked insertion order.

What led me there was `load_baseline`'s own docstring. It already names the
hazard — it cites the "1-second-resolution `started_at`" as the reason
`exclude_run_id` exists. That guard closes the half where the *current* run is
the collider. Two *prior* runs sharing a timestamp still tied. A stated reason
is a test case, and the question to ask is which half of it is actually covered.

The consequence is the artifact CI posts on a PR. Two prior runs at one second
scoring 0.90 and 0.30, against a current run of 0.60:

    good written first -> baseline 0.30, mean_delta +0.30, nothing flagged
    bad  written first -> baseline 0.90, mean_delta -0.30, every row flagged

A clean pass or a regression, same three runs, decided by write order.

`list_runs` was the sharper half. `--limit` did not merely reorder the output,
it changed which runs appeared: over all six insertion permutations of three
tied runs, `limit=2` returned three different *sets*. A run silently vanished
from the operator's history. Reordering output is cosmetic; dropping a row is
not — so the test asserts on membership at the limit boundary, not just order.

The tiebreak is `run_id`, the primary key: unique, total, and *content* rather
than a position. A `rowid` tiebreak would make the result independent of the
query plan but not of the insertion order, which is the actual defect — the
same distinction that came out of agent-orchestration-platform#120 earlier in
this run. The repo already does this job properly one module over: `dataset.py`
sorts its tag inventory on `(-count, name)`.

I left `utc_now_iso()` alone, and measured why. Sub-second and whole-second
stamps do not lexicographically interleave — `"...T07:17:08.123456Z" <
"...T07:17:08Z"` is `True`, because `.` sorts before `Z` — so switching the
format would make a newer run sort *before* an older one already on disk. That
needs its own issue and a migration story, and it is not a prerequisite for a
total order.

One honest limitation, stated in the docstring rather than left for the reader
to infer: a `run_id` tiebreak makes the order a pure function of the stored
data. It does not recover which tied run truly ran last, since `run_id` is a
random UUID. Determinism is the property being fixed.

**Why this work, this session:** the static `priority:high` queue was globally
empty again, so the issue came out of a firsthand probe of the read/write and
ordering seams in this repo.

**Open questions / blockers:** none. `#177` (calibration doc table) still needs
the maintainer's intended per-group breakdown.

**Next session:** sub-second `started_at` with a migration story is the natural
follow-up, but it is a stored-format change and wants JT's call on the
compatibility question.

---

## 2026-08-21 — drift reports that changed their mind when you reordered the file (#208)

`compute_drift` is the function that decides whether production traffic has
moved far enough from the golden set to fail CI. It turned out not to be a
function of the corpora at all — it was a function of the corpora *and the order
the lines happened to be in*.

The tell was in a docstring. `_kmeans` said "stride-init for determinism," and
that claim is true only if the input order is fixed. It isn't: the drift CLI
reads its corpora from JSONL files, and shuffling lines in a JSONL file is a
semantically null edit. So I shuffled one. Forty times, against one fixed
candidate set: ten different embedding scores from 0.0088 to 0.1414, a sixteen-
fold spread, and both verdicts — seventeen shuffles said `ok`, twenty-three said
`drifted`, for byte-identical corpora.

What made this more than a one-line fix is that three separate things in that
function read the input order. The stride init picked its seeds by position.
The assignment loop settled a cosine tie by taking whichever centroid it met
first. And the centroid update accumulated with `+=` — float addition isn't
associative, so summing the same numbers in a different order gives a different
answer in the last bits. That third one is the reason "just sort the seeds"
would have looked like a fix and not been one: a last-bit wobble in a centroid
carries into the next assignment round, and can push an input across a cluster
boundary, which is a whole-bucket change in the histogram the divergence is
computed over. So rather than tiebreak three sites, the fix canonicalizes the
processing order once at the top of the function and maps the assignments back
to the caller's indexing on the way out. That map-back got its own test, because
`compute_drift` throws the assignments away and would never have caught a
regression in it.

There was a second, sharper defect alongside it. The "representative examples" —
the inputs that look least like anything in the golden set — were sorted on
distance alone and then truncated to five. Sorting is stable, so tied inputs
were ranked by where they sat in the file, and the truncation turned that into a
difference in *membership*: six tied candidates contesting five slots produced
six different five-element sets over sixty shuffles. This is the same shape as
the run-history bug fixed last session one module over, and the lesson repeats:
at a truncation boundary, an untiebroken sort doesn't reorder the output, it
changes what's in it.

Ties here aren't a corner case. `hash_embed` sums per-token vectors, so it's a
bag of tokens: duplicate inputs embed identically, and duplicates are the normal
condition of a production traffic sample. The argument for reachability comes
straight out of the embedder's own algebra.

One published number moved. The README quotes the drift example's output, and
the repo's doc-lock test went red on `embedding=0.156`. The deterministic result
on the same committed fixtures is `0.147`. Nothing was regenerated to make the
build pass — the lock caught a real number changing, which is exactly what it's
for, and its failure message says so itself: source is the truth.

I left one thing alone deliberately, and filed it as #210. A text with no
alphanumeric tokens — an empty string, punctuation, an emoji — embeds to the
zero vector, and the zero vector's cosine with every centroid is exactly zero.
So it scores a distance of 1.000: maximal novelty. A genuinely novel request
measured 0.647. Put five emoji and one real novel request in a candidate set and
the real one is surfaced zero times out of forty; the punctuation takes every
slot. That's the same class as two other fixes this month — a value standing in
for "not measurable" that happens to sit at an end of the scale doesn't abstain,
it ranks — but the remedy here is a genuine design choice between excluding
these inputs, rejecting them, or reporting them as their own category, and there
is a knock-on question about them all piling into cluster zero and skewing the
histogram. That deserves a deliberate call, not a drive-by.

Cluster seeding quality is also untouched, and worth naming: a stride over a
sorted list is still weak k-means initialization, and when `k` is more than half
of `n` the stride collapses to 1 and it's simply the first `k` vectors.
Determinism was the defect. Better seeding is a different argument that would
move already-published numbers on its own merits.

---

## 2026-08-24 — Issue #210: a token-less input is uncomparable, not maximally distant (D-017)

**What got done.** `hash_embed` returns the all-zero vector for any input with
no alphanumeric tokens — an empty string, punctuation, an emoji run, whitespace
— and `_cosine` of the zero vector with any centroid is exactly `0.0`. Nothing
in `drift.py` distinguished that from a *genuine* cosine of `0.0`, so a
content-free input scored a distance of `1.000`, the ceiling of the range, and
outranked every input with real content. Because `representative_examples` is
sorted and then *truncated*, that did not merely rank wrongly, it evicted:

```
golden = 6 billing + 6 shipping utterances, cluster_k=4
candidates = 4 real + 6 token-less, n_representative_examples=5
  -> ['', ' \n\t ', '!!!', '---', '???']     0 of the 4 real inputs surfaced
```

The same tie corrupted the histogram the embedding JSD is computed over.
`_assign` starts at `best_sim = -2.0` and every centroid ties at `0.0`, so the
first one always wins and every token-less input piles into cluster 0:

```
4 real candidates              emb JSD 0.1909   histogram (1, 3, 0, 0)
the same 4 + 6 token-less      emb JSD 0.3122   histogram (7, 3, 0, 0)
```

Six inputs carrying no information moved a published drift score by 0.12. One
`'!!!'` row on the *golden* side did the mirror thing — it seeded k-means from
the origin, moving the golden histogram to `(6, 5, 0, 2)` and the score from
0.1909 to 0.1432.

**The finding that wasn't in the issue.** A golden set in which *nothing* is
embeddable was accepted and reported `embedding drift_score=0.000, status="ok"`.
Every centroid is the zero vector, every candidate assigns to cluster 0, and the
two histograms come out identical — which is this module's encoding of "no
drift". A maximal false negative on the regression gate, produced by a baseline
that can measure nothing. That is the third instance of the class already fixed
in #91 (one-empty JSD) and #93 (the length-histogram open bucket), reached this
time through the embedder.

**The decision (D-017).** The remedy splits by side, because the two sides have
different economics. A golden set is *authored* — small, reviewed, fixable — so
one with nothing embeddable now raises. A candidate set is a *sampled production
traffic slice*, so a single emoji must not abort a 10,000-line drift run: those
inputs are counted in a new `DriftReport.n_uncomparable` field and excluded from
the cluster histograms and the example list. That split is what let the issue's
two competing remedies both be right, on the side each was right for. The length
and judge axes deliberately still see these inputs — a char count is truthful
and a judge can legitimately score them — and a test asserts it rather than
assuming it, because dropping them from every axis would trade one wrong number
for three.

Counting rather than silently dropping is the point of the field: "6 of 10
candidate inputs have no embeddable content" is itself a drift finding, and it
is rendered in the HTML report and named in the embedding axis's `detail`
string, not just left on the dataclass.

**Two things worth carrying forward.** First, `sum(cluster_counts) ==
ClusterStats.n` is now an invariant with a test — `n` is the *clustered* count,
not the input count, so `n_golden - n` is exactly the uncomparable count.
Excluding inputs without moving `n` would have made the two disagree silently,
which is the shape of defect this change exists to fix. Second, the tie-break
fixture added by #207 was built out of the very inputs this issue removes
(`["", "!!!", "...", "???", "———", "🎉🎉🎉"]` tie precisely *because* they all
embed to the zero vector). It has been rebuilt from the six permutations of one
three-token bag, which is the reachability argument `compute_drift`'s own
tie-break comment makes. A fixture that exercises a property via a degenerate
input stops exercising it the moment the degenerate input is fixed.

**Why this was prioritized.** Filed but not worked by the 2026-08-21 run, in the
priority-tier repo that sits first in the §8 build sequence, with a concrete
acceptance-criteria list and a measured reproduction already attached.

**Open questions.** Whether `hash_embed` itself should get a character n-gram
backoff so an emoji run embeds to *something* rather than to nothing. Deferred
deliberately: it would move every already-published number on every axis, and it
answers a different question than what the zero vector *means*.

**Tests.** 38 new (`tests/test_drift_uncomparable_inputs.py`), of which 14 fail
against a narrowed revert of the four behavioural hunks. Suite 872 → 910 green,
ruff clean, mypy clean.

## 2026-08-25 — `dataset.py` no longer accepts records it cannot write back (#213)

**What got done.** `Dataset.dump_jsonl`'s docstring promised that `load → dump →
re-load` is byte-stable "for any well-formed input, which is what makes round-trip
identity testable." That was prose, and the repo had never actually tested it over
a table — only over two hand-built happy rows. Running a 19-row variant table
through it broke the claim twice. A non-finite number anywhere on a record (most
plausibly inside the free-form `provenance` object) came back out as a bare
`NaN`/`Infinity` token, which is not JSON; and a lone surrogate — legal JSON escape
syntax that Python decodes — loaded clean and then killed the writer with
`UnicodeEncodeError`. Both files passed `eval-harness validate` with `findings=0`.
One iterative record walk in `_validate_record`, the single choke point `load_jsonl`
and `validate_dataset` both route through, closes both.

**Why this was prioritized.** No `priority:high` issue existed anywhere in the
portfolio, so the target was found firsthand in the priority-tier repo that sits
first in the §8 build sequence. `dataset.py` owns the repo's primary artifact — the
golden-dataset format every other subcommand, the pytest plugin, and downstream
repos read.

**The detail that makes it a real finding.** It is not enough that the emitted line
is invalid JSON; what matters is what consumers *do* with it. Browser `JSON.parse`
rejects it outright, which is survivable. `jq` 1.7.1 parses it **silently**, turning
`Infinity` into `1.7976931348623157e+308` and `NaN` into `null`, with no error and
no exit code — so a pipeline step that shells out to `jq` gets a plausible wrong
number instead of a failure.

**Not a new policy.** `runner.py` already enforces this exact finiteness contract on
every numeric field it loads (#42, #185, #204), and its comment states the rationale
verbatim. `calibration.py` gets it for free, because `human_score` is range-checked
and `0.0 <= nan <= 1.0` is False. Of the sites the rule applies to, `dataset.py`'s
`provenance` was the one that disagreed — and the only one behind a canonical writer.

**Open questions.** None for this issue. `calibration.py`'s `provenance` is
unguarded too, but that module has no canonical writer, so the egress this fix is
about does not exist there.

**Tests.** 35 new (`tests/test_dataset_representability.py`) — a 15-row ACCEPT table
and an 8-row REJECT table. Disabling the guard turns every REJECT row red and leaves
every ACCEPT row green; the ACCEPT half is the anti-vacuous control, since a check
written too broadly would turn the REJECT rows green while quietly breaking real
datasets. Suite 865 → 900 green, ruff clean, mypy clean.

## 2026-08-26 — the same byte either killed the run or vanished (#215)

**What got done.** `#213`, shipped hours earlier, taught the *dataset* seam that
a string with no UTF-8 encoding is not well-formed, because `dump_jsonl` cannot
emit it. `drift` reads through a different loader and writes through a different
writer, and got neither half. `compute_drift` now rejects an unencodable input
on both sides, and the detection lives once in `io_utils.find_unencodable`,
shared with the dataset check.

**The lens was the previous fix's own rationale.** `#213` argued for itself by
naming where the bad input comes from — "they reach traffic samples from broken
UTF-16 handling upstream". Drift detection *is* the traffic-sample consumer. It
was the one place the rule was argued for and not applied. When a fix justifies
itself by naming a producer, go read that producer.

**Four outcomes for one byte, decided by position rather than by badness.**
`render_html` puts raw input text in exactly one place — `html.escape(r.text)`
truncated to 200 characters, over `representative_examples`. So a lone surrogate
crashed the run only if the JSD ranking picked its row *and* it sat below
character 200. On a highly-distant candidate row it died at exit 1 with a raw
traceback. On a near-duplicate of a golden row it was ranked out of the top-N and
the report was written with that row simply absent. At character 240 the `[:200]`
slice dropped it. In the golden set it was never rendered at all. When a crash
depends on a ranking or a truncation, the absence of a crash proves nothing.

**The exit code is what makes it a contract bug.** `UnicodeEncodeError`
subclasses `ValueError`, not `OSError`, so the write seam's `except OSError`
could never have caught it, and it escaped at exit **1** — which in this CLI
means *findings*. A gate treating 1 as "drift detected, alert the team" and 2 as
"infrastructure error, retry" was told there was drift when no report existed.

**Choosing the choke point meant counting the roads.** The obvious fix was the
loader, but the README ships a library snippet — `compute_drift(...)` then
`write_text(render_drift_html(report))` — that has no loader. `compute_drift` is
the one function both roads pass through, it was already this module's
input-contract choke point, and putting the check there landed it inside
`drift.cli`'s existing `except ValueError`, so exit 2 came for free with no new
catch.

**Why this needed a decision (D-018).** D-017 deliberately lets token-less
candidate rows through — one emoji must not abort a 10k-line traffic slice — and
it would have been easy to extend that here. It doesn't transfer: D-017 is about
*embeddability*, and a token-less row can still be written to the report. This
one cannot be written down at all. Dropping it instead would deflate
`n_candidate` and both histograms with no diagnostic, the same false-negative
class as #91 and #93.

**A plan correction.** The plan said "README impact: none expected". Wrong — the
paragraph immediately above the new rule ends "a candidate sample is production
traffic, so one emoji there is counted, not fatal (D-017)", which now reads as a
blanket promise. A new exception to a documented leniency has to land next to the
leniency.

**Measured and deliberately not filed.** `load_calibration` admits surrogates,
but every CLI writer it feeds uses `json.dumps` at the default
`ensure_ascii=True`, which escapes them back to ASCII. `dump_jsonl` is the only
writer in the package using `ensure_ascii=False`, and #213 already guards it. The
`runs.py` SQLite `INSERT` does raise on a surrogate, but its only text source is
judge output from the API rather than an operator-supplied file, so reachability
needs its own measurement — noted, not filed as padding.

**Tests.** 55 new. Neutering the drift guard turns 25 red with no control row
affected; neutering the shared helper turns 42 red across *both* this file and
`test_dataset_representability.py` — that second number is the one that proves
the definition is really single. Suite 945 → 1000 green, ruff and mypy clean.

## 2026-08-27 — #217: a calibration row that cannot be written down

`#213` taught the golden-dataset loader to reject a record the canonical writer
cannot emit; `#215` taught `drift.compute_drift` the same. The grid for "who
else" was sitting in `io_utils`' own module docstring, which enumerates four
writer families. Two had the guard. The calibration loader and the CLI write
seam did not.

The sharp part is not the crash, it is the pre-flight. `validate_calibration`
exists, in its own words, so an operator "can fix every issue before
`eval-harness calibrate` spends judge tokens". On a three-row file that is pure
ASCII on disk — the surrogate is the six-character escape `\ud800` — it reported
`ok: rows=3 valid=3 findings=0`. Then the whole set was judged, and the report
write died with a raw `UnicodeEncodeError` at exit 1. Exit 1 on `calibrate` is
the "Cohen's κ below threshold" outcome, so the crash and the legitimate finding
were the same signal, and the money was already spent. `calibrate` now exits 2 at
the load seam, before the backend is even constructed.

The write seam was the other half. `_write_output` was added precisely so no
`--out` site calls `atomic_write_text` bare. `atomic_write_text` raises exactly
two things and it caught one: `UnicodeEncodeError` is a `ValueError`, not an
`OSError`. `_run_validate` already carries the matching arm on the *read* side,
with a comment spelling out the same reasoning. Reachable with no judge and no
API key at all, through the run-JSON artifact the Action uploads and downloads.

The record walk moved to `io_utils.find_unrepresentable`, so the two record-level
sites share one detector while each still phrases its own consequence. Its
`kinds` parameter is load-bearing rather than decorative: `dataset` enforces the
non-finite axis because `dump_jsonl` re-emits the record, and calibration does
not, because nothing writes a calibration record back out. A rejection with no
consequence to name is how a guard drifts away from the harm it was written for,
so the absence is pinned by its own test instead of left to a comment.

And a lesson that cost real time: writing *about* a lone surrogate is how you
ship one. A bare escape inside a non-raw docstring is not six characters after
compilation, it is a real unpaired surrogate. Where it lands decides how it
fails — `compile()` refuses a docstring outright, but compiles an assignment, a
`return` literal, a dict value or an f-string piece and silently carries the
surrogate into the module. The bytes on disk catch neither half; the file is
valid UTF-8 either way. So the new lock walks the compiled constants of every
package module and every test module, and the package now satisfies in its own
source the rule it enforces on its inputs.


## 2026-08-27 (correction) - #217: I pinned an interpreter property as if it were a code property

The PR said "1099 passed". That was true on Python 3.14, which is what my local
venv runs, and CI runs 3.11 and 3.12. Four of seven jobs went red.

The cause was worth the trip. `test_the_docstring_half_is_caught` asserted that
`compile()` refuses a docstring containing a lone surrogate. That is not a
property of the code being tested; it is a property of the interpreter. On 3.14,
`compile()` raises for module, function and class docstrings. On 3.11 and 3.12 it
raises for nothing at all - every literal position compiles cleanly and silently
carries a real unpaired surrogate into the module.

Which means the "loud half / silent half" matrix in the PR body was measured on
one interpreter and stated unconditionally, and on the versions CI actually runs
there is no loud half. Both of the slips that motivated writing the lock in the
first place would have shipped straight through CI rather than crashing at
import. The lock is worth more than the PR claimed, not less.

The fix is to assert the outcome rather than the road: a surrogate-bearing
literal is caught, and which arm catches it - the compile refusal or the constant
walk - is an interpreter detail. Whenever a test names a mechanism, the question
is whether the mechanism or the result is the contract.

Two things I should have done. My own notes carry a rule about host-environment
assertions, and interpreter version belongs on that list next to clock, CPU and
filesystem. And I had merged a PR this same morning whose design comment says, in
so many words, that a guarantee cannot be conditional on which Python is running
it - then wrote a test that was. Checking the CI matrix before probing language
behaviour would have cost thirty seconds.

I also nearly mis-blamed my own diff: my local 3.11 fails a different test file,
and stashing and re-running on `main` showed it fails there too - a stale pytest
in that interpreter, nothing to do with the change.

## 2026-08-28 - issue #218: the judge seam translated exactly one of its exceptions

The issue reported that `JudgeParseError` escapes `calibrate` as a raw traceback at
exit 1 - the code that means "Cohen's kappa below threshold" - so a judge that
answered in the wrong format was reported to CI as a calibration failure. It also
asked for the answer as a grid rather than a list: which judge-layer exceptions can
reach each subcommand's top frame, and which of those each subcommand translates.

Building that grid before planning is what made the fix bigger than the issue.
`run` has the identical gap, and the parse error is not the only escapee. Only two
subcommands ever construct a judge, and across nine failure modes exactly one -
`JudgeAuthError`, which got an explicit arm in #194 - was translated. Everything
else, including an `ImportError` from an install without the optional `judge`
extra, exited 1 with a stack trace. On these two paths that is not merely untidy:
exit 1 already means "a row regressed" or "the judge is no longer calibrated", so
an operational failure was being answered as a quality result.

Two comments in the repo had already reasoned about the exception they then let
escape. One calls the minimal-install `ImportError` a break of the exit-code
contract and handles it only on the path where the backend is never built. The
other validates the dataset first precisely so that `ImportError` cannot mask a
dataset error - it ordered the code around the exception and never translated it.
That pattern, where a fix's own wording points at the site it missed, is the third
run in a row it has paid.

The sharper find was a green test asserting the fix in prose. It says subclassing
`ValueError` is "the property keeping the CLI's exit-2 translation working without
a new arm", and neither judge seam has ever caught the broad `ValueError`. The test
passes because it only checks the class relationship; the CLI behaviour it narrates
was never true. The same claim had spread by citation to two more places, each
naming the broken case as its precedent. All three now describe the mechanism that
actually holds, which is an explicit `except` arm and nothing else.

Shipped: parse errors and the construction `ImportError` translated to exit 2 at
both seams, the two judge loops re-raising with the failing row's id so the message
names the site and not just the symptom, and the grid pinned as a test - including
the clean baseline, so the table cannot pass vacuously, and the rows I deliberately
did not change. Those are remote backend failures and bugs in a caller's own
`Backend`; catching them would need `except Exception`, which turns someone else's
real bug into a usage error. That is issue #220, and pinning the current behaviour
means it has to edit the test on purpose.

Two process notes worth keeping. My anti-vacuous probe grepped pytest's tail for
"N failed" and read a collection error as zero failures - reverting the arm also
removed the import - which is a trap my own notes already warn about; grep the
summary line. And a stash-plus-restore loop nearly lost one file's edit, because I
had backed up three of the four files I touched. Diffing the stash against the
working tree before dropping it is what caught it.

## 2026-08-31 — Issue #222: the plugin's failure-context hook never fired
**Duration:** ~18 min · **Branch:** `session/2026-08-31-0711-issue-222`

- `pytest_runtest_makereport`'s docstring promised that when something other than the threshold assertion raised — a judge timeout, a parse error, an answer-source failure — "the row id and the response are still surfaced". Ran it: it surfaced nothing, on all three. Three independent causes, each sufficient on its own. It returned unless the failure was in the `call` phase, but the autouse `_ensure_judge_score_runs` fixture pulls `judge_score` via `getfixturevalue`, so the answer source and the judge always run in **setup**. The row, response and score were stashed only after *both* calls returned, so the failure paths had nothing to read — a judge failure discarded a response it had already computed. And the block it built went to `item._eval_failure_extra`, whose named consumer `pytest_runtest_logreport` had an empty body.
- Fixed all three: each value is stashed the moment it becomes known, the hook handles setup and call, and the block is attached with `longrepr.addsection` — not `report.sections`, which is the captured-output channel and gets filtered by `--show-capture=no`, a common CI flag that would have quietly restored the bug. There's a test pinning that. The threshold path is unchanged and suppressed from the new section, keyed off a flag set at the raise site rather than off `AssertionError`, because a user's own `assert` in the body is an `AssertionError` too and should get the block.
- 7 new tests, 1128 → 1136 green. Each of the four reverts (phase widening, stash ordering, write-only stash, threshold suppression) turns a distinct subset red.

**Why this work, this session:** all three pre-existing open issues in this repo are gated on a JT decision (#177 needs the maintainer's intended calibration breakdown; #212 and #220 each need a recorded contract decision before an arm can be written), so the session hunted instead. `pytest_plugin.py` is 304 lines with essentially no prior issue traffic while `drift`, `cli`, `judge` and `comment` each carry 50+ — the module nobody has filed against is the unread one, not the correct one.

**Open questions / blockers:** none for this issue. A follow-up (#223) is filed and deferred: an eval-marked test with a no-arg body isn't parametrized at all and dies on `fixture 'eval_row' not found`. It needs a small contract decision (illegal, or supported) rather than a drive-by.

**Next session:** #223 if a decision is taken; otherwise the repo's backlog stays JT-gated.

## 2026-09-01 — Issue #223: an eval body that doesn't name `eval_row`
**Branch:** `session/2026-09-01-0710-issue-223`

- The pytest plugin only parametrized `eval_row` when the test body already
  named it, so the marker's own promise — one item per dataset row, "regardless
  of body signature" — was false for anything else. The issue reported it as a
  no-arg-body problem; a six-shape variant table run through `pytester` showed
  the real rule is "`eval_row` never reached the fixture closure", which also
  breaks `def test(tmp_path)` and `def test(**kwargs)`. All three collected one
  unparametrized item and then died in setup with a message naming the plugin's
  internals rather than anything the user wrote.
- Fixed by widening the closure before parametrizing, so every shape now
  collects one item per row, keyed by row id, and is scored by the judge.
  Recorded as D-019 — the issue had leaned the other way (fail at collection),
  on the grounds that always parametrizing "needs care"; measuring it showed it
  works on both ends of the supported pytest range, so the contract got wider
  instead of the API getting narrower.
- The variant table ships with an arm that guards the table itself: if someone
  trims it back to the shapes that always worked, that arm goes red rather than
  the suite quietly covering nothing.

**Why this work, this session:** #223 was split out of #222 last run and
deferred rather than ridden along; it was the only unblocked, non-decision-
revisit issue in the repo, and its `priority:low` label was a scoping judgement,
not a severity one.

**Open questions / blockers:** none.

**Next session:** #220 (judge-seam remote-failure contract) still needs a
written decision before it can be worked.

## 2026-09-02 — #226: the temp-name byte budget was counting the wrong bytes

`io_utils._cap_base_for_temp` shortens a destination's basename before it goes
into the temp filename `.<base>.<random>.tmp`, so a name already close to
NAME_MAX doesn't push the temp name over the 255-byte limit. Its comment states
the rule plainly — "Budget is in BYTES (NAME_MAX is a byte limit)" — and that
sentence is true. The code underneath it counted `base.encode("utf-8")`, which
is a *different* set of bytes from the ones NAME_MAX limits.

The two counts agree for every name that is valid UTF-8, which is why this sat
here unnoticed. They disagree for the rest by raising. On POSIX, Python decodes
path bytes — and `sys.argv` — with the `surrogateescape` handler, so a byte
that isn't valid UTF-8 arrives as a lone surrogate in the U+DC80–U+DCFF range,
and strict UTF-8 encoding refuses to encode it. `--output $'report\xff.html'`
was enough: the cap raised `UnicodeEncodeError` before it ever got as far as
asking how long the name was.

What made this worth fixing rather than shrugging at is the exception *class*.
On the CI and Action runner (ext4, which accepts any non-NUL byte in a
filename) the write would have gone through fine. On macOS it fails either way,
but a plain `Path.write_text` of that target raises `OSError [Errno 92]
Illegal byte sequence` — which is what every write seam in this package is
written to catch. `drift --output` catches `OSError` only, so it turned into a
raw traceback at exit 1 and broke the documented `0 = clean / 1 = findings /
2 = I/O or usage error` contract. `cli._write_output` *did* catch it, through
the `UnicodeEncodeError` arm added in #217 — and then told the operator their
rendered output wasn't encodable as UTF-8, sending them to look at their
dataset over a byte in the filename they had typed. A correct catch with the
wrong diagnosis is worse than no catch.

The fix is one line: measure with `os.fsencode`, the filesystem encoding
together with its own error handler, which is exactly what the kernel receives
and what NAME_MAX counts. It returns the identical number for every valid-UTF-8
name, so no name that worked before changes budget, and it never raises —
`surrogateescape` on POSIX, `surrogatepass` on Windows.

`cli._write_output`'s docstring says "`atomic_write_text` raises exactly two
things". That enumeration counts *causes*, and both of its arms are about
content. The cap had quietly added a third cause wearing the second arm's
class. Fixing the measurement makes the enumeration true again, which is better
than adding a third arm — and I deliberately did not widen `drift.cli` to catch
`UnicodeEncodeError`, because once the measurement is right I can't drive that
path: `render_html` doesn't interpolate the input paths (checked), and
`compute_drift` rejects unencodable content at the door (#215). An arm I can't
make fire is an unfalsifiable guard.

**Testing was harder than the fix, for one reason:** ext4 and APFS give
different, both-correct answers. Asserting the write succeeds is a Linux-only
test; asserting it fails is a macOS-only test. The property that holds on both
is "if it fails, it fails as an `OSError`" — assert the class, not the outcome.
The pure-function half of the coverage is a variant table over the real
population: short and long, crossed with pure-ASCII, multibyte, surrogate-
bearing and mixed. Each row asserts the capped name is a character-boundary
prefix, within budget, and *maximal* — that last one exists because a cap
returning the empty string for everything satisfies the first two.

Reverting the single measurement line turns 9 of the 15 new assertions red and
leaves the 6 encodable-name controls green.

**Why this work, this session:** picked by counting open issues per module —
`io_utils.py` had 4 mentions across the whole issue history against 40–60 for
`cli`, `judge` and `drift`. The least-discussed module is the one nobody has
read.

**Open questions / blockers:** none.

**Next session:** the identical `_cap_base_for_temp` body is in eight sibling
repos (`llm-cost-optimizer`, `rag-production-kit`, `chunking-strategies-lab`,
`prompt-regression-suite`, `embedding-model-shootout`, `vector-search-at-scale`,
`python-async-llm-pipelines`, and `mcp-server-cookbook`'s `filesystem-sandbox-py`).
Each needs its own issue: the fix is the same one line, but the write-seam
callers and the exit-code consequence differ per repo.

## 2026-09-03 — #228: `suite` was the one field the delta parser never type-checked

`DeltaReport.from_json` reads a delta-JSON artifact — the thing
`diff-json --format json` writes and the CI Action feeds back to
`eval-harness comment`. Its contract is deliberately two-sided: permissive
about *presence* (its docstring says "no required fields at the top level —
every field has a documented default") and strict about *type*, because the
renderers downstream are not defensive and `cli._run_comment` calls them
**outside** its exit-2 `try`.

Every field it reads is validated. `threshold_drop` must be a finite number.
`summary` must be an object; `mean_delta` finite; the six `n_*` counts
int-coercible. `rows` must be an array; each row an object; each
`example_id` a non-empty string; each `status` a string; each score finite.
`current_run_id` and `baseline_run_id` must be strings. That is eleven checks
accumulated over #42, #89, #116, #120, #150, #160 and #190 — and `suite`, the
twelfth field, had none at all.

So `{"suite": null}` in a delta artifact reached
`md_code_span(report.suite)` and died with
`AttributeError: 'NoneType' object has no attribute 'replace'` — not a
`ValueError`, not a `KeyError`, so nothing in `_run_comment` caught it, and the
CLI exited 1 with a traceback instead of the documented exit 2.

**The guard that describes this bug already exists, one level down.** The
`status` check inside `RowDelta.from_json` explains itself like this: `status`
is "a free-form string that lands in two renderers", and a non-string "would
raise a raw AttributeError (`md_table_cell(...).replace`) ... at exit 1,
breaking the exit-2 contract the comment path honors". Every clause is true of
`suite` one level up — it is free-form, operator-chosen, and it lands in
`comment.render_delta_markdown` and in `runner.render_delta_ascii`.

The two renderers fail *differently*, which is why the guard belongs at the
parse boundary and not in either of them. `md_code_span` calls `.replace` on
the value, so markdown crashes loudly. `render_delta_ascii` interpolates with a
plain `{}`, so it does not crash at all — it prints
`# delta aaaaaaaa vs bbbbbbbb (suite=None, threshold_drop=0.05)`, a header
stating the suite is literally named `None`. Both are public API. A fix in
`comment.py` would have closed the visible half and made the invisible half
permanent.

I built and ran the two plausible wrong fixes before settling. Coercing with
`str(...)` stops the traceback and exits 0 with a heading reading `None` —
it passes any test that only asserts "does not crash". Rejecting `None`
specifically stops that one case and lets `3`, `1.5`, `True`, `["a"]` and
`{"a": 1}` through. Asserting the exit *code*, over a variant table that
includes those five, is what separates the real fix from both. `True` is in
the table on purpose: `bool` is an `int` subclass and looks string-ish to a
sloppy guard, but `isinstance(True, str)` is False and the renderers break on
it exactly like `None` does.

The last test in the new file discovers `DeltaReport`'s `str`-annotated fields
from the dataclass instead of listing them, because hand-listing is precisely
how `suite` was missed: the run-id guard enumerated two of the three
`.get`-with-default string fields and read like a survey of all of them. It
carries a floor assertion — at least three fields found, `suite` among them —
because a discovery helper that matches nothing collects zero parametrized
cases and passes silently.

**Next session:** the remaining open issues here (#220, #212, #177) are a
contract decision, a `priority:low` enhancement, and a doc question needing
JT's intended breakdown.

## 2026-09-04 — Issue #230: `RowDelta.flagged` accepted any JSON value
**Branch:** `session/2026-09-04-0709-issue-230` · **PR:** #232

`RowDelta.from_json` read `flagged` with a bare `payload.get("flagged", False)`
and no type check — the last field on the row shape without one, and the
row-level sibling of the `suite` gap closed last session in #228.

What made it the last one left is that it fails differently from its
neighbours. A non-string `example_id` or `status` crashes a renderer, so it
announces itself as a traceback. `flagged` is read only by *truthiness* — in
the markdown table cell, in the ascii row, and in `regressed_ids` — so a
non-bool is read successfully, as the wrong answer, at exit 0. Before writing
any code I reproduced it: a delta artifact whose row carries `"flagged":
"false"` (the shape a shell-templated CI step produces, since every JSON string
is truthy) posts a `:warning:` on an `unchanged` row underneath a summary line
reading `flagged 0 · regressed 0 · unchanged 1`. The two halves of one PR
comment contradict each other, and the unvalidated half is the one a reviewer
sees.

The issue named one direction; there are two. A truthy non-bool invents a flag;
a falsy one — `0`, `""`, `[]`, or a present explicit `null` — suppresses a real
one. Both are now rejected as the `ValueError` the comment path translates to a
clean exit 2.

The fix is one `isinstance(bool)` check, and the work was in ruling out three
neighbours that all look right. `bool(payload.get(...))` makes the field's type
correct and fixes nothing, because `bool("false")` is `True` — it launders the
issue's own reproducer into a flag. `isinstance(v, int)` reads as correct
precisely because `isinstance(True, int)` is `True` in Python, so it passes for
every legitimate value while still accepting a raw `1`/`0` the writer can never
emit. And rejecting only `str` closes the issue's title exactly while leaving
`1`, `[0]` and `{"x": 1}` inventing flags. All three are built and run in the
test file; the separating inputs are `1` and `0`.

Honest severity, since the issue asked: the CLI's non-zero exit is *not*
affected — it gates on `summary["n_flagged"]`, which `_require_int` already
validates. This was silently-wrong output plus a phantom id in the public
`regressed_ids` property, not a wrong gate. I enumerated that property's
consumers rather than assuming.

A portfolio-wide grep for the same pattern came back with exactly one hit: the
line fixed here.

## 2026-09-07 — Issue #220: a remote judge failure is not a quality result
**Duration:** ~18 min · **Branch:** `session/2026-09-07-0710-issue-220`

- Closed the last two rows of the judge seam's exit-code grid. A non-transient
  400 from the remote, and a transient failure that outlasted `retry_call`'s
  budget, both escaped `run` and `calibrate` as a raw traceback at exit 1 — the
  code that on those two subcommands already means "a row dropped past
  `--threshold-drop`" and "Cohen's κ below threshold". A 429 storm was being
  reported to CI as a quality regression. Both now exit 2, and the difference an
  operator acts on rides in the message.
- The mechanism is `is_backend_failure`, a third duck-typed, import-free sibling
  of `is_transient_error` / `is_auth_error`. It asks a provenance question —
  "did this come back over the wire?" — rather than a severity one, which is how
  the fix avoided the `except Exception` the issue explicitly ruled out.
- **The grid test stayed green through the whole code change.** It was replacing
  `AnthropicBackend` wholesale at the `cli` seam, so its two `sdk-*` rows modelled
  our own remote backend raising a raw SDK error *past* `complete` — a shape
  production cannot produce, because the SDK raises it one layer down, inside the
  very frame the fix lives in. Its assertion also read
  `pytest.raises((_FakeStatusError, ValueError, TypeError))`, and
  `JudgeBackendError` is a `ValueError`, so the pin would have passed unchanged
  even if the fix had wrongly swallowed the caller-`Backend` rows too. Both rows
  now drive a real `AnthropicBackend` with a fake client.

**Why this work, this session:** #220 was the one open issue in this repo that
was a real piece of engineering rather than a maintainer question, and its
acceptance criteria named the decision, the mechanism constraint, and the tests
that had to be edited on purpose — a fully specified job.

**Open questions / blockers:** none. The alternative D-020 rejected (a distinct
exit 3 so CI could auto-retry a transient outage) is recorded with the evidence
that should reopen it: a consumer that actually wants to auto-retry.

**Next session:** #231 (`find_unrepresentable` raises a raw `AttributeError` on a
non-string dict key) is the remaining actionable issue here; #177 and #212 both
need JT's input rather than code.

## 2026-09-08 — Issue #234: the writer emitted files its own loader rejects
**Duration:** ~35 min · **Branch:** `session/2026-09-08-1420-issue-234`

- #213 stopped `load_jsonl` admitting values `dump_jsonl` cannot faithfully
  emit, and the writer's docstring claimed the seam was closed:
  "That guarantee is enforced, not merely asserted." `_validate_record` runs on
  the **load** path. `Example` is exported, is a frozen dataclass with no
  `__post_init__`, and a `Dataset` assembled in Python — the ordinary use of a
  reusable eval framework — never meets a loader.
- Measured on `main`, no loader involved: `provenance={"cost_usd": inf}` was
  written as a bare `Infinity` token and `load_jsonl` of the file *just
  written* raised `DatasetLoadError`; a lone surrogate raised a raw
  `UnicodeEncodeError` naming "position 94" of the serialized line and no
  record; `provenance={1: "one"}` was written `{"1": "one"}` **silently** and
  reloaded with the key changed from `int` to `str`.
- `dump_jsonl` now walks every record through the loader's own
  `_find_unrepresentable` before writing any bytes, and `find_unrepresentable`
  reports a non-`str` object key as a third finding kind instead of raising
  `AttributeError` (#231). Suite 1288 → 1444.
- **A true reason for an over-broad exclusion.** `dataset.py` says "Rejecting
  at load is the correct side of the seam. `dump_jsonl` could write with
  `errors="surrogatepass"`, but that puts invalid UTF-8 on disk." True — and it
  answers *how* the writer should handle a bad value, not *whether it is
  reachable with one*.
- **The enumeration counted the wrong unit, again.** `io_utils`' module comment
  listed four enforcement sites, and every member of that survey was an
  *ingress*: two loaders, a drift compute seam, a CLI backstop. Nothing in it
  asked whether the rule's own writer could be reached without passing one.
- **#231 was promoted by the fix itself.** It was filed `priority:low` because
  both call sites are fed `json.loads` output, whose keys are always `str`.
  That was true; routing the writer through the shared walk is what creates the
  third call site that is not. Check the low pile before wiring a new caller
  into a shared helper.
- **The green neighbour that taught the most**, for the second run running:
  copying the rules into the writer instead of sharing them passes all 19
  rejection rows, all 18 accept rows, every message assertion and the whole
  parity table. Only an AST check that `dump_jsonl` names the shared helper,
  and a count that each reason string is written once, separate it. That
  "written once" lock had to *parse* rather than grep — the module comment
  explaining the fix contains the same words.

**Why this work, this session:** llm-eval-harness is first in the build
sequence among the priority-tier repos past their freshness floor, its two
`priority:med` issues both need a maintainer decision, and the hunt started
where the freshest surface is — the PRs merged in this session's own Phase A.

**Open questions / blockers:** none.

**Next session:** #235 — the write path checks representability but not schema,
so `Example(id=123)` still writes an `id` `load_jsonl` refuses. The boundary is
pinned by a test rather than assumed.

## 2026-09-09 — Issue #235: the write path learned the schema, and the quiet rows were the point
**Duration:** ~62 min · **Branch:** `session/2026-09-09-0737-issue-235`

#234 put the representability rule on `dump_jsonl` and its docstring scoped the
schema out by name. `_validate_record` runs on the load path only, so a
`Dataset` assembled in Python wrote files `load_jsonl` refuses.

The issue named seven fields. Measuring found thirteen shapes across three
layers — per-field shape, the cross-record rules `load_jsonl` enforces in its
own loop (unique ids, one `dataset_version`, non-empty), and `Dataset.version`,
which belongs to no record at all. A write-side gap has as many layers as the
reader has loops.

Ten of the thirteen wrote a file the loader refuses, which a user at least
*sees*. Three round-tripped and were wrong, and those were worth the change:
`Example.to_dict()` does `list(self.tags)` and `dict(self.provenance)`, so
`tags="urgent"` became six single-character tags, a list `provenance` became
`{}`, and a `Dataset.version` that disagreed with its rows reloaded as the other
version.

That last fact settled the design. The obvious spelling is to check the record
`to_dict()` produced — and it passes eleven of the thirteen rows, because by the
time a string `tags` reaches the record it is already a well-formed list of six
strings. The check reads the `Example`'s attributes instead. Built and ran that
neighbour: seven red, exactly the two silent rows and their twins.

The other neighbour is the one this repo has now measured three runs running:
copy the rules into the writer rather than share them. It passes all thirteen
reject rows, all eight accept rows and both destination-untouched tables, and is
caught only by the two structural tests. A behavioural suite cannot distinguish
one definition from two identical ones — that is what the shape *is*.

Two details the extraction forced. `_validate_record` checks `tags` after the
`expected_outputs` item loop, so a record with both a bad tag and a bad item
reports the item; a single all-fields call would have re-ranked that diagnosis
with nothing failing, so the shared helper takes its field order as a parameter
and there is a named test for it. And the cross-record rules had to be an
accumulator rather than a function over the whole list, because `load_jsonl`
enforces them streaming — collecting first would change when it fails on a large
file and which line a later error reports.

**Why this work, this session:** the priority tier crossed its 18-hour floor and
this was the only one of the repo's three open issues that needed no maintainer
input (#177 needs the intended per-group breakdown, #212 needs a coordinate-space
decision and moves published numbers).

**Open questions / blockers:** none. D-022 records the reject-vs-overwrite fork.

**Next session:** #212 is the remaining substantive one here and it is genuinely
gated — it moves every already-published number on every axis.

---

## 2026-09-10 — the walk type-checked keys, not values (#238)

**Focus:** `io_utils.find_unrepresentable` — the record walk shared by both
loader sites and by `Dataset.dump_jsonl`.

**What got done.** #234 gave the walk a third finding kind, `NON_STRING_KEY`,
and its docstring explains why in a sentence worth reading twice: `json.dumps`
*coerces* an int/float/bool/None key to a string, and raises a raw `TypeError`
for any other key type. That sentence names two distinct harms — one silent,
one loud — and #234 closed both. For keys. The walk still looked at values
along only three *axes*: is this string encodable, is this float finite, is
this key a string. A value whose *type* was none of the five the walk branches
on fell straight through it.

So `provenance` — the one field this format documents as free-form
(`dict[str, Any]`), and therefore the one place an arbitrary Python object is
the ordinary input rather than an abuse — carried the identical pair of harms
with neither closed. Measured on `main` by building a `Dataset` in Python,
dumping it, and reloading with this package's own loader: a `tuple` was written
as a JSON array and came back a `list`, silently, with no error and a file that
validates clean; a `set`, `frozenset`, `bytes`, `bytearray`, `date`,
`mappingproxy`, `Decimal`, `complex` or plain object raised a bare `TypeError`
out of `json.dumps` naming no example, no id and no field, escaping every
caller's `except ValueError` exactly as #231's `AttributeError` and #235's did.

The tuple row is the one worth the change, and it is the reason this is a type
check and not the obvious `try: json.dumps(...) except TypeError`. A tuple
serializes without erroring. Nothing fires, the file validates, the line
reloads — and `load_jsonl(dump_jsonl(ds))` is no longer equal to `ds`, which is
the round-trip identity `dump_jsonl`'s own docstring exists to guarantee. Nor
is a tuple exotic in this dataclass: `Example.expected_outputs` and
`Example.tags` are both *declared as tuples*, so tuple-valued metadata is the
house idiom.

`UNSERIALIZABLE_TYPE` is the fourth axis, and the value-side twin of
`NON_STRING_KEY` down to the shape: one kind rather than two, with the type
name in `detail`, because the arm it mirrors already merges exactly that
coerce-or-crash pair. `tuple` sits deliberately outside the faithful set — it
serializes, but not faithfully, and D-022 already settled that a lossy write no
reader can detect is refused rather than performed. No new decision was needed;
this applies D-022 rather than revisiting it.

**The correction worth keeping.** Both plausible wrong fixes were built and
run. The `except TypeError` wrapper passes 9 of 14 rejected rows and is red on
exactly the five tuple-shaped ones — the entire point of the change. The other
neighbour, `type(v) in` instead of `isinstance`, I had already described in a
code comment as refusing *five* kinds of working input, on the reasoning that a
`Counter`, an `OrderedDict`, an `IntEnum`, a `str` subclass and a `list`
subclass all satisfy `isinstance` but not identity. Built it: it refuses one.
The other four never reach the new arm at all, because the arms above it are
spelled with `isinstance` and consume them first — a `Counter` is handled by the
`dict` arm. The faithful set turns out to be enforced by two mechanisms that
have to agree, and each wrong spelling breaks a *different* subset. The comment
and the test now say the measured thing instead of the plausible one.

**Why this was prioritized.** `llm-eval-harness` had no open `priority:high`
issue, and the highest-yield surface in this portfolio is the diff merged
twenty minutes earlier in the same run.

**Open questions / blockers:** none. `validate_dataset` still holds a third
copy of the duplicate-id and version-drift rules that #235 unified for
`load_jsonl` and `dump_jsonl` — no measured divergence yet, but it is the
obvious next place to look in this file.

## 2026-09-11 — the HTML report's 200-character cap was counting markup (#240)

**What got done.** `render_html` put a candidate input into the drift report's
"most distant examples" cell as `html.escape(r.text)[:200]`. Read quickly that
is a 200-character cap on the text. It is a 200-character cap on the *escaped
markup*, and every `&`, `<`, `>`, `"` and `'` in the input costs four or five
characters of that budget. Measured through the real renderer: an
apostrophe-heavy prose row showed 170 of its 412 characters where the cap
promises 200, an XHTML-authoring prompt showed 147, and — the row that makes this
a bug rather than a rounding preference — a 193-character code-review prompt,
which is *under* the cap and should therefore have been left completely alone,
lost 31 characters. With no marker, so it read as a whole input.

There is a second harm that follows from measuring the cut in the wrong unit: the
cut index can fall between the `&` and the `;` of a reference the escape had just
produced. `"x" * 197 + "&"` rendered a literal `&am`; `"x" * 197 + "'"` rendered
`&#x`. HTML5 resolves *some* of those fragments from its legacy named set and
renders others literally, so the corruption was offset-dependent — which is worse
than uniformly broken, because it would not reproduce from a rounded repro.

The fix cuts the source first and marks the cut, which is what the other three
truncations in this package already did: `cli.py`'s run-id column, `judge.py`'s
non-finite-score message, and `comment.py`'s `md_code_span(run_id[:8])`. The
correct ordering was already here three times; `render_html` was the one site
that did not have it. A lock now pins the ordering over the package's AST rather
than over one line, so a second escape-then-slice site anywhere in `eval_harness`
fails too.

**Two things I got wrong and fixed.** The first draft of that lock was a line
regex, and it matched the new helper's own docstring — which has to quote
`html.escape(text)[:limit]` in order to explain the defect. The obvious repair,
skipping string tokens, would have been worse: the real site lives *inside* an
f-string, and Python 3.11 tokenises an f-string as a single string token while
3.12 breaks it into pieces. CI runs 3.11 and 3.12; this machine runs 3.14. A
token-based lock would have been green locally and gated nothing in CI — a
host-environment assertion wearing a source check's clothes. The AST is the one
view of the file that is identical on all three.

The second was in my own falsification harness. I ran four plausible wrong fixes
against the new tests, and the third came back with zero failures. It had a
syntax error: the module never imported, pytest failed at collection, and my
"count the FAILED lines" check read that as a clean pass. An arm runner needs an
import guard before it is allowed to report anything.

**Why this was prioritized.** Both of `llm-eval-harness`'s open issues are
waiting on a decision from JT, so the work came from hunting, and the richest
surface was the renderer nobody had re-read since the representability sweep
argued about its truncation in passing — and argued about it in the wrong unit.

**A second issue, filed not fixed.** Regenerating `docs/demo-artifacts/drift_report.html`
to check whether this change moved it showed that the committed artifact does not
reproduce from `main` at all: the embedding axis reads 0.1722 in the committed
file and 0.2454 when regenerated, and the representative-example table differs in
ordering, not just in one value. I confirmed that is independent of this change by
putting `main`'s `drift.py` back in place and regenerating again. It is #241; this
PR leaves the artifact untouched rather than mixing an unrelated numeric change
into a diff about string truncation.

**Open questions / blockers:** none for #240. #241 needs someone to establish
*which* number is correct before regenerating — a regression in `hash_embed` or
`_kmeans` would look exactly like a stale artifact.

## 2026-09-14 — Session on #241 (62 min)

**Focus.** #241 reported that the demo's drift report "does not reproduce":
the embedding axis read 0.1722 in the committed artifact and 0.2454 when
regenerated from `main`.

**What actually turned out to be true.** Checking the premise before working
the acceptance criteria is what found the real bug. `docs/demo-artifacts/` has
been gitignored since `61c9f98` — the same commit that introduced
`scripts/capture_demo.py` — and `git log --all` on that path is empty, so the
directory has never been tracked. The 0.1722 file was a stale leftover on the
local disk, not a published artifact, and nothing outside `capture_demo.py`
references it. The README's drift numbers, which *are* published and committed,
reproduce exactly and are already locked. So two of the issue's three acceptance
criteria were not actionable as written.

**The number question, answered by bisection.** The embedding axis moved at
`1185fe9` (#208, the order-independence fix). The current value is the right one,
and not merely because it is newer: at the commit before that fix, 60 random
shuffles of the byte-identical demo corpus produce 19 distinct embedding scores,
and 0.1722 is one draw that came up 3 times. After the fix, all 60 agree on
0.2454. The value was also checked against a Jensen-Shannon divergence computed
from first principles over the cluster histograms, agreeing to 1e-15.

**The real defect.** The demo flow had no value lock. Its two existing checks
assert that the string "embedding axis" appears in stdout and that the HTML
contains `<svg` and `</html>` — containment locks, blind to values. The clinching
evidence is that #208 moved *both* of this repo's published drift surfaces in one
commit: the README's number was caught by its value lock and updated in that same
commit, while the demo's moved in silence and stayed wrong for 36 commits.

**Shipped.** `tests/test_demo_drift_published_values.py` pins the stdout scores,
the HTML summary table, the most-distant-inputs rows in order, and an
order-independence arm that is what makes the pinned literals a property rather
than a snapshot of a coin flip. Everything derives from running the example
itself, so editing the corpus or `cluster_k` also trips the lock.

**Two things worth remembering.** First, the lock was falsified historically
rather than only synthetically: run against the pre-#208 tree, 4 of its 7 arms
go red and reproduce the issue's stale table exactly, while all 5 existing smoke
tests are green there. Second, my first two perturbation cases passed against
working code — JSD is invariant to candidate mass moving between buckets the
golden set never occupies, so appending 400 characters to an input visibly
changed the histogram and left the score bit-identical. Filed as #243.

**Open.** PR #244 (ready). #243 filed, not worked.

## 2026-09-15 — Issue #243: the mass the drift axes cannot see move
**Duration:** 9 min (measured) · **Branch:** `session/2026-09-15-0725-issue-243`

**Re-checking my own premise first.** I filed #243 yesterday with one
perturbation as evidence. One example is consistent with the axis merely being
coarse, so I enumerated the space instead: all 28 ways to redistribute the demo
corpus's 6 out-of-support candidate inputs across the empty buckets give the
identical `0.5689626904850149`. The invariance is total, not approximate.

**The issue's suggested scope was overcautious, and the repo said so.** I had
written that a companion signal "is a design question, not an obvious yes."
D-017 had already answered the general question: `n_uncomparable` reports the
inputs the *embedding* axis structurally cannot see, on the argument written
into its own comment — such a count "is itself a drift finding, and often a more
actionable one than the JSD on the axis it was corrupting." This is the same
shape a second time, so it is an application of a recorded decision rather than
a new one.

**A guess I had to throw away.** I predicted the score decomposes as
`f/2 + (1-f)·JSD(on-support part)`. Tested, it is false on every trial — the
golden side doesn't renormalize the same way. The identity that *is* true is the
per-bucket one: the off-support buckets contribute exactly half the
out-of-support fraction. Checked against a from-definition decomposition over
400 random histogram pairs, with an assertion that the decomposition reproduces
the shipped function first, so the identity isn't being checked against the
wrong quantity.

**The thing I nearly got wrong.** I planned a test where the JSD is bit-identical
and the new count moves. Halfway through writing it I realised the count is
invariant to *exactly the same* redistribution — moving mass between
out-of-support buckets changes neither. A companion metric can share the very
blind spot it was meant to expose. What the count actually discriminates is two
*reports*: found by exhaustive search, against a golden histogram of
`(4,4,0,0,0)` the candidates `(0,8,0,0,0)` and `(2,2,0,0,4)` both score
`0.311278124459`, with 0% and 80% of that identical number frozen. That is the
honest claim, and it's what the docs and the test now say.

**Shipped.** `DriftReport.n_length_off_support` and `n_judge_off_support`
(`None` when the judge axis is skipped, not `0`, which would claim a clean
result for an axis that never ran). Surfaced in the two axes' detail strings and
in the HTML report, all three only when non-zero, so an ordinary report is
byte-unchanged and no axis score moves. The invariance is documented in
`jensen_shannon`, in `compute_drift`, in the README and in `architecture.md` —
including the part the count does *not* answer.

**The number worth remembering:** 6 of 8 demo candidate inputs are off support on
*both* histogram axes. Three quarters of that traffic sits where neither axis can
see it move, and 66% of the published length score is frozen.

**Anti-vacuity.** Against the pre-change tree with only the helper grafted in,
5 feature arms go red and 6 math arms stay green — the correct split, since the
invariance predates this change. Three wrong-unit neighbours built and run:
counting buckets instead of inputs (6 red), operands swapped (7 red), the wrong
side of the `g == 0` test (7 red).

**Decision.** D-023. **Suite:** 1580 → 1592 green; ruff, `ruff format --check`
and mypy clean.

## 2026-09-21 — Issue #246: D-023 excluded the embedding axis on a false premise
**Duration:** 13 min (measured) · **Branch:** `session/2026-09-21-0710-issue-246`

**How it was found.** leh had no pickable issue — both open ones genuinely need
a maintainer's input — so this was hunted, and the freshest surface in the repo
was the PR this same session had merged twelve minutes earlier. D-023 added an
off-support count to two of the three drift axes and wrote down why the third
was excluded: "every comparable candidate is assigned to some golden centroid,
so 'outside the support' has no counterpart there."

That sentence is true, and it is about centroids. *The support* is the set of
buckets the **golden histogram** occupies. `_kmeans` retains a centroid whose
cluster went empty rather than dropping it, so a cluster carrying no golden mass
is reachable, candidates get assigned to it, and the embedding score is the same
`jensen_shannon` over a histogram with the same `q_i / 2` invariance. The claim
was not wrong — it walked the wrong population.

**Measured rather than argued.** 70 of 20,000 random corpora put candidate mass
in such a cluster; 1,531 had a golden-empty cluster at all. Reproduced at a
second seed with different vocabularies, through the public `compute_drift`
rather than the internals. On golden `(3,0,0,1)` against candidate `(1,2,0,0)`,
all three redistributions of the off-support mass among the two empty clusters
give the identical `0.5176503615477757`, with 64.4% of that score frozen.

**Real English didn't reproduce it.** Sentences drawn from two disjoint topical
vocabularies gave zero hits in 60,000 trials; random word salad gave 79 in
20,000. The property needs repetition to collapse vectors, which is why the
corpus that shipped carries five copies of `"rollback"` — the duplicates are
load-bearing, and greedy delta-debugging (drop each item, then each word, while
the property holds) could not remove them. It took 10 golden + 13 candidate
inputs down to 4 + 3.

**The denominator was part of the finding.** The two sibling axes count against
`n_candidate`, and copying that would have been measurably wrong: the embedding
axis drops uncomparable inputs, and the JSD normalizes the histogram it is
actually handed. On a report with one uncomparable candidate the true frozen
contribution is `(1/2)/2 = 0.25` of a `0.4733` score; an `n_candidate` base
claims `0.1667`.

**A correction to my own test.** The arm *named* for the denominator recomputed
the base from `cluster_stats[1].n` — so when I patched the shipped code to emit
`n_candidate` instead, the arm passed. It was pinning this test's arithmetic,
not the code's choice of unit. It now reads the published base back off the
detail string and computes the identity from that. I only found it by building
and running the neighbour; the test name had claimed more than the test pinned.

**Shipped.** `n_embedding_off_support`, in the axis detail string and the HTML
block, both only when non-zero so an ordinary report is byte-unchanged and no
axis score moves. Thirteen tests. D-024 records the amendment, including the
fact that it also falsifies one of D-023's rejected alternatives — "it would
force a meaningless value on the embedding axis" — which stays rejected on its
other ground but not for that reason.

**Deliberately not changed.** The divergence (D-014 holds) and `_kmeans`'
empty-centroid retention. Dropping a retained centroid would move every
published embedding number, and it repairs the documentation by changing the
measurement.

**Anti-vacuity.** A worktree at the pre-change sha with only the new test file
grafted in: 9 feature arms red, 4 math/mechanism arms green — the correct split,
since both the invariance and the empty-centroid retention predate the change.
Five wrong neighbours built and run, each caught.

**Suite:** 1592 → 1606 green — 13 new tests plus one auto-parametrized case,
because `test_source_representability` parametrizes over every test *file* and a
new file joins it. Verified by diffing collected node ids rather than trusting
the arithmetic. ruff, `ruff format --check` and mypy clean.

## 2026-09-22 — Issue #248: D-024's own sentence, applied one field over
**Duration:** see the issue's plan/close comment timestamps · **Branch:** `session/2026-09-22-0800-issue-248`

This one came out of a PR this session had merged twenty minutes earlier.
D-024's load-bearing sentence is "the support is the set of buckets the *golden*
histogram occupies, not the set of centroids that exist" — a claim about a
population. So I grepped for every other place that iterates `centroids`, and
found the representative-example ranking still doing
`max(_cosine(v, c) for c in centroids)` under a field named
`distance_to_nearest_golden_cluster`. D-024 fixed the count; the ranking was
still walking the set of centroids that exist.

Two hypotheses died first and cheaply. I thought the judge axis's off-support
denominator differed between the HTML sink (`n_candidate`) and the axis note
(`len(c_scores)`) — but `c_scores` is one score per candidate input, so they are
equal. And I thought the CLI's stdout summary omitting the off-support counts
was a sink-parity gap — but the README explicitly scopes them to the HTML
report. Read the doc before calling a scope a gap.

The defect is an understatement *by construction*, which is a stronger claim
than a measured one: a candidate is assigned to the cluster whose centroid it is
nearest, so one sitting in a golden-empty cluster is necessarily closer to that
empty centroid than to any occupied one. I did not have to search for the
direction — the assignment rule gives it. The consequence still had to be
searched for, and it is the truncation. #210's own sentence applies verbatim:
"because the list is truncated, it did not merely rank wrongly, it evicted the
inputs the operator needs to see." Over 60,000 random corpora, 677 had a
golden-empty centroid, and one of those pushed `kappa lam theta` — the candidate
genuinely in the golden-empty cluster — out of the top five in favour of an
input that sits inside the golden support.

The sharpest thing I learned was about my own test. My property arm guarded its
non-vacuity with "the search found a golden-empty centroid", and it passed
against the unfixed code — because that is the wrong population. The property
differs only when a candidate is actually *assigned* to such a cluster. Of 400
random corpora at that seed, six had a golden-empty centroid and **zero** had
candidate mass in one; the rate is about 1 in 4,000 for that vocabulary. The
non-vacuity guard has to walk the population the property discriminates, not the
nearest available proxy. That is the same lens I have been applying to other
people's docstrings, turned on my own arm.

Two smaller notes. Restricting a `max` turns a wrong number into a possible
crash, so the totality argument got two arms — the occupied set over 200 random
shapes, and the D-017 rejection that is the precondition it rests on. And I
wrote a false claim into one of my own docstrings ("pinned as the repr of the
shipped floats") while the code correctly used `pytest.approx`; the code was
right, given this morning's host-float lesson in `rag-production-kit`, and the
prose was wrong. A docstring that claims more than its assert is the same defect
as a test name that does.

Suite 1606 → 1616, with no pre-existing test modified. Nothing shipped moves:
the drift fixtures leave no cluster golden-empty, so the README's pinned stdout
line and the demo's published rows are untouched — the same posture as D-024.

**Open questions:** none. `_kmeans`' empty-centroid retention stays as D-024
left it, for the reason D-024 gave.

## 2026-09-23 — Issue #250: the report heading named the measurement D-025 replaced
**Duration:** ~5 min (measured) · **Branch:** session/2026-09-23-0722-issue-250

- D-025 changed `distance_to_nearest_golden_cluster` from "distance to the nearest centroid that exists" to "distance to the nearest cluster the golden set occupies", and updated the field docstring, the `compute_drift` docstring and `docs/architecture.md`. It left the HTML report's column heading and the README sentence describing it, both of which said "from any golden cluster centroid" — the replaced expression spelled in English.
- Found the one corpus in 300,000 where the two readings render differently: `'tau omicron eta'` reads `0.603` under the old wording and `0.667` in the column. They differ at the three decimal places the cell shows.
- Added a lock that runs in both directions — revert the measurement and the rendered cell stops matching; revert the heading and it stops stating the restriction. The heading arm checks that the restriction is *stated* rather than pinning the exact sentence, so it also rejects a heading that drops only the word "golden".

**Why this work, this session:** the freshest surface in the repo is the diff merged twenty minutes earlier, and a semantic fix that updates three docstrings and no rendered label is the shape that keeps recurring.

**Open questions / blockers:** the CLI's stdout summary carries no off-support counts, and `eval-harness drift` exits 0 even when every axis is `drifted`. The first is a small observability gap; the second would change a shipped exit code and needs JT.

**Next session:** the drift module has now been worked three sessions running (D-024, D-025, #250) — the vein is close to worked out; prefer a different module.

## 2026-09-24 — Issue #252: six gates decided at full precision and explained at fixed
**Duration:** ~11 min · **Branch:** `session/2026-09-24-0754-issue-252` · **Decision:** D-026

- `pytest_plugin.py` asserted `score=0.600 < threshold=0.600`; `cli.py`'s `::error::` annotation printed `Cohen's κ 0.600 < threshold 0.6`, which read as written is *false*; `calibration.render_report` published a FAIL beside numbers that read as equal. No test could catch any of it, because the verdict is correct in every colliding case.
- New `eval_harness/comparison.py`, following the posture `markdown.py` already sets in this package for a class that kept recurring because the fix was written inline at three call sites.
- **The issue said three sites; there were six.** The AST population arm found `drift.py`'s length, embedding and judge report rows, where the comparison is not spelled at all — it is a score cell, a threshold cell, and a status decided at full precision. The neighbour that fixes exactly the three named sites is caught by that one arm and nothing else.
- **The repo's own demo-values lock caught a regression in the fix.** The first version hardcoded three places, which narrowed the drift table from four and republished `0.5690` as `0.569`. Widening to remove an invisible ordering and narrowing a published column are both changes to an artifact, so the helper takes the caller's width as its starting point.

**Why this work, this session:** hunted. The portfolio's non-gated backlog was cleared earlier in the same run, and this came out of sweeping for the shape `prompt-regression-suite#175` generalises to — which also produced `rag-production-kit#225`, filed not worked.

**Open questions / blockers:** none. Nothing tracked moved; the drift demo artifact is gitignored.

**Next session:** the transferable lesson is about centralising formatters. Five sites were at three places and three at four; a single default silently overrides every call site that disagreed with it. Enumerate the widths before writing the helper, not after a lock tells you.

---

### 2026-09-25 — #254: the copy was there, it was just one level deep

`Example` is this repo's best-defended record on the frozen-dataclass-aliasing
axis. It copies `provenance` on the way in and on the way out, and
`dump_jsonl`'s docstring calls the second copy load-bearing. Both copies were
`dict(...)`, and `provenance` is documented free-form JSON — so the protection
held for the mapping and for nothing inside it. Read `ex.to_dict()`, edit a
nested value in what comes back, and the frozen record changes; the next
`dump_jsonl` writes it to the file. No exception anywhere, because nothing is
ever rebound.

The right anti-vacuity probe here was not "take the fix out" — it was "put a
*shallow* copy in", since a shallow copy is what the defect was. That probe
turns more arms red than a plain revert does. A test that only proved a copy
happened would have been satisfied by the bug.

Two smaller things worth keeping. The first draft of the copy helper also
recursed into tuples, which rebuilds a namedtuple as a plain tuple and makes the
repo's rejection message name the wrong type — caught by a test that was already
there. And `copy.deepcopy`, the obvious lazy alternative, turns eight arms red
because it deep-copies exactly the types this package refuses to serialize; the
objection to it is measured rather than argued.

One existing test had to change. It asserted that a list `provenance` came out
of `to_dict()` as an empty object — and its own docstring called that "silently
coerced, losing or reshaping the caller's data". It was pinning a symptom, so it
was updated rather than worked around.

Four of the six candidates the portfolio-wide sweep listed for this package are
not defects. They are now pinned by name with their measurements, so the next
person to run that sweep does not have to re-derive them.

## 2026-09-28 — Issue #256: a drift score beside its own status
**Duration:** ~12 min · **Branch:** `session/2026-09-28-0718-issue-256`

- `drift.py` publishes the same three JSD scores in seven places. #252 routed the
  three table rows, where a score and a threshold sit in adjacent cells. The other
  four pair a score with its `status` and no threshold at all, so #252's discovery
  arm — which requires a threshold in the string — could not reach them. At three
  decimal places against the shipped 0.10 default, the identical published string
  `Length JSD = 0.100` appeared with `(drifted)` in one run and `(ok)` in another.
- Added `render_classified`, which widens until the rendered value read back as a
  float falls in the same band as the true value: below the boundary, on it, or
  above it. Three levels rather than two — a "would the verdict flip" check is
  satisfied by a below-threshold value rendering at the threshold, which is the
  very string that collides.
- Searched for reachability rather than assuming it: about two million draws over
  the module's own length histograms produced eight real Jensen-Shannon scores
  inside the colliding band, on both sides, from corpora of thirty-odd inputs.
  Four are committed and two run end to end into the rendered SVG title.

**Why this work, this session:** it was the repo's only open `priority:high`
issue, and the PR it was blocked behind merged in this session's Phase A.

**Open questions / blockers:** none. #257 was filed for `threshold_drop`, which is
published at two different widths on two surfaces and rounds `0.001` to `0.00`.

**Next session:** #257 is unblocked once this PR merges.

## 2026-09-29 — #257: the tool was misreporting its own configuration (~15 min)

`eval_harness.comparison` had two renderers and needed a third. D-026 covers a
decided comparison — two numbers, one ordering. D-028 covers a value beside its
own classification — one number, one verdict. #257 is one number and nothing
else: the policy input an operator typed, echoed back at a fixed width.
`runner.py` published the delta gate at `.2f` and `comment.py` published the
same field at `.3f`, so `--threshold-drop 0.0125` came out as `0.01` in one
place and `0.013` in the other, in the same CI run. At the bottom of the range
`0.001` collapsed to `0.00` — the strictest setting the flag has, printed for
the loosest configuration.

**The population was eight sites, not the two the issue named.** Six more reach
`render_comparison` as its second operand, and that loop stops as soon as the
two strings differ — which says nothing about whether either operand survived
the trip. A configured `0.6004` against a κ of `0.9` publishes `threshold
0.600`. Four of five probe pairs narrowed the configured side. It stayed
invisible because every shipped default in this package is round.

**The lesson worth keeping is that my own end-to-end arms were green against a
call-site revert, and the cause was the orientation of a fixture I borrowed from
the neighbouring class.** The calibration arm used κ = 0.6002 against a threshold
of 0.6004 — a near-threshold pair, D-026's shape — and the plain loop already
widens there, so the configured side came out exact by accident and the revert
was 1 red. Rebuilt on κ = 0.9, a measurement nowhere near the threshold, the same
revert went 3 red. The orientation that exposes this class is the opposite of the
one that exposes its neighbour, and it is the ordinary case, not the corner one.
Only the probe said so.

Shipped `render_configured` (widen until the rendering reads back as the value
that was set, `repr` as terminal fallback) and `exact_other` on
`render_comparison`. 86 new arms; the suite went 1865 → 1951. Six neighbours were
built and run and all six were rejected, including `repr` and `:g` — both
round-trip correctly and both narrow `0.100` to `0.1`, which is a change to a
published artifact. One string moves on purpose: the ASCII header widens `0.10`
→ `0.100`, because "same precision" and "never narrow" together leave exactly
one option. Recorded as D-029.

## 2026-09-29 — #259: the refusal walker did not terminate either (~39 min)

`copy_json_value` was recursive, so `Example(provenance=<cyclic>)` raised
`RecursionError` out of its own constructor — the defect the issue described,
found when `rag-production-kit` ported this function and its SSE totality suite
went 8 red.

**Checking the issue's premise is what found the real defect.** Its first
acceptance criterion offered "refusing may be the better answer here, because this
package *rejects* unrepresentable records at the write seam." Measured:
`find_unrepresentable`, the refusal walker itself, **does not terminate on a
cycle**. It is iterative, so it has no `RecursionError` to raise — and with no
ancestor tracking it grew both its stack and its path string without bound until
the process was OOM-killed. My first probe exited 137.

Its own docstring is the argument against it. The walk is iterative so that a
`RecursionError`, "which is not a `ValueError`", cannot escape a caller's
`except ValueError`. A hang escapes `except ValueError` too, and forever. The
rewrite bought a different way to not terminate.

**And that made the obvious fix worse.** `__post_init__` copies before anything
else, so the copy's `RecursionError` was *masking* the walker's hang. Porting the
sibling's iterative memo copier on its own — the move #259 points at — lets the
cyclic record through and converts an exception into an infinite loop. Both halves
ship together, and an arm says so, so a future partial revert reads as a
regression rather than a simplification.

The cycle is preserved by the copier and refused by the walk as a fifth
representability kind. `rag` preserves *and emits*, because its wire seam may not
raise; this package refuses, so the only question was where — and a copier that
refused would be a second enforcement site carrying neither the example id nor the
field path. Third time today that the same class needed a different remedy per
repo.

**The process lesson is the sharpest of the run: my probe harness reported 0 red
for three real regressions, and I nearly believed it twice.** Two independent
causes. `pytest --collect-only -q` prints `path: count` in this version rather than
ids, so the id list was empty and every probe looped zero times. And a *hanging*
arm makes `pytest-timeout` abort the whole session with an `INTERNALERROR` and zero
`FAILED` lines, which a summary parser reads as clean. The tell was arithmetic — a
manual single-test run showed the mutation active and the arm red while the harness
said zero. One subprocess per test id, each with its own timeout, fixes both: a
hang becomes a result rather than a dead run. A probe that cannot distinguish
"green" from "did not run" is not a probe.

Two implementation choices were decided by measurement rather than by copying the
sibling: ancestors rather than a global visited set (a DAG is legal and
`json.dumps` writes it), and an on-path set with an exit marker rather than a fresh
`frozenset` per node (quadratic without a depth cap — 20000 levels costs 0.059s one
way and 1.573s the other). Recorded as D-030, amending D-027.

## 2026-09-30 — Issue #262: result records own their containers (D-031)
**Duration:** ~10 min · **Branch:** session/2026-09-30-0718-issue-262

- `CalibrationResult`, `DeltaReport` and `StoredRun` now take copies of their container fields. D-027 had cleared three of these because the in-package producer builds them locally — true of the producer, not of the public, hand-built classes. `StoredRun.rows` was not on the issue; deriving the population (every frozen dataclass with a mutable-container field) found it.
- `CalibrationResult` also enforces `n == len(rows) == len(judge_scores)`; one repo fixture was rendering "10 rows" over an empty table.
- 38 new arms; eight revert probes each red with totals checked; rendered diff-json and calibration output byte-identical.

**Why this work, this session:** it was the last `portfolio-ops#71` row for this repo and was only blocked on #261 merging, which Phase A did.

**Open questions / blockers:** none. The issue's fourth criterion named `docs/calibration_report.md`, which is operator-generated and not committed; the check ran on what is rendered instead.

**Next session:** leh's non-gated backlog is now empty apart from #177 (maintainer-gated) and #212 (low).

## 2026-09-30 — Issue #264: the run record's writer enforces its reader's rules (D-032)
**Duration:** ~8 min · **Branch:** session/2026-09-30-0737-issue-264

- `run_suite` could write a run JSON that this package's own reader refuses (a NaN or bool `judge_kappa`), and SQLite turned the NaN into NULL. Every reader rule is now one shared function called by both sides, κ is checked when the `RunSpec` is built, and κ has the `[-1, 1]` range the calibration report already enforced.
- 30 new arms, including an identical-message parity table and a set-equality arm over the reader's and writer's rule calls. Six revert probes are all red.

**Why this work, this session:** found by widening the sibling sweep from #262. #186 had hardened only the read side.

**Open questions / blockers:** this PR takes D-032 because #263 takes D-031, so merge #263 first and rebase this one.

**Next session:** grep the portfolio for other repos that write floats to SQLite, since NaN silently becomes NULL there.

## 2026-09-30 — Issue #267: the drift example quotes the real stdout
**Duration:** ~1 min · **Branch:** session/2026-09-30-0910-issue-267

- The README's drift `# stdout:` line omitted the `wrote <path>:` prefix the CLI prints; its lock recomputed the numbers instead of running the CLI. A new arm runs the CLI and compares the whole line. The library snippet imports `Path`, and an arm checks every README Python block for undefined names.

**Why this work, this session:** found by the fresh-clone Quickstart audit.

**Open questions / blockers:** #263 and #265 are open here too (MEMORY conflicts only).

**Next session:** none.

## 2026-09-30T09:36:42Z — #269: the validator example wrote report.json into the checkout

The README's dataset-validator example used `--out report.json`. Run from a fresh
clone, like every other command there, it left an untracked file in the repo root
that `.gitignore` doesn't cover. Every other output example already wrote under
`/tmp/`, so this one now does too. A README test requires the same of every
`--out` or `--output` in a bash block; it ignores shell comments, since one
comment line mentions `--out` as prose. Checked and left alone:
`docs/calibration_report.md` is meant to be committed after a real run.

## 2026-09-30T09:46:10Z — #271: added .env.example, which surfaced an undocumented judge-model knob

Writing the `.env.example` the portfolio handoff asks for turned up
`EVAL_HARNESS_JUDGE_MODEL`. It sets the model that scores every row, and nothing
documented it; you could only find it by reading `judge.py`. The new file lists
it along with the Anthropic key and the GitHub token (plus its `GH_TOKEN`
fallback) for the PR-comment command. The README's real-API section points at
the file. A test derives the variable names from the source, so the file can't
drift. Part of portfolio-ops#80.

## 2026-10-01 — Issue #266: the delta record's constructors enforce its reader's rules (D-033)
**Duration:** ~11 min · **Branch:** session/2026-10-01-0719-issue-266

- `DeltaReport` and `RowDelta` now run every rule their `from_json` readers state, through the same functions and with the same messages, so a hand-built report can no longer render (or crash the renderer) in a shape the `comment` CLI refuses. The reader also stopped accepting the two things `diff_runs` never emits: a negative `threshold_drop`, and a `status` outside the five `diff_runs` produces.
- `threshold_drop` and the row scores are stored as checked floats, because both renderers crash on a numeric string. 56 new arms. Eight revert probes are all red, and the demo `diff-json`/comment output is byte-identical.

**Why this work, this session:** highest-priority unblocked issue in the priority tier, unblocked by this run's Phase A merges of #263 and #265.

**Open questions / blockers:** none.

**Next session:** two consistency rules neither reader states (`flagged` only when `regressed`; `n_flagged` vs the flagged rows) are deferred, not filed.

## 2026-10-01 — Issue #275: a bad --db is exit 2, and run finds out before paying
**Duration:** ~4 min · **Branch:** session/2026-10-01-0900-issue-db

- A `--db` that was not a database, was a directory, or sat under a regular file crashed `run`, `diff` and `list` with a raw traceback at exit 1, the code these subcommands use for "a row regressed". `run` was worse: it opened the database only after scoring every row, so it paid a judge call per row and lost the result. A new `check_db` now runs before the judge loop, both in `run_suite` and in the CLI before the backend is built, and the read-side subcommands translate database errors to `::error::` with exit 2. 12 new tests; both revert probes are red.

**Why this work, this session:** found by this run's second hunt wave in a priority-tier repo.

**Open questions / blockers:** none.

**Next session:** none queued.

## 2026-10-01T08:52Z — #274: atomic writes honour the umask and keep an existing file's mode

`atomic_write_text` built its temp file with `NamedTemporaryFile`, which always
creates 0600, and `os.replace` carried that mode onto the target. With umask 022
every new artifact came out 0600 (run/diff `--out`, the calibrate and drift HTML
reports, `Dataset.dump_jsonl`), and overwriting a 0644 file demoted it to 0600.
The temp file is now opened with mode 0o666, so the kernel applies the umask. If
the target already exists, its mode is copied onto the temp before the rename.
The temp-name cap, surrogate handling, the `encoding` parameter, fsync and
cleanup are unchanged. 11 new tests cover umask 022 and 077, overwrites of
0644/0600/0640, the capped-name path, a latin-1 write, an unknown encoding, and
`Dataset.dump_jsonl`. Reverting to main's helper turns 8 of them red. Part of
portfolio-ops#81.

## 2026-10-02 — a bare string is refused where a collection of strings is expected (#278)

A `str` is a `Sequence[str]`, so three entry points accepted one and split it
into letters. `compute_drift(golden, "Who wrote Macbeth?")` scored one
candidate per character and called a paid judge once per letter.
`Example(tags="geometry")` could not be selected by its own tag. And
`filter_examples_by_tags(rows, "geometry")` selected every row tagged with one
of those letters, so `run_suite` scored the wrong subset without complaint.
One helper, `refuse_bare_string`, now raises `ValueError` at all three. The
message names the parameter, shows the value, says it would be split into
characters, and gives the working spelling. Every other collection behaves as
before. 29 new tests; reverting each guard on its own turns 7, 4 and 4 of them
red, and the 4 for the filter include an arm that goes through `run_suite`.

Two existing locks needed attention. The `dump_jsonl` tests built
`Example(tags="urgent")`, which the constructor now refuses, so they set the
attribute past the constructor to keep the write-side guard covered. The
frozen-record ownership lock flagged `Example.tags` as validated but not
copied. The check only looks at the type of the object bound to the field,
which `frozen=True` already protects, so the detector now ignores a read that is
passed only to `refuse_bare_string`. Adding a second, element-level read beside
it still turns the lock red.

## 2026-10-02 — the test session fails if any test rewrites a committed file (portfolio-ops#79)

Ported from python-async-llm-pipelines#115, where a test overwrote a committed
artifact on every CI run. The overwrite only happened on Linux, so nobody
noticed. `tests/_committed_files_guard.py` records a hash of every git-tracked
file when the session starts and fails the session if any changed or
disappeared. It covers every tracked file, not only `docs/`, because committed
outputs live in different places in each repo and no current test writes any of
them. A self-test runs a real inner pytest session in a throwaway git repo
using the same guard file. A test that writes a tracked file fails that
session, a test that deletes one fails it, and a test that writes only under
`tmp_path` passes. Checked here by running a throwaway test that appended to
`README.md`: the session failed and named the file.

## 2026-10-02 — run refuses a read-only database before paying for the judge (#281)

#276 added a database check that runs before `run` scores anything. On a
database that already exists, though, its schema step writes nothing, so a
database the process could read but not write still passed. `run` then paid one
judge call per row and failed when it tried to save. The check now performs a
real write inside a transaction that it rolls back. `BEGIN IMMEDIATE` on its own
was tried first and passes both read-only cases, so it wasn't enough. 8 new
tests cover a read-only file, a read-only directory, zero judge calls, and the
CLI's exit 2.

## 2026-10-02 — Cohen's κ is exact, so a judge right at the threshold passes (#283)

κ was computed from floating-point fractions. A value that is exactly a round
number could land a hair below it: an exact 3/5 came out as
0.5999999999999996. The calibration gate is "κ ≥ 0.6", so a judge that met the
bar exactly was reported as FAIL and the CLI exited with an error. The same
effect labelled an exact 0.4 as "fair" instead of "moderate". κ is now computed
exactly from the integer counts and converted to a float once at the end. A new
test checks every 2×2 table up to 30 rows against the exact value.

## 2026-10-02 — drift reads JSONL the way the rest of the package does (#285)

`drift` split its JSONL input with `str.splitlines()`, which also treats
U+2028, U+2029 and U+0085 as line breaks. Those characters can appear raw
inside a JSON string, so a valid row was cut in half and refused as invalid
JSON. That happened even on a file the package's own writer produced and its
own validator accepted. It now splits only on real line endings. 13 new tests,
including dump → validate → drift on the same file.

## 2026-10-02 — calibrate and run check their output path before paying the judge (#287)

#276 and #282 made `run` check its database before scoring anything. The
other output paths were still checked only at the end. `calibrate --report`
into an unwritable directory paid for all 50 judge calls and then failed.
`run --out` paid for every row before exiting 2. Both now check the path up
front, doing exactly what the real writer does and leaving no file behind.
5 new tests.

## 2026-10-05 — the regression gate treats equal drops equally (#289, D-034)

The CI gate flags a row when its score drops by more than `--threshold-drop`
(0.1 by default). It subtracted the two scores as floats, and float rounding
made 0.8 → 0.7 and 0.4 → 0.3 look slightly bigger than 0.1, while the other
eight one-decimal drops looked slightly smaller. Those two drops failed CI and
the rest passed, though all ten are exactly 0.1. The gate now compares the
decimal values the scores stand for, so every drop of exactly 0.1 passes and a
drop even a hair larger is still flagged. Doing exact arithmetic on the raw
binary values would not have helped, and I checked: it flags the same two drops.
The delta column is still printed at three decimals beside its flag, which can
show two identical-looking deltas with different verdicts. That is filed
separately.

## 2026-10-05 — the delta column can't contradict its own flag (#291)

The diff table and the PR comment printed each row's score change to three
decimals beside a verdict decided at full precision. So a drop of 0.1004
(flagged) and one of 0.0996 (not flagged) both showed `-0.100`, and a tiny rise
showed `+0.000` next to "improved". Both tables now widen a number until it
reads back on the same side of every boundary its verdict depends on: the
threshold for the flag, and zero for regressed versus improved. A seeded search
over 2,400 score pairs checks that every printed delta agrees with its row's
verdict.

## 2026-10-05 — the calibration report's difference column adds up (#293)

The calibration report shows the human score, the judge score, and their
difference, all to two decimals. The difference was computed from the
unrounded scores, so with a judge that answers three-decimal scores, six of
fifty rows didn't add up. It's now the difference of the two printed numbers.
The committed report doesn't change.

## 2026-10-05 — the missing-key error gives advice that works (#295)

When `run` or `calibrate` couldn't find an Anthropic key, the error suggested
`eval-harness drift --judge-stub`, which is a different command, and a flag
the user's command doesn't accept. It now suggests setting a key, or using
the library with your own backend as the bundled example does. The test used
to check that the bad suggestion was present. It now checks that every flag
the message mentions exists on those commands and every file it names exists.

## 2026-10-05 — the env template's GitHub token placeholder no longer wins (#297)

The template shipped a fake value for `GITHUB_TOKEN` beside an empty
`GH_TOKEN`. The code uses `GITHUB_TOKEN` first, so filling in only `GH_TOKEN`
and loading the file sent the fake token. Both now ship empty, and a test
loads the template and checks that whichever token you fill in is the one
used.

## 2026-10-06 — "4 attempts" now means four requests (#299)

When the judge API kept failing, the harness reported "unreachable after 4
attempts". Each of those attempts actually went through the Anthropic client,
which retries twice on its own, so the harness had made twelve requests, and
even a setting of one attempt made three. The client's own retries are now
turned off, so the harness's documented retry budget is the real number of
requests. Against a stub server that always reports overload, the same command
now makes exactly four requests.

## 2026-10-06 — a rejected run no longer weakens the regression gate (#301)

`eval-harness run` checked the `--threshold-drop` and `--baseline` options only
after it had scored every row and saved the run. A typo such as a negative
threshold made the command fail, but the run had already been stored, and the
next run uses the latest stored run as its comparison point. So after fixing
the typo, a drop from 0.9 to 0.2 was compared with the rejected 0.2 run and
passed. Both options are now checked before any judge call; the corrected run
in the same sequence now fails the gate as it should.

## 2026-10-06 — network failures in `comment` exit 2, not 1 (#303)

`eval-harness comment` posts the results comment to GitHub. It turned GitHub
error responses into a clean "exit 2" message, but a refused connection, a
timeout or a non-JSON reply crashed with a traceback and exit code 1, which
CI treats as "a regression was found". All of those now produce the same
single error line and exit 2.

## 2026-10-06 — a token test that tested the machine (#305)

A test meant to catch the GitHub token being cached when the module loads
only checked that the developer's own shell had no token set. It failed for
anyone with a token exported, which the repo's `.env.example` encourages, and
it would not have noticed the caching bug it was named after. It now changes
the token between two lookups and requires the second value, which catches a
cached token and works whatever the shell has set.

## 2026-10-06 — the delta table's columns line up (#307)

The plain-text delta table that `run` and `diff` print had fixed column
widths that matched neither the headers nor the data, so nothing lined up and
the FLAG marker for a failing row appeared under the delta column. Each column
is now as wide as its header and its widest value, with numbers aligned on the
right.

## 2026-10-07 — the sticky PR comment fits GitHub's size limit (#312)

GitHub rejects comments over 65,536 characters, and the eval-delta comment
listed every row, so a suite of roughly 1,100 rows or more could never post it
and an old comment with a stale verdict stayed on the PR. The comment now stays
under the limit: when it can't show every row it keeps the flagged ones first,
then the other changed rows, and says how many it left out. The full table is
still available from `diff-json --format markdown`.
## 2026-10-07 — the README's downstream workflow snippet runs (#309)

The README shows other repos how to post the sticky eval-delta comment from
their own CI. Copied as written, the block was not valid YAML, its multi-line
commands collapsed into one broken line, and even fixed it would skip the
comment on any PR with a regression, because `diff-json` exits 1 there and
GitHub Actions stops at the first failing step. The block is rewritten so the
comment is always posted and the job still goes red on a regression. A new
test parses the block and runs each step the way a runner would. This repo's
own `eval.yml` has a milder version of the same shape, filed as #310.
## 2026-10-07 — drift detection handles accents and Indic/Arabic scripts (#314)

The drift detector's tokenizer threw away accent and vowel marks. The same
accented text typed two visually identical ways looked "drifted", and Hindi or
Arabic words broke into single letters. Text is now normalised and marks stay
part of their word. The repo's documented drift example produces exactly the
same report as before.
## 2026-10-07 — the eval workflow stops on bad input (#310)

The repo's own eval workflow ignored any failure from the diff step, so a
missing fixture would carry on and try to post a comment from a file that was
never written. It now continues only on "a regression was flagged" and stops on
a real error.
## 2026-10-07 — an absurdly large number in a results file is bad input, not a regression (#318)

A results file with a score written as a 400-digit integer crashed the diff
tool with exit code 1, which this repo uses to mean "a regression was found".
It now reports the bad value cleanly with the bad-input code (2). Also filed
#317 for JT: a judge answering "7" (out of 10) is clamped to a perfect 1.0.
## 2026-10-07 — a broken regex in a dataset is caught at validation (#321)

A dataset row could declare a "regex" expected answer that Python can't even
compile, and validation called the file valid. It is now reported as an error
on that row. Also filed #320 for JT: the dataset format documents "exact" and
"regex" checks that the harness never actually runs.

## 2026-10-08 — `diff` no longer creates a database it was only asked to read (#323)

`eval-harness diff` only reads the run history, but when `--db` pointed at a
path that did not exist it created the missing directories and an empty
database there, then reported that the run id was unknown. A typo in the path
left a stray `runs.db` behind. `list` already refused to create a database; now
`diff` does the same. It exits 2 with a message saying no database exists at
that path, and leaves the filesystem unchanged.

## 2026-10-08 — `list --limit 0` is an error whether or not a database exists (#325)

`eval-harness list` only checked `--limit` once it had opened the database. If
the database did not exist yet it printed "no runs" and exited 0 first, so
`--limit 0` or `--limit -3` looked fine on a fresh machine and only failed
(exit 2) after a run had been recorded. The check now runs before anything
else, in text and JSON mode alike, using the same rule `list_runs` uses.
## 2026-10-08 — writing to a symlinked --out updates the linked file (#327)

When `--out` (or `--report`/`--output`) was a symlink, the atomic writer
replaced the link with a plain file and left the file it pointed at
unchanged. It now writes through the link, the way a plain write does,
and keeps that file's permissions. The "is this output writable?" check
that runs before paid judge calls now looks at the same file, so a link
into a read-only folder is caught before any money is spent. Same fix as
python-async-llm-pipelines #157.
## 2026-10-08 — the calibration report's numbers agree with their labels (#329)

The calibration report prints Cohen's κ and Pearson r next to a word label
("strong", "fair" and so on). A value just under a cutoff was rounded up to the
cutoff, so the report could read "0.700 | strong" when its own scale calls
0.700 "very strong". It happens with ordinary judge scores on the shipped
50-row set. Those cells now show an extra digit when needed (`0.6997`), and
every other value prints the same as before.
## 2026-10-08 — two more kinds of broken regex are reported, not crashed on (#332)

Yesterday's fix (#321) made the dataset checker report a regex that doesn't
compile, but it only caught one of the ways Python refuses a pattern. A
huge repeat count like `a{4294967296}`, or thousands of nested brackets,
still crashed the checker with exit code 1, which reads as "findings" for
`validate` and "a row regressed" for `run`. Both are now reported as a
problem on that row. Also filed #333: deeply nested JSON crashes every
reader the same way. Also filed #331 for JT: the drift detector's
embedding check can never fire when the golden set has only one distinct
input.

## 2026-10-08 — Issue #333: JSON nested too deep to decode is bad input, not a crash
**Duration:** ~25 min · **Branch:** session/2026-10-08-issue-333

- Every JSON reader in the package caught `JSONDecodeError` only, but `json.loads` raises `RecursionError` on deep nesting (100k levels on the 3.11/3.12 CI interpreters). `diff-json`, `comment`, `validate`, `validate --calibration` and `drift` all escaped with a traceback at exit 1 — the code `diff-json` uses for "a row regressed", which `eval.yml` treats as "post the comment".
- One helper, `io_utils.loads_json`, now re-raises it as a `JSONDecodeError`, and all eight reader sites go through it, so each site's existing handler applies: exit 2 in the CLI, a `parse` finding in the collecting validators (which now keep going past the bad line). A test pins that no module calls `json.loads` directly.
- 14 new tests; with the call sites reverted (helper kept), 9 go red.

**Why this work, this session:** filed earlier tonight by the wave-3 hunt as the leh side of rag-production-kit#299.

**Open questions / blockers:** none

**Next session:** merge in Phase A.

## 2026-10-09 — The diff headline no longer reports a fall that did not happen (#336)

The eval-delta PR comment opens with the change in the mean score. Each run's
mean is stored as an ordinary floating-point average, so two runs with the same
true mean (say 0.15) could differ in the last binary digit. The headline then
printed "−0.000", which reads as a drop. The difference is now worked out from
the scores' decimal values, as the per-row deltas already were. It also uses the
same sign-aware formatting as the rows, so a genuinely tiny change shows its
digits rather than reading as zero.

## 2026-10-09 — A misconfigured Anthropic profile is a clean exit 2 (#338)

The harness already turned a missing or invalid API key into a clear error at
exit 2. The SDK also supports named profiles. When the profile named in
`ANTHROPIC_PROFILE` does not exist, the failure happens earlier, while the SDK
client is being created. That case crashed with a traceback at exit 1, the code
that means "a test regressed". The harness now reports it like the other
credential problems: one clear error line and exit 2.

## 2026-10-09 — The judge retries the same failures the SDK used to (#340)

An earlier fix switched off the Anthropic SDK's built-in retries so that the
harness's own retry setting would be exact. That made the harness's list of
"retry this" errors the only one in play, and it was shorter than the SDK's.
It skipped several server-side 5xx errors, including the 520–524 timeouts, and
ignored the API's explicit "retry / don't retry" header. The harness now uses
the SDK's rule: follow the header when present, otherwise retry rate limits,
timeouts and any 5xx.

## 2026-10-09 — calibrate checks its threshold before judging anything (#342)

`calibrate` sends every row to the judge, which costs one paid call per row,
and then writes a report. The `--threshold-kappa` value was only checked while
the report was being written. A typo such as `nan` or `2` therefore cost the
whole run, and then crashed with exit 1, the code that means "agreement too
low". The threshold is now checked first: an invalid value exits 2 with a clear
message before any judge call.

## 2026-10-09 — A suite name the database cannot store is refused before judging (#344)

`run` saves the `--suite` name with the results. A name containing a byte that
is not valid UTF-8 (possible from a shell variable or a script) passed every
check and was only rejected by the database at the very end, after all the
paid judge calls, with a crash at exit 1. The name, and the model name, are
now checked first, with a clean error at exit 2.

## 2026-10-12 — `run` refuses a baseline from another suite before judging (#346)

`run --baseline <id>` checked that the id existed before paying for any
judging, but not that it belonged to the same suite. A pasted id from another
suite was only refused after every row had been judged and the run saved. That
saved run then became the suite's default baseline, so the next run could hide
a real drop from 0.9 to 0.2 and pass. The pre-check now refuses the mismatch
up front, with no judge calls and nothing saved.

## 2026-10-12 — `list` prints run ids that `diff` accepts (#348)

The `list` table shortened each run id to 12 characters. `diff` and
`run --baseline` need the full id, so pasting an id from the table failed. The
README's example didn't match what the command printed either. The table now
shows the full id, and the README example is the renderer's own output, checked
by a test.

## 2026-10-12 — Delta tables don't show two equal scores beside "improved" (#350)

The delta tables show each example's baseline score, current score, change
and status. An earlier fix made the change column precise enough to agree
with the status, but the two score columns still rounded to three decimals.
A row going from 0.5 to 0.5004 therefore read "improved: 0.500 → 0.500". The
two scores are now printed together, precise enough that their difference
agrees with the row's status. Ordinary scores look exactly as before.

## 2026-10-12 — A judge reply that isn't a message is a clear error (#352)

If the judge endpoint answered "200 OK" with something other than a model
reply (a proxy's login page, broken JSON, an error notice sent with a success
code), the harness crashed with a raw Python error at exit code 1. In CI that
code means "the quality got worse". It now reports that the backend answered
with something that isn't a message, without repeating the body, and exits
with code 2, the code for a setup or connection problem.

## 2026-10-13 — Delta output names the baseline by an id `diff` accepts (#355)

When `run` compares against the suite's previous run, the delta table header
is the only place it says which run that was, and it showed just the first 8
characters of the id. The PR comment did the same. `diff` and
`run --baseline` need the whole id, so the id shown could not be used to
repeat the comparison. Both now print the full id, the same fix #348 made for
the `list` table.

## 2026-10-13 — The demo comment's mean change matches its rows (#357)

The eval workflow posts a comment on every PR comparing two committed demo
runs. One of them recorded an average score of 0.79, but its five scores
average 0.77. Every PR comment therefore headlined a mean change of -0.050,
while the table below it added up to -0.070. The demo file now records 0.77.
A test checks that each committed demo run's average matches its own scores,
and that the demo comparison shows -0.070.

## 2026-10-13 — A huge whole-number label in the calibration file is a clear finding (#359)

A calibration row could give its human score as an integer too large for the
computer's number type, for example a 401-digit number. When it did, checking
the file (`validate --calibration`) or running `calibrate` crashed with a raw
Python error at exit code 1. For `calibrate`, that code means "the judge's
agreement is below the bar". The same fix had already been made for run files
on 10-08, but not for the calibration reader. Such a row is now reported like
any other out-of-range score. The checker keeps going and lists the rest of the
file, and `calibrate` exits with code 2 for bad input.

## 2026-10-13 — Calibration report rows agree with the κ above them (#361)

The calibration report computes κ by sorting each score into pass or fail at
0.5. The per-row table showed scores to two decimals, so a judge score of
0.497 showed up as `0.50` and looked like a pass, even though κ had counted it
as a fail. In one example the report said FAIL at κ 0.546, but working κ out
from the table's own numbers gave 0.798. The two scores in a row now get as
many decimals as they need to land on the right side of 0.5 (here `0.497`).
Rows that were already correct look exactly as before.

## 2026-10-13 — A regression threshold above 1 is refused (#363)

Scores run from 0 to 1, so no row can drop by more than 1. A
`--threshold-drop` above 1 therefore turned the regression gate off without
saying so. `--threshold-drop 5` (easy to type when you mean 5%) passed a run
where every score fell to zero. Infinity was already refused for exactly this
reason. Any value above 1 is now refused the same way, with exit code 2,
before the judge is called.

## 2026-10-14 — A JSON number with thousands of digits is bad input, not a crash (#365)

Python 3.11 and later refuse to convert an integer with more than 4300 digits.
When a data file contains one, the JSON reader raises a different kind of error
from an ordinary syntax mistake, and the harness's shared reader only handled
the syntax kind and the "nested too deep" kind (#333). So `validate` crashed
with exit code 1, which means "found problems", and `run` crashed with exit
code 1, which means "a row regressed". Neither command reported the bad line.
The shared reader now treats the long number like any other unreadable JSON.
`validate` reports that line and keeps checking the rest of the file. Every
other command exits 2 and says which file could not be read.

## 2026-10-14 — A score difference too big to store is a clear error (#368)

Comparing two run files whose scores differ by more than the largest number a
computer float can hold (for example 1e308 against -1e308) crashed `diff-json`
with a raw Python error at exit code 1. In CI that code means "a row
regressed". The same thing happened when the two runs' average scores were
that far apart. These cases used to give a clean error at exit code 2. That
stopped in October, when the delta was changed to exact decimal arithmetic.
They now give a clean error again, naming the row or the average, at exit
code 2. Scores near the limit that can still be stored are reported normally.

## 2026-10-14 — the missing-judge-extra hint no longer points at someone else's package (#369)

When the `judge` extra was missing, the error told the operator to run
`pip install 'eval-harness[judge]'`. This project isn't on PyPI, and
`eval-harness` there is an unrelated third-party package, so following the hint
would install someone else's code into the environment that holds the API key.
The hint now says `pip install -e '.[judge]'` from the checkout, matching the
README. A new test reads the package name from `pyproject.toml` and fails if any
tracked file tells the reader to install that name from an index.

## 2026-10-15 — Judge retries wait as long as the server asks (#372)

When the Anthropic API rate-limits a request, its reply says how long to wait
before trying again (`retry-after`). Since #299 the harness does its own
retrying, and it ignored that header. It always waited 0.5 s, then 1 s, then
2 s. So a rate limit that asked for 5 s used up all four attempts in about
3.5 s, and `run` or `calibrate` gave up with exit code 2. The SDK's own client
would have waited and succeeded. The harness now follows the same rule the
SDK used: if the server asks for a wait between 0 and 60 seconds (as seconds,
milliseconds or a date), it waits that long for that retry. Otherwise it keeps
its own backoff. Waits longer than 60 s are still capped, which is a separate
decision.

## 2026-10-15 — A judge reply that is JSON but not an object is a clear error (#376)

The October fix for #352 made the judge report a clean error, at exit code 2,
when the API endpoint answers 200 with something that is not a message. It
covered an HTML page, broken JSON, and a JSON object with no content. It did
not cover JSON that is not an object at all. For a body of `[]`, `null`, a
number or `true`, the Anthropic SDK passes the value back unchanged, and `run`
crashed with a raw `AttributeError` at exit code 1, which in CI means "a row
regressed". These four shapes now get the same clean exit-2 error, and the
error does not echo the body. A Message-shaped reply whose content our code
cannot read still shows its traceback, as before.

## 2026-10-15 — A gateway error page is described, not pasted, in the error line (#378)

When something in front of the API (a proxy or gateway) answered with an HTML
error page, the judge's error line pasted the whole page into `::error::`.
GitHub ends an annotation at the first line break, so the PR check showed only
`(InternalServerError: <html>`. It lost the sentence saying whether a re-run
might help, and never showed the HTTP status. Everything the page contained
also went into the log, which #352 had already ruled out for 200 responses.
The line now names the status and the body's size, for example `HTTP 502 with a
non-JSON body of 85 characters`, and fits on one line. JSON error bodies from
the API itself still show their message, because that is where the API says
what was wrong.
## 2026-10-16 — The PR-comment step describes a gateway error page instead of pasting it (#380)

Yesterday's #378 stopped the judge from pasting a proxy's HTML error page into
the job's error line. The PR-comment step talks to GitHub through its own small
HTTP helper and had the same problem: a 502 page from a proxy went into the log
line by line, and the PR check annotation showed only `<html>`. Error bodies
that are JSON, which is how GitHub itself reports a missing PR or a bad token,
still show their message, now on one line. Anything else is described by its
status and size.

## 2026-10-16 — A malformed comments page never causes a second PR comment (#382)

The PR-comment step finds its earlier comment by reading GitHub's list of
comments. If that response wasn't a list, it was treated as "no comments yet"
and a second report comment was posted, which is exactly the duplication the
step is built to avoid. Malformed entries crashed with a traceback and the exit
code that means "a regression". A malformed page is now a clear error that
writes nothing. If GitHub's reply to a successful write has an unreadable id,
the step falls back to the id it already knew instead of crashing.

## 2026-10-16 — A judge that matches the human labels perfectly no longer crashes calibration (#384)

The correlation between judge scores and human scores is always between -1 and
1 mathematically, but floating-point rounding can push it a hair past 1 when
the two agree exactly. The report generator checks that range, so the best
possible calibration crashed with a traceback and no report. The correlation
is now clamped to the valid range, and a perfectly agreeing judge gets a PASS
report.

## 2026-10-16 — Equal averages show a change of zero on Python 3.11 too (#386)

Comparing two runs stored in the SQLite database could report a tiny nonzero
change (-0.0000000000000001) between runs whose averages were exactly equal.
On Python 3.11 the floating-point sum depends on the order the scores are
added, and the database returned them sorted by example id instead of in the
order they were scored, so a check from #336 failed for one run. Rows now load
in the order they were scored, and the check accepts the stored average from
any supported Python version's way of summing.

## 2026-10-16 — A failing κ check never prints "-0.000 < 0.000" (#388)

With a calibration threshold of 0 and a κ just below zero, the CI annotation
said "Cohen's κ -0.000 < threshold 0.000", which reads as false because both
numbers are zero. The helper that widens numbers until they look different
stopped as soon as the text differed, and "-0.000" and "0.000" are different
text for the same number. It now keeps widening until the two numbers differ,
so the line reads "-0.0005 < threshold 0.0000".

## 2026-10-15 — A gateway error page is described, not pasted, in the error line (#378)

When something in front of the API (a proxy or gateway) answered with an HTML
error page, the judge's error line pasted the whole page into `::error::`.
GitHub ends an annotation at the first line break, so the PR check showed only
`(InternalServerError: <html>`. It lost the sentence saying whether a re-run
might help, and never showed the HTTP status. Everything the page contained
also went into the log, which #352 had already ruled out for 200 responses.
The line now names the status and the body's size, for example `HTTP 502 with a
non-JSON body of 85 characters`, and fits on one line. JSON error bodies from
the API itself still show their message, because that is where the API says
what was wrong.

## 2026-10-16 — The demo capture script works with a relative output folder (#390)

`scripts/capture_demo.py --output-dir demo-out` copied the drift report and
then crashed while opening it in the browser, because a file URL needs an
absolute path. The path is now made absolute first.

## 2026-10-19 — A huge `list --limit` is a usage error, not a crash (#392)

`eval-harness list --limit` accepted any positive whole number, but the run
database can only store numbers up to 9,223,372,036,854,775,807. A bigger limit
crashed with a traceback and the exit code that means "a regression" when a
database existed, and quietly printed "no runs" when one didn't. It is now
refused with a clear error and the usage-error exit code either way.

## 2026-10-19 — A mistyped `comment --repo` is a usage error, not a "regression" (#394)

If `--repo` had a space, an accented letter or a line break in it, the
PR-comment step crashed with a traceback while building the web request. It
exited with the code that CI reads as "a regression was found". It now checks
that `--repo` looks like a GitHub `owner/name` before doing anything else, and
it refuses a bad value with a clear error and the usage-error exit code. The
lower-level request helper also turns an address it can't send into the same
kind of error, for code that calls it directly.

## 2026-10-19 — The demo-capture script refuses an absurd pause up front (#396)

`scripts/capture_demo.py --pause-seconds` already refused infinity because
it crashed the script after the first stage had run. A very large but finite
number, like 10 billion seconds, crashed the same way. Pauses over an hour are
now refused with a clear error before anything runs.

## 2026-10-19 — A judge reply the run database can't store is a clear error, not a "regression" (#398)

If the judge's one-sentence reasoning contained a broken character (half of an
emoji's escaped pair, which a misbehaving gateway or a custom backend can send),
`eval-harness run` judged every row, then crashed while saving the run. It
showed a traceback and used the exit code that CI reads as "a regression was
found", and nothing was saved. The run now stops at the row with the bad reply,
names it, and exits with the usage/I-O error code.

## 2026-10-19 — A garbled reply from GitHub is a clear error, not a "regression" (#402)

If GitHub, or a proxy in front of it, sent a reply that broke partway through
(a body cut short, a broken chunk, a first line that isn't HTTP, or far too
many or too-long headers), the PR-comment step crashed with a traceback. It
exited with the code that CI reads as "a regression was found". These replies
now produce one clear error line that names the request, with the usage/I-O
error exit code, the same as a refused connection or a timeout.

## 2026-10-20 — A judge score of "-0" is plain zero (#404)

A judge that answered `SCORE: -0` had its score stored as negative zero. The
JSON run file kept the minus sign and the SQLite store dropped it. Comparing
the same two runs from the database printed `0.000`, while comparing them
from the JSON files (the path the CI comment uses) printed `-0.000`. The
calibration report showed `-0.00` too. Negative zero now becomes zero when
the score is parsed, and also when a custom judge builds a score directly.

## 2026-10-20 — The demo prints the same thing every time (#408)

The demo recording script promises that re-recording gives identical frames,
but the regression example created new random run ids every time it ran, so
the printed ids and the comparison header changed between recordings. The
example now uses fixed run ids and prints them in full.

## 2026-10-20 — A GitHub token with a stray newline is refused without printing it (#406)

If `GITHUB_TOKEN` or `GH_TOKEN` ended in a newline (a secret pasted with one,
or a Windows-style `.env` file), the PR-comment step's error line printed the
token itself. On GitHub, secret masking may hide it, but a local terminal or
another CI system shows it in full. The token is now checked before anything
is sent. If it contains a newline, a space, a control character or a
non-ASCII character, the step stops with an error that says which variable
is wrong and why, and never shows the value. Request errors that could quote
a header no longer copy that text into the error line either.

## 2026-10-20 — A bad judge model name or judge reply is caught before calibration pays for it (#407)

`eval-harness run` already refused a model name containing a byte with no
UTF-8 encoding when it came from `--model`. It did not check the same name
when it came from the `EVAL_HARNESS_JUDGE_MODEL` environment variable, and
`calibrate` checked neither source. On those routes the Anthropic SDK crashed
with a traceback and used the exit code CI reads as a finding. Both commands
now check the model name the judge will actually use before doing anything
else, and stop with the usage/I-O error code. `calibrate` also stops at the
first judge reply it could not write into the report. Before, it paid for all
50 judge calls and then failed when writing the report.

## 2026-10-20 — Old result files no longer print "-0.000" (#412)

The previous fix (#404) stopped the harness from writing a judge score of
"negative zero". Result files written before that fix still contained it, and
the commands that read those files printed `-0.000` next to `0.000`. That
affected `diff-json`, the PR comment, and the calibration report. Every reader
now treats negative zero as plain zero, using one shared helper so the readers
stay consistent. It also covers a case the issue did not list: a regression
threshold of `-0` printed as `-0.000`. Comparing an old file through `diff-json`
now prints exactly what `diff` prints from the database.

## 2026-10-21 — `validate --calibration` and `calibrate` now agree on whitespace at a row's edge (#415)

The calibration validator trimmed every kind of Unicode whitespace from each
line, but the loader that `calibrate` uses removed only the newline. A row that
started or ended with a non-breaking space, an ideographic space or an ASCII
separator control therefore passed the pre-flight check, and `calibrate`
then refused it as invalid JSON. The loader now trims lines the same way the
validator does, which is also how the golden-dataset loader and validator
already work. A new test checks every whitespace character Python recognises
at both ends of a row and confirms the two functions give the same answer.

## 2026-10-21 — A threshold of "-0" no longer prints as "-0.000" (#416)

The #412 fix missed two thresholds. `calibrate --threshold-kappa -0` wrote
`threshold for κ: -0.000` in its report, and `compute_drift` called with a
drift threshold of `-0.0` printed `-0.0000` in the HTML table. Both now treat
negative zero as zero. The kappa check already returned a cleaned-up value,
but nothing used it: the report and the command line both kept the value as
typed. Both now use the checked value, which also fixes the `::error::` line
printed when kappa is below the threshold. No other range-checked number in
the harness appears in any output, so this class should now be closed.

## 2026-10-22 — A constant judge now gets a correlation of exactly 0, not "-0.000" (#420)

`pearson_r` is documented to return exactly 0 when either list of scores has
no spread. It decided that by checking whether the computed variance was zero.
For a judge that always gave the same score, say 0.05, rounding made the
average land a hair away from 0.05. The variance then came out as a tiny
non-zero number, the check missed it, and the correlation was rounding noise
that the report printed as `-0.000`. The function now checks directly whether
all the scores are equal before doing any arithmetic. The issue's suggested
reproduction, using the bundled calibration file, did not actually show the
bug: every human score in it is 1.0, which was already handled. The new test
uses hand-written scores instead.

## 2026-10-22 — An input identical to a golden input is now at distance 0, not slightly below it (#419)

The drift report lists the candidate inputs furthest from the golden set,
with each input's distance to the nearest golden cluster. That distance was
computed as one minus a cosine similarity with no bound. Rounding can put an
input's similarity to an identical cluster centre a hair above 1, so an exact
copy of a golden input was reported at about -0.0000000000000002 and the HTML
table showed `-0.000`. The distance is now clamped to its valid range of 0 to
2. The similarity function itself is unchanged, because clustering uses it to
pick the closest centre, and clamping there could create ties that move
inputs between clusters.

## 2026-10-22 — A key written twice in one row is now refused instead of silently using the second value (#421)

Every file the harness reads goes through one JSON reader, and that reader
used Python's default behaviour for a key that appears twice in the same
object: keep the last value, say nothing. So a hand-edited calibration row
with `"human_score"` written twice quietly used the second label, and a
dataset row with `"id"` written twice quietly used the second id. `validate`
reported both files as clean. The reader now refuses a repeated key as
invalid JSON, so `validate` lists it as a parse error and the loaders, `run`
and `drift` reject the file the same way they reject any other broken row.
The same key at different levels of nesting is still fine. Every data file
committed to the repo still loads unchanged.

## 2026-10-23 — Inputs whose words cancel out are now treated as uncomparable instead of maximally distant (#426)

The drift report's embedding turns each word into a +1 or -1 in one of 64
slots. When two words land in the same slot with opposite signs they cancel,
so a short input like "what refund" ends up as an all-zero vector, the same
thing an input with no words produces. The check for "can this input be
compared" only asked whether the input had any words, so these inputs counted
as comparable. They were reported at the maximum distance of 1.000 and pushed
real inputs out of the "most distant" list. Even an input identical to a
golden one was reported at 1.000. The check now looks at the actual vector,
so these inputs are counted as uncomparable like the wordless ones. Two of
the older off-support test cases had been relying on this kind of input
without anyone noticing, so they were found again with inputs that don't
cancel.

## 2026-10-23 — The docs now say "uncomparable" is decided at the report's embedding size (#429)

The fix for #426 made the "can this input be compared" check depend on how
many slots the embedding uses, because which words cancel each other out
changes with the slot count. The drift report already used the right slot
count. But the docs for the uncomparable count, and for `compute_drift`,
still pointed at the check without saying which size to use, and that means
the default of 64. Run with 32 slots, following the docs gave the opposite
answer for the issue's example: the input they called uncomparable was
clustered and reported, and the one they called fine was counted as
uncomparable. Both docstrings, the README and the architecture doc now
name the size-aware call. New tests check the wording and pin the count at
several non-default sizes.

## 2026-10-23 — Writing a dataset with a deeply nested value now raises the documented error instead of a crash (#430)

`dump_jsonl` promises that anything it can't write is refused with a
`ValueError` that names the example and the field. A free-form field like
`provenance` nested thousands of levels deep broke that promise. Python's
JSON encoder ran out of stack and raised a `RecursionError`, which is a
different kind of error and gets past code that only catches `ValueError`.
How deep is too deep depends on the Python version: about 1,000 levels on
3.11, about 10,000 on 3.12, and 3.14 copes with far more. So the writer now
catches the encoder's own failure, works out which field caused it, and
raises the documented `ValueError`. It does not enforce a fixed depth limit,
because the reader accepts much deeper files than the 3.11 encoder can write,
and a shared limit would have made the reader reject files it reads today.
Nothing is written to disk when the error happens. While testing this I
found that the check that walks these values uses memory that grows with the
square of the depth, and filed that separately as #432.

## 2026-10-23 — The record check now uses memory in step with nesting depth, not its square (#432)

Before a record is loaded or written, a walk checks every value in it, and
it built the full text path to each value (like `provenance.p[0][0]...`) as
it went. A value nested N levels deep gave each level a path string of
length N, so memory grew with the square of the depth: about 218 MB at
12,000 levels and 605 MB at 20,000. Each value now keeps only a link to its
parent and its own piece of the path, and the full path is put together
only when there is a problem to report. The same walk now peaks at 2.8 MB
and 6.6 MB. Reported paths are the same as before, character for character.
New tests check that, including the odd case of empty-string keys, where
the old code left out the dot. Another new test fails if memory starts
growing faster than the depth again.

## 2026-10-26 — The PR comment headline can no longer contradict the table under it (#435)

A delta file stores per-row results and a summary of counts, and the PR
comment builds its headline and verdict icon from the summary alone. The
reader never checked the summary against the rows. If a delta file had lost
its summary, the comment said `[=] ... flagged 0` directly above a row
marked with a warning, and still exited 0. The reader also accepted rows the
diff could never have produced, such as an `unchanged` row that was also
flagged, or the same example listed twice. The diff now works out each row
from a single helper, and the reader and the constructor check every row
against that same helper. They also check that each summary count matches
the rows, so a contradictory file is refused with exit 2. A missing count is
still fine when the rows would give zero. A missing mean change can't be
checked against the rows, so it now shows as a dash instead of a made-up
`+0.000`. Every documented command gives exactly the same output as before.

## 2026-10-27 — The delta cell is worked out from the same exact difference as the flag (#437)

Since D-034, whether a row is flagged depends on the exact decimal
difference between its two scores, but the delta cell beside the flag was
still worked out from the rounded float that the JSON stores. That float
can land exactly on the threshold, so `0.8 → 0.7` and
`0.2 → 0.09999999999999999` both printed `-0.100` at a 0.1 threshold, one
flagged and one not. That is the same output #291 fixed. Both the PR
comment and the terminal table now work out and print the cell from the
exact difference, adding digits until the printed number falls on the
right side of zero and of the threshold. The flagged row now reads
`-0.10000000000000001`. The mean change in the headline is only compared
against zero, which rounding can't cross, so it is unchanged. The JSON
value is also unchanged. The demo commands give exactly the same output as
before.

## 2026-10-27 — The #291 test now reads the delta cell as the decimal it prints (#440)

The test that checks every printed delta cell against its row's verdict
converted each cell back to a float before comparing it with the
threshold. A float can't tell `-0.10000000000000001` apart from `-0.1`,
so the test would have called #437's correct flagged cell wrong, and it
would have passed the old, wrong `-0.100`. It only stayed green because
its random inputs never landed exactly on the threshold. It now reads
cells back as exact decimals, which is what the flag is decided on. It
also adds rows that sit right on each threshold as floats, and it checks
that some of those rows are flagged and some are not. Run against the
renderers from before #437, the stronger test fails and the old one
passes. Only the test changed; nothing in the shipped code did.

## 2026-10-27 — A calibration result can no longer state a κ its own rows contradict (#438)

A calibration result holds the per-row human and judge scores plus two
summary numbers, Cohen's κ and Pearson r, and the report puts its PASS/FAIL
verdict and labels on those two numbers. The result already checked that its
row count matched its rows, but nothing checked the two numbers. So a result
built by hand with κ = 0.95 over four rows where the judge disagreed with
the human every time rendered "PASS, almost perfect". The rows actually give
κ = -1. The result now recomputes κ and r from its rows, using the same
helper the real calibration run uses, and refuses any value that is not
exactly the same number. There is no tolerance, because κ is what the CI
gate compares against, and a tiny rounding gap once flipped PASS to FAIL
(#283). A result with no rows has nothing to check against, so it is
accepted as before. Real calibration runs are never refused, which a test
checks over 40 randomly generated datasets.

## 2026-10-27 — The two score cells in the delta table print the scores themselves (#443)

When a delta row's change sits right on the threshold, the table adds digits
until the numbers read the right way. The change cell was already worked out
from the scores' exact decimals (#437), but the baseline and current cells
beside it were printed from the computer's binary approximation. At 17
digits that shows the approximation's noise: a score of 0.2 printed as
`0.20000000000000001`, and the two cells did not subtract to the change
printed next to them. Both cells now come from the scores' decimals. Once a
row needs more than 15 digits, every cell in it, including the change, is
the exact number, so a reader subtracting the two scores gets exactly the
change shown. The demo commands give exactly the same output as before.

## 2026-10-27 — A new or removed row prints its score the way a paired row does (#446)

Since #443 the delta table prints a row's two scores from their exact
decimals, rounding a tie to the even digit. A row that exists in only one
of the two runs has a single score, and that cell was still printed the old
way. So the same score could read two ways in one column: 0.0005 showed as
`0.000` beside its pair and `0.001` on its own. Both the PR comment and the
terminal table now print the lone score the same way as the pair. A test
checks all 1000 four-digit ties at once. The demo commands give exactly the
same output as before.

## 2026-10-27 — The calibration report prints a zero κ or r without a minus sign (#445)

A calibration result that states its agreement score (κ) or correlation (r)
as negative zero printed `-0.000` in the report's table. An earlier fix
(#416) had removed that sign from the threshold line only. The report now
prints `0.000` for both, and the whole report for a negative zero is now
identical to the report for zero. Only a result built by hand with no rows
can carry a negative zero: the calibration arithmetic itself never returns
one, which a new test checks over a grid of inputs.

## 2026-10-28 — A delta file's average change must match its own numbers (#449)

Last week's fix made the delta report refuse a summary whose counts disagree
with its rows. It left the average change unchecked, on the belief that it
could not be checked. It can: the file holds both runs' averages and every
score. A hand-edited average of +0.5, sitting over averages of 0.77 and 0.84,
was posted as the PR comment's headline. That file is now refused with a
clear error. The check accepts every value the real diff could have written,
including files written before an earlier rounding fix. A stricter version
wrongly refused about 13% of genuine files, because Python 3.11 adds numbers
in an order-dependent way, and the tests now pin that case. PR #450.

## 2026-10-28 — Saving a dataset with a huge number now says which example (#451)

An integer with more than 4,300 digits cannot be written to JSON by Python
without changing a global setting. Saving a dataset that held one failed
with Python's own message, which named no example. The same number is already
refused when a file is read. Saving now fails with the dataset's usual error,
naming the example, its id and the field, and the file on disk is left
untouched. PR #452.

## 2026-10-29 — A typo inside an expected answer is now refused (#453)

The dataset loader already refused an unknown top-level field, so that a
typo would not be silently ignored. Inside each expected answer, though, it
only checked that `kind` and `value` were present. A misspelt key (`"valu"`)
or a guessed option (`"flags"`) therefore passed validation, and saving the
dataset dropped it without a word. Such an answer is now refused with an
error that names its position and the extra keys. A bad `kind` still gets
its own message first. `provenance` stays free-form, as documented. PR #454.

## 2026-10-30 — Two suites on one PR now keep two comments (#455)

Every sticky comment carried the same hidden marker. A project that posts
one comment per suite, as the README's workflow does, ended up with a single
comment that each suite overwrote in turn. A regression in one suite could
vanish under another suite's clean result. The marker now names the suite,
with the name encoded so it cannot break out of the hidden HTML comment, and
each suite keeps its own comment. A comment posted before this change is
taken over by the first suite to post, so it is not left stale. The related
#456 (ignore comments that only quote the marker) was not changed. The
recorded decision D-009 explicitly chose "the marker appears anywhere in the
comment", so changing that is JT's call. PR #458.

## 2026-10-30 — A read-only output file is no longer silently overwritten (#457)

Every write goes through a helper that writes a temporary file and renames
it over the target, so an interrupted write can't leave a half-written
file. But a rename only needs permission on the directory. So a file made
read-only with `chmod 444` was rewritten anyway: `--out`, `--report` and
`drift --output` replaced it and reported success. A plain file write
refuses in that case, and the CLI already documented a read-only path as an
error with exit 2. The helper now checks that an existing target is
writable before it starts. The pre-flight check that `run` and `calibrate`
do before calling the judge now asks the same question, so a read-only
output is refused before any judge call is paid for. New files and writable
files behave as before. PR #459.

## 2026-12-01 — `--out /dev/null` works, and a named pipe stays a pipe (#461)

Every write goes through a helper that writes a temporary file beside the
target and renames it over the target. That is the wrong thing to do when
the target is not an ordinary file. `--out /dev/null`, the usual way to say
"run it and throw the file away", failed because no temporary file can be
created in `/dev`. A named pipe given to `--out` was replaced by an ordinary
file, so the program reading the pipe waited forever. The helper now writes
directly into a target that already exists and is neither an ordinary file
nor a directory, as a plain file write does. The pre-flight check that `run`
and `calibrate` do before calling the judge gives the same answer, from the
target's own write permission, without opening it. Ordinary files, new
files, read-only files and directories behave as before. Not checked: running
as root on Linux, and a Unix socket as the target. PR #464.

## 2026-12-01 — The documented upsert call works again, and a stray surrogate is a clean error (#460)

Two problems in the PR-comment path. First, after #458 gave each suite its
own hidden marker, the library function that posts the comment still looked
for the old shared marker by default. The call shown in the module's own
documentation therefore failed with "body is missing the sticky marker" on
every comment the renderer produces. The function now reads the marker from
the first line of the comment it is given. It also takes over a comment
posted before #455, as the command line already did. Passing a marker
explicitly works as before, and how a marker is matched against existing
comments (#456) is unchanged.

Second, a delta file can be edited by hand, and a half-formed Unicode
character (a lone surrogate, written `\ud800` in JSON) in the suite name, a
run id or an example id made `eval-harness comment` crash with a traceback
and exit code 1. Exit 1 is the code the workflow reads as "a regression was
found". It is now refused with a one-line error and exit 2.

This fix is wider than the issue proposed. The issue suggested refusing the
character only when a delta file is read. The check was put in the rules
shared by the reader and by the code that builds a delta from two runs,
because `diff-json` had the same crash: of 18 combinations tried on main, 7
ended in a traceback. All 18 now exit 2. The price is that `diff-json
--format json`, which used to exit 1 and write a delta file that `comment`
then crashed on, now exits 2 as well, and one existing test that pinned the
old exit code was rewritten. The PR calls this out for JT to confirm.
PR #463.

## 2026-12-01 — A misspelt marker argument now stops the run (#462)

The pytest marker `@pytest.mark.eval(...)` looked up the six arguments it
knows by name and never looked at anything else. A misspelt
`treshold=0.9`, the CLI's flag name `threshold_drop=0.9`, or arguments
passed without a name were dropped, and the test ran at the default
threshold of 0.6. With a judge scoring 0.7, a test its author meant to gate
at 0.9 passed all 10 rows. The marker now refuses any positional argument
and any keyword it does not read. The error comes during collection, before
any judge call, names the argument, suggests the likely spelling, and lists
the accepted names. The architecture doc described the marker with a
`judge=` argument that never existed; it now lists the real six.

Not changed: when two eval markers reach one test, the closest one is used
and the other is ignored. Stacked on one function, the lower decorator
wins. That may be a mistake worth refusing or ordinary pytest overriding,
so it is filed as #465 for JT. PR #466.

## 2026-12-02 — Issue #465: two eval markers at one level
**Duration:** ~40 min · **Branch:** session/2026-12-02-0818-issue-465

- When two `@pytest.mark.eval` markers reached one test at the same level, the plugin used one and ignored the other. Stacked on a function, the bottom decorator gated, so a `threshold=0.9` written above a `threshold=0.1` passed all 10 rows with a judge scoring 0.7. That is now a collection error naming the test, the level and the arguments that differ.
- A marker on a function still overrides one on its class, and a class's overrides its module's. A marked class inheriting from a marked base class is refused, because pytest puts both markers on the one class node and the base's was the one used.
- Recorded as D-035. This memory entry was written on 2026-12-03; the 12-02 run ended before its memory commit.

**Why this work, this session:** it was the follow-up #462 left open, and a gate that does not run is the failure this plugin exists to prevent.

**Open questions / blockers:** none.

**Next session:** #467 (unchecked `suite`, `rubric`, `answer_source`, `judge_backend` values).

## 2026-12-03 — Issue #467: marker values checked at collection
**Duration:** ~15 min · **Branch:** session/2026-12-03-0820-issue-467

- `@pytest.mark.eval` checked the names of its arguments but not most of their values. `suite=None` and `rubric=123` were turned into text and all 10 rows passed, with the judge given the rubric "123". `answer_source=object()` and `judge_backend=None` collected all 10 rows and then failed each one in setup with an error about the plugin's internals.
- Each of these is now one error during collection that names the argument and shows the value, before any judge call. Of the 35 combinations tried (five arguments, seven wrong-typed values), 32 are refused and 3 are accepted: an empty or blank `suite` string, and `rubric=None`, which means the default rubric.
- Kept working on purpose: a `pathlib.Path` dataset, and any object that has the one method the plugin calls (a stub, a mock).
- The issue left two questions for JT. Both were answered the narrow way: a `Path` dataset stays, and a `suite` that is not a string is refused while any string, even an empty one, is kept, because the plugin never reads the suite name.

**Why this work, this session:** it was the follow-up #465 left open.

**Open questions / blockers:** whether an empty `suite` string should also be refused. Passing a class instead of an instance (`answer_source=DatasetEchoSource` without parentheses) still fails once per row; not filed.

**Next session:** nothing queued from this issue. PR #470.

## 2026-12-07 — Issues #471 and #472: an eval marker on `pytest.param` is refused
**Duration:** ~10 min to this entry, resuming uncommitted work from 2026-12-04 · **Branch:** session/2026-12-04-0824-issue-471

- An eval marker written on a parameter set, `pytest.param(..., marks=pytest.mark.eval(...))`, was never read when tests were collected. Next to a marker on the function it was ignored completely: a param marker with four mistakes in it passed all 10 rows with 10 judge calls and nothing reported. On its own it left one test without dataset rows, which failed in setup with `fixture 'eval_row' not found`.
- Both are now one error during collection that names the test and says the marker belongs on the function, class or module. No judge call is made. Other marks on `pytest.param`, such as `skip` and `xfail`, work as before.
- #472, same file and same PR: `threshold=10**400` raised a bare `OverflowError`; it now gets the same threshold error as every other unusable value.
- Suite went from 3808 to 3834 passed (28 skipped) on Python 3.12 and 3.11. With the source change reverted, 15 of the 26 new tests fail and 11 pass as controls.
- The code and tests were mostly written by the 2026-12-04 session, which was interrupted before committing. This session rebased them, reproduced both issues on current `main`, reworded two sentences of the error message, and ran the probe and gates.

**Why this work, this session:** #465 had noted the param case and set it aside; #471 tracked it.

**Open questions / blockers:** none. Not verified against pytest 8.0, the lowest version the package allows; both environments installed 9.2.0.

**Next session:** #475, a class-level eval marker on a `unittest.TestCase`, which ends in the same setup error for a different reason. PR #474.

## 2026-12-04 — Issue #469: `--out /dev/stdout` with a redirected stdout (entry written 2026-12-07)
**Branch:** session/2026-12-03-0820-issue-469 · **PR:** #473, merged 2026-12-07

This entry was written by the #471 session on 2026-12-07, because the #469 session was interrupted before its memory commit. Everything here is taken from the merged PR #473 description and file list; nothing was re-measured.

- `--out /dev/stdout` worked when stdout was a pipe and failed when the same command was run with `> o.txt`, leaving `o.txt` empty. `atomic_write_text` and `check_writable` now recognise a path that stands for an open descriptor (`/dev/stdout`, `/dev/fd/N` and similar) and the writer writes to a duplicate of that descriptor, with no temp file and no rename.
- `check_writable` used to pass a unix socket that the writer then could not open. Both now refuse a socket with one `OSError`.
- Two files changed: `eval_harness/io_utils.py` and a new test file with 54 tests. The PR reports 45 of the 54 red against the unfixed source, and 3807 passed, 28 skipped on Python 3.12.12 and 3.11.14.

**Open questions / blockers:** the PR lists Linux as verified only by CI, and Windows as out of scope.

## 2026-12-09 — Issue #475: an eval marker on a `unittest.TestCase` is refused
**Duration:** ~15 min to this entry, resuming uncommitted work from 2026-12-08 · **Branch:** session/2026-12-08-0817-issue-475

- An eval marker on a `unittest.TestCase` test never worked. pytest does not parametrize `TestCase` methods, so the plugin generated no dataset rows for them, and each test failed in setup with `fixture 'eval_row' not found`. Reproduced on current `main` with the issue's example: 1 error, exit 1, no judge call.
- It is now one error during collection that names the test, names where the marker sits (the method, the class, a base class or the module's `pytestmark`) and says to write the eval test as a plain function or in a class that does not inherit from `unittest.TestCase`. No judge call is made. The README's pytest plugin section says so too.
- A `TestCase` without an eval marker, an eval-marked plain class, an eval-marked function beside an unmarked `TestCase`, and a marked `TestCase` with no test methods all collect as before.
- One case changed that did not error before: an eval-marked `TestCase` under `@unittest.skip` used to be reported as 1 skipped and is now refused. A skipped plain function with an eval marker is already checked at collection in the same way.
- 18 new tests. The suite is 3853 passed, 28 skipped on Python 3.12 and 3.11. With the source change reverted, 12 of the 18 fail and 6 pass as controls.
- The code, tests and README paragraph were written by the 2026-12-08 session, which was interrupted before committing. This session reproduced the issue on `main`, read the change against the issue, ran the probe and the gates, and kept it as written.

**Why this work, this session:** filed from the #471 session as the remaining way to reach the same setup error.

**Open questions / blockers:** none. Making the marker work on a `TestCase` would need something other than parametrization (D-012) and is left for the maintainer to decide. Only pytest 9.2.0 was exercised.

**Next session:** none queued for the pytest plugin. PR #476.

## 2026-12-10 — Issue #477: an over-long pid in `/proc/<pid>/fd/N` is a write error, not a traceback
**Duration:** ~15 min, resuming uncommitted work from 2026-12-09 · **Branch:** session/2026-12-09-0829-issue-477

- `--out` / `--output` with a `/proc/<pid>/fd/N` path whose pid part had more than 4300 digits ended in a `ValueError` traceback at exit 1. The helper that recognises descriptor names converted the pid with `int()`, and Python refuses to convert a digit string that long. The same path one digit shorter was already the one-line `::error::failed to write` at exit 2.
- The pid is now compared as text with this process's pid, after dropping leading zeros, so the digits are never converted. A pid of any length that is not ours gets the ordinary path rules.
- Checked beyond the issue's one command: `drift`, `validate`, `list`, `diff-json` and `calibrate` were each run with six over-long paths, and every run printed one error line and exited 2.
- 34 new test cases. The suite is 3887 passed, 28 skipped on Python 3.11 and 3.12. With the source change reverted, 13 of the 34 fail and 21 pass as controls.
- The code and tests were written by the 2026-12-09 session, which was interrupted before committing. This session ran the revert probe, the command sweep and the gates, and kept the change as written.

**Why this work, this session:** it was the only open issue in this repo that does not wait on a maintainer decision, and the work was already sitting uncommitted in a worktree.

**Open questions / blockers:** a zero-padded copy of this process's pid (`/proc/0<pid>/fd/N`) is still treated as this process, as it was before; Linux has no such name, so whether it should count is left open. Linux was not run locally.

**Next session:** none queued. PR #478.

## 2026-12-15 — Issue #479: a legacy sticky comment is kept when the PR has an exact multiple of 100 comments
**Duration:** ~10 min · **Branch:** session/2026-12-15-0829-issue-479

- The `comment` subcommand looks for its earlier comment on a PR by reading the comments 100 at a time. A comment posted before the marker named its suite is meant to be taken over by the first suite to post. When the PR had exactly 100, 200, ... comments, the last full page was followed by an empty one, and the search gave up at that empty page without returning the old comment it had already found. A second comment was posted and the old one was left stale.
- Reproduced on current `main` with a fake API: at 99, 101 and 250 comments the old comment was found and updated; at 100 and 200 it was not found and a new comment was posted. After the change all five find and update it.
- The change is one line: the empty-page exit returns the old comment's id, as the other two exits of the loop already did.
- 22 new test cases against a fake API that serves comments in pages. The suite is 3910 passed, 28 skipped on Python 3.11 and 3.12. With the source change reverted, 9 of the 22 fail and 13 pass as controls.

**Why this work, this session:** filed by the 2026-12-15 hunt; it needs no maintainer decision.

**Open questions / blockers:** none. Linux was not run locally, and the real GitHub API was not called.

**Next session:** none queued for the comment module. PR #481.

## 2026-12-16 — Issue #480: a doctest in an eval-marked module runs as a plain doctest
**Duration:** not measured (resumed from the 2026-12-15 session's uncommitted work) · **Branch:** session/2026-12-15-0837-issue-480

- Under `pytest --doctest-modules`, a doctest in a module whose `pytestmark` carries the eval marker inherits that marker. The plugin's always-on fixture saw the marker and asked for a judge score, which needs a dataset row. Only test functions are given dataset rows, so every such doctest failed in setup with `fixture 'eval_row' not found`.
- Reproduced with the plugin source from current `main`: a module with two doctests and one eval test over ten rows gave 10 passed and 2 errors. After the change it gives 12 passed.
- The change is a two-line early return: the fixture does nothing for an item that is not a test function. The README's pytest plugin section says doctests in an eval-marked module run as plain doctests.
- 10 new test cases run pytest inside pytest. They check that the doctests pass, that a failing doctest fails as a doctest, that the eval rows still fail below the threshold, and that the judge is called once per row and never for a doctest. The suite is 3921 passed, 28 skipped on Python 3.11 and 3.12. With the source change reverted, 6 of the 10 fail and 4 pass as controls.

**Why this work, this session:** filed by the 2026-12-15 hunt; it needs no maintainer decision. The previous session was cut off with the change written but not committed.

**Open questions / blockers:** none. Linux was not run locally, and only pytest 9.2.0 was tried.

**Next session:** none queued for the pytest plugin. PR #482.

## 2026-12-18 — Issue #483: drift and calibrate keep their status lines out of a report sent to stdout
**Duration:** about 10 min (08:18Z to 08:27Z by the clock) · **Branch:** session/2026-12-16-0835-issue-483

- `drift --output /dev/stdout` and `calibrate --report /dev/stdout` wrote the report to stdout and then printed their status lines to the same stream. Redirected to a file, the drift report was 10447 bytes instead of 10355 and ended with `</html>wrote /dev/stdout: length=0.729 ...`, at exit 0.
- A new helper, `io_utils.names_stdout`, says whether a path is an alias of descriptor 1. When it is, both commands print the status lines to stderr. For any other destination they stay on stdout. After the change the redirected file is byte-identical to the one `--output file.html` writes.
- The rule looks at the path, not at what the descriptor is open on. In a terminal, descriptors 1 and 2 are the same device, so a comparison of open files would have treated `/dev/stderr` as stdout.
- 39 new test cases, most of them running the command in a child process with stdout redirected, piped, or appended to a log. The suite is 3961 passed, 28 skipped on Python 3.11 and 3.12. With the two call sites reverted, 9 fail and 30 pass as controls.

**Why this work, this session:** filed by the 2026-12-16 sweep; it needs no maintainer decision, and the 2026-12-16 session was cut off after creating the branch.

**Open questions / blockers:** none. Linux was not run locally, and the calibrate case was measured only through the tests.

**Next session:** none queued for this. PR #484.

## 2026-12-22 — Issue #485: a closed stdout is one error line and exit 2
**Duration:** about 15 min for the resumed part (08:14Z to 08:27Z by the clock) · **Branch:** session/2026-12-21-0832-issue-485

- When the program reading the CLI's output closed the pipe early (`eval-harness diff-json ... | head -1`), the command ended in a `BrokenPipeError` traceback at exit 1, the code reserved for a finding. Small output did not fail in the command at all: Python's flush at exit printed "Exception ignored" and the process exited 120.
- A new helper, `io_utils.run_guarding_stdout`, now wraps the whole command in `cli.main` and in the `python -m eval_harness.drift` entry point. It flushes stdout before returning and turns a broken pipe into one `::error::failed to write to stdout` line on stderr and exit 2. Only a broken pipe is caught around the command, so a bug elsewhere keeps its traceback.
- When rows are flagged and stdout is closed, the exit code is 2 and not 1, because the report was not delivered.
- 39 new test cases. The child-process ones hand the command a pipe whose read end is already closed, so they do not depend on the host's pipe buffer size. The suite is 4001 passed, 28 skipped on Python 3.11 and 3.12. With the three source files reverted, 25 fail and 14 pass as controls.
- The draft left by the previous session replaced the dispatch chain with a table of handlers built at import time. Two existing tests patch a handler by name and failed against it, so the original chain was kept.

**Why this work, this session:** filed by an earlier sweep; it needs no maintainer decision, and the 2026-12-21 session was cut off with the fix drafted but uncommitted and untested.

**Open questions / blockers:** none. Linux was not run locally. A broken pipe raised inside a command by something other than stdout would be reported as a stdout failure.

**Next session:** none queued for this. PR #487.

## 2026-12-22 — Issue #488: with no stderr, diagnostics are dropped instead of written to stdout
**Duration:** about 12 min (08:48Z to 09:00Z by the clock) · **Branch:** session/2026-12-22-0848-issue-488

- When the harness was started with stderr closed (`2>&-`), Python set `sys.stderr` to `None` and every `print(..., file=sys.stderr)` wrote to stdout. `drift --output /dev/stdout 2>&- > drift.html` produced 10447 bytes instead of 10355, with the status line after `</html>`, at exit 0. A mistyped subcommand put argparse's usage text on stdout, and `run` left its delta table after the run JSON.
- `io_utils.run_guarding_stdout`, the wrapper #487 put around `cli.main` and the `python -m eval_harness.drift` entry point, now gives the command a stderr that discards what it is given whenever there is none, and sets `sys.stderr` back to `None` when the command returns. No individual `print` was changed. Exit codes are the same as with `2>/dev/null`.
- With descriptor 2 closed, the next file the process opens is given the number 2. A probe showed this was the report's temp file for `drift`, `diff-json --out` and `calibrate --report`. Nothing in the harness was found writing to descriptor 2 by number, so no corrupted report was measured, but the guard now holds the null device on a closed descriptor 2 while the command runs and closes it again afterwards.
- 28 new tests. The child-process ones start a real process with descriptor 2 closed and compare stdout byte for byte, and the exit code, with the same command under `2>/dev/null`. The suite is 4030 passed, 28 skipped on Python 3.11 and 3.12. With `io_utils.py` reverted, 21 fail and 7 pass as controls.

**Why this work, this session:** filed by tonight's sweep after #487 merged; it needs no maintainer decision.

**Open questions / blockers:** none. Linux and Windows were not run locally. A program that calls `eval_harness.drift.cli` directly does not pass through the guard.

**Next session:** none queued for this. PR #489.

## 2026-12-23 — Issue #490: `scripts/capture_demo.py` did not get the CLI's closed-stderr and closed-stdout handling

- #488 gave `eval-harness` a discarding stderr when descriptor 2 is closed, and #485 made a consumer that closed stdout early one error line at exit 2. Both were added to `cli.main`. `scripts/capture_demo.py` has its own `main` and its own promise of the same exit-code contract, and was left as it was.
- Measured before the fix: with `2>&-`, a mistyped flag put 148 bytes of usage text on stdout, and the two `::error::` paths put their line there. With the reader of stdout gone, the script ended in "Exception ignored ... BrokenPipeError" at exit 120.
- `main` now runs through `run_guarding_stdout`, as `cli.main` does, with argument parsing inside it. After the fix stdout is empty in those three cases and the closed-stdout case is one `::error::` line at exit 2.
- 12 new tests with real child processes. Against the unfixed script 7 fail and 5 pass as controls. The suite is 4043 passed, 28 skipped on Python 3.11 and 3.12.

**Why this work, this session:** found by re-running last night's #488 fix against every entry point in the repo. The PR for #488 listed what it did not cover and this script was not on the list.

**Open questions / blockers:** none. The three scripts under `examples/` were left alone: they take no arguments and write nothing to stderr.

**Next session:** none queued. PR #491.

## 2026-12-24 — Issue #492: a redirected comment POST was reported as "upserted ... id=0" with nothing posted

- `urllib` follows a 301, 302 or 303 on a POST by sending a GET with no body to the new location. For the POST that creates the sticky comment, that GET returned the comment list under a 200, and `eval-harness comment` printed `upserted sticky comment id=0` at exit 0. GitHub answers the old path of a renamed or transferred repository with a redirect, so a stale `--repo` could reach this.
- `_do_request` now checks, for a POST or PATCH, whether the reply came through a redirect, and raises the `RuntimeError` the CLI already reports as one `::error::` line at exit 2. The message names where the request was redirected to and says to check `--repo`. A 307 or 308 on the POST, and any redirect on the PATCH, were already errors; their message now names the `Location` too. The listing GET still follows a redirect.
- The write is refused, not sent again to the new location. Re-sending would need a rule for when the token may go to the new URL.
- The first version used a separate opener for writes that does not follow redirects. Three existing tests in `test_comment_bad_repo.py` replace `request.urlopen` to stand in for the network, and with the separate opener their POST went to the real API (with the token `dummy`, answered 401). The check was moved to after `request.urlopen` returns, so every request still goes through the one place the tests replace. The cost is that `urllib` still sends one GET with no body to the new location before the error.
- 26 new tests against a loopback server. With `comment.py` reverted, 19 fail and 7 pass as controls. The suite is 4070 passed, 28 skipped on Python 3.11 and 3.12.

**Why this work, this session:** filed by tonight's hunt and reproduced on `origin/main` before any change; it needs no maintainer decision.

**Open questions / blockers:** none for this issue. Seen while measuring and not changed here: the listing GET forwards the Authorization header to a different host when it is redirected there. Linux was not run locally, and what status api.github.com gives a POST to a renamed repository was not tested.

**Next session:** none queued for this. PR #493.

## 2026-12-25 — Issue #494: the GitHub token followed a redirect to another host, and a redirected POST still sent one GET

- `comment.py` used urllib's default redirect handling, which re-sends every header to wherever a `Location` points. The comment-listing GET therefore carried the Bearer token to another host or port, and a POST answered with a 301, 302 or 303 was re-sent as a GET with no body (and the token) before the check from #493 could refuse it. The CLI always starts at `api.github.com`, whose own redirects stay on that host, so this was hardening for a proxy or a library caller passing `api_base`.
- The test suite got a guard first, before `comment.py` was touched: an autouse fixture that fails any test which connects to a non-loopback address or looks up a host name other than `localhost`. An earlier attempt at #493 had sent six real POSTs to api.github.com from the suite when a new opener went around the tests' replacement of `request.urlopen`. With the guard alone the existing suite was green (4100 passed, 28 skipped on Python 3.11).
- Requests now go through an opener whose redirect handler follows a redirect only for a GET to the same scheme, host and port. Any other redirect is the existing `RuntimeError` naming the status and the `Location`, and nothing is sent to the new location. A `Location` with a user-info part, or with a scheme other than http or https, counts as another origin.
- `request.urlopen` cannot be given a redirect handler. So that the existing tests keep working, `comment._open` uses its own opener only while `request.urlopen` is still the standard-library function; a replaced `request.urlopen` receives every request as before. This is production code that exists for the tests, and the PR says so.
- Seven assertions from #493 that described the stray GET were updated (the POST 301/302/303 rows, the CLI rows for the same codes, and the redirect-back-to-itself case); the PR lists them.
- 142 new tests: 29 for the guard and 113 for the redirect rule, against two loopback servers. With `comment.py` reverted, 66 of the 168 tests in the affected files fail and 102 pass (the guard tests and marked controls). The suite is 4214 passed, 28 skipped on Python 3.11 and 3.12.

**Why this work, this session:** resumed from a run that was cut off on 2026-12-24 after posting the plan and drafting the guard. The draft guard was kept with one change: it requested the `monkeypatch` fixture, which changed teardown order and broke an unrelated test's umask fixture, so it now patches and restores by hand.

**Open questions / blockers:** none for this issue. Linux was not run locally. Seen and not changed: on Python 3.14, `test_the_two_output_sizes_straddle_pythons_stream_buffer` fails on `origin/main` as well, because that interpreter's default stream buffer is 131072 bytes.

**Next session:** none queued for this. PR #495.
