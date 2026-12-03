# Core Decisions

Strategic decisions for this repo, with reasoning. Append-only — superseded decisions are marked, not removed.

## D-001 — Scope locked to portfolio handoff §2 (2026-05-10)
**Decision:** Scope of this repo is fixed by the portfolio handoff document, section 2.

**Why:** The handoff spec was deliberated; ad-hoc scope expansion within a session is the failure mode this prevents.

**Alternatives considered:** None — this is a baseline.

**Reversibility:** Expensive. Scope changes require a deliberate revisit and a new decision entry.

**Related issues:** —

## D-002 — `expected_outputs` is a list of typed objects (2026-05-11)
**Decision:** Each acceptable answer in a golden dataset is `{kind, value}` rather than a plain string. `kind` is one of `exact | semantic | regex`.

**Why:** The judge wrapper (#2) needs to know how to compare each expected output — exact-match for short factual answers, embedding/LLM judgment for semantic equivalence, regex for span-based assertions. Encoding the comparator with the data avoids a separate "how to compare this row" config that drifts from the data, and means the format is forward-compatible with new `kind`s without a schema revision.

**Alternatives considered:**
- `list[str]` (plain strings) — rejected: would force one global comparator per dataset, or a sidecar config keyed by id. Both are worse.
- Single `expected: str` field — rejected: real factual QA routinely has multiple acceptable answers ("Paris" / "Paris, France"), and short-answer eval needs them.

**Reversibility:** Cheap. The dataset format is opaque to consumers other than the loader; we can migrate `v0.1 → v0.2` if needed.

**Related issues:** #1, #2

## D-003 — `dataset_version` is opaque metadata (2026-05-11)
**Decision:** `dataset_version` is a free-form string owned by the dataset author. The loader treats it as opaque and only enforces that it's identical across every line in a file.

**Why:** Different datasets have different versioning conventions (semver, date-stamped, domain-stamped). Forcing one convention buys nothing — the harness only needs the version to be (a) stable per file and (b) a join key for PR-comment eval diffs. Both work with any non-empty string.

**Alternatives considered:**
- Require semver in the loader — rejected: authors already use whatever convention fits their data; this would just force them to invent fake versions.
- Allow mixed versions in a single file — rejected: makes the PR-comment join key ambiguous and hides bad data merges.

**Reversibility:** Cheap. Stricter validation can be layered on later without changing the on-disk format.

**Related issues:** #1, #6

## D-004 — Judge backend is a single-method `Backend` Protocol (2026-05-15)
**Decision:** `eval_harness.judge.Backend` is a Protocol with one method, `complete(system: str, user: str) -> str`. `Judge` takes any conforming backend. The production binding is `AnthropicBackend`; tests use a deterministic dict-lookup stub.

**Why:** The judge wrapper has to be testable without an API key, otherwise CI gates on a paid resource (the failure mode that makes test suites brittle). A single-method Protocol is the smallest possible seam — implementations don't inherit, they just expose `complete`. Adding a new provider is one new class with one method, no framework plumbing.

**Alternatives considered:**
- Hard-coded Anthropic client inside `Judge` — rejected: tests would need the SDK installed and an API key set even for unit-level work.
- Abstract base class — rejected: adds unnecessary inheritance ceremony for what's structurally a one-method seam.
- Dependency-injection container — rejected: gross overkill for one optional dependency.

**Reversibility:** Cheap. Protocol shape can grow methods in a backward-compatible way (defaults on the base or `hasattr` checks at the call site).

**Related issues:** #2, #3

## D-005 — Calibration metrics: Cohen's κ on binarized + Pearson r on continuous; only κ gates CI (2026-05-15)
**Decision:** The calibration step computes two metrics: Cohen's κ on scores binarized at threshold 0.5 and Pearson r on continuous scores. Both go in the calibration report. Only κ ≥ 0.6 gates CI.

**Why:** A judge that's "almost always right" on the binary call (correct/incorrect) but systematically scores 0.7 where humans say 0.9 has high κ but low r — the binary call agrees, but the magnitudes drift. Reporting both lets the operator see *which* dimension regressed when calibration moves. κ is the gate because the regression runner downstream consumes binary pass/fail signals; r is informational for now (and useful when the runner gains a continuous-comparison mode).

**Alternatives considered:**
- κ only — rejected: hides systematic over/under-scoring biases.
- r only — rejected: too lenient (high r with always-too-high scores still passes).
- MSE/MAE — rejected: less interpretable than κ for a `yes this is faithful / no it isn't` decision.
- Accuracy at threshold — rejected: equivalent to κ when classes are balanced, *worse* than κ when they aren't (chance-correction matters).

**Reversibility:** Cheap. Adding a third metric is a one-line change in `CalibrationResult`.

**Related issues:** #2

## D-006 — Calibration set is self-labeled with explicit honest disclosure (2026-05-15)
**Decision:** `fixtures/calibration.jsonl` is a 50-row set self-labeled by jt-mchorse on 2026-05-15, with the limitations spelled out in `docs/calibration_format.md` and on every row's `provenance`. The set is intentionally distributed across the score axis (clear-positive, partial credit, clear-negative, refusal, off-topic, subtle errors, edge cases) so that a judge that only handles clear cases doesn't pass calibration.

**Why:** A multi-rater calibration set is the right long-term answer, but blocking the judge wrapper on it would mean blocking every downstream eval on a multi-month calibration project. The pragmatic move is to ship a smaller self-labeled set with the limitations explicitly disclosed, and let the κ ≥ 0.6 threshold (which is calibrated against this single-labeler set) be the working baseline. When a multi-rater set lands, it supersedes this one via a new D-NNN with a fresh κ baseline.

**Alternatives considered:**
- Require multi-rater calibration before shipping the judge — rejected: blocks the rest of the portfolio for months.
- Ship the judge without a calibration set — rejected: the judge then has no measurable agreement-with-humans claim, which is the whole point of the calibration step.
- Generate the set with an LLM — rejected: makes the calibration self-referential (a judge measured against a judge isn't measured against humans at all).

**Reversibility:** Cheap. The set is small enough to relabel from scratch in ~30 minutes; supersede via a new D-NNN when better data arrives.

**Related issues:** #2

## D-007 — AnswerSource is a separate Protocol from judge Backend (2026-05-15)
**Decision:** The regression runner introduces an `AnswerSource` Protocol with one method, `answer(example) -> str`, distinct from the existing `Backend` Protocol used by the judge. The default `DatasetEchoSource` echoes the example's first `expected_outputs.value` so the runner can be exercised hermetically; real model-under-test sources land when a consumer needs one.

**Why:** The model under test and the judge model are conceptually different roles, and conflating them would either lock callers into "score model X with model X's own judge" (which defeats the point of LLM-as-judge) or require role-flag hacks on `Backend`. Two narrow protocols are cleaner than one wide one.

**Alternatives considered:**
- Merge `AnswerSource` into `Backend` with a `role` argument — rejected: makes the contract muddier and harder to substitute in tests.
- Single backend that serves both roles — rejected: same reason.

**Reversibility:** Cheap. Both protocols have one method each.

**Related issues:** #3

## D-008 — Run history persisted in SQLite, two tables, foreign key enforced (2026-05-15)
**Decision:** Run history is stored in a single SQLite file (default `~/.eval-harness/runs.db`, override via `--db`) with two tables: `runs` for aggregate metadata, `rows` for per-example scores, joined on `run_id`. `init_db(path)` is idempotent (`CREATE TABLE IF NOT EXISTS`); the `PRAGMA foreign_keys = ON` is set on every connection so the `rows.run_id` FK is actually enforced.

**Why:** Diffs are conceptually a join, and SQLite is the smallest-possible substrate that makes joins fast without adding a dependency. JSON-lines history would force per-diff scans; Postgres or Mongo would force a service. The PRAGMA is documented as load-bearing because SQLite silently drops orphan rows without it.

**Alternatives considered:**
- JSON-lines history (no indexes) — rejected: every diff becomes an O(N runs × N rows) scan.
- Postgres/Mongo — rejected: forces a service for a library that's supposed to run locally and in CI.
- No persistence, only in-memory diffs against a passed-in baseline — rejected: callers would need to manage history themselves, recreating this layer in each consumer.

**Reversibility:** Cheap. Two `CREATE TABLE` statements; export/import is a `.dump` away.

**Related issues:** #3, #4 (drift detection consumes this), #6 (GitHub Action persists CI runs here)

## D-009 — Sticky PR comment identified by hidden HTML marker, not author/title (2026-05-16)
**Decision:** The eval-harness PR-comment workflow uses a hidden `<!-- eval-harness:sticky-comment -->` HTML marker embedded in the comment body to find its prior comment when upserting. Matching is "marker substring appears in body"; first-match wins. The bot does *not* identify its prior comments by author name or by title parsing.

**Why:** Marker-based identity survives bot renames, token rotations, the same action running from multiple repos under different bot identities, and even a human editing the comment first. Title or author matching breaks under any of those. The downside — someone could spoof the marker in their own comment — is accepted: spoofing is a deliberate prank, not a security failure, and the worst case is "the bot edits the wrong comment", which is reversible.

**Alternatives considered:**
- Match on comment author username — rejected: changes when the token rotates; fails across orgs.
- Match on title/heading prefix — rejected: titles can be edited; markdown rendering varies.
- Locked-thread metadata — rejected: GitHub doesn't expose per-comment metadata to non-Marketplace apps.

**Reversibility:** Cheap. The marker is a single constant in `eval_harness/comment.py`.

**Related issues:** #6

## D-010 — `diff-json` operates on RunResult JSON files, not SQLite (2026-05-16)
**Decision:** A new CLI subcommand `eval-harness diff-json --current X.json --baseline Y.json` diffs two JSON files (the format `eval-harness run --out` writes) and emits a `DeltaReport` in JSON, ascii, or markdown. It does not read or write SQLite.

**Why:** CI action runners are ephemeral. The existing `eval-harness diff` requires both runs to live in local SQLite — fine for a developer's machine, useless in an Action job. Splitting the diff is cheaper than threading "use this DB" / "use these files" through one subcommand because the two paths actually serve different use cases (dev-time history-vs-history, CI-time current-vs-committed-baseline). Both share the same `diff_runs(current, baseline)` core so semantics can't drift.

**Alternatives considered:**
- Persist runs to SQLite in the action then call `diff` — rejected: the ephemeral runner means SQLite has to be uploaded as an artifact and downloaded next run; much more plumbing than diffing two committed JSON files.
- Ship the SQLite DB as a workflow artifact — rejected: storage cost + same plumbing burden.
- Re-extract via GitHub API on each run — rejected: requires Marketplace permissions and a network hop.

**Reversibility:** Cheap. The new subcommand is ~30 lines of plumbing on top of the shared `diff_runs` core.

**Related issues:** #6, #7

## D-011 — Top-level `calibrate` subcommand with `judge calibrate` kept as hidden alias (2026-05-16)
**Decision:** The `eval-harness` CLI exposes `calibrate` as a top-level subcommand alongside `run`, `list`, and `diff` (the four-subcommand contract from issue #7). The pre-existing `judge calibrate` (nested form) stays callable and routes into the same handler. The nested form is not documented in the new README quickstart but is still mentioned in the module docstring as the legacy alias.

**Why:** Issue #7's body lists the public surface as `run / list / calibrate / diff`. The repo shipped `judge calibrate` first because the calibration loop was the only thing the `judge` parent then exposed (the assumption was the `judge` namespace would grow more peers). It didn't, and the nesting forces `eval-harness judge calibrate` instead of `eval-harness calibrate` for what's a top-level concern. Removing the nested form entirely would break any consumer script or CI snippet that already invokes it — a free correction with zero upside.

**Alternatives considered:**
- Remove `judge calibrate` entirely — rejected; pure churn for downstreams.
- Keep only `judge calibrate` and close #7 as "naming disagreement" — rejected; the issue's public-surface contract is the part that matters and the nested form is unfriendly.
- Use `argparse.add_subparsers(aliases=...)` — `argparse` aliases share `--help` text, which makes the legacy form's separate semantics harder to document; the duplicated parser is two lines of code and clearer.

**Reversibility:** Cheap. The legacy alias is two `if` clauses in `main()`; removing it after a deprecation cycle is a one-line edit. If a future minor version deprecates it, the deprecation can be a `print_to_stderr` from inside `_run_calibrate` when `args.command == "judge"`.

**Related issues:** #7

## D-012 — Pytest plugin parametrizes via `pytest_generate_tests`, not collection_modifyitems (2026-05-16)
**Decision:** `@pytest.mark.eval(...)` tests are expanded one-item-per-row using pytest's `pytest_generate_tests` hook + `metafunc.parametrize()`. The plugin does NOT synthesize new test items in `pytest_collection_modifyitems`.

**Why:** The parametrize seam is what `pytest -k`, `--collect-only`, pytest-xdist (parallel runners), and pytest's per-item caching all hook into. Synthesizing items in `modifyitems` would have given the plugin tighter control over the item's lifecycle but at the cost of breaking those integrations — `pytest -k qa_001` would no longer single out a row by id, and xdist's work-stealing wouldn't see the items at collection time. The parametrize path is also the documented extension point pytest itself recommends for "one test, many inputs."

**Alternatives considered:**
- Full ownership in `pytest_collection_modifyitems` — rejected; breaks `-k`, `--collect-only`, xdist.
- Custom `Item` subclass — rejected; same brittle integration problem as modifyitems, plus more pluggy surface.
- Helper function called from each test (no parametrize) — rejected; the issue's acceptance criterion is "each eval row becomes a test", which means one pytest item per row, not one item that internally loops.

**Reversibility:** Cheap. If a future feature needs the modifyitems path (e.g., dynamic discovery of eval files), the plugin can grow a second hook while keeping the parametrize path.

**Related issues:** #5

## D-013 — Threshold assertion lives in `pytest_pyfunc_call` hookwrapper, not autouse fixture teardown (2026-05-16)
**Decision:** The "score < threshold → fail" assertion is enforced inside a `pytest_pyfunc_call` hookwrapper (a "call-phase" hook). The earlier draft used an autouse fixture with the assertion after `yield` (teardown phase), and this was changed.

**Why:** pytest classifies test outcomes by *phase*: failures in the `call` phase are reported as `failed`; failures in `setup` or `teardown` are reported as `error`. An eval row that misses its threshold is a *test failure* — not a setup error or a teardown error — and should look like one in pytest output, in CI summaries, and in `--last-failed` reruns. The hookwrapper runs the user's test body, then runs the threshold check, then raises if the score is too low — all inside the call phase.

**Alternatives considered:**
- Autouse fixture with `pytest.fail` in teardown — rejected; pytest still reports it as an `error`, not a `failed`.
- Custom `runtest` method on a subclassed `pytest.Item` — rejected; couples the plugin to pytest's internal Item lifecycle and breaks the modifyitems alternative cleanly.
- Force users to write `assert score >= threshold` themselves — rejected; the issue says "the plugin asserts the threshold automatically", and a marker that's only inert without a hand-rolled assertion is half a feature.

**Reversibility:** Cheap. The hookwrapper is one function; switching to a different enforcement seam is a localized rewrite.

**Related issues:** #5

## D-014 — Drift axes use Jensen-Shannon divergence (base-2, bounded in [0, 1]) (2026-05-16)
**Decision:** Each drift axis in `eval_harness.drift` (length, embedding-cluster, judge) scores the difference between the golden distribution and the candidate distribution with Jensen-Shannon divergence in base-2. JSD is symmetric in its arguments and bounded in `[0, 1]`. The same threshold scale (0.0 = identical, 1.0 = maximally different) is used per axis, with axis-specific defaults the caller can override.

**Why:** Three reasons stack. (1) **Bounded** — KL divergence has no upper bound, so picking a threshold means picking a number that has no natural meaning; "0.42 drift" only signifies something if the operator already knows the scale of that axis. JSD's 0..1 range gives every axis the same scale and the same threshold semantics. (2) **Symmetric** — KL is direction-dependent (`KL(golden||candidate)` is not the same as `KL(candidate||golden)`), and that asymmetry is a frequent source of bugs when someone swaps argument order. JSD removes the question entirely. (3) **Works on every axis we need** — KS only operates on ordered scalars, which is fine for length but doesn't generalize to the cluster-id axis (cluster ids are categorical, not ordered). JSD operates on any discrete distribution, so the same formula scores all three axes.

**Alternatives considered:**
- KL divergence (either direction) — rejected; unbounded and asymmetric, both ergonomic failures.
- Kolmogorov-Smirnov statistic — rejected; doesn't generalize to categorical (cluster id) data.
- Total variation distance — viable; bounded and symmetric, but the 0..1 range interprets differently and it's less common in ML drift literature, so we'd lose recognizability.
- Wasserstein / Earth Mover's distance — rejected; the natural implementation needs an extra dep (`scipy`) and the math doesn't generalize to categorical clusters without a ground metric we'd have to invent.

**Reversibility:** Cheap. The metric is one function (`jensen_shannon`) called from three call sites; swapping to a different metric is a localized rewrite.

**Related issues:** #4

## D-015 — Atomic-write helpers live in package-level `io_utils`, not file-private (2026-05-26)
**Decision:** Atomic-write helpers in this repo (and the wider portfolio) live in a package-level `io_utils` module — for `llm-eval-harness` that is `eval_harness/io_utils.py` exposing `atomic_write_text(path, text, encoding="utf-8")`. File-private helpers like the `_atomic_write_text` PR #49 originally placed in `cli.py` are an anti-pattern: they prevent other modules in the same package from reaching the helper, and they fragment the test surface so each importing module has to monkey-patch a different `<mod>.os.replace`.

**Why:** The 2026-05-26 atomic-write arc landed similar helpers across six repos. `rag-production-kit#44/#45` led with a package-level `rag_kit/io_utils.atomic_write_text` and three call sites; `prompt-regression-suite#40` followed in `prompt_regression/io.py`; `mcp-server-cookbook#37` used a separate `atomic_write.ts` module. Only `llm-eval-harness#49` kept the helper file-private, on the theory that "only cli.py needs it." That theory broke immediately: this issue (#50) found three additional call sites in `drift.py`, `dataset.py`, and a fifth in `cli.py` itself that the private placement either obscured or couldn't reach. Promoting the helper centralizes the test surface (one `io_utils.os` to monkeypatch) and gives every module in the package a path to atomicity guarantees without re-implementing the pattern.

**Alternatives considered:**
- Keep the helper file-private in `cli.py` — rejected; the call sites in `drift.py` and `dataset.py` would have to either duplicate the helper or import a private symbol across module boundaries (anti-pattern flagged by every linter).
- Split into one helper per call-site file — rejected; the pattern is identical across all five sites, so duplication has no upside and several downsides (each copy can drift, each needs its own test suite).
- Ship a separate distribution package — rejected; gross over-engineering for ~25 lines that has exactly one consumer.

**Reversibility:** Cheap. The helper is two dozen lines and a stable API; if a future evolution wants per-module variants, the public symbol can call into private ones.

**Related issues:** #48, #50

## D-016 — Non-strict mypy gate as the baseline strictness bar (2026-07-07)
**Decision:** Adopt a non-strict `mypy` gate for `eval_harness` as the baseline strictness bar, wired into CI (`ci.yml` lint job) and locked by a test (`tests/test_mypy_clean.py`). Config lives in `pyproject.toml` `[tool.mypy]`: no blanket `ignore_missing_imports`, a per-module override for the optional `anthropic` SDK only, and `warn_unused_ignores` + `warn_redundant_casts` on.

**Why:** #146 shipped a `py.typed` marker so `eval_harness`'s annotations are visible to downstream type-checkers (notably `rag-production-kit`, which mirrors `eval_harness.runner.RunResult`), but nothing machine-checked them in this repo — they could silently drift from the code. A gate keeps them honest. Non-strict (rather than full strict mode) is the right starting bar: the 7 pre-existing errors were mostly annotation-shape and one latent `AttributeError`, none needing strict-mode machinery; forcing `disallow_untyped_defs` now would generate churn without correctness value. Declining the blanket `ignore_missing_imports` keeps a mistyped import surfacing; the per-module override scoped to `anthropic.*` handles the one genuinely-optional dependency and, being config rather than an inline ignore, stays clean whether or not the `judge` extra is installed (verified both ways).

**Alternatives considered:**
- Full strict mode now — rejected; churn without correctness value at this stage. Tightening is a follow-up.
- Blanket `ignore_missing_imports = true` — rejected; it would silently swallow a typo'd import. Only `anthropic` needs the escape hatch, so a per-module override is more precise.
- No gate (leave annotations unchecked) — rejected; that's exactly the silent-drift failure the py.typed marker's value depends on avoiding.
- pyright instead of mypy — rejected; mypy is already the portfolio's Python convention and installs cleanly into the existing `dev` extra.

**Reversibility:** Cheap. The strictness bar is a few config lines; tighten or swap the checker in a follow-up (a mypy-strict or pyright migration would be its own decision).

**Related issues:** #146, #148

---

## D-017 — The all-zero `hash_embed` vector means *uncomparable*, not *maximally distant*

**Date:** 2026-08-24

**Decision.** An input with no alphanumeric tokens embeds to the all-zero
vector, and every cosine-derived quantity for it is **undefined**, not zero.
The remedy splits by side: a *golden* set with nothing embeddable is rejected
outright; *candidate* inputs that are uncomparable are counted in a new
`DriftReport.n_uncomparable` field and excluded from the cluster histograms and
from `representative_examples`. The length and judge axes still see them.

**Why.** `_cosine` of the zero vector with any centroid is exactly `0.0`, and
nothing in the module distinguished that from a genuine cosine of `0.0`. So a
content-free input scored a distance of `1.000` — the ceiling of the range in
practice — and outranked every input with real content. Because
`representative_examples` is *truncated*, that did not merely rank wrongly, it
evicted: with a golden set of 6 billing + 6 shipping utterances and a candidate
set of 4 real inputs plus 6 token-less ones, all five example slots went to
punctuation and none of the four real inputs surfaced. The same tie also made
`_assign` (which starts at `best_sim = -2.0` and takes the first centroid that
beats it) pile every token-less input into cluster 0, moving the published
embedding JSD from `0.1909` to `0.3122` — a 0.12 shift caused by six inputs
carrying no information at all.

The split by side is the substance of the decision, and it comes from the two
sides having different economics. A golden set is *authored* — small, reviewed,
and fixable — so the strictest possible response is affordable there, and it is
warranted: measured before this change, `compute_drift(['!!!', '???'], ...)` was
accepted and reported `embedding drift_score=0.000, status="ok"`. Every centroid
is the zero vector, every candidate lands in cluster 0, and the two histograms
come out identical, which is this module's encoding of "no drift". That is a
maximal false negative produced by a baseline that can measure nothing — the
same class as #91 (one-empty JSD) and #93 (the length-histogram open bucket),
reached through the embedder instead. A candidate set, by contrast, is a
*sampled production traffic slice*: large, unreviewed, and full of whatever real
users typed. Aborting a 10,000-line drift run because one row is an emoji would
be the wrong trade, so those are counted and set aside.

Counting rather than silently dropping matters on its own terms. "4,120 of
10,000 candidate inputs had no comparable content" is itself a drift finding,
and often a more actionable one than the JSD it was corrupting. It is rendered
in the HTML report and named in the embedding axis's `detail` string, not merely
left available on the dataclass.

**Alternatives considered.**
- *Exclude silently, report no count* — rejected; loses the junk-traffic signal
  entirely, which is arguably the more useful finding.
- *Reject uncomparable candidate inputs at ingest, the way the empty golden set
  and out-of-range thresholds are rejected* — rejected; a single emoji in a
  10k-line traffic sample would abort the run.
- *Keep them and give them a dedicated histogram bucket* — rejected; it changes
  the length of `cluster_counts` and the meaning of a cluster id for every
  consumer, to encode a category that is not a cluster.
- *Leave it, and document the skew as accepted* — rejected; the eviction of real
  examples is not a rounding error, it is total at the default `n=5`.
- *Change `hash_embed` itself (character n-gram backoff, so an emoji run embeds
  to something)* — rejected **for this issue**; it would move every
  already-published number on every axis, and it answers a different question
  than "what does the zero vector mean". A legitimate separate decision.

**Reversibility:** Cheap. One dataclass field, one guard, and two filters.

**Related issues:** #210, #208

## D-018 — an unrepresentable input is rejected on both drift sides (2026-08-26)

**Decision.** `compute_drift` rejects a golden *or* candidate input that has no
UTF-8 encoding — in practice a lone surrogate — rather than excluding it from
the report the way D-017 excludes token-less inputs on the candidate side.

**Why.** D-017's asymmetry is deliberate and still right for what it covers: a
golden set is authored, small and fixable, so one with nothing embeddable is a
broken baseline and fails loud, while a candidate set is a sampled traffic slice
and a single emoji must not abort a 10k-line run. But that argument is about
*embeddability*. A token-less input is perfectly representable — it can be
written to the report, it just has no angle to any centroid. A lone surrogate
cannot be written down at all: `render_html` produces a string that
`atomic_write_text` cannot encode, so there is no version of "keep going" that
still produces the artifact the command exists to produce.

Excluding the row instead would silently deflate `n_candidate` and both
histograms with no diagnostic — the same false-negative class this repo has
already fixed twice, in #91 (one-empty JSD) and #93 (the length-histogram open
bucket). And it is the same call #213 made one seam over, for the same reason:
there is no faithful spelling of the value to write, so the input is refused
rather than repaired.

**Alternatives considered.** (1) Extend D-017's split and drop unencodable
candidate rows — rejected for the deflation above. (2) Sanitise on write with
`errors="surrogatepass"` or a replacement character — the first puts invalid
UTF-8 on disk, which is strictly worse than refusing; the second silently
alters the operator's data in the one place the operator is meant to eyeball
it. (3) Catch `UnicodeEncodeError` at the write seam and return exit 2 — this
turns the crash into a clean failure but still spends the whole run to discover
a problem visible in the input, and does nothing for the library road the README
documents.

**Reversibility.** Cheap. One check at one choke point, and the "before"
behaviour is a documented, measured variant table in
`tests/test_drift_unencodable_inputs.py`.

## D-019 — A no-arg eval body is supported, not illegal (2026-09-01)
**Decision:** `pytest_generate_tests` parametrizes `eval_row` for **every**
eval-marked test, widening the item's fixture closure first when the body does
not already pull the name in — rather than failing collection for bodies that
omit it.

**Why:** The marker's contract, written in three places, is "one item per
dataset row… regardless of body signature". The old guard —
`if "eval_row" in metafunc.fixturenames` — honoured that only for bodies that
named the row. #223 reported it as a no-arg-body problem, but the real predicate
was never "the body is empty", it was "`eval_row` never reached the closure":
`def test_demo()`, `def test_demo(tmp_path)` and `def test_demo(**kwargs)` all
collect **one** unparametrized item and then die in setup with
`fixture 'eval_row' not found`, because the autouse `_ensure_judge_score_runs`
resolves `judge_score`, which declares `eval_row`, and nothing ever *defines*
an `eval_row` fixture — it exists only as a parametrized value.
`def test_demo(judge_score)` escapes only incidentally, because that
declaration is what drags the name into the closure.

The issue leaned toward failing at collection, on the grounds that always
parametrizing "needs care". That was worth measuring rather than assuming:
appending the name to `metafunc.fixturenames` before `metafunc.parametrize`
turns all six shapes into two passing items on **pytest 8.4.2 and 9.0.3** — the
two ends of the `pytest>=8.0` dev floor — and pytest passes only the funcargs a
body's signature names, so a body that ignores the row is unaffected at call
time. Given that it works, supporting the shape beats outlawing it: failing
collection would make the marker's own "regardless of body signature" claim
permanently false and force boilerplate on a user who wants a row-scoped eval
plus a `tmp_path` and nothing else.

**Alternatives considered:**
- *Fail at collection with a message naming `eval_row`* — rejected: cheap and
  honest, but it narrows a documented contract to avoid a two-line change that
  measurement showed is available.
- *Define a real `eval_row` fixture* — rejected: a no-arg body would then run
  **once**, not once per row, which is the inert-marker failure D-013's autouse
  fixture exists to prevent.
- *Document that bodies must name `eval_row`* — rejected: same narrowing,
  without even a collection-time error to enforce it.

**Reversibility:** Cheap. Two lines in `pytest_generate_tests`, and the
before/after behaviour of all six shapes is a measured variant table in
`tests/test_pytest_plugin_body_signatures.py`.

## D-020 — Remote judge failures share exit 2; the message, not the code, tells them apart (2026-09-07)
**Decision:** The two judge-seam rows #218 left open — the remote rejecting the
request (a non-transient 400/404, a bad `--model`) and a transient failure that
outlasted `retry_call`'s attempt budget (429/5xx/connection) — both exit **2**,
and the difference an operator acts on is carried in the `::error::` message
rather than in a distinct exit code.

**Why:** Exit 1 on `run` and `calibrate` is not a spare code. It already means
"a row dropped past `--threshold-drop`" and "Cohen's κ below threshold", so a
429 storm that outlasted the retry budget was being reported to CI as a
*quality regression* — the one reading that sends an operator to look at their
prompts instead of at the API status page. Exit 1 is the only genuinely wrong
answer here.

They share exit 2 because `_fail`'s own documented contract is "I/O **or**
usage error", and these two are precisely its two halves: a rejected request is
the usage half, an exhausted budget against a remote that is down is the I/O
half. The one thing a shared code would lose is whether to fix the invocation
or simply run it again later — and that rides in the message, which is exactly
where this repo already carries every other exit-2 distinction. A missing file
and a malformed file are both 2 with different messages.

Because that argument makes the message load-bearing, it is pinned rather than
trusted: `test_the_two_halves_are_distinguishable_in_the_message` asserts the
two lines are not equal, that "re-running may succeed" appears on exactly the
retryable one, and that the retry line names the budget it actually spent.

**Mechanism.** `is_backend_failure`, a third duck-typed, import-free sibling of
`is_transient_error` and `is_auth_error`. It asks a different *kind* of
question — provenance ("did this come back over the wire?") rather than
severity — and that is what let the fix avoid the `except Exception` the issue
ruled out. The retag lives inside `AnthropicBackend.complete`, a frame a
caller's own `Backend` never enters, and a bug in our own content-block loop
inside that same `try` carries no status code and no SDK class name, so both
keep their traceback.

**Alternatives considered:**
- A distinct exit 3 for retry-exhausted transients, so CI could auto-retry —
  rejected because nothing in this repo or its GitHub Action branches on a
  fourth code today, and every consumer reading "non-zero, non-one" as
  "something is wrong" would need updating for a capability no caller has asked
  for. This is the alternative to revisit, and the evidence that should reopen
  it is a consumer that actually wants to auto-retry on an outage.
- Leaving both on exit 1 (the status quo) — rejected: it is the one reading
  that is actively false.
- `except Exception` at the CLI seam — rejected: it would swallow a genuine bug
  in a caller's own `Backend` into a clean usage-error line and delete the stack
  trace that is the only way they could fix it. Strictly worse than the
  traceback it replaces.
- Splitting the pair — 400 on exit 2, retry-exhausted 5xx on exit 1 — rejected:
  it divides them along the one axis that is not about severity, and leaves half
  the problem exactly where it was.

**Reversibility:** Cheap. The contract is pinned by one grid test and two doc
tables, all edited in the same PR.

**Related issues:** #220, #218, #194

---

## D-021 — `dump_jsonl` enforces the loader's representability rule, on the write path, through the same walk
**Date:** 2026-09-08

**Decision.** `Dataset.dump_jsonl` walks every record through the loader's own
`_find_unrepresentable` before writing any bytes, raising `ValueError` naming
the example index, its `id` and the JSON path. A non-`str` object key becomes a
representability finding of its own (`NON_STRING_KEY`) rather than an
`AttributeError` out of the walk.

**Why.** #213 closed one side of this seam and the writer's docstring claimed
the whole of it: "That guarantee is enforced, not merely asserted:
`_validate_record` rejects the two classes of value this writer cannot
faithfully emit." `_validate_record` runs on the **load** path. `Example` is
exported, is a frozen dataclass with no `__post_init__`, and assembling a
`Dataset` in Python — the ordinary use of a reusable eval framework — never
meets the loader. Measured on `main`, with no loader involved: a `provenance` of
`{"cost_usd": inf}` was written as a bare `Infinity` token, and `load_jsonl` of
the file *just written* raised `DatasetLoadError`; a `{1: "one"}` key was
written `{"1": "one"}` silently and reloaded with the key changed from `int` to
`str`. The canonical writer emitted files its own reader refuses.

The comment that reads as covering this does not. `dataset.py` says "Rejecting
at load is the correct side of the seam. `dump_jsonl` could write with
`errors="surrogatepass"`, but that puts invalid UTF-8 on disk." That reason is
*true*, and it answers **how** the writer should handle a bad value — not
**whether it is reachable with one**.

The non-string-key axis was required rather than optional. Routing the writer
through the shared walk is exactly what first hands that walk a Python-built
dict, and it answered with `AttributeError: 'int' object has no attribute
'encode'` (#231) — escaping every caller's `except ValueError` precisely as the
`RecursionError` the walk is iterative to avoid would. It is also a finding on
its own terms: `json.dumps` *coerces* an `int`/`float`/`bool`/`None` key to a
string and raises a bare `TypeError` for any other key type.

**Scope boundary, stated rather than assumed.** This is the representability
rule, not full schema validation on the write path. `Example(id=123)` still
writes an `id` that `load_jsonl` refuses; that is a strictly larger change with
a different shape, and `test_the_scope_boundary_is_representability_not_schema`
pins the boundary so the next reader does not conclude the write path is fully
guarded.

**Alternatives considered.**
- Writing with `errors="surrogatepass"` — rejected: it puts invalid UTF-8 on
  disk, which is strictly worse than refusing the record, and there is no
  faithful JSON spelling of `NaN` to write at all.
- Validating in `Example.__post_init__` — rejected: it moves the failure to
  construction, cannot see a `provenance` dict mutated after construction (the
  dataclass is frozen, the dict it holds is not), and would not cover a
  `Dataset` whose `examples` list is assigned directly.
- A second copy of the rules local to the writer — rejected, and this is the
  neighbour that taught the most: it passes every behavioural assertion in the
  new module. Only the two structural tests catch it.
- Full schema validation on the write path — deferred, filed separately.

**Reversibility:** Cheap. One call site, one kind constant, and the boundary is
pinned by tests rather than by prose.

**Related issues:** #234, #231, #213

## D-022 — `dump_jsonl` rejects a `Dataset` whose `version` disagrees with its rows
**Date:** 2026-09-09 · **Issue:** #235 · **Reversibility:** cheap

`Dataset.version` is documented as "the value of `dataset_version` carried by
every line in the file". Nothing checked that on the way out, so
`Dataset(version="v1", examples=[Example(dataset_version="v2")])` wrote a file
that reloaded as `v2` — the field that names the version quietly lost the
argument to the field on the row.

Two repairs were available. Overwriting every row with `self.version` makes the
write succeed, and that is exactly what is wrong with it: it is a lossy write no
reader can detect. The row said `v2`, the file says `v1`, and nothing on disk
records that a value was changed. Rejecting matches what the loader already says
for the neighbouring mixed-version case — "split mixed-version data into separate
files" — and leaves the caller to state which version they meant.

Scope is the write path only. `load_jsonl` is unchanged: it already derives the
file version from the rows and rejects rows that disagree with each other.

---

## D-023 — Report out-of-support candidate mass; document the invariance that causes it
**Date:** 2026-09-15 · **Reversibility:** cheap

**Decision.** `DriftReport` gains `n_length_off_support: int` and
`n_judge_off_support: int | None` — candidate inputs sitting in a histogram
bucket the golden set never occupies. The two histogram axes' `detail` strings
and the HTML report surface them, all three only when non-zero, so an ordinary
report is byte-unchanged. No axis score changes and no existing number moves.

**The property.** Jensen-Shannon divergence over a histogram is invariant to how
the candidate distribution redistributes mass among buckets where `P_i == 0`.
The per-bucket term reduces to exactly `Q_i / 2` — a function of the mass, not
of which zero-`P` bucket holds it. So an input can move several buckets further
from the golden distribution without moving the axis by a single bit.

This was verified rather than asserted. All 28 redistributions of the demo
corpus's 6 out-of-support inputs produce the identical `0.5689626904850149`, and
the exact contribution identity — off-support buckets sum to half the
out-of-support fraction — was checked against a from-definition decomposition
over 400 random histogram pairs. On the demo corpus that means 6 of 8 candidate
inputs are off support on *both* histogram axes, so `0.375` of the `0.5690`
length score, about 66%, is frozen.

**This is not a defect and is not being fixed.** A categorical divergence over
unordered buckets has no notion of "further outside the support" — a bucket
carries no order. That is the price of D-014's bounded, symmetric choice, and
the alternatives it rejected (KL: unbounded and asymmetric; KS: ordered scalars
only) are still rejected for the same reasons. The invariance is documented and
reported, not removed.

**Why a count is the right companion.** This is the second instance of a shape
D-017 already decided. `n_uncomparable` reports the inputs the *embedding* axis
structurally cannot see, with the argument written into its own comment: such a
count "is itself a drift finding, and often a more actionable one than the JSD
on the axis it was corrupting." Issue #243 called this "a design question, not
an obvious yes" — that was overcautious. The repo had already answered the
general question; this applies it to a second blind spot in the same report.

**What the count does not do.** It is invariant to exactly the same
redistribution the JSD is, so it does *not* distinguish "just outside the
support" from "far outside it" — and nothing here does. It answers how much of
the score is frozen, which is a different and cheaper question. What it does
discriminate is two *reports*: against a golden histogram of `(4,4,0,0,0)`, the
candidates `(0,8,0,0,0)` and `(2,2,0,0,4)` both score `0.311278124459`, with 0%
and 80% of that identical number frozen respectively. That pair was found by
exhaustive search, not constructed.

**Alternatives considered:**
- Change the divergence to something order-aware — rejected; D-014's reasons
  hold, and reporting a blind spot is not the same as removing it.
- A fraction rather than a count — rejected; `n_candidate` is on the report so
  the fraction is derivable, and a count matches `n_uncomparable` and
  `bucket_counts`.
- Put the field on `AxisReport` so all three axes carry it — rejected; it would
  force a meaningless value on the embedding axis, whose structure is cluster
  assignment rather than a histogram over a fixed domain.
- Documentation only — rejected; a documented property with no field and no test
  is a claim, and the operator reading an HTML report never sees the docstring.

**Two named fields, not one tuple.** Every other tuple field on `DriftReport`
reads `(golden, candidate)`. A tuple whose slots were *axes* would invite
exactly the wrong-unit misreading; two plain fields cannot be misindexed. And
`None` rather than `0` on the judge slot, because `0` would claim a clean result
for an axis that never ran.

**Related issues:** #243, #241, #210

---

## D-024 — the embedding axis carries the off-support count too
**Date:** 2026-09-21 · **Amends:** D-023 · **Reversibility:** cheap

**Decision.** `DriftReport` gains `n_embedding_off_support`, the third member of
the family D-023 introduced. D-023 deliberately left the embedding axis out; the
reason it gave is a true premise with a false conclusion, and this corrects it.

**Why.** D-023 wrote that the embedding axis has no counterpart for "outside the
support" because "every comparable candidate is assigned to some golden
centroid". Every candidate is indeed assigned to *some* centroid. But the
support is the set of buckets the **golden histogram occupies**, not the set of
centroids that exist, and `_kmeans` *retains* a centroid whose cluster went
empty rather than dropping it:

```python
for ci in range(k):
    if counts[ci] == 0:
        new_centroids[ci] = list(centroids[ci])   # retained, not dropped
        continue
```

So a cluster carrying no golden mass is reachable, `_assign` will route a
candidate to it, and the embedding score is the same `jensen_shannon` over a
histogram with the same `q_i / 2` invariance. The claim was about the wrong
population.

**Measured, not argued.** 70 of 20,000 random corpora put candidate mass in such
a cluster; 1,531 of 20,000 had a golden-empty cluster at all. Reproduced at a
second seed with different vocabularies through the public `compute_drift`. On
one case — golden `(3, 0, 0, 1)`, candidate `(1, 2, 0, 0)` — all three
redistributions of the off-support mass among the two empty clusters give the
identical `0.5176503615477757`, and a from-definition decomposition puts 64.4%
of that score in the frozen regime.

**The one thing this axis does not share with its siblings: the denominator.**
The embedding axis excludes uncomparable inputs (D-017), so the count's base is
the *clustered* candidate count, not `n_candidate`. That is numerical, not
presentational — the frozen contribution is half the off-support fraction *of
the histogram the JSD normalizes*. On a measured report with one uncomparable
candidate the true frozen contribution is `(1/2)/2 = 0.25` of a `0.4733` score,
where an `n_candidate` base would claim `0.1667`.

**Alternatives considered:**
- Leave it as D-023 shipped — rejected; the exclusion rests on a premise this
  session falsified by measurement, and a documented false reason is worse than
  no documentation.
- Base the count on `n_candidate` for uniformity — rejected, and measured wrong:
  it understates the frozen fraction whenever any candidate is uncomparable.
  Uniformity of unit is not uniformity of meaning.
- Drop empty centroids in `_kmeans` so D-023's original claim becomes true —
  rejected; it would move every published embedding number including the
  README's pinned `# stdout:` example, and it repairs the documentation by
  changing the measurement.

**What this does not change.** D-014's divergence stands, and `_kmeans`'
empty-centroid retention is untouched. This reports a blind spot; it does not
remove one — exactly how D-023 framed itself.

**It also falsifies one of D-023's rejected alternatives.** "Put the field on
`AxisReport` so all three axes carry it — rejected; it would force a meaningless
value on the embedding axis." The value is not meaningless there. That
alternative stays rejected on its other ground (the shape of hanging a count off
`AxisReport`), but its stated reason was wrong.

**Related issues:** #246, #243, #210, #207

---

## D-025 — Representative examples rank against the clusters golden *occupies*, not every retained centroid

**Date:** 2026-09-22 · **Reversibility:** cheap · **Issue:** #248 (applies D-024)

**Decision.** `representative_examples` ranks candidates by their distance to
the nearest cluster the *golden set occupies*, rather than to the nearest
centroid that exists. This is D-024's population rule applied one field over;
it introduces no new rule of its own.

**Why.** D-024 established that the support is the set of buckets the *golden*
histogram occupies, not the set of centroids that exist — `_kmeans` retains a
centroid whose cluster went empty rather than dropping it. It applied that to
the count. The ranking one block down still walked every centroid:

```python
nearest_sim = max(_cosine(v, c) for c in centroids)
```

So a field named `distance_to_nearest_golden_cluster` reported the distance to
a centroid no golden input occupies. A fix's own wording pointing at the site it
missed, one field over.

**It is an understatement by construction, never a coin flip.** A candidate is
assigned to the cluster whose centroid it is nearest, so one sitting in a
golden-empty cluster is necessarily closer to that empty centroid than to any
occupied one. The reported distance was strictly smaller than the truth for
precisely the inputs the list exists to surface — the ones `compute_drift`'s
docstring calls "the inputs that look least like anything in the golden set".
Measured on a 7/4 corpus: 0.602640 published against a true 0.666667, with every
candidate in an occupied cluster unchanged to the bit.

**And the list is truncated, which is the consequence that matters.** #210's own
reasoning applies verbatim: "because the list is *truncated*, it did not merely
rank wrongly, it evicted the inputs the operator needs to see." Over 60,000
random corpora, 677 had a golden-empty centroid and one of those changed the
top-5 *set* — `kappa lam theta`, the candidate actually in the golden-empty
cluster, was evicted by `theta gamma epsilon`, which does sit in the golden
support.

**Totality.** `centroids` is seeded from the comparable golden vectors, and a
golden set in which nothing is comparable is rejected outright (D-017). So every
centroid list reaching this line has at least one occupied cluster, and the
restricted `max` is never over an empty sequence. Pinned as two arms — the
occupied set over 200 random shapes, and the D-017 rejection itself — because an
empty `max()` is a crash rather than a wrong number.

**Reachability.** Nothing shipped moves. The drift fixtures give golden cluster
counts `(2, 7, 6, 5)` with no empty cluster, so the README's pinned stdout line
and the demo's published rows are unaffected, and no pre-existing test was
touched. Same posture as D-024.

**Not changed:** `_kmeans`' empty-centroid retention. D-024 declined to revisit
it because dropping a retained centroid would move every published embedding
number and repairs the documentation by changing the measurement. That reasoning
still holds; this ranks *around* the blind spot rather than removing it.

**A vacuous arm I caught in myself.** My first property arm asserted only that
the search had found a golden-empty centroid — and it passed against the unfixed
code, because that is the wrong population. The property differs only when a
candidate is *actually assigned* to such a cluster. Measured: of 400 random
corpora at that seed, six had a golden-empty centroid and **zero** had candidate
mass in one; the rate is roughly 1 in 4,000 for that vocabulary. So the
discriminating corpora are supplied rather than hoped for, and the non-vacuity
guard is on `n_embedding_off_support`, not on golden emptiness.

**Alternatives considered:**
- Drop golden-empty centroids in `_kmeans` — rejected; the same call D-024
  declined, and it moves every published embedding score.
- Rank against the clusters the *candidate* occupies — rejected; built and run,
  three arms red. The support is a property of the golden side by definition,
  and this is the wrong side of exactly the distinction D-024 drew.
- Test `n >= 0` instead of `n > 0` — rejected; built and run, three arms red. It
  keeps every centroid, i.e. it is the unfixed behaviour spelled differently.
- Correct the distance and leave the sort key alone — rejected; the eviction is
  the consequence that matters, and a distance-only fix would pass a
  distance-only test.

**Related issues:** #248, #246, #210, #207

## D-026 — A decided comparison is rendered so the decision stays readable
**Date:** 2026-09-24 · **Reversibility:** cheap · **Issues:** #252 (with #250, #204, #142)

Every gate in this package decides at full float precision and then explains the decision in a string a human reads, at fixed precision. At a near-threshold margin the explanation contradicted the verdict it was explaining: `pytest_plugin.py` asserted `score=0.600 < threshold=0.600`. **No test in the suite could have caught it** — the verdict is correct in every colliding case, so an assertion about pass/fail can never fire. The only thing wrong was that the sentence disagreed with itself, and nothing asserted that a sentence is self-consistent.

`eval_harness/comparison.py` holds `render_comparison`, which widens from the caller's width only while the two values render identically, always returns both sides at the same precision, and never narrows.

**Six sites, not the three the issue named.** #252's body listed `pytest_plugin.py`, `cli.py` and `calibration.render_report`. The AST population arm found three more: the `length`, `embedding` and `judge` rows of `drift.py`'s report table, where the comparison is not spelled at all — it is spread across three adjacent cells, a score, a threshold, and a status that is `"drifted" if drift > threshold`. A row in a table and a sentence with the word "below" are the same defect; only one of them says so.

**That arm had to be redefined twice before it walked the right population.** Keying off a comparison word or operator gave five false positives, because `<` and `>` match every HTML tag in `render_html`. Keying off "mentions a threshold and has a fixed width anywhere" matched two standalone readouts of a configured parameter — one number, no ordering claimed. The rule that works requires the fixed-width spec on a *different* interpolation than the threshold. The docstring also records what the arm structurally cannot see: a pair split across two f-strings, which `calibration.render_report` is, covered by its own arm instead.

**The repo's own published-values lock caught a regression in this fix, and that is the sharpest lesson.** The first version hardcoded three places, which narrowed `drift.render_html`'s summary table from four to three and silently republished `0.5690` as `0.569`. `tests/test_demo_drift_published_values.py` went red with a message that is exactly right: "any committed GIF/video of the demo now shows numbers the code no longer produces." Widening to remove an invisible ordering and narrowing a published column are both changes to an artifact, and this fix is only allowed to do the first — hence the `places` parameter, with `drift.py` passing `places=4`.

**The same-precision half is the easy one to miss, and `cli.py` was already the counter-example.** Widening only the side that needs it looks correct for as long as that side carries the long decimal expansion, which is what happens whenever the threshold is a round configured number. `cli.py`'s pre-existing form was κ at `.3f` against an unformatted threshold, rendering `Cohen's κ 0.600 < threshold 0.6` — and `0.600 < 0.6` is false as written. The annotation did not hide the ordering, it stated the reverse of it, in a `::error::` annotation on the PR check.

**Duplicated from `prompt-regression-suite`'s D-012, not shared.** Two separate distributions with no dependency between them; manufacturing one so a six-line formatter could be imported would be the worse trade. The module cites `eval_harness/markdown.py` as the in-repo precedent, whose docstring says the GFM class "kept recurring" because the fix "was written inline at three call sites". This class reached three before anyone noticed, and was actually six.

---

## D-027 — a frozen record copies its free-form JSON field deeply, over containers only

**Date.** 2026-09-25 · **Issue.** #254 · **Reversibility.** cheap

**Decision.** `io_utils.copy_json_value` copies a JSON value deeply over `dict`
and `list` and leaves everything else by reference. `Example` uses it at the
constructor *and* at `to_dict()`; `CalibrationRow` uses it at the constructor
only.

**Why.** `frozen=True` prevents rebinding an attribute. It says nothing about
the object the attribute points at, so a `dict` field stays editable in place
through any reference a caller still holds — and no `FrozenInstanceError` ever
fires, because nothing is rebound.

The interesting part is that the defect was not a *missing* copy. `Example` was
this repo's best-defended record on this axis: it copied `provenance` on the way
in and on the way out, and `dump_jsonl`'s docstring calls the second copy "load-
bearing rather than incidental". Both were `dict(...)` — one level deep — while
`provenance` is documented free-form JSON. Measured end to end: read
`ex.to_dict()`, edit a nested value in the returned dict, and the frozen
`Example` changes, and the next `dump_jsonl` writes the change to the file.

The second row was a **false declared parity**. `calibration._row_from_dict`
passed `obj["provenance"]` straight through while `dataset._parse_example`
copied it — in a module that calls itself the analog of `dataset` three separate
times. Diff the populating code, not the field names.

**The asymmetry between the two is deliberate.** `Example` is copied on both
sides because `to_dict` feeds `dump_jsonl`. `CalibrationRow` is copied inbound
only, because that module has no `to_dict` and no writer — its own comment says
"nothing in this package writes a calibration record back out". Inventing an
outbound half to make the two look symmetric would be a guard with no harm to
name.

**`dict` and `list` only.** That covers exactly the two mutable containers
`dump_jsonl`'s faithfulness table *accepts*. Everything else on that table is
rejected at the write seam with its own type named, and copying those is
actively wrong: a `namedtuple` rebuilt through `tuple(...)` loses its class, so
the guard that must name `_Point` reports `tuple`. That was my own first draft,
and the repo's existing faithfulness table is what caught it. `set` and
`bytearray` are mutable but have no writer to corrupt, since the record is
refused both on the way in and on the way out.

A `dict` or `list` subclass is normalised to its base. `Counter`, `OrderedDict`
and a `list` subclass are all on the accept table, all compare equal to their
base, and all serialize to identical JSON. Rebuilding via `type(value)(...)`
would preserve the class for those three and raise for any subclass with a
different `__init__` — a worse trade at a JSON boundary.

**An existing arm pinned the old behaviour, and it was pinning a symptom.**
`test_a_sequence_provenance_is_not_an_empty_object` asserted that a *list*
`provenance` came out of `to_dict()` as `{}`, and its own docstring calls that
"silently coerced, losing or reshaping the caller's data". The faithful copy
removes the coercion, so the arm was updated to assert the better behaviour
while keeping what it was actually protecting — the write-side rejection. The
sibling `tags` arm still carries the "the write-side rule must read the
`Example`" argument on a case that is still live.

**Four of the six `portfolio-ops#71` rows in this package are false positives**
and are now pinned by name in the test module, so a re-run of that sweep does
not re-file them: `CalibrationResult.rows` and `.judge_scores` (not reachable —
`calibrate` does `list(rows)`), `_EvalSpec.answer_source` (an `Any` holding a
callable), and `DeltaReport.summary` (built locally; every `to_json` consumer
`json.dumps` it immediately). Two of six matches the ~⅓ hit rate that issue
predicted.

**Alternatives considered.** All built and run.
- *A shallow `dict(...)` at the new sites.* Rejected: 7 red. This is the
  decisive probe — a shallow copy *is* the defect, so an arm that only asks
  "was it copied at all" would be satisfied by the bug.
- *Copy inbound only, leave `to_dict` shallow.* Rejected: 4 red.
- *Recurse into `tuple` as well.* Rejected: 2 red — it drops a namedtuple's
  class.
- *`copy.deepcopy`.* Rejected: 8 red. It deep-copies the very types the
  faithfulness table rejects. The objection is measured, not argued.
- *Fix all six sweep rows.* Rejected: four are measured false positives.

## D-028 — A value beside its own status renders in the band it falls in (2026-09-28)

**Decision:** A number published alongside a classification it did not compute —
a drift score beside its `status` — is rendered through
`eval_harness.comparison.render_classified`, which widens the rendering until
the rendered value, read back as a float, falls on the same side of the boundary
as the true value: below it, on it, or above it.

**Why:** D-026 closed the shape where a gate and its *threshold* share one
string, and its population arm requires a threshold to be in the string. Four
sites in `drift.py` pair a score with its `status` and mention no threshold at
all — the three SVG chart titles and the `drift` CLI summary line — so that arm
provably could not reach them, and its docstring says so.

At three decimal places against the shipped `DEFAULT_LENGTH_THRESHOLD = 0.10`,
the identical published string `Length JSD = 0.100` appears with `(drifted)` in
one run and `(ok)` in another. The `(drifted)` form is not merely ambiguous: the
comparison is strict, so `0.100` claims the score is *at* the threshold while
the label claims it is *past* it, and only one of those can be true.

That band is reachable from ordinary data, and that was searched rather than
assumed. About two million random draws over this module's own nine-bucket
length histograms, with counts between zero and five, produced eight genuine
Jensen-Shannon divergences inside the colliding band on both sides of the
shipped default. Four are committed as a fixture; two are carried end to end
through `compute_drift` into the rendered SVG title, so the test reads the
string a person sees rather than the number the module computed.

The rule has three levels rather than two, and that is what carries both halves
of the defect in one sentence. A two-level "would the verdict flip" predicate is
satisfied by a below-threshold value rendering *at* the threshold — which is
precisely the string an above-threshold value used to render as, so the
collision survives it. Measured: forty-five red arms for that neighbour.

The first implementation was a one-line delegation to `render_comparison`, on
the argument that two renderings differing at a given width must straddle the
boundary. The arms falsified it twice. Signed zero breaks it — `-0.0001` renders
`-0.000` and `0.0` renders `0.000`, two different strings for one value, and
`-0.0` is not below `0.0`. A boundary that does not survive a three-place round
trip breaks it again — for a value sitting exactly on `0.1004`, the pairwise
rule short-circuits on equality and publishes `0.100`, which reads back as
strictly *below* a boundary the value is on. Neither is reachable through
`drift.py` today, because a JSD is non-negative and the shipped thresholds are
round. That is the point: this is a public helper in a `py.typed` package, and a
rule that happens to hold for the current call sites is not the rule it claims
to be.

**Alternatives considered:**
- *Delegate to `render_comparison(value, boundary)[0]`* — rejected, built and
  run, 13 red. It was the first draft.
- *A two-level "did the status flip" predicate* — rejected, built and run, 45
  red. It leaves the below-threshold half of the collision in place.
- *A wider fixed width* — rejected, built and run: `.6f` 6 red and `.12f` 6 red.
  A fixed width relocates the collision rather than removing it, and a rule
  spelled as a hand-picked number of places cannot say what it is for.
- *Round the decision to match the display* — rejected, built and run, 8 red,
  and already rejected on principle in four portfolio repos. It makes the gate
  less precise in order to make the message consistent, which is backwards.
- *Fix only the three chart titles the issue listed first* — rejected. The CLI
  summary is the fourth site, and the population arm is what holds a future
  fifth axis to the rule.
- *Fold `threshold_drop`'s two widths into this change* — rejected and filed as
  #257. It is a standalone readout of a configured parameter, the shape D-026's
  arm was deliberately narrowed to exclude, and it has a different remedy:
  `--threshold-drop 0.001` publishes `threshold_drop=0.00`, collapsing a policy
  input to the strictest possible setting.

**Two sites decided out explicitly, not by omission.**
`distance_to_nearest_golden_cluster` has no status and no threshold beside it,
so it has no band; the table does not enforce distinctness either, so two rows
rendering equally make no false claim. `threshold_drop` is #257.

**Reversibility:** Cheap.

**Related issues:** #256, #252, #257

---

## D-029 — a configured parameter is echoed back as the value that was set (2026-09-29)

**Context.** `eval_harness.comparison` already held two renderers. D-026 covers a
*decided comparison* — two numbers and an ordering stated between them — and
D-028 covers a *value beside its own classification* — one number and a verdict,
with no threshold in the string. #257 is the third shape in the family and the
only one that is not a comparison at all: **one number and nothing else**, the
policy input an operator typed, echoed back at a fixed width.

```python
# runner.py:789 — the ASCII/Markdown delta header
f"(suite={report.suite}, threshold_drop={report.threshold_drop:.2f})"

# comment.py:90 — the sticky PR comment
f"· threshold drop: `{report.threshold_drop:.3f}`"
```

`--threshold-drop` is `type=float` with no width constraint. `0.0125` was
published as `0.01` in one place and `0.013` in the other, in the same CI run,
for the same number.

**The harm is not a sentence contradicting itself.** It is the tool misreporting
its own configuration. `--threshold-drop 0.001` printed as `threshold_drop=0.00`
does not read as ambiguous — it reads as *the strictest setting the flag has*,
the opposite end of the range from what was asked for. A measurement has a
near-threshold case; a configured value does not. It is the number that was set,
or it is wrong.

**The population is eight sites, and the issue named two.** Six more reach
`render_comparison` as its *second* operand — `calibration.render_report`'s
threshold bullet, the `::error::` κ annotation in `cli.py`, the pytest plugin's
assertion message, and the three Threshold cells of `drift.render_html`. That
loop stops as soon as the two strings differ, so a configured `0.6004` against a
κ of `0.9` publishes `threshold 0.600`: a policy nobody set, and one under which
a future κ of `0.6002` reads as passing against the threshold the report itself
printed. Four of five probe pairs narrowed the configured side.

That half was invisible because **every shipped default in this package is a
round number** — `DEFAULT_THRESHOLD_DROP = 0.1`, the three drift thresholds,
`--threshold-kappa 0.6`. All of them round-trip at their published width, so the
defect needs an operator who configured something, and the test suite never did.
It is D-026's `cli.py` lesson one level up: "the side that happens to carry the
long expansion" is now "the side that happens to be round".

**Decision.** `render_configured(value, *, places)` widens from the caller's
published width until `float(rendered) == value`, with `repr` as the terminal
fallback. `render_comparison` gains `exact_other`, which adds the same
requirement to the threshold side of a pair while keeping both operands at one
shared precision.

**The lesson worth keeping: my first end-to-end arms were green against a
call-site revert, and the orientation is why.** The calibration arm used κ =
0.6002 against a threshold of 0.6004 — a *near-threshold* pair, which is D-026's
shape. The plain pairwise loop already widens to four places there, so the
configured side came out exact by accident and the revert was 1 red (the AST
population arm alone). Rebuilt on κ = 0.9 — a measurement nowhere near the
threshold — the same revert went 3 red. **The orientation that exposes this class
is the opposite of the one that exposes D-026, and it is the ordinary case, not
the corner one.** That distinction is now pinned as an arm of its own.

**Rejected.** `repr` and `:g`, which both round-trip and both *narrow* `0.100` to
`0.1` — the exact regression `test_demo_drift_published_values.py` caught in
D-026 — and `:g` additionally prints `1e-05` in a line a human reads (10 and 13
red). A wider fixed width (15 red): for any width there is a legal
`--threshold-drop` one digit finer. Delegating to `render_comparison(v, v)[0]`
(21 red): the pairwise stopping condition is about *two* numbers. Unifying both
surfaces at two places (3 red): it buys "same precision" by narrowing the PR
comment. Widening only the configured side (10 red): that is `cli.py`'s pre-#252
mixed-precision shape, which states an ordering that is false as written.
Refusing a fine-grained threshold at parse time: rejected on principle, not
deferred — `0.0125` is a legitimate policy, and making the tool less capable to
make its message correct is the same trade this portfolio has rejected five
times.

**The one deliberate change to published output.** The ASCII header widens
`0.10` → `0.100`. The two surfaces have to share a precision and neither may
narrow; unifying at two narrows the comment, unifying at three widens the header,
and widening is the allowed direction. Nothing in `tests/`, `README.md` or
`docs/` pinned the old literal — checked before the change, not after.

---

## D-030 — a cycle is preserved by the copier and refused by the walk (2026-09-29)

**Amends D-027.** The deep-copy posture, the "deep over containers rather than
`copy.deepcopy`" argument and the `dict`/`list`-only container set all stand. One
thing changes: the copy is iterative, and the walk it feeds learns to describe a
cycle.

D-027 gave `Example.provenance` a deep copy and wrote it **recursively**, one call
upstream of `find_unrepresentable` — which is iterative *on purpose*, and whose
docstring gives the reason:

> a recursive walk would add frames on top of that and could raise
> `RecursionError` — which is not a `ValueError`, so it would escape a caller's
> `except ValueError` and abort a collecting validation pass instead of becoming
> one finding.

The reason was already written down; the copy just did not inherit it.
`rag-production-kit`'s D-022 ported this function and that repo's own SSE
totality suite went 8 red on exactly this, which is how the sibling was found.

### The issue's premise was wrong in a way that changed the fix

#259 offered "refusing may be the better answer here, because this package
*rejects* unrepresentable records at the write seam". Measured at `de38a56`:

| call | result |
|------|--------|
| `copy_json_value(<cyclic>)` | `RecursionError` |
| `copy_json_value(<5000 deep>)` | `RecursionError` |
| `find_unrepresentable(<cyclic>)` | **did not terminate in 25s** |
| `find_unrepresentable(<5000 deep>)` | `None` |

**The refusal walker did not terminate either.** It is iterative, so it has no
`RecursionError` to raise — it pushed onto its stack with no ancestor tracking, so
a cycle grew both the stack and the path string without bound until the process
was OOM-killed. My first probe exited 137.

Its own docstring is the argument against it: a `RecursionError` is unacceptable
because it escapes `except ValueError`. **A hang escapes `except ValueError` too,
and forever.** The iterative rewrite traded one non-`ValueError` failure for a
strictly worse one on the same input class. *Ask of any iterative rewrite whether
it bought termination or only a different way to not terminate.*

### The sequencing is load-bearing

`Example.__post_init__` copies before anything else, so the copy's
`RecursionError` was **masking** the walker's hang. Porting `rag`'s iterative memo
copier on its own — the move the issue points at — lets the cyclic record through
and converts a `RecursionError` into a non-terminating loop. Pinned as
`test_the_copy_fix_alone_would_not_have_been_shippable`, so a future partial
revert reads as a regression rather than a simplification.

### Preserve in the copier, refuse at the seam

`rag` preserves *and emits*, because its wire seam may not raise (D-017, "stream
alive, don't raise"). This package refuses, so the only question was *where*. Not
in the copier: that would be a second enforcement site with its own message,
which is the duplication #213/#217/#234/#238 spent four issues collapsing into one
walk — and the seam's message carries the example id *and* the field path, which a
copier has neither of. Measured: refusing in the copier, 6 red.

**Ancestors, not a global visited set.** Two keys pointing at one dict is a legal
DAG that `json.dumps` writes by duplicating the subtree; a `visited` set would
refuse a record the writer accepts (2 red on the DAG and diamond controls). Only a
container reachable *from itself* is a cycle.

**An on-path set plus an exit marker, not a fresh `frozenset` per node.** `rag`'s
`_json_safe` uses the frozenset shape and can afford it because it truncates at
`_MAX_DEPTH`; this walk has no cap, so that shape is quadratic in depth. Measured
on a linear chain: 5000 levels 0.005s vs 0.088s, 20000 levels 0.059s vs 1.573s.
Four times the depth costs 12× here and 18× there — the quadratic showing up, not
a constant factor. A walk whose cost depends quadratically on a caller's nesting
is the same class of host-dependent boundary the iterative rewrite existed to
remove.

### Two things worth keeping about the process

The repo's own kind-coverage lock caught the fifth axis arriving exactly as it did
the fourth: `test_every_kind_the_walk_can_return_has_a_reason` went red at the
*discovery* the moment `CIRCULAR_REFERENCE` entered `_ALL_KINDS`, rather than at
some later caller printing a wrong sentence.

And **my probe harness reported 0 red for three real regressions.** Two causes.
`pytest --collect-only -q` prints `path: count` in this version rather than ids, so
the id list was empty and every probe looped zero times. And a *hanging* arm makes
`pytest-timeout` abort the whole session with an `INTERNALERROR` and zero `FAILED`
lines, which a summary parser reads as clean. The fix is one subprocess per test
id with its own timeout, so a hang is a result rather than a dead run. *A probe
that cannot distinguish "green" from "did not run" is not a probe.*

**Reversibility:** Cheap.

**Related issues:** #259, #254, #238, #234, #217, #213

## D-031 — Result records own their containers, whoever built them (2026-09-30)
**Decision:** `CalibrationResult` takes owned copies of `judge_scores` and `rows`
(shallow `list(...)` after a shape check and a per-element type check) and
enforces `n == len(rows) == len(judge_scores)`; `DeltaReport` copies `summary`
with `copy_json_value` on the way in *and* out of `to_json()`; `StoredRun` copies
`rows` with `copy_json_value`. Amends D-027.

**Why:** D-027 cleared three of these rows — "`calibrate()` does `list(rows)`",
"built inside `calibrate()`", "built locally; every `to_json` consumer
`json.dumps` it". Each reason was true of the one in-package producer and said
nothing about the class. Both classes are public and hand-built: `render_report`
and `render_delta_markdown` take them as arguments. So a caller who appended to
both lists they passed in got "calibration set: 1 rows" above a two-row table,
appending to one raised `zip() argument 2 is longer` *out of the renderer*, and
`to_json()` handed out the dict the CLI's exit code reads `n_flagged` from. This
is yesterday's D-029 lesson — a true statement about today's callers is not a
contract — pointed backwards at D-027.

Deriving the population instead of taking the issue's three found a fourth row:
`StoredRun.rows`, which `load_run_result_from_json` *validates* (unique ids,
finite scores, `n_rows == len(rows)`) and then stored by reference. The arm walks
every frozen dataclass by `rglob` and is pinned by value at six rows, with
detector controls so an empty pass cannot read as green.

**Shallow is complete for the two lists only because the elements are checked.**
`JudgeScore` is frozen with scalar fields; `CalibrationRow` is frozen and owns its
`provenance` (D-027). An annotation proves nothing, so each element is
`isinstance`-checked, and a premise arm fails if either element type stops being
frozen. The shape check runs first because `list("ab")` splats and `list(gen)`
drains.

**`n` is enforced rather than left to the copy**, because the copy only closes the
*outside* route to a disagreement. A repo fixture built `n=10, rows=[]` and
rendered "10 rows" over an empty table; it is `n=0` now.

**What "owned" means is D-027's line, not immutability.** The record stops sharing
its container with the caller; code holding the record can still edit its own
attribute. My first `StoredRun` comment claimed `stored.rows.pop()` was
prevented. It is not, and the comment was rewritten before commit.

**The issue's fourth criterion named an artifact that does not exist.**
`docs/calibration_report.md` is written only when an operator runs the real CLI.
The byte-identity check ran on what *is* rendered — `diff-json` in all three
formats over the demo fixtures, plus a calibration report over
`fixtures/calibration.jsonl` with a deterministic judge: 5535 bytes, identical.

**Alternatives considered:**
- Tuples instead of lists — rejected: changes the public annotation and buys immutability, which is not the defect.
- Deep copy of the two lists — rejected: the element check proves shallow is complete.
- `dict(summary)` — rejected, built and run, 1 red: `dict[str, Any]` proves nothing about its values.
- Copy before the shape check — rejected, built and run, 4 red.
- Leave `n` to the copy — rejected, built and run, 5 red.
- Inbound-only for `summary` — rejected, built and run, 2 red.
- Move `n_rows == len(rows)` into `StoredRun.__post_init__` — deferred: `read_run` builds both from one transaction, and a constructor raise there changes the exit-code surface of every `read_run` caller.

**Reversibility:** Cheap.

**Related issues:** #262, #254, #259

## D-032 — The run record's writer enforces every rule its reader states (2026-09-30)
**Decision:** Each rule `load_run_result_from_json` states is one module-level `_check*` function, called by the reader and by a new `RunResult.__post_init__`. `RunSpec.__post_init__` checks `judge_kappa` too, and `judge_kappa` gains the `[-1, 1]` range the calibration report already enforces.

**Why:** The reader accumulated its rules one issue at a time (#83, #116, #150, #185, #186, #190) and the writer had none of them. `run_suite` copied `RunSpec.judge_kappa` into both stores unchecked. With `nan`, the run JSON carried a bare `NaN` token that this module's own reader refuses, and SQLite — which stores NaN as NULL — recorded "no κ", so one run had two stores giving two answers. With `True`, the JSON said `true` and was refused. `1.5` was accepted by both paths even though `calibration._require_correlation_range` refuses it for the same quantity in the report.

`RunSpec` checks first because `run_suite` writes SQLite *before* it builds the `RunResult`: with only the constructor check, a bad κ would still reach the database, after a judge call per row.

"One definition" is made observable as identical messages: eleven corruptions are built both as a constructor call and as a payload, and the two errors must match word for word. A population arm requires the reader's and the writer's `_check*` calls to be the same set, and pins the reader's four remaining inline raises as JSON-shape rules only, so a new value rule written inline fails too.

`RunResult` now validates `rows`, so by the D-019 pair it also keeps them — as a tuple, which is the whole depth because `RowScore` is frozen with scalar fields.

Found by widening the #262 sibling sweep: `RunResult.n_rows` beside `rows` looked like the same shape, but `run_suite` always agrees. The defect was one field over.

**Alternatives considered:**
- Check only in `RunResult` — rejected, built and run, 7 red: SQLite is written first.
- A second copy of the κ rule in the writer — rejected, built and run, 3 red: the messages drift.
- No range — rejected, built and run, 3 red.
- Coerce and store κ as `float` in the constructor — rejected: the reader accepts a numeric string, so emitting one is not an asymmetry.

**Reversibility:** Cheap.

**Related issues:** #264, #186, #185, #190, #262, #204

## D-033 — The delta record's constructors enforce every rule its reader states (2026-10-01)
**Decision:** Each rule `DeltaReport.from_json` and `RowDelta.from_json` state is one module-level `_check*` function, called by the reader and by the record's `__post_init__`. The two rules where the reader was looser than `diff_runs` now take `diff_runs`' definition: a negative `threshold_drop` is refused everywhere, and `status` must be one of the five values in `DELTA_ROW_STATUSES`.

**Why:** It is #264's shape one record over. The readers gained their rules one issue at a time (#42, #89, #116, #150, #190, #228, #230) and the constructors had none, so a hand-built report could be rendered and written in a shape the `comment` CLI's own reader refuses — and `suite=None` crashed the markdown renderer outright. The reader also read back two things the producer can never emit: a negative `threshold_drop`, which inverts the regression test, and a status that none of the summary's `n_*` counts include.

`threshold_drop` and the three row scores are stored as the checked float, not only checked. D-032 declined to coerce κ because a stored numeric string still round-trips. These fields are different: both renderers format them as floats, so a stored `"0.5"` was a raw ValueError at render time.

**Alternatives considered:**
- Check without storing — rejected, built and run: 1 red each, and a numeric string crashes both renderers.
- A second copy of a rule in its own words — rejected, built and run, 2 red.
- Keep the reader loose on negative `threshold_drop` (8 red) or on `status` (2 red) — rejected.
- A `flagged`-only-when-`regressed` consistency rule — deferred: it is a new rule, not one either reader states.

**Reversibility:** Cheap.

**Related issues:** #266, #264, #262, #230, #228, #190, #164, #42

## D-034 — The regression gate compares the decimal values of the scores (2026-10-05)
**Decision:** `diff_runs` decides whether a row is flagged using the exact difference between the two scores' decimal values (`Fraction(repr(x))`), compared against the threshold's decimal value. The published `delta` is the nearest float to that exact difference.

**Why:** The README says a row is flagged when it drops by *more than* `--threshold-drop`. Subtracting the floats split ten identical drops: `0.7 - 0.8` is `-0.10000000000000009` but `0.6 - 0.7` is `-0.09999999999999998`. So at the default threshold of 0.1, a drop from 0.8 to 0.7 or from 0.4 to 0.3 failed the CI gate, and the other eight one-decimal drops passed. Scores and the threshold are decimals that someone wrote down (a judge's `SCORE: 0.8`, an operator's `--threshold-drop 0.1`), and the decimal each float stands for is its shortest round-trip representation. Using that, `0.7 - 0.8` is exactly `-1/10`.

**Alternatives considered:**
- Exact arithmetic on the binary values (`Fraction(0.7)`). Rejected: 0.7 and 0.8 aren't exactly representable, so the same two drops stay flagged. Built and run: 5 red.
- Round the delta to 9 places. Rejected: it's a tolerance, and it stops flagging a drop one ULP past the threshold. Built and run: 2 red. #283 rejected a tolerance for kappa for the same reason.
- Fix only the flag and keep publishing the float delta. Rejected: the table would show `-0.10000000000000009` beside an unflagged row.

**Reversibility:** Cheap.

**Related issues:** #289, #283

## D-035 — Two eval markers at one level are refused (2026-12-02)
**Decision:** When the closest level that carries a `@pytest.mark.eval` marker (the function, else its class, else its module) carries more than one, collection fails with a `ValueError`. A marker on a closer level still overrides one on a farther level.

**Why:** A function marker overriding a class or module marker is ordinary pytest behaviour and a reasonable way to give one test its own threshold. Two eval markers on the same node have no such reading, and the plugin used one and ignored the other without a word. Stacked on one function, the bottom decorator gated, so a `threshold=0.9` written above a `threshold=0.1` never ran. A "level" is the node pytest reports as the marker's owner, so a marked class that inherits from a marked base class counts as one level too; there the base's marker was the one used.

**Alternatives considered:**
- Refuse any second eval marker reaching a test — rejected because it removes the per-test override of a class or module marker.
- Keep the behaviour and document it — rejected because a gate the author wrote would still not run.

**Reversibility:** Cheap.

**Related issues:** #465, #462, #467
