# LEARNING — architecture walkthrough & interview prep

## One-page walkthrough

**Problem.** Prompt/model changes are usually judged by eyeballing a few
outputs or comparing two aggregate accuracy numbers. Both mislead: aggregate
means confound case difficulty with config quality, and small samples make
noise look like signal. This harness makes the comparison a paired experiment
with a CI gate.

**Data flow.** A JSONL dataset (`dataset.py`, strict validation, duplicate-id
rejection) and a JSON config naming a model go into `runner.py`, which calls
`model.complete(input)` per case and hands the output to the per-case scorer
(`scorers.py`). A model exception scores that case 0 with the error recorded —
one timeout must not lose a 500-case run. `run` reports one config;
`compare` runs two configs on identical cases and feeds the paired per-case
scores to `stats.py`. `report.py` renders JSON + a self-contained HTML file;
`cli.py` owns the exit-code contract (0 pass / 1 regression / 2 error).

**The model boundary is one method.** `Model` is a protocol with
`complete(prompt) -> str`. `MockModel` (strong/weak rule-based variants) makes
everything testable offline and deterministically; `OpenAICompatibleModel`
(stdlib `urllib`, key from env at call time) talks to any
`/chat/completions` endpoint, so a prompt A/B is two config files differing in
`system_prompt`. Runner/scorers/stats never know which they are talking to.

**Scorers return partial credit + evidence.** Exact/contains/regex/numeric
(with abs/rel tolerance and number extraction from prose) cover deterministic
tasks; the `judge` scorer delegates to a `Judge` protocol — a deterministic
token-F1 `MockJudge` offline, `LLMJudge` wrapping any model for real runs.
Every score carries a detail string so failures are debuggable from the
report alone.

**Statistics are the point.** Paired differences `d_i = B_i − A_i` cancel case
difficulty. The headline is the mean diff with a **seeded bootstrap percentile
CI** (no normality assumption — right for lumpy 0/1 diffs; seeded so the CI
gate is deterministic and never flakes), backed by a **paired t-test** whose
CDF is computed via the regularized incomplete beta function (continued
fraction), so there is no scipy dependency. Win/loss/tie counts and per-task
diffs make the result interpretable ("worse overall, driven by arithmetic").
The gate trips on mean diff < −threshold; significance is reported separately,
because "statistically significant but tiny" and "large but noisy" are
different decisions.

**Demo as known-effect recovery.** The weak mock differs algorithmically
(left-to-right arithmetic, truncating division, punctuation-keeping
extraction, negation-blind sentiment), and the 150-case dataset exercises
exactly those shortcuts. Injecting a known −0.54 gap and recovering it with
CI [−0.62, −0.46], correct per-task attribution, and a tripped gate validates
the whole pipeline. The t-test was cross-checked against scipy once (exact
agreement); tests pin it against t-table values so it stays correct without
scipy installed.

## Likely interview questions → where to point

1. **Why paired instead of comparing two accuracy numbers?**
   `stats.py: compare_paired` — pairing cancels case difficulty; a hard case
   both fail contributes 0, not noise. Two independent proportions would need
   far more cases for the same power and can't attribute wins/losses per case.
2. **Why bootstrap instead of just a t-test?**
   `stats.py: bootstrap_mean_ci` — score diffs are bounded, tied, non-normal;
   bootstrap makes no distributional assumption. Both are reported; agreement
   is a sanity signal. Seeded RNG → deterministic CI gate.
3. **How do you compute a p-value with no scipy?**
   `stats.py: regularized_incomplete_beta` + `_betacf` (Lentz continued
   fraction), `t_two_sided_p`. Verified against t-table critical values in
   `tests/test_stats.py` and cross-checked vs scipy in `BENCHMARKS.md`.
4. **How does this run in CI / what stops flakiness?**
   `cli.py` exit codes 0/1/2; threshold gate on mean diff; seeded bootstrap;
   mock models for offline tests. Real-API nondeterminism (even at temp 0) is
   a stated limitation — small effects would need repeated runs.
5. **How would you eval free-form outputs where exact match fails?**
   `scorers.py: Judge / MockJudge / LLMJudge` — judge interface with partial
   credit and threshold; mock judge keeps tests offline. Then the honest part:
   validate the judge against human labels, watch position/verbosity bias.
6. **A case times out mid-run — what happens?**
   `runner.py: run_dataset` — per-case error isolation, score 0, error kept
   on the result so "answered wrong" ≠ "never answered" in the report.
7. **How do you know the stats code is correct?**
   `tests/test_stats.py` — known synthetic effects (detect −0.20; don't claim
   +0.02 from 6W/4L/90T), hand-computed t, t-table p-values, bootstrap
   determinism; plus the scipy cross-check in `BENCHMARKS.md`.
8. **Dataset quality / leakage / ceiling effects?**
   Demo strong mock = 1.000 by construction — named as a ceiling artifact in
   README/BENCHMARKS. Real suites need boundary cases, held-out sets, and
   refresh cadence; per-task slices are diagnostics (multiple comparisons).
9. **Why zero dependencies?**
   `pyproject.toml` — runs in any CI image, no dependency-bump breakage; cost
   is hand-rolled stats/HTTP, which is exactly the part worth demonstrating.
   `rng.choices` bootstrap measured ~4× faster than a randrange loop.
10. **Security considerations?**
    Model output is untrusted → HTML-escaped in `report.py` (tested); API key
    read from env at call time, never stored or written to reports
    (`models.py: OpenAICompatibleModel`); arithmetic mock uses AST evaluation
    with an operator whitelist, never `eval` on model/dataset text.

## Extensions next (in rough priority order)

1. **Real-endpoint run + nondeterminism handling:** run the adapter against a
   live model, repeat each case k times, average scores / model the extra
   variance before gating on small effects.
2. **Better interval:** BCa bootstrap or exact sign-flip permutation test for
   heavily tied diffs; power/sample-size calculator ("how many cases to
   detect a 2-point regression?").
3. **Concurrency + caching:** bounded-parallel HTTP calls with rate-limit
   backoff; content-hash cache of (config, case) → output so re-scoring with
   a new scorer doesn't re-spend API calls.
4. **Judge validation harness:** human-label a subset, report judge–human
   agreement (Cohen's κ), position-swap consistency checks.
5. **Richer scorers:** JSON-schema/structured-output validation, code
   execution with sandboxing, embedding similarity; cost/latency as gated
   metrics alongside quality (quality–cost Pareto, not quality alone).
6. **Dataset tooling:** stratified sampling, dedup/near-dup detection,
   slice definitions as config, drift checks between dataset versions.
