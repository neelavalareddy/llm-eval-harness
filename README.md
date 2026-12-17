# evalharness — LLM eval / prompt-regression harness

A small, dependency-free Python harness for answering one question with
evidence instead of vibes: **"did this prompt/model/config change make things
better or worse, and is the difference real?"**

It runs a dataset of cases against two configs, scores every case, and does a
**paired** statistical comparison (per-case differences, bootstrap confidence
interval, paired t-test, win/loss/tie counts). A `compare` run exits non-zero
when the candidate regresses past a threshold, so it drops straight into CI as
a regression gate. Everything runs **fully offline** against deterministic
mock models; an OpenAI-compatible HTTP adapter is included for real endpoints
but is never called by the tests.

No production usage is claimed — this is a self-contained project with a demo
dataset and mock models, built to demonstrate eval methodology end to end.

## Quickstart

Requires Python ≥ 3.10. No third-party packages.

```bash
cd llm-eval-harness
export PYTHONPATH=src

# Run one config on the demo dataset (150 cases)
python3 -m evalharness run \
  --dataset data/demo.jsonl \
  --config configs/mock-strong.json \
  --out reports/run-strong.json --html reports/run-strong.html

# Paired A/B: baseline strong vs candidate weak -> regression gate trips
python3 -m evalharness compare \
  --dataset data/demo.jsonl \
  --config-a configs/mock-strong.json \
  --config-b configs/mock-weak.json \
  --threshold 0.02 \
  --out reports/compare-strong-vs-weak.json \
  --html reports/compare-strong-vs-weak.html
echo "exit=$?"   # 1: regression beyond threshold

# Tests (offline, mock model + mock judge only)
python3 -m unittest discover -s tests -v
```

Actual output of the compare above (mock models, demo data — see
`BENCHMARKS.md` for method and environment):

```
A mock-strong: mean=1.0000  B mock-weak: mean=0.4600  n=150
mock-weak - mock-strong = -0.5400 mean score (95% bootstrap CI [-0.6200, -0.4600], paired t=-13.23, p=6.629e-27, n=150; mock-weak wins 0, loses 81, ties 69). mock-weak is significantly WORSE than mock-strong.
  arithmetic       n=50   A=1.0000 B=0.4000 diff=-0.6000
  extraction       n=50   A=1.0000 B=0.5000 diff=-0.5000
  sentiment        n=50   A=1.0000 B=0.4800 diff=-0.5200
FAIL: regression -0.5400 exceeds threshold -0.02
```

Reversing A/B (weak → strong) prints `PASS` and exits 0.

## Exit codes (the CI contract)

| Code | Meaning |
|---|---|
| 0 | success / no regression beyond `--threshold` |
| 1 | regression gate tripped (`compare`: mean(B−A) < −threshold; `run`: mean < `--min-score`) |
| 2 | usage / dataset / config error |

## Concepts

**Dataset** — JSONL, one case per line. `id`, `input`, `expected` required;
`scorer` and `metadata` optional. Duplicate ids and malformed lines are hard
errors (a silently dropped case in a regression suite is worse than a loud
failure).

```json
{"id": "arith-001", "input": "What is 16 - 75? Reply with just the number.",
 "expected": "-59", "scorer": {"type": "numeric", "abs_tol": 0.01},
 "metadata": {"task": "arithmetic", "kind": "easy"}}
```

**Config** — a JSON file naming the model, so the exact thing being
regression-tested is version-controlled next to the dataset:

```json
{"name": "mock-strong", "model": {"type": "mock", "variant": "strong"}}
```

For a real endpoint, `{"type": "openai_compatible", "base_url": ...,
"model": ..., "api_key_env": "OPENAI_API_KEY", "system_prompt": ...}` — see
`configs/example-openai-compatible.json`. The key is read from the environment
at call time and never written to reports. Prompt A/Bs are just two configs
differing in `system_prompt`.

**Scorers** (chosen per case): `exact` (normalised string equality),
`contains`, `regex`, `numeric` (first number in output vs expected, abs/rel
tolerance), and `judge` (LLM-as-judge interface; a deterministic token-F1
mock judge ships for offline use, `LLMJudge` wraps any model for real runs).
Every scorer returns a 0–1 value (partial credit allowed), a pass flag, and a
detail string that lands in the report.

**Paired statistics** — because both configs run the *same* cases, the unit
of analysis is the per-case difference `d_i = score_B(i) − score_A(i)`, which
cancels case difficulty. The report gives the mean difference, a seeded
bootstrap percentile CI (deterministic, so the CI gate never flakes), a paired
t-test (t CDF via the regularized incomplete beta function — no scipy needed),
win/loss/tie counts, and a per-task breakdown. "CI includes zero" is reported
as *no significant difference detected*, explicitly not as equivalence.

**Reports** — JSON (full per-case detail, machine-readable for CI artifacts)
and a self-contained HTML file (inline CSS + SVG chart, no JS or external
assets; model output is HTML-escaped).

## Architecture

```
 data/*.jsonl ──► dataset.py ──► runner.py ──► scorers.py ──► RunResult
 configs/*.json ─► models.py ──┘   (per-case      │  exact/regex/numeric/
                     │              error          │  contains/judge
                     │              isolation)     ▼
        ┌────────────┴───────────┐            stats.py (paired diffs,
        │ MockModel strong/weak  │             bootstrap CI, paired t,
        │ OpenAICompatibleModel  │             win/loss/tie, per-task)
        │ (HTTP, not used in     │                  │
        │  tests)                │                  ▼
        └────────────────────────┘            report.py ──► JSON + HTML
                                              cli.py ─────► exit 0/1/2
```

| File | Responsibility |
|---|---|
| `src/evalharness/dataset.py` | JSONL loading + strict validation |
| `src/evalharness/models.py` | `Model` protocol, mock variants, HTTP adapter |
| `src/evalharness/scorers.py` | scorers + judge interface / mock judge / LLM judge |
| `src/evalharness/runner.py` | run cases, isolate per-case model errors |
| `src/evalharness/stats.py` | paired comparison, bootstrap, incomplete-beta t CDF |
| `src/evalharness/report.py` | JSON + self-contained HTML reports |
| `src/evalharness/cli.py` | `run` / `compare` subcommands, exit-code contract |
| `scripts/make_demo_data.py` | deterministic generator for `data/demo.jsonl` |
| `tests/` | 39 offline unit tests (scorers, stats vs known values, CLI gates) |

## The demo, honestly

The two mock configs are rule-based solvers that differ *algorithmically*:
the weak one evaluates arithmetic left-to-right (ignoring precedence),
truncates division, keeps trailing punctuation on extracted emails, and does
keyword sentiment without negation handling or a wide lexicon. The 150-case
demo dataset (arithmetic / extraction / sentiment, 50 each) is authored so
those weaknesses are exercised — which means the strong mock sits at the 100%
ceiling by construction. This is a **known-effect recovery test**: inject a
real, sized behavioural gap (−0.54 mean score) and verify the harness detects
it, sizes it, attributes it per task, and trips the gate. It says nothing
about any real model's quality. Details in `BENCHMARKS.md`.

## Limitations

- **Mock results are mock results.** The demo validates the harness, not a
  model. Real conclusions need a real endpoint (adapter provided, untested
  against a live API in this repo) and a dataset that represents real traffic.
- **Ceiling effect in the demo:** strong = 1.000 leaves no headroom to detect
  improvements; a real suite needs cases near the decision boundary.
- **Bootstrap percentile CIs** are unreliable for very small n (the report
  warns below n=20) and can be optimistic for heavily tied 0/1 diffs; BCa or
  exact sign-flip permutation tests would be the upgrade.
- **No multiple-comparison correction:** slicing per-task results across many
  tasks inflates false positives; treat per-task diffs as diagnostics, the
  overall paired test as the gate.
- **Judge caveats:** the mock judge is token-F1, not a quality judge. A real
  LLM judge brings position/verbosity/self-preference bias and needs its own
  validation against human labels before its scores mean anything.
- **Single-turn, text-in/text-out only:** no tool use, multi-turn, streaming,
  latency/cost scoring (latency is recorded per case but not gated), or
  nondeterminism handling beyond temperature=0 defaults — real APIs are not
  perfectly deterministic even at temperature 0, so repeated runs / averaged
  scores would be needed for small effects.
- **Sequential execution:** fine for mocks and small suites; large real-API
  runs would want bounded concurrency with rate-limit handling.
