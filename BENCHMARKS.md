# Benchmarks / demo results

All numbers below are **actual runs of the mock models on the authored demo
dataset** — they validate that the harness recovers a known behavioural gap,
sizes it, and gates on it. They are not measurements of any real LLM.

## Environment

- Date: 2026-12-17
- OS/kernel: Linux 7.0.0-57-generic x86_64
- Python: 3.12.3 (`/usr/bin/python3`), stdlib only at runtime
  (numpy 1.26.4 / scipy 1.11.4 happen to be installed on this machine and were
  used once, offline, to cross-check the hand-rolled t-test — see below;
  the harness itself imports neither)

## Dataset and configs

- `data/demo.jsonl`: 150 authored cases (50 arithmetic, 50 email extraction,
  50 sentiment), generated deterministically by `scripts/make_demo_data.py`
  (seed 20261217). Regenerate with `python3 scripts/make_demo_data.py`.
- `configs/mock-strong.json` vs `configs/mock-weak.json`: rule-based mock
  solvers differing algorithmically (operator precedence, division truncation,
  email punctuation stripping, negation-aware sentiment lexicon — see
  `src/evalharness/models.py` docstring). By construction the strong mock can
  solve every demo case (ceiling), and the weak mock fails exactly the cases
  exercising its shortcuts: 81 of 150.

## Commands and actual output

```bash
export PYTHONPATH=src
python3 -m evalharness run --dataset data/demo.jsonl \
  --config configs/mock-strong.json \
  --out reports/run-strong.json --html reports/run-strong.html
# mock-strong (mock-strong): n=150 mean=1.0000 pass_rate=100.0% errors=0
#   arithmetic/extraction/sentiment each mean=1.0000   exit=0

python3 -m evalharness run --dataset data/demo.jsonl \
  --config configs/mock-weak.json \
  --out reports/run-weak.json --html reports/run-weak.html
# mock-weak (mock-weak): n=150 mean=0.4600 pass_rate=46.0% errors=0
#   arithmetic 0.4000   extraction 0.5000   sentiment 0.4800   exit=0

python3 -m evalharness compare --dataset data/demo.jsonl \
  --config-a configs/mock-strong.json --config-b configs/mock-weak.json \
  --threshold 0.02 \
  --out reports/compare-strong-vs-weak.json \
  --html reports/compare-strong-vs-weak.html
```

```
A mock-strong: mean=1.0000  B mock-weak: mean=0.4600  n=150
mock-weak - mock-strong = -0.5400 mean score (95% bootstrap CI [-0.6200, -0.4600], paired t=-13.23, p=6.629e-27, n=150; mock-weak wins 0, loses 81, ties 69). mock-weak is significantly WORSE than mock-strong.
  arithmetic       n=50   A=1.0000 B=0.4000 diff=-0.6000
  extraction       n=50   A=1.0000 B=0.5000 diff=-0.5000
  sentiment        n=50   A=1.0000 B=0.4800 diff=-0.5200
FAIL: regression -0.5400 exceeds threshold -0.02
exit=1
```

Reversed (A=weak, B=strong): mean diff +0.5400, 95% CI [+0.4600, +0.6200],
`PASS`, exit=0. Identical configs: diff 0, exit 0 (covered in tests).

## Headline numbers

| Metric | Value |
|---|---|
| Strong mock mean score | 1.0000 (150/150) |
| Weak mock mean score | 0.4600 (69/150) |
| Paired mean diff (weak − strong) | −0.5400 |
| 95% bootstrap CI (10,000 resamples, seed 12345) | [−0.6200, −0.4600] |
| Paired t (df=149) | −13.23 |
| p-value | 6.6e-27 |
| Win/loss/tie (weak vs strong) | 0 / 81 / 69 |
| Regression gate at threshold 0.02 | FAIL, exit 1 (correct: injected gap is real) |
| Compare wall time (both runs + 10k bootstrap + reports) | ~0.34 s |
| Test suite | 39 tests, all passing, fully offline |

## Validation of the statistics implementation

- The hand-rolled paired t-test was cross-checked against
  `scipy.stats.ttest_rel` on the same per-case scores:
  scipy t=−13.2255, p=6.629e-27; this harness t=−13.2255, p=6.629e-27
  (agreement to all printed digits). Scipy is not a dependency; this was a
  one-off verification.
- Unit tests pin the t CDF against standard t-table critical values
  (t=2.262, df=9 → p≈0.05; t=3.250, df=9 → p≈0.01), check the bootstrap is
  deterministic under its seed, and check known synthetic effects: a −0.20
  mean diff (20 losses / 100) is detected as significant, while a +0.02 diff
  from 6 wins / 4 losses / 90 ties correctly yields a CI containing zero.

## Honest caveats

- The −0.54 gap was **injected by design** (authored dataset + deliberately
  weaker mock). Recovering it proves the pipeline and statistics work; it is
  not evidence about any real model or prompt.
- Strong mock at 1.000 is a ceiling artifact of the authored dataset.
- Timings are for deterministic in-process mocks; a real HTTP endpoint would
  dominate wall time and add nondeterminism this demo does not model.
