"""Paired A/B statistics, stdlib only.

Comparing two configs on the *same* cases is a paired design: the unit of
analysis is the per-case difference ``d_i = score_B(i) - score_A(i)``, which
cancels case difficulty (a hard case both configs fail contributes 0, not
noise). Reporting only two aggregate means throws that pairing away and
cannot distinguish "B is worse" from "the dataset got harder".

Two complementary inferences on the mean difference:

* **Bootstrap percentile CI** -- resample cases with replacement (seeded,
  so CI runs are reproducible), recompute the mean diff, take percentiles.
  Makes no normality assumption; the right default for 0/1 and partial-
  credit scores, whose differences are lumpy and bounded.
* **Paired t-test** -- classic, with the t CDF computed via the regularized
  incomplete beta function (continued-fraction evaluation, Numerical
  Recipes ``betai``). Included because reviewers ask for a p-value, and
  implemented by hand so the harness needs no scipy.

Agreement between the two is itself a sanity signal; the report shows both.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs: list[float]) -> float:
    """Sample standard deviation (n-1 denominator)."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# --------------------------------------------------------------------------
# Regularized incomplete beta -> Student-t CDF (no scipy needed)
# --------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float, max_iter: int = 200) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t_stat: float, df: int) -> float:
    """Two-sided p-value P(|T| >= |t|) for Student's t with ``df`` d.o.f."""
    if df <= 0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return regularized_incomplete_beta(df / 2.0, 0.5, x)


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------

def bootstrap_mean_ci(diffs: list[float], *, confidence: float = 0.95,
                      n_resamples: int = 10_000,
                      seed: int = 12345) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences.

    Seeded so a CI gate in CI (continuous integration) is deterministic:
    the same two configs on the same dataset always produce the same
    interval and therefore the same pass/fail decision.
    """
    if not diffs:
        return (0.0, 0.0)
    if len(set(diffs)) == 1:
        return (diffs[0], diffs[0])
    rng = random.Random(seed)
    n = len(diffs)
    # rng.choices is ~4x faster than a randrange loop here (measured:
    # 0.20s vs 0.78s for 10k resamples at n=150), which matters when the
    # compare gate runs on every CI build.
    means = [sum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples)]
    means.sort()
    alpha = 1.0 - confidence
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return (lo, hi)


# --------------------------------------------------------------------------
# Paired comparison
# --------------------------------------------------------------------------

@dataclass
class Comparison:
    n: int
    mean_a: float
    mean_b: float
    mean_diff: float                 # B - A
    ci_low: float
    ci_high: float
    confidence: float
    t_stat: float
    p_value: float
    wins_b: int                      # cases where B > A
    losses_b: int                    # cases where B < A
    ties: int
    per_task: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        """CI excludes zero (equivalently, roughly, p < 1 - confidence)."""
        return self.ci_low > 0 or self.ci_high < 0

    def statement(self, name_a: str = "A", name_b: str = "B") -> str:
        pct = int(round(self.confidence * 100))
        base = (f"{name_b} - {name_a} = {self.mean_diff:+.4f} mean score "
                f"({pct}% bootstrap CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}], "
                f"paired t={self.t_stat:.2f}, p={self.p_value:.4g}, n={self.n}; "
                f"{name_b} wins {self.wins_b}, loses {self.losses_b}, "
                f"ties {self.ties}).")
        if self.ci_high < 0:
            verdict = f"{name_b} is significantly WORSE than {name_a}."
        elif self.ci_low > 0:
            verdict = f"{name_b} is significantly BETTER than {name_a}."
        else:
            verdict = ("No significant difference detected "
                       "(CI includes zero) -- absence of evidence, "
                       "not evidence of equivalence.")
        if self.n < 20:
            verdict += (f" Caution: n={self.n} is small; bootstrap "
                        "percentile intervals are unreliable below ~20 cases.")
        return f"{base} {verdict}"

    def to_dict(self) -> dict:
        return {
            "n": self.n, "mean_a": self.mean_a, "mean_b": self.mean_b,
            "mean_diff_b_minus_a": self.mean_diff,
            "bootstrap_ci": {"confidence": self.confidence,
                             "low": self.ci_low, "high": self.ci_high},
            "paired_t": {"t": self.t_stat, "p_value": self.p_value},
            "wins_b": self.wins_b, "losses_b": self.losses_b,
            "ties": self.ties, "significant": self.significant,
            "per_task": self.per_task,
        }


def compare_paired(scores_a: list[float], scores_b: list[float],
                   tasks: list[str] | None = None, *,
                   confidence: float = 0.95, n_resamples: int = 10_000,
                   seed: int = 12345, tie_epsilon: float = 1e-9) -> Comparison:
    """Paired comparison of config B against config A on identical cases."""
    if len(scores_a) != len(scores_b):
        raise ValueError("paired comparison needs equal-length score lists "
                         f"({len(scores_a)} vs {len(scores_b)})")
    if not scores_a:
        raise ValueError("paired comparison needs at least one case")
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    md = mean(diffs)
    sd = stdev(diffs)
    if sd == 0.0:
        # All diffs identical: t is 0/0 if md==0, infinite otherwise.
        t_stat = 0.0 if md == 0 else math.copysign(math.inf, md)
        p_value = 1.0 if md == 0 else 0.0
    else:
        t_stat = md / (sd / math.sqrt(n))
        p_value = t_two_sided_p(t_stat, n - 1)
    ci_low, ci_high = bootstrap_mean_ci(
        diffs, confidence=confidence, n_resamples=n_resamples, seed=seed)
    per_task: dict[str, dict[str, float]] = {}
    if tasks is not None:
        if len(tasks) != n:
            raise ValueError("tasks must align with scores")
        buckets: dict[str, list[int]] = {}
        for i, task in enumerate(tasks):
            buckets.setdefault(task, []).append(i)
        for task, idx in sorted(buckets.items()):
            per_task[task] = {
                "n": float(len(idx)),
                "mean_a": mean([scores_a[i] for i in idx]),
                "mean_b": mean([scores_b[i] for i in idx]),
                "mean_diff": mean([diffs[i] for i in idx]),
            }
    return Comparison(
        n=n, mean_a=mean(scores_a), mean_b=mean(scores_b), mean_diff=md,
        ci_low=ci_low, ci_high=ci_high, confidence=confidence,
        t_stat=t_stat, p_value=p_value,
        wins_b=sum(1 for d in diffs if d > tie_epsilon),
        losses_b=sum(1 for d in diffs if d < -tie_epsilon),
        ties=sum(1 for d in diffs if abs(d) <= tie_epsilon),
        per_task=per_task)
