"""Scorers: turn (expected, actual) into a 0..1 score.

Every scorer returns a :class:`Score` with a float ``value`` (partial credit
is allowed, e.g. from the judge), a boolean ``passed`` (value >= threshold,
default 1.0 for the deterministic scorers), and a human-readable ``detail``
that lands in the report so a failure is debuggable without re-running.

Scorer types, selected per-case in the dataset:
  exact    -- string equality after optional normalisation
  contains -- expected substring present in the output
  regex    -- expected (or ``pattern`` param) regex searched in the output
  numeric  -- first number in the output vs expected, within tolerance
  judge    -- delegated to a Judge (LLM-as-judge interface + mock judge)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .dataset import Case


@dataclass(frozen=True)
class Score:
    value: float
    passed: bool
    detail: str = ""


def _normalize(text: str, *, case_sensitive: bool, strip: bool,
               collapse_ws: bool) -> str:
    if strip:
        text = text.strip()
    if collapse_ws:
        text = re.sub(r"\s+", " ", text)
    if not case_sensitive:
        text = text.casefold()
    return text


def score_exact(expected: str, actual: str, params: dict[str, Any]) -> Score:
    opts = dict(case_sensitive=bool(params.get("case_sensitive", False)),
                strip=bool(params.get("strip", True)),
                collapse_ws=bool(params.get("collapse_ws", True)))
    ok = _normalize(expected, **opts) == _normalize(actual, **opts)
    return Score(1.0 if ok else 0.0, ok,
                 "" if ok else f"expected {expected!r}, got {actual!r}")


def score_contains(expected: str, actual: str, params: dict[str, Any]) -> Score:
    case_sensitive = bool(params.get("case_sensitive", False))
    hay, needle = (actual, expected) if case_sensitive else (
        actual.casefold(), expected.casefold())
    ok = needle.strip() in hay
    return Score(1.0 if ok else 0.0, ok,
                 "" if ok else f"{expected!r} not found in output")


def score_regex(expected: str, actual: str, params: dict[str, Any]) -> Score:
    pattern = str(params.get("pattern", expected))
    flags = 0 if params.get("case_sensitive", False) else re.IGNORECASE
    try:
        match = re.search(pattern, actual, flags)
    except re.error as exc:
        return Score(0.0, False, f"invalid regex {pattern!r}: {exc}")
    ok = match is not None
    return Score(1.0 if ok else 0.0, ok,
                 "" if ok else f"pattern {pattern!r} did not match output")


_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def extract_number(text: str) -> float | None:
    match = _NUMBER_RE.search(text.replace("$", " "))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def score_numeric(expected: str, actual: str, params: dict[str, Any]) -> Score:
    exp = extract_number(expected)
    got = extract_number(actual)
    if exp is None:
        return Score(0.0, False, f"expected value {expected!r} has no number")
    if got is None:
        return Score(0.0, False, f"no number found in output {actual!r}")
    abs_tol = float(params.get("abs_tol", 1e-9))
    rel_tol = float(params.get("rel_tol", 0.0))
    tol = max(abs_tol, rel_tol * abs(exp))
    diff = abs(got - exp)
    ok = diff <= tol
    return Score(1.0 if ok else 0.0, ok,
                 "" if ok else f"expected {exp:g} +/- {tol:g}, got {got:g}")


# --------------------------------------------------------------------------
# LLM-as-judge
# --------------------------------------------------------------------------

@runtime_checkable
class Judge(Protocol):
    name: str

    def judge(self, *, prompt: str, expected: str, actual: str) -> Score:
        """Score ``actual`` against ``expected`` for ``prompt``; value in 0..1."""
        ...


class MockJudge:
    """Deterministic offline judge: token-level F1 against the reference.

    It is deliberately simple and fully reproducible -- the point is to
    exercise the judge interface, partial credit, and thresholding in tests
    and CI without a network call, not to mimic a real LLM judge's quality.
    Swap in :class:`LLMJudge` for real runs; the scorer plumbing is identical.
    """

    name = "mock-judge(token-f1)"

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold

    def judge(self, *, prompt: str, expected: str, actual: str) -> Score:
        exp_tokens = re.findall(r"[a-z0-9]+", expected.casefold())
        act_tokens = re.findall(r"[a-z0-9]+", actual.casefold())
        if not exp_tokens or not act_tokens:
            value = 1.0 if expected.strip() == actual.strip() else 0.0
            return Score(value, value >= self.threshold, "empty token set")
        # Multiset overlap so repeated tokens cannot inflate precision.
        remaining: dict[str, int] = {}
        for tok in exp_tokens:
            remaining[tok] = remaining.get(tok, 0) + 1
        overlap = 0
        for tok in act_tokens:
            if remaining.get(tok, 0) > 0:
                overlap += 1
                remaining[tok] -= 1
        precision = overlap / len(act_tokens)
        recall = overlap / len(exp_tokens)
        f1 = 0.0 if precision + recall == 0 else (
            2 * precision * recall / (precision + recall))
        return Score(round(f1, 6), f1 >= self.threshold,
                     f"token-F1={f1:.3f} (P={precision:.3f}, R={recall:.3f})")


class LLMJudge:
    """LLM-as-judge over any Model (typically the HTTP adapter).

    Asks for a bare 0..1 grade and parses the first number back. Never
    invoked by the offline test suite; present so a real judge is a config
    change, not a code change. Known caveats (position/verbosity bias,
    self-preference) are documented in the README limitations.
    """

    def __init__(self, model: Any, threshold: float = 0.8,
                 rubric: str | None = None) -> None:
        self.model = model
        self.threshold = threshold
        self.name = f"llm-judge({getattr(model, 'name', 'model')})"
        self.rubric = rubric or (
            "Grade how well the candidate answer satisfies the reference "
            "answer for the task. Reply with a single number from 0 to 1.")

    def judge(self, *, prompt: str, expected: str, actual: str) -> Score:
        request = (f"{self.rubric}\n\nTask:\n{prompt}\n\nReference answer:\n"
                   f"{expected}\n\nCandidate answer:\n{actual}\n\nGrade (0-1):")
        reply = self.model.complete(request)
        value = extract_number(reply)
        if value is None:
            return Score(0.0, False, f"judge reply had no number: {reply!r}")
        value = min(1.0, max(0.0, value))
        return Score(value, value >= self.threshold,
                     f"judge grade={value:.3f}")


_SCORERS = {"exact": score_exact, "contains": score_contains,
            "regex": score_regex, "numeric": score_numeric}


def score_case(case: Case, actual: str, judge: Judge | None = None) -> Score:
    """Dispatch to the scorer named in ``case.scorer``."""
    kind = case.scorer.get("type", "exact")
    if kind == "judge":
        active = judge or MockJudge(
            threshold=float(case.scorer.get("threshold", 0.8)))
        return active.judge(prompt=case.input, expected=case.expected,
                            actual=actual)
    try:
        scorer = _SCORERS[kind]
    except KeyError:
        return Score(0.0, False, f"unknown scorer type {kind!r}")
    return scorer(case.expected, actual, case.scorer)
