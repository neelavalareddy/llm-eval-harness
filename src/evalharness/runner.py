"""Dataset runner: model -> scorer per case, with failure isolation.

A model exception on one case (timeout, HTTP 500, parse error in a mock)
scores that case 0 and records the error; it must not abort a 500-case run
and lose every other result. The error is kept on the case result so the
report can distinguish "model answered wrong" from "model never answered".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .dataset import Case
from .models import Model
from .scorers import Judge, Score, score_case
from .stats import mean


@dataclass
class CaseResult:
    case_id: str
    task: str
    input: str
    expected: str
    output: str
    score: float
    passed: bool
    detail: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case_id, "task": self.task, "input": self.input,
            "expected": self.expected, "output": self.output,
            "score": self.score, "passed": self.passed,
            "detail": self.detail, "error": self.error,
            "latency_ms": round(self.latency_ms, 3),
            "metadata": self.metadata,
        }


@dataclass
class RunResult:
    config_name: str
    model_name: str
    results: list[CaseResult]

    @property
    def mean_score(self) -> float:
        return mean([r.score for r in self.results])

    @property
    def pass_rate(self) -> float:
        return mean([1.0 if r.passed else 0.0 for r in self.results])

    @property
    def n_errors(self) -> int:
        return sum(1 for r in self.results if r.error)

    def per_task(self) -> dict[str, dict[str, float]]:
        buckets: dict[str, list[CaseResult]] = {}
        for r in self.results:
            buckets.setdefault(r.task, []).append(r)
        return {task: {"n": float(len(rs)),
                       "mean_score": mean([r.score for r in rs]),
                       "pass_rate": mean([1.0 if r.passed else 0.0
                                          for r in rs])}
                for task, rs in sorted(buckets.items())}

    def summary(self) -> dict[str, Any]:
        return {"config": self.config_name, "model": self.model_name,
                "n": len(self.results), "mean_score": self.mean_score,
                "pass_rate": self.pass_rate, "errors": self.n_errors,
                "per_task": self.per_task()}

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary(),
                "cases": [r.to_dict() for r in self.results]}


def run_dataset(cases: list[Case], model: Model, *,
                config_name: str = "config",
                judge: Judge | None = None) -> RunResult:
    results: list[CaseResult] = []
    for case in cases:
        start = time.perf_counter()
        error: str | None = None
        try:
            output = model.complete(case.input)
        except Exception as exc:  # isolate per-case model failures
            output = ""
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - start) * 1000.0
        if error:
            score = Score(0.0, False, "model error")
        else:
            score = score_case(case, output, judge=judge)
        results.append(CaseResult(
            case_id=case.id, task=case.task, input=case.input,
            expected=case.expected, output=output, score=score.value,
            passed=score.passed, detail=score.detail, error=error,
            latency_ms=latency_ms, metadata=dict(case.metadata)))
    return RunResult(config_name=config_name,
                     model_name=getattr(model, "name", type(model).__name__),
                     results=results)
