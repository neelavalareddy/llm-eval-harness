"""Dataset loading and validation.

A dataset is JSONL: one case per line.

    {"id": "arith-001",
     "input": "What is 3 + 4 * 5?",
     "expected": "23",
     "scorer": {"type": "numeric", "abs_tol": 0.01},
     "metadata": {"task": "arithmetic", "difficulty": "medium"}}

``id``, ``input`` and ``expected`` are required. ``scorer`` defaults to
exact match; ``metadata`` defaults to ``{}``. Validation is strict about
duplicate ids and malformed lines because a silently-dropped case in a
regression suite is worse than a loud failure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KNOWN_SCORERS = {"exact", "regex", "numeric", "contains", "judge"}


class DatasetError(ValueError):
    """Raised for any malformed dataset line; message carries the line number."""


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: str
    scorer: dict[str, Any] = field(default_factory=lambda: {"type": "exact"})
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def task(self) -> str:
        return str(self.metadata.get("task", "default"))


def parse_case(obj: Any, line_no: int) -> Case:
    where = f"line {line_no}"
    if not isinstance(obj, dict):
        raise DatasetError(f"{where}: expected a JSON object, got {type(obj).__name__}")
    for key in ("id", "input", "expected"):
        if key not in obj:
            raise DatasetError(f"{where}: missing required field {key!r}")
        if not isinstance(obj[key], (str, int, float)):
            raise DatasetError(f"{where}: field {key!r} must be a string/number")
    scorer = obj.get("scorer", {"type": "exact"})
    if not isinstance(scorer, dict) or scorer.get("type") not in KNOWN_SCORERS:
        raise DatasetError(
            f"{where}: scorer.type must be one of {sorted(KNOWN_SCORERS)}, got {scorer!r}")
    metadata = obj.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DatasetError(f"{where}: metadata must be an object")
    return Case(id=str(obj["id"]), input=str(obj["input"]),
                expected=str(obj["expected"]), scorer=dict(scorer),
                metadata=dict(metadata))


def load_dataset(path: str | Path) -> list[Case]:
    """Load and validate a JSONL dataset. Blank lines and ``#`` comments skip."""
    cases: list[Case] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"line {line_no}: invalid JSON: {exc}") from exc
            case = parse_case(obj, line_no)
            if case.id in seen:
                raise DatasetError(f"line {line_no}: duplicate case id {case.id!r}")
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise DatasetError(f"{path}: no cases found")
    return cases
