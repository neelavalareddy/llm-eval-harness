"""CI-friendly CLI.

    python -m evalharness run     --dataset data/demo.jsonl \
        --config configs/mock-strong.json --out reports/run.json \
        --html reports/run.html [--min-score 0.8]

    python -m evalharness compare --dataset data/demo.jsonl \
        --config-a configs/mock-strong.json \
        --config-b configs/mock-weak.json --threshold 0.02 \
        --out reports/compare.json --html reports/compare.html

Exit codes (the CI contract):
  0  success / no regression beyond threshold
  1  regression gate tripped (compare: mean(B-A) < -threshold;
     run: mean score < --min-score)
  2  usage / dataset / config error

A config file is JSON: ``{"name": ..., "model": {...}}`` where the model
dict is whatever :func:`evalharness.models.build_model` accepts. Keeping
the config in a file (not flags) means the exact thing being regression-
tested is version-controlled next to the dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .dataset import DatasetError, load_dataset
from .models import build_model
from .report import compare_report_html, run_report_html, write_json
from .runner import run_dataset
from .scorers import MockJudge
from .stats import compare_paired

EXIT_OK, EXIT_REGRESSION, EXIT_ERROR = 0, 1, 2


def load_config(path: str) -> tuple[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "model" not in data:
        raise ValueError(f"{path}: config must be an object with a 'model' key")
    return str(data.get("name", Path(path).stem)), data["model"]


def _run_one(dataset: str, config_path: str):
    cases = load_dataset(dataset)
    name, model_config = load_config(config_path)
    model = build_model(model_config)
    # Offline default judge; a real LLMJudge is wired in code, not config,
    # so tests/CI can never accidentally spend API calls via a config edit.
    return cases, run_dataset(cases, model, config_name=name,
                              judge=MockJudge())


def cmd_run(args: argparse.Namespace) -> int:
    _, run = _run_one(args.dataset, args.config)
    print(f"{run.config_name} ({run.model_name}): n={len(run.results)} "
          f"mean={run.mean_score:.4f} pass_rate={run.pass_rate:.1%} "
          f"errors={run.n_errors}")
    for task, v in run.per_task().items():
        print(f"  {task:<16} n={int(v['n']):<4} mean={v['mean_score']:.4f} "
              f"pass_rate={v['pass_rate']:.1%}")
    if args.out:
        write_json({"kind": "run", "dataset": args.dataset,
                    **run.to_dict()}, args.out)
        print(f"wrote {args.out}")
    if args.html:
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(run_report_html(run, args.dataset),
                                   encoding="utf-8")
        print(f"wrote {args.html}")
    if args.min_score is not None and run.mean_score < args.min_score:
        print(f"FAIL: mean {run.mean_score:.4f} < --min-score "
              f"{args.min_score:g}", file=sys.stderr)
        return EXIT_REGRESSION
    return EXIT_OK


def cmd_compare(args: argparse.Namespace) -> int:
    cases, run_a = _run_one(args.dataset, args.config_a)
    _, run_b = _run_one(args.dataset, args.config_b)
    # Same dataset file => same case order; assert ids align before pairing.
    ids_a = [r.case_id for r in run_a.results]
    ids_b = [r.case_id for r in run_b.results]
    if ids_a != ids_b:
        print("error: case ids do not align between runs", file=sys.stderr)
        return EXIT_ERROR
    comparison = compare_paired(
        [r.score for r in run_a.results], [r.score for r in run_b.results],
        tasks=[r.task for r in run_a.results],
        confidence=args.confidence, n_resamples=args.resamples,
        seed=args.seed)
    regressed = comparison.mean_diff < -args.threshold
    print(f"A {run_a.config_name}: mean={comparison.mean_a:.4f}  "
          f"B {run_b.config_name}: mean={comparison.mean_b:.4f}  "
          f"n={comparison.n}")
    print(comparison.statement(run_a.config_name, run_b.config_name))
    for task, v in comparison.per_task.items():
        print(f"  {task:<16} n={int(v['n']):<4} A={v['mean_a']:.4f} "
              f"B={v['mean_b']:.4f} diff={v['mean_diff']:+.4f}")
    payload = {"kind": "compare", "dataset": args.dataset,
               "threshold": args.threshold, "regressed": regressed,
               "comparison": comparison.to_dict(),
               "run_a": run_a.to_dict(), "run_b": run_b.to_dict()}
    if args.out:
        write_json(payload, args.out)
        print(f"wrote {args.out}")
    if args.html:
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(
            compare_report_html(run_a, run_b, comparison, args.dataset,
                                args.threshold, regressed),
            encoding="utf-8")
        print(f"wrote {args.html}")
    if regressed:
        print(f"FAIL: regression {comparison.mean_diff:+.4f} exceeds "
              f"threshold -{args.threshold:g}", file=sys.stderr)
        return EXIT_REGRESSION
    print(f"PASS: no regression beyond -{args.threshold:g}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalharness",
        description="LLM eval / prompt-regression harness (offline-first).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run one config on a dataset")
    p_run.add_argument("--dataset", required=True)
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--out", help="JSON report path")
    p_run.add_argument("--html", help="HTML report path")
    p_run.add_argument("--min-score", type=float, default=None,
                       help="exit 1 if mean score is below this")
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="paired A/B comparison")
    p_cmp.add_argument("--dataset", required=True)
    p_cmp.add_argument("--config-a", required=True, help="baseline config")
    p_cmp.add_argument("--config-b", required=True, help="candidate config")
    p_cmp.add_argument("--threshold", type=float, default=0.02,
                       help="max tolerated mean-score drop B vs A "
                            "(default 0.02); exit 1 beyond it")
    p_cmp.add_argument("--confidence", type=float, default=0.95)
    p_cmp.add_argument("--resamples", type=int, default=10_000,
                       help="bootstrap resamples")
    p_cmp.add_argument("--seed", type=int, default=12345,
                       help="bootstrap seed (deterministic CI gate)")
    p_cmp.add_argument("--out", help="JSON report path")
    p_cmp.add_argument("--html", help="HTML report path")
    p_cmp.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (DatasetError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
