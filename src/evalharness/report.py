"""JSON + self-contained HTML reports.

The HTML report is a single file with inline CSS and an inline SVG chart:
no JavaScript, no external assets, so it can be attached to a CI run or
emailed and still render identically. All interpolated strings are
HTML-escaped -- model output is untrusted text.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .runner import RunResult
from .stats import Comparison

_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:2rem auto;
max-width:960px;padding:0 1rem;color:#1a1a2e;background:#fff}
h1{font-size:1.4rem} h2{font-size:1.1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;font-size:.85rem}
th,td{border:1px solid #ddd;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f0f0f5} .pass{color:#137333} .fail{color:#b3261e}
.verdict{padding:.8rem 1rem;border-radius:6px;background:#f0f0f5;font-size:.95rem}
code{background:#f0f0f5;padding:.1rem .3rem;border-radius:3px}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.8rem}
""".strip()


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n",
                          encoding="utf-8")


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _task_chart(per_task: dict[str, dict[str, float]],
                keys: list[tuple[str, str]]) -> str:
    """Inline SVG grouped bars. ``keys`` = [(dict_key, colour), ...]."""
    if not per_task:
        return ""
    tasks = sorted(per_task)
    bar_w, gap, height = 26, 14, 160
    group_w = bar_w * len(keys) + gap
    width = max(320, group_w * len(tasks) + 20)
    parts = [f'<svg width="{width}" height="{height + 34}" '
             f'role="img" aria-label="per-task mean scores">']
    for gi, task in enumerate(tasks):
        x0 = 10 + gi * group_w
        for bi, (key, colour) in enumerate(keys):
            value = max(0.0, min(1.0, per_task[task].get(key, 0.0)))
            h = value * height
            x = x0 + bi * bar_w
            parts.append(
                f'<rect x="{x}" y="{height - h:.1f}" width="{bar_w - 3}" '
                f'height="{h:.1f}" fill="{colour}"><title>{_esc(task)} '
                f'{_esc(key)}: {value:.3f}</title></rect>')
            parts.append(
                f'<text x="{x}" y="{height - h - 4:.1f}" font-size="9">'
                f'{value:.2f}</text>')
        parts.append(
            f'<text x="{x0}" y="{height + 16}" font-size="10">'
            f'{_esc(task)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _cases_table(run: RunResult, other: RunResult | None = None) -> str:
    other_by_id = {r.case_id: r for r in other.results} if other else {}
    rows = []
    for r in run.results:
        cls = "pass" if r.passed else "fail"
        cells = [f"<td class=mono>{_esc(r.case_id)}</td>",
                 f"<td>{_esc(r.task)}</td>",
                 f"<td>{_esc(r.input)}</td>",
                 f"<td>{_esc(r.expected)}</td>",
                 f"<td>{_esc(r.output) if not r.error else _esc(r.error)}</td>",
                 f"<td class={cls}>{r.score:.3f}</td>"]
        if other is not None:
            o = other_by_id.get(r.case_id)
            cells.append(f"<td>{o.score:.3f}</td>" if o else "<td>-</td>")
            if o:
                diff = o.score - r.score
                dcls = "pass" if diff > 0 else "fail" if diff < 0 else ""
                cells.append(f"<td class={dcls}>{diff:+.3f}</td>")
            else:
                cells.append("<td>-</td>")
        cells.append(f"<td>{_esc(r.detail)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    extra = "<th>score B</th><th>B-A</th>" if other is not None else ""
    return ("<table><tr><th>id</th><th>task</th><th>input</th><th>expected</th>"
            f"<th>output A</th><th>score A</th>{extra}<th>detail</th></tr>"
            + "".join(rows) + "</table>")


def run_report_html(run: RunResult, dataset: str) -> str:
    per_task = run.per_task()
    task_rows = "".join(
        f"<tr><td>{_esc(t)}</td><td>{int(v['n'])}</td>"
        f"<td>{v['mean_score']:.4f}</td><td>{v['pass_rate']:.1%}</td></tr>"
        for t, v in per_task.items())
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>evalharness run: {_esc(run.config_name)}</title>
<style>{_CSS}</style></head><body>
<h1>Eval run: {_esc(run.config_name)}</h1>
<p>Dataset <code>{_esc(dataset)}</code> &middot; model <code>{_esc(run.model_name)}</code>
&middot; n={len(run.results)} &middot; mean score <b>{run.mean_score:.4f}</b>
&middot; pass rate <b>{run.pass_rate:.1%}</b> &middot; model errors {run.n_errors}</p>
<h2>Per-task</h2>
{_task_chart(per_task, [("mean_score", "#3b6ea5")])}
<table><tr><th>task</th><th>n</th><th>mean score</th><th>pass rate</th></tr>
{task_rows}</table>
<h2>Cases</h2>
{_cases_table(run)}
</body></html>
"""


def compare_report_html(run_a: RunResult, run_b: RunResult,
                        comparison: Comparison, dataset: str,
                        threshold: float, regressed: bool) -> str:
    verdict = comparison.statement(run_a.config_name, run_b.config_name)
    gate = (f"Regression gate: FAIL (mean diff {comparison.mean_diff:+.4f} "
            f"&lt; -{threshold:g})" if regressed else
            f"Regression gate: PASS (threshold -{threshold:g})")
    task_rows = "".join(
        f"<tr><td>{_esc(t)}</td><td>{int(v['n'])}</td>"
        f"<td>{v['mean_a']:.4f}</td><td>{v['mean_b']:.4f}</td>"
        f"<td>{v['mean_diff']:+.4f}</td></tr>"
        for t, v in comparison.per_task.items())
    chart_data = {t: {"mean_a": v["mean_a"], "mean_b": v["mean_b"]}
                  for t, v in comparison.per_task.items()}
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>evalharness compare: {_esc(run_a.config_name)} vs {_esc(run_b.config_name)}</title>
<style>{_CSS}</style></head><body>
<h1>Eval compare: {_esc(run_a.config_name)} (A) vs {_esc(run_b.config_name)} (B)</h1>
<p>Dataset <code>{_esc(dataset)}</code> &middot; n={comparison.n} paired cases
&middot; A mean <b>{comparison.mean_a:.4f}</b> &middot; B mean <b>{comparison.mean_b:.4f}</b></p>
<div class="verdict">{_esc(verdict)}<br><b>{gate}</b></div>
<h2>Per-task (blue = A, orange = B)</h2>
{_task_chart(chart_data, [("mean_a", "#3b6ea5"), ("mean_b", "#d97b29")])}
<table><tr><th>task</th><th>n</th><th>mean A</th><th>mean B</th><th>B-A</th></tr>
{task_rows}</table>
<h2>Cases (output shown for A; scores for both)</h2>
{_cases_table(run_a, run_b)}
</body></html>
"""
