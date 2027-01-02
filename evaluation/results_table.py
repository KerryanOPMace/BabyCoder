"""Rebuild evaluation/results.csv: one row per benchmark run, from every
evaluation/results/<model>/<split>-<date>/summary.json.

Called automatically at the end of evaluation/benchmark.py. Can also be run alone:
    python evaluation/results_table.py

The CSV is rebuilt from scratch each time, so it always lists every run that exists on disk.
Percentages are pass@1 in %, with the 95% confidence interval for the overall score.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "evaluation/results"
CSV_PATH = ROOT / "evaluation/results.csv"

LEVELS = range(1, 9)
TASK_TYPES = ["generate_function", "debug_code", "complete_code", "predict_output"]


def pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:.1f}"


def row_of(summary_path: Path) -> dict:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    run, o = s["run"], s["overall"]
    row = {
        "date": run["date"],
        "model": run["model"],
        "split": run["split"],
        "prompt_mode": "chat" if run["chat"] else "completion",
        "answer_hint": "" if run.get("answer_hint") is None else run["answer_hint"],
        "grader_version": run.get("grader_version", ""),
        "n_problems": o["n"],
        "passed": o["passed"],
        "pass@1_%": pct(o["pass@1"]),
        "ci95_low_%": pct(o["ci95"][0]),
        "ci95_high_%": pct(o["ci95"][1]),
        "syntax_ok_%": pct(s["syntax_ok"]),
        "scope_ok_%": pct(s["scope_ok"]),
        "truncated": s["truncated"],
    }
    # JSON turned the integer level keys into strings.
    for lvl in LEVELS:
        r = s["by_level"].get(str(lvl))
        row[f"L{lvl}_%"] = pct(r["pass@1"]) if r else ""
    for tt in TASK_TYPES:
        r = s["by_task_type"].get(tt)
        row[f"{tt}_%"] = pct(r["pass@1"]) if r else ""
    row.update({
        "max_new_tokens": run["max_new_tokens"],
        "limit": "" if run["limit"] is None else run["limit"],
        "device": run["device"],
        "dtype": run["dtype"],
        "generation_s": run["generation_seconds"],
        "peak_gpu_gib": "" if run["peak_gpu_memory_gib"] is None else run["peak_gpu_memory_gib"],
        "run_dir": summary_path.parent.relative_to(ROOT).as_posix(),
    })
    return row


def update_csv() -> Path:
    rows = sorted((row_of(p) for p in RESULTS_DIR.glob("*/*/summary.json")), key=lambda r: r["date"])
    if rows:
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return CSV_PATH


if __name__ == "__main__":
    print(f"{update_csv().relative_to(ROOT)} rebuilt")
