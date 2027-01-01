"""Human-readable audit report of the BabyCoder exports (BabyCoder.md §4.7).

    python -m data.audit --input datasets/v1

Writes <input>/report.md: volumes per split, level and task type, quota
shortfalls, sources and licenses, rejects, mutation score, examples.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from data.generate import read_jsonl

SPLITS = ["cpt", "sft", "rl", "validation", "test"]


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit report of the BabyCoder exports.")
    ap.add_argument("--input", default="datasets/v1")
    args = ap.parse_args()
    root = Path(args.input)
    m = json.loads((root / "manifest.json").read_text("utf-8"))
    data = {s: list(read_jsonl(root / m["files"][s]["path"])) for s in SPLITS}

    md = [f"# BabyCoder-Python {m['version']} — audit report", "",
          f"Generated on {m['created_at']} · seed {m['seed']} · schema {m['schema_version']} · "
          f"scope `{m['scope_catalog']['path']}` v{m['scope_catalog']['version']}", ""]

    md += ["## Files", "", table(["Split", "File", "Rows", "SHA-256 (prefix)"],
                                    [[s, m["files"][s]["path"], m["files"][s]["rows"], m["files"][s]["sha256"][:16]]
                                     for s in m["files"]]), ""]

    for s in SPLITS:
        rows = data[s]
        types = sorted({r["task_type"] for r in rows})
        levels = sorted({r["difficulty"] for r in rows})
        cnt = Counter((r["difficulty"], r["task_type"]) for r in rows)
        body = [[f"L{l}"] + [cnt[(l, t)] for t in types] + [sum(cnt[(l, t)] for t in types)] for l in levels]
        body.append(["**total**"] + [sum(cnt[(l, t)] for l in levels) for t in types] + [len(rows)])
        md += [f"## {s} — level × task type", "", table(["Level"] + types + ["Total"], body), ""]

    md += ["## Quota shortfalls", "",
           "Quotas not met for lack of valid data (no filler data was fabricated).", ""]
    for s, sf in m["shortfalls"].items():
        if sf:
            md += [f"**{s}**: " + ", ".join(f"{k} {v['got']}/{v['target']}" for k, v in sorted(sf.items())), ""]

    md += ["## Sources", "", table(
        ["Source", "License", "Contamination", "Raw", "In scope", "Validated", "Used (all phases)"],
        [[src, info.get("license"), info.get("contamination"),
          m["import"]["per_source"].get(src, {}).get("raw", "-"),
          m["import"]["per_source"].get(src, {}).get("in_scope", "-"),
          m["import"]["per_source"].get(src, {}).get("validated", "-"),
          sum(1 for s in SPLITS for r in data[s] if r["provenance"]["source"] == src)]
         for src, info in m["sources"].items()]), ""]

    rej = Counter()
    for r in m["import"]["rejects"]:
        rej[r["reason"]] += r["count"]
    md += ["## Top reject reasons", "", table(["Reason", "Count"], [[k, n] for k, n in rej.most_common(20)]), ""]

    md += ["## Test quality", "",
           f"- Unique problems after deduplication: {m['problems']['unique']} "
           f"({m['problems']['clusters']} near-duplicate clusters)",
           f"- Mean mutation score: {m['mutation']['mean_score']} over {m['mutation']['problems_analysed']} problems; "
           f"share of problems killing all their mutants: {m['mutation']['full_score_ratio']}",
           f"- Validation/test: only problems killing 100% of their mutants, >= "
           f"{m['config']['filters']['eval_min_tests']} tests, from {', '.join(m['config']['eval_sources'])}",
           f"- SFT/CPT overlap: {m['overlap']['sft_problems_also_in_cpt']} of the "
           f"{m['overlap']['sft_problems']} SFT problems also appear in CPT (allowed, measured)", ""]

    tests = Counter(len(r["tests"]) for s in ("sft", "validation", "test") for r in data[s] if "tests" in r)
    md += ["Number of tests per executable task (SFT + benchmark): "
           + ", ".join(f"{k} tests: {v}" for k, v in sorted(tests.items())), ""]

    md += ["## Examples (random sample)", ""]
    rng = random.Random(0)
    by = defaultdict(list)
    for s in ("cpt", "sft"):
        for r in data[s]:
            by[(s, r["task_type"])].append(r)
    for (s, t), rows in sorted(by.items()):
        r = rng.choice(rows)
        md += [f"### {s} / {t} (level {r['difficulty']}, {r['provenance']['source']})", ""]
        if "text" in r:
            md += ["```text", r["text"][:1200], "```", ""]
        else:
            md += ["**instruction**", "", "```text", r["instruction"][:1200], "```", "",
                   "**response**", "", "```text", r["response"][:800], "```", ""]
    (root / "report.md").write_text("\n".join(md), "utf-8")
    print(f"Report: {root / 'report.md'}")


if __name__ == "__main__":
    main()
