"""Rapport d'audit lisible des exports BabyCoder (BabyCoder.md §4.7).

    python -m data.audit --input datasets/v1

Écrit <input>/report.md : volumes par split, niveau et type de tâche, écarts
aux quotas, sources et licences, rejets, mutation score, exemples.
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
    ap = argparse.ArgumentParser(description="Rapport d'audit des exports BabyCoder.")
    ap.add_argument("--input", default="datasets/v1")
    args = ap.parse_args()
    root = Path(args.input)
    m = json.loads((root / "manifest.json").read_text("utf-8"))
    data = {s: list(read_jsonl(root / m["files"][s]["path"])) for s in SPLITS}

    md = [f"# BabyCoder-Python {m['version']} — rapport d'audit", "",
          f"Généré le {m['created_at']} · seed {m['seed']} · schéma {m['schema_version']} · "
          f"périmètre `{m['scope_catalog']['path']}` v{m['scope_catalog']['version']}", ""]

    md += ["## Fichiers", "", table(["Split", "Fichier", "Lignes", "SHA-256 (début)"],
                                    [[s, m["files"][s]["path"], m["files"][s]["rows"], m["files"][s]["sha256"][:16]]
                                     for s in m["files"]]), ""]

    for s in SPLITS:
        rows = data[s]
        types = sorted({r["task_type"] for r in rows})
        levels = sorted({r["difficulty"] for r in rows})
        cnt = Counter((r["difficulty"], r["task_type"]) for r in rows)
        body = [[f"L{l}"] + [cnt[(l, t)] for t in types] + [sum(cnt[(l, t)] for t in types)] for l in levels]
        body.append(["**total**"] + [sum(cnt[(l, t)] for l in levels) for t in types] + [len(rows)])
        md += [f"## {s} — niveau × type de tâche", "", table(["Niveau"] + types + ["Total"], body), ""]

    md += ["## Écarts aux quotas", "",
           "Quotas non atteints faute de données valides (aucune donnée de remplissage n'a été fabriquée).", ""]
    for s, sf in m["shortfalls"].items():
        if sf:
            md += [f"**{s}** : " + ", ".join(f"{k} {v['got']}/{v['target']}" for k, v in sorted(sf.items())), ""]

    md += ["## Sources", "", table(
        ["Source", "Licence", "Contamination", "Brut", "Dans le périmètre", "Validés", "Utilisés (toutes phases)"],
        [[src, info.get("license"), info.get("contamination"),
          m["import"]["per_source"].get(src, {}).get("raw", "-"),
          m["import"]["per_source"].get(src, {}).get("in_scope", "-"),
          m["import"]["per_source"].get(src, {}).get("validated", "-"),
          sum(1 for s in SPLITS for r in data[s] if r["provenance"]["source"] == src)]
         for src, info in m["sources"].items()]), ""]

    rej = Counter()
    for r in m["import"]["rejects"]:
        rej[r["reason"]] += r["count"]
    md += ["## Principaux motifs de rejet", "", table(["Motif", "Nombre"], [[k, n] for k, n in rej.most_common(20)]), ""]

    md += ["## Qualité des tests", "",
           f"- Problèmes uniques après déduplication : {m['problems']['unique']} "
           f"({m['problems']['clusters']} clusters de quasi-doublons)",
           f"- Mutation score moyen : {m['mutation']['mean_score']} sur {m['mutation']['problems_analysed']} problèmes ; "
           f"part des problèmes tuant tous leurs mutants : {m['mutation']['full_score_ratio']}",
           f"- Validation/test : uniquement des problèmes tuant 100 % de leurs mutants, >= "
           f"{m['config']['filters']['eval_min_tests']} tests, issus de {', '.join(m['config']['eval_sources'])}",
           f"- Chevauchement SFT/CPT : {m['overlap']['sft_problems_also_in_cpt']} des "
           f"{m['overlap']['sft_problems']} problèmes SFT apparaissent aussi en CPT (autorisé, mesuré)", ""]

    tests = Counter(len(r["tests"]) for s in ("sft", "validation", "test") for r in data[s] if "tests" in r)
    md += ["Nombre de tests par tâche exécutable (SFT + benchmark) : "
           + ", ".join(f"{k} tests : {v}" for k, v in sorted(tests.items())), ""]

    md += ["## Exemples (tirage aléatoire)", ""]
    rng = random.Random(0)
    by = defaultdict(list)
    for s in ("cpt", "sft"):
        for r in data[s]:
            by[(s, r["task_type"])].append(r)
    for (s, t), rows in sorted(by.items()):
        r = rng.choice(rows)
        md += [f"### {s} / {t} (niveau {r['difficulty']}, {r['provenance']['source']})", ""]
        if "text" in r:
            md += ["```text", r["text"][:1200], "```", ""]
        else:
            md += ["**instruction**", "", "```text", r["instruction"][:1200], "```", "",
                   "**response**", "", "```text", r["response"][:800], "```", ""]
    (root / "report.md").write_text("\n".join(md), "utf-8")
    print(f"Rapport : {root / 'report.md'}")


if __name__ == "__main__":
    main()
