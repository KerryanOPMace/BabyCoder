"""Pipeline de construction des datasets BabyCoder V1 (BabyCoder.md §4.5).

    python -m data.generate --config configs/data_v1.yaml --seed 42 --output datasets/v1

Étapes (les étapes 1 et 3 sont mises en cache dans interim_dir ; --force les refait) :
  1. import   : sources brutes -> problèmes canoniques, filtrés par périmètre,
                référence exécutée contre les tests d'origine, tests réécrits
                en {args, kwargs, expected} avec valeurs calculées par exécution
  2. dedup    : déduplication (AST normalisé, énoncé) et regroupement en
                clusters de quasi-doublons (AST, nom de fonction, énoncé)
  3. analyse  : mutants (mutation score, bugs pour le debugging), lignes
                masquables (complétion), sortie standard (prédiction)
  4. split    : clusters réservés test -> validation -> RL -> train (SFT/CPT),
                aucun cluster partagé entre deux splits
  5. export   : CPT, SFT, RL, benchmark (validation + test), manifest, rapport
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

from data import importers, mutate, scope, values
from data.executor import Pool

warnings.filterwarnings("ignore", category=SyntaxWarning)

SCHEMA_VERSION = "1.0"
LEVELS = range(1, 8)
GENERIC_NAMES = {"f", "func", "function", "solution", "solve", "main", "foo", "helper", "calculate",
                 "process", "compute", "check", "test", "run", "answer", "result", "fn"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(s: str, n: int = 12) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def run_all(pool: Pool, jobs: list[dict], label: str, size: int = 4000) -> list[dict]:
    out, t0 = [], time.time()
    for k, chunk in enumerate(chunked(jobs, size)):
        out.extend(pool.map(chunk))
        log(f"  {label}: {len(out)}/{len(jobs)} ({time.time() - t0:.0f}s)")
    return out


# ============================================================ 1. import

def instruction_ok(text: str | None, cfg: dict) -> bool:
    if not text or not text.strip():
        return False
    if len(text) > scope.catalog()["limits"]["max_instruction_chars"]:
        return False
    low = text.lower()
    for w in cfg["filters"]["instruction_blocklist"]:
        if re.search(r"(?<![a-z])" + re.escape(w.lower()) + r"(?![a-z])", low):
            return False
    return True


def prepare(raw: dict, cfg: dict) -> tuple[dict | None, str | None]:
    """Canonicalise et filtre un problème brut. Renvoie (problème, motif de rejet)."""
    canon = scope.canonicalize(raw["code"] or "")
    if canon is None:
        return None, "parse_or_no_function"
    tree = scope.ast.parse(canon)
    names = scope.function_names(tree)
    entry = raw["entry_point"] if raw["entry_point"] in names else (names[0] if not raw["asserts"] else None)
    if entry is None:
        return None, "entry_point_missing"
    violations = scope.check(tree)
    if violations:
        return None, "scope:" + violations[0].split(":")[0] + ":" + violations[0].split(":")[-1]
    if canon.count("\n") + 1 > scope.catalog()["limits"]["max_code_lines"]:
        return None, "too_long"
    buggy = None
    if raw.get("buggy_code"):
        b = scope.canonicalize(raw["buggy_code"])
        if b and not scope.check(scope.ast.parse(b)) and b != canon:
            buggy = b
    cpts = scope.concepts(tree)
    nst = scope.n_statements(tree)
    p = {
        "pid": sha(raw["source"] + "|" + raw["source_id"]),
        "source": raw["source"], "source_id": raw["source_id"], "contamination": raw["contamination"],
        "instruction": (raw["instruction"] or "").strip() or None,
        "instruction_ok": instruction_ok(raw["instruction"], cfg),
        "code": canon, "entry_point": entry, "signature": scope.signature(tree, entry),
        "explanation": raw["explanation"], "buggy_code": buggy,
        "concepts": cpts, "level": scope.level(cpts, nst), "n_lines": canon.count("\n") + 1,
        "structure_hash": scope.structure_hash(canon),
        "_alias": raw["alias"], "_asserts": raw["asserts"], "_calls": raw["calls"][:20],
    }
    return p, None


def _tests_from(results: list[dict], calls: list) -> list[dict]:
    tests, seen = [], set()
    for (args, kwargs), r in zip(calls, results):
        if not r["ok"]:
            continue
        key = json.dumps([args, kwargs], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        t = {"args": args, "expected": r["value"]}
        if kwargs:
            t["kwargs"] = kwargs
        tests.append(t)
    return tests[:10]


def stage_import(cfg: dict, interim: Path, force: bool) -> Path:
    out = interim / "problems.jsonl"
    if out.exists() and not force:
        log(f"1. import : cache {out}")
        return out
    root = Path(cfg["external_dir"])
    rejects: Counter = Counter()
    per_source: dict = defaultdict(Counter)
    prepared: list[dict] = []
    for src in cfg["sources"]:
        log(f"1. import : {src}")
        for raw in importers.IMPORTERS[src](root):
            per_source[src]["raw"] += 1
            p, why = prepare(raw, cfg)
            if p is None:
                rejects[(src, why)] += 1
                continue
            per_source[src]["in_scope"] += 1
            prepared.append(p)
    log(f"1. import : {len(prepared)} problèmes dans le périmètre, exécution des références")
    jobs = [{"code": p["code"], "entry": p["entry_point"], "alias": p["_alias"],
             "asserts": p["_asserts"], "calls": p["_calls"]} for p in prepared]
    timeout = scope.catalog()["limits"]["timeout_seconds"]
    with Pool(hashseed=0, timeout=timeout) as pool:
        res0 = run_all(pool, jobs, "références")
    # L'ordre d'itération des sets dépend de PYTHONHASHSEED (et deux graines peuvent coïncider
    # par hasard) : tous les problèmes testés sont rejoués sous plusieurs graines.
    check_idx = [i for i, p in enumerate(prepared) if p["_calls"] and res0[i]["ok"]]
    reruns = []
    for seed in (1, 2, 3):
        with Pool(hashseed=seed, timeout=timeout) as pool:
            reruns.append(dict(zip(check_idx, run_all(pool, [jobs[i] for i in check_idx],
                                                      f"références (hash seed {seed})"))))
    kept = []
    for i, (p, r) in enumerate(zip(prepared, res0)):
        src = p["source"]
        if not r["ok"]:
            rejects[(src, "timeout" if r["error"] == "timeout" else "definition_error")] += 1
            continue
        if not all(r["asserts"]):
            rejects[(src, "reference_fails_original_tests")] += 1
            continue
        results = r["results"]
        for rr in reruns:  # résultats dépendants de la graine de hachage -> tests écartés
            if i in rr and rr[i]["ok"]:
                results = [a if (a["ok"] and b["ok"] and a["value"] == b["value"]) else {"ok": False}
                           for a, b in zip(results, rr[i]["results"])]
            elif i in rr:
                results = [{"ok": False}] * len(results)
        p["tests"] = _tests_from(results, p["_calls"])
        if p["_asserts"] and not p["tests"]:
            rejects[(src, "no_usable_test")] += 1
            continue
        for k in ("_alias", "_asserts", "_calls"):
            p.pop(k)
        per_source[src]["validated"] += 1
        kept.append(p)
    write_jsonl(out, kept)
    stats = {"per_source": {k: dict(v) for k, v in per_source.items()},
             "rejects": [{"source": s, "reason": w, "count": n} for (s, w), n in sorted(rejects.items())]}
    (interim / "import_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), "utf-8")
    log(f"1. import : {len(kept)} problèmes validés -> {out}")
    return out


# ============================================================ 2. dedup + clusters

def norm_name(name: str) -> str | None:
    n = re.sub(r"[^a-z]", "", name.lower())
    return None if not n or name.lower() in GENERIC_NAMES else n


def norm_text(text: str | None) -> str | None:
    if not text:
        return None
    t = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return t[:150] if len(t) >= 30 else None


class UnionFind:
    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def stage_dedup(problems: list[dict], cfg: dict) -> tuple[list[dict], dict]:
    prio = {s: i for i, s in enumerate(cfg["sources"])}
    problems.sort(key=lambda p: (prio[p["source"]], -len(p["tests"]), p["pid"]))
    seen_h: dict[str, dict] = {}
    seen_i, kept = set(), []
    dups = Counter()
    for p in problems:
        h, i = p["structure_hash"], norm_text(p["instruction"])
        if h in seen_h or (i and i in seen_i):
            dups[p["source"]] += 1
            first = seen_h.get(h)
            if first is not None and p["buggy_code"] and not first["buggy_code"]:
                first["buggy_code"] = p["buggy_code"]  # HumanEvalPack : bug réel conservé
            continue
        seen_h[h] = p
        if i:
            seen_i.add(i)
        kept.append(p)
    uf = UnionFind()
    for p in kept:
        keys = ["h:" + p["structure_hash"]]
        if (n := norm_name(p["entry_point"])):
            keys.append("n:" + n)
        # énoncé normalisé complet : un préfixe commun (« you are given a list of integers your
        # task is to… ») enchaînait des problèmes sans rapport en un cluster géant
        if (i := norm_text(p["instruction"])):
            keys.append("i:" + i)
        for k in keys:
            uf.union("p:" + p["pid"], k)
    for p in kept:
        p["cluster"] = sha(uf.find("p:" + p["pid"]), 10)
    log(f"2. dedup : {len(kept)} problèmes uniques, {len({p['cluster'] for p in kept})} clusters")
    return kept, {"duplicates_removed": dict(dups)}


# ============================================================ 3. analyse

def render(v) -> str:
    """Littéral Python déterministe (sets triés)."""
    if isinstance(v, set):
        return "{" + ", ".join(sorted(render(x) for x in v)) + "}" if v else "set()"
    if isinstance(v, list):
        return "[" + ", ".join(render(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(render(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{render(k)}: {render(x)}" for k, x in v.items()) + "}"
    return repr(v)


def call_text(entry: str, test: dict) -> str:
    parts = [render(values.decode(a)) for a in test["args"]]
    parts += [f"{k}={render(values.decode(v))}" for k, v in test.get("kwargs", {}).items()]
    return f"{entry}({', '.join(parts)})"


def has_set(v) -> bool:
    if isinstance(v, dict):
        return "$set" in v or any(has_set(x) for x in v.values())
    if isinstance(v, list):
        return any(has_set(x) for x in v)
    return False


def killed(result: dict, tests: list[dict]) -> bool:
    if not result["ok"]:
        return True
    for t, r in zip(tests, result["results"]):
        if not r["ok"] or not values.equal(values.decode(r["value"]), values.decode(t["expected"])):
            return True
    return False


def stage_analyse(problems: list[dict], cfg: dict, interim: Path, seed: int, force: bool) -> None:
    """Ajoute à chaque problème : predict (programme + stdout), mutants, mask, buggy."""
    cache = interim / "analysis.jsonl"
    if cache.exists() and not force:
        log(f"3. analyse : cache {cache}")
        by_pid = {r["pid"]: r for r in read_jsonl(cache)}
        for p in problems:
            p.update(by_pid.get(p["pid"], {}))
        return
    f = cfg["filters"]
    placeholder = cfg["placeholder_line"]
    pred_jobs, pred_idx, mut_jobs, mut_meta = [], [], [], []
    for i, p in enumerate(problems):
        if not p["tests"] or p["level"] > 7:
            continue
        # prédiction : premier test sans set, code court
        t = next((t for t in p["tests"] if not has_set(t["expected"]) and not has_set(t["args"])), None)
        if t and p["n_lines"] <= f["max_predict_code_lines"] and "set" not in p["concepts"]:
            program = p["code"] + "\n\n" + f"print({call_text(p['entry_point'], t)})"
            pred_jobs.append({"program": program})
            pred_idx.append((i, program))
        if not (p["instruction_ok"] and len(p["tests"]) >= f["min_tests"]):
            continue
        calls = [[t["args"], t.get("kwargs", {})] for t in p["tests"]]
        rng = random.Random(f"{seed}:mut:{p['pid']}")
        for m in mutate.mutants(p["code"], rng, f["mutants_per_problem"]):
            mut_jobs.append({"code": m["code"], "entry": p["entry_point"], "calls": calls})
            mut_meta.append((i, "mutant", m))
        lines = mutate.maskable_lines(p["code"])
        rng.shuffle(lines)
        for ln in lines[:2]:
            masked, missing, passed = mutate.mask(p["code"], ln, placeholder)
            mut_jobs.append({"code": passed, "entry": p["entry_point"], "calls": calls})
            mut_meta.append((i, "mask", {"context": masked, "missing": missing, "line": ln}))
        if p["buggy_code"]:
            mut_jobs.append({"code": p["buggy_code"], "entry": p["entry_point"], "calls": calls})
            mut_meta.append((i, "buggy", {"code": p["buggy_code"]}))
    log(f"3. analyse : {len(pred_jobs)} programmes de prédiction, {len(mut_jobs)} mutants/masques")
    with Pool(hashseed=0, timeout=scope.catalog()["limits"]["timeout_seconds"]) as pool:
        pred_res = run_all(pool, pred_jobs, "prédiction")
    with Pool(hashseed=0, timeout=f["mutant_timeout_seconds"]) as pool:
        mut_res = run_all(pool, mut_jobs, "mutants")
    ana: dict[int, dict] = defaultdict(dict)
    for (i, program), r in zip(pred_idx, pred_res):
        out = r.get("stdout", "") if r["ok"] else ""
        if r["ok"] and out.strip() and len(out) <= f["max_predict_stdout_chars"]:
            ana[i]["predict"] = {"program": program, "stdout": out.rstrip("\n")}
    for (i, kind, m), r in zip(mut_meta, mut_res):
        a = ana[i]
        k = killed(r, problems[i]["tests"])
        usable_bug = k and r["ok"]  # faux résultat, sans crash ni timeout : bug réaliste
        if kind == "mutant":
            a.setdefault("mutants", []).append({"kind": m["kind"], "killed": k,
                                                "code": m["code"] if usable_bug else None})
        elif kind == "mask" and k and "mask" not in a:
            a["mask"] = {"context": m["context"], "missing": m["missing"]}
        elif kind == "buggy" and k:
            a["buggy_verified"] = True
    rows = []
    for i, a in ana.items():
        p = problems[i]
        muts = a.get("mutants", [])
        a["mutation_score"] = (sum(m["killed"] for m in muts) / len(muts)) if muts else None
        p.update(a)
        rows.append({"pid": p["pid"], **a})
    write_jsonl(cache, rows)
    log(f"3. analyse : {len(rows)} problèmes analysés -> {cache}")


# ============================================================ 4. split

def capabilities(p: dict, cfg: dict) -> set[str]:
    f = cfg["filters"]
    caps = set()
    if p["level"] > 7:
        return caps
    gen = p["instruction_ok"] and len(p["tests"]) >= f["min_tests"]
    if gen:
        caps.add("generate_function")
        if p.get("mask"):
            caps.add("complete_code")
        if (p.get("buggy_verified") and p["buggy_code"]) or any(m["code"] for m in p.get("mutants", [])):
            caps.add("debug_code")
    if p.get("predict"):
        caps.add("predict_output")
    return caps


def eval_ok(p: dict, cfg: dict) -> bool:
    f = cfg["filters"]
    return (p["source"] in cfg["eval_sources"] and "generate_function" in p["caps"]
            and len(p["tests"]) >= f["eval_min_tests"]
            and (not f["eval_require_full_mutation_score"] or p.get("mutation_score") == 1.0))


def level_quota(total: int, dist: dict) -> dict[int, int]:
    return {int(l): round(total * share) for l, share in dist.items()}


def stage_split(problems: list[dict], cfg: dict, seed: int) -> dict:
    dist = cfg["level_distribution"]
    q = cfg["quotas"]
    for p in problems:
        p["caps"] = capabilities(p, cfg)
    clusters: dict[str, list[dict]] = defaultdict(list)
    for p in problems:
        clusters[p["cluster"]].append(p)
    order = sorted(clusters)
    random.Random(f"{seed}:clusters").shuffle(order)

    assignment: dict[str, str] = {}
    picked: dict[str, list[dict]] = {"test": [], "validation": [], "rl": []}
    # Test et validation se partagent les clusters éligibles au prorata de leurs quotas :
    # si le réservoir d'un niveau est trop petit, les deux sont réduits (pas l'un vidé par l'autre).
    q_test, q_val = level_quota(q["test"]["total"], dist), level_quota(q["validation"]["total"], dist)
    eligible = Counter()
    for c in order:
        rep = next((p for p in clusters[c] if eval_ok(p, cfg)), None)
        if rep:
            eligible[rep["level"]] += 1
    eval_quota = {"test": {}, "validation": {}}
    for lvl in q_test:
        want = q_test[lvl] + q_val[lvl]
        n_val = q_val[lvl] if eligible[lvl] >= want else round(eligible[lvl] * q_val[lvl] / want)
        eval_quota["validation"][lvl] = n_val
        eval_quota["test"][lvl] = min(q_test[lvl], eligible[lvl] - n_val)
    for split in ("test", "validation"):
        quota = eval_quota[split]
        count = Counter()
        for c in order:
            if c in assignment:
                continue
            rep = next((p for p in clusters[c] if eval_ok(p, cfg)), None)
            if rep and count[rep["level"]] < quota[rep["level"]]:
                assignment[c] = split
                count[rep["level"]] += 1
                picked[split].append(rep)
    # RL : au plus 25 % des clusters restants de chaque niveau, pour préserver SFT/CPT
    quota = level_quota(q["rl"]["total"], dist)
    avail = Counter()
    for c in order:
        if c not in assignment:
            rep = next((p for p in clusters[c] if "generate_function" in p["caps"]), None)
            if rep:
                avail[rep["level"]] += 1
    quota = {l: min(n, avail[l] // 4) for l, n in quota.items()}
    count = Counter()
    for c in order:
        if c in assignment:
            continue
        rep = next((p for p in clusters[c] if "generate_function" in p["caps"]), None)
        if rep and count[rep["level"]] < quota[rep["level"]]:
            assignment[c] = "rl"
            count[rep["level"]] += 1
            picked["rl"].append(rep)
    train = [p for p in problems if assignment.get(p["cluster"], "train") == "train"]
    log(f"4. split : test={len(picked['test'])} validation={len(picked['validation'])} "
        f"rl={len(picked['rl'])} train={len(train)} problèmes")
    return {"test": picked["test"], "validation": picked["validation"], "rl": picked["rl"], "train": train,
            "assignment": assignment}


def assign_task_types(pool: list[dict], total: int, shares: dict, dist: dict, seed: str,
                      reuse: bool) -> tuple[list[tuple[dict, str]], dict]:
    """Choisit (problème, type de tâche) par niveau et type selon les quotas.
    reuse=False : chaque problème sert au plus une fois (évaluation, RL)."""
    rng = random.Random(seed)
    by_level: dict[int, list[dict]] = defaultdict(list)
    for p in sorted(pool, key=lambda p: p["pid"]):
        by_level[p["level"]].append(p)
    items, shortfall = [], {}
    for lvl in LEVELS:
        cands = by_level[lvl][:]
        rng.shuffle(cands)
        used = set()
        # types les plus contraints d'abord
        for tt in sorted(shares, key=lambda t: {"debug_code": 0, "complete_code": 1,
                                                  "predict_output": 2, "generate_function": 3}[t]):
            want = round(total * shares[tt] * dist[lvl])
            got = 0
            for p in cands:
                if got >= want:
                    break
                if tt in p["caps"] and (reuse or p["pid"] not in used) and (p["pid"], tt) not in used:
                    items.append((p, tt))
                    used.add(p["pid"] if not reuse else (p["pid"], tt))
                    got += 1
            if got < want:
                shortfall[f"{tt}/L{lvl}"] = {"target": want, "got": got}
    return items, shortfall


# ============================================================ 5. export

GEN_T = ["{instr}\n\nWrite the function `{sig}`.",
         "{instr}\n\nImplement `{sig}` in Python.",
         "{instr}\n\nYour answer must define the function `{sig}`."]
PRED_T = ["What does this program print?\n\n```python\n{program}\n```",
          "Read the following Python program. What does it print?\n\n```python\n{program}\n```",
          "Predict the exact output of this program.\n\n```python\n{program}\n```"]
COMP_T = ["{instr}\n\nComplete the function below: replace the line `{ph}` with the missing line of code. "
          "Answer with the missing line only.\n\n```python\n{context}\n```",
          "{instr}\n\nOne line of this function is missing (marked `{ph}`). Write that line only.\n\n"
          "```python\n{context}\n```"]
DBG_T = ["{instr}\n\nThe function below should do this, but it has a bug. Write the corrected function.\n\n"
         "```python\n{buggy}\n```",
         "{instr}\n\nThis implementation is wrong. Find the bug and write the fixed function.\n\n"
         "```python\n{buggy}\n```"]


def provenance(p: dict, revisions: dict) -> dict:
    src = revisions.get(p["source"], {})
    return {"source": p["source"], "source_id": p["source_id"], "revision": src.get("revision"),
            "license": src.get("license"), "contamination": p["contamination"]}


def common(p: dict, tt: str, split: str, prefix: str, revisions: dict) -> dict:
    return {"id": f"{prefix}-{sha(p['pid'] + '|' + tt + '|' + split)}", "schema_version": SCHEMA_VERSION,
            "split": split, "family": norm_name(p["entry_point"]) or p["entry_point"],
            "topic": scope.topic_of(p["level"]), "concepts": p["concepts"], "difficulty": p["level"],
            "task_type": tt, "provenance": provenance(p, revisions)}


def build_task(p: dict, tt: str, split: str, prefix: str, revisions: dict, seed: int, ph: str) -> dict:
    rng = random.Random(f"{seed}:{tt}:{p['pid']}")
    row = common(p, tt, split, prefix, revisions)
    sig = "def " + p["signature"] + ":"
    if tt == "generate_function":
        row["instruction"] = rng.choice(GEN_T).format(instr=p["instruction"], sig=sig)
        row["response"] = p["code"]
    elif tt == "predict_output":
        row["instruction"] = rng.choice(PRED_T).format(program=p["predict"]["program"])
        row["response"] = p["predict"]["stdout"]
        row["program"] = p["predict"]["program"]
        return row
    elif tt == "complete_code":
        row["instruction"] = rng.choice(COMP_T).format(instr=p["instruction"], ph=ph, context=p["mask"]["context"])
        row["response"] = p["mask"]["missing"]
        row["context"] = p["mask"]["context"]
        row["placeholder"] = ph
    elif tt == "debug_code":
        if p.get("buggy_verified") and p["buggy_code"]:
            buggy = p["buggy_code"]
        else:
            buggy = rng.choice([m["code"] for m in p["mutants"] if m["code"]])
        row["instruction"] = rng.choice(DBG_T).format(instr=p["instruction"], buggy=buggy)
        row["response"] = p["code"]
        row["buggy_code"] = buggy
    row["entry_point"] = p["entry_point"]
    row["tests"] = p["tests"]
    return row


def lesson_text(p: dict) -> str:
    parts = [f"Task: {p['instruction']}", "", "Solution:", "```python", p["code"], "```"]
    if p.get("explanation"):
        parts += ["", p["explanation"].strip()]
    elif p["tests"]:
        parts += ["", "Examples:"]
        for t in p["tests"][:3]:
            parts.append(f"- {call_text(p['entry_point'], t)} returns {render(values.decode(t['expected']))}")
    return "\n".join(parts)


def raw_text(p: dict) -> str:
    lines = [p["code"]]
    if p["tests"]:
        lines.append("")
        for t in p["tests"][:2]:
            lines.append(f"# {call_text(p['entry_point'], t)} returns {render(values.decode(t['expected']))}")
    return "\n".join(lines)


def build_cpt(train: list[dict], cfg: dict, seed: int, revisions: dict) -> tuple[list[dict], dict]:
    q = cfg["quotas"]["cpt"]
    dist = cfg["level_distribution"]
    n_nl = round(q["total"] * q["nl_replay_ratio"])
    n_py = q["total"] - n_nl
    n_raw = round(n_py * q["raw_code_ratio"])
    n_lesson = n_py - n_raw
    rng = random.Random(f"{seed}:cpt")
    by_level: dict[int, list[dict]] = defaultdict(list)
    for p in sorted(train, key=lambda p: p["pid"]):
        if 1 <= p["level"] <= 7:
            by_level[p["level"]].append(p)
    rows, shortfall = [], {}
    for lvl in LEVELS:
        cands = by_level[lvl][:]
        rng.shuffle(cands)
        lessons = [p for p in cands if p["instruction_ok"]]
        want_l, want_r = round(n_lesson * dist[lvl]), round(n_raw * dist[lvl])
        chosen_l = lessons[:want_l]
        used = {p["pid"] for p in chosen_l}
        chosen_r = [p for p in cands if p["pid"] not in used][:want_r]
        for kind, chosen, want in (("lesson", chosen_l, want_l), ("raw_code", chosen_r, want_r)):
            if len(chosen) < want:
                shortfall[f"{kind}/L{lvl}"] = {"target": want, "got": len(chosen)}
            for p in chosen:
                row = common(p, kind, "train", "cpt", revisions)
                row["text"] = lesson_text(p) if kind == "lesson" else raw_text(p)
                rows.append(row)
    stories = list(importers.tinystories(Path(cfg["external_dir"])))
    rng.shuffle(stories)
    nl_rev = revisions.get("roneneldan/TinyStories", {})
    for s in stories[:n_nl]:
        rows.append({"id": f"cpt-{sha(s['source'] + '|' + s['source_id'])}", "schema_version": SCHEMA_VERSION,
                     "split": "train", "family": "tinystories", "topic": "natural_language", "concepts": [],
                     "difficulty": 0, "task_type": "nl_replay",
                     "provenance": {"source": s["source"], "source_id": s["source_id"],
                                    "revision": nl_rev.get("revision"), "license": nl_rev.get("license"),
                                    "contamination": "n/a"},
                     "text": s["text"]})
    if len(stories) < n_nl:
        shortfall["nl_replay"] = {"target": n_nl, "got": len(stories)}
    return rows, shortfall


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def distribution(rows: list[dict]) -> dict:
    return {"task_type": dict(sorted(Counter(r["task_type"] for r in rows).items())),
            "difficulty": {str(k): v for k, v in sorted(Counter(r["difficulty"] for r in rows).items())},
            "source": dict(sorted(Counter(r["provenance"]["source"] for r in rows).items()))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Construit les datasets BabyCoder V1.")
    ap.add_argument("--config", default="configs/data_v1.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output", default="datasets/v1")
    ap.add_argument("--force", action="store_true", help="refaire import et analyse (ignorer les caches)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text("utf-8"))
    seed = args.seed if args.seed is not None else cfg["seed"]
    out = Path(args.output)
    interim = Path(cfg["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)
    revisions = json.loads((Path(cfg["external_dir"]) / "sources_manifest.json").read_text("utf-8"))
    ph = cfg["placeholder_line"]

    problems = list(read_jsonl(stage_import(cfg, interim, args.force)))
    problems, dedup_stats = stage_dedup(problems, cfg)
    stage_analyse(problems, cfg, interim, seed, args.force)
    sp = stage_split(problems, cfg, seed)
    dist = cfg["level_distribution"]
    q = cfg["quotas"]

    exports: dict[str, list[dict]] = {}
    shortfalls: dict[str, dict] = {}
    for split, prefix in (("test", "test"), ("validation", "val")):
        items, sf = assign_task_types(sp[split], q[split]["total"], q[split]["task_types"], dist,
                                      f"{seed}:{split}", reuse=False)
        exports[split] = [build_task(p, tt, split, prefix, revisions, seed, ph) for p, tt in items]
        shortfalls[split] = sf
    items, sf = assign_task_types(sp["rl"], q["rl"]["total"], q["rl"]["task_types"], dist, f"{seed}:rl", reuse=False)
    rl_full = [build_task(p, tt, "train", "rl", revisions, seed, ph) for p, tt in items]
    shortfalls["rl"] = sf
    exports["rl"] = [{k: v for k, v in r.items() if k != "response"} for r in rl_full]
    exports["rl_reference"] = [{"id": r["id"], "response": r["response"]} for r in rl_full]
    items, sf = assign_task_types(sp["train"], q["sft"]["total"], q["sft"]["task_types"], dist,
                                  f"{seed}:sft", reuse=True)
    exports["sft"] = [build_task(p, tt, "train", "sft", revisions, seed, ph) for p, tt in items]
    shortfalls["sft"] = sf
    exports["cpt"], shortfalls["cpt"] = build_cpt(sp["train"], cfg, seed, revisions)

    paths = {"cpt": out / "cpt/train.jsonl", "sft": out / "sft/train.jsonl", "rl": out / "rl/train.jsonl",
             "validation": out / "benchmark/validation.jsonl", "test": out / "benchmark/test.jsonl",
             "rl_reference": out / "internal/rl_reference.jsonl"}
    files = {}
    for name, rows in exports.items():
        rows.sort(key=lambda r: r["id"])
        n = write_jsonl(paths[name], rows)
        files[name] = {"path": paths[name].relative_to(out).as_posix(), "rows": n,
                       "sha256": file_sha256(paths[name])}
        if name != "rl_reference":
            files[name]["distribution"] = distribution(rows)
        log(f"5. export : {paths[name]} ({n} lignes)")

    # chevauchement SFT/CPT (autorisé, mais mesuré)
    cpt_pids = {r["provenance"]["source_id"] for r in exports["cpt"]}
    sft_pids = {r["provenance"]["source_id"] for r in exports["sft"]}
    analysed = [p for p in problems if p.get("mutation_score") is not None]
    import_stats = json.loads((interim / "import_stats.json").read_text("utf-8"))
    manifest = {
        "name": "BabyCoder-Python", "version": cfg["version"], "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "config": cfg,
        "software": {"python": platform.python_version(), "platform": platform.platform(),
                     **{pkg: metadata.version(pkg) for pkg in ("pyarrow", "pyyaml", "jsonschema")}},
        "scope_catalog": {"path": "data/catalog/babypython_v1.yaml", "version": scope.catalog()["version"]},
        "sources": {k: {kk: v.get(kk) for kk in ("revision", "license", "usage", "contamination")}
                    for k, v in revisions.items()},
        "import": import_stats, "dedup": dedup_stats,
        "problems": {"unique": len(problems), "clusters": len({p["cluster"] for p in problems}),
                     "by_level": {str(k): v for k, v in sorted(Counter(p["level"] for p in problems).items())},
                     "by_split": {k: len(v) for k, v in sp.items() if k != "assignment"}},
        "mutation": {"problems_analysed": len(analysed),
                     "mean_score": round(sum(p["mutation_score"] for p in analysed) / max(len(analysed), 1), 4),
                     "full_score_ratio": round(sum(p["mutation_score"] == 1.0 for p in analysed)
                                               / max(len(analysed), 1), 4)},
        "overlap": {"sft_problems_also_in_cpt": len(sft_pids & cpt_pids), "sft_problems": len(sft_pids)},
        "files": files, "shortfalls": shortfalls,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
    log(f"Manifeste : {out / 'manifest.json'}")


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
