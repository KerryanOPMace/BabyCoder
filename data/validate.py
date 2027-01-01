"""Validation of the BabyCoder exports (BabyCoder.md §4.6–4.7).

    python -m data.validate --input datasets/v1

Checks: JSON schema, ID uniqueness, manifest hashes, BabyPython scope of the
reference code, execution of the references (generation, reinserted
completion, bug fix, predicted output), initial bug that actually fails, no
leakage between train and validation/test (families, code, source problems).
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import jsonschema

from data import scope, values
from data.executor import Pool
from data.generate import GENERIC_NAMES, killed, read_jsonl

warnings.filterwarnings("ignore", category=SyntaxWarning)
SCHEMA = json.loads((Path(__file__).parent / "schemas/babycoder_v1.schema.json").read_text("utf-8"))
KIND = {"cpt": "cpt", "sft": "sft", "rl": "rl", "validation": "eval", "test": "eval"}


def validator(kind: str):
    schema = {**SCHEMA, "$ref": f"#/$defs/{kind}"}
    return jsonschema.Draft202012Validator(schema)


def reinsert(context: str, placeholder: str, line: str) -> str:
    rows = context.split("\n")
    i = next(k for k, r in enumerate(rows) if r.strip() == placeholder)
    indent = rows[i][: len(rows[i]) - len(rows[i].lstrip())]
    return "\n".join(rows[:i] + [indent + line] + rows[i + 1:])


def empty_strings(obj, path="") -> list[str]:
    if isinstance(obj, str):
        return [path] if not obj.strip() else []
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in empty_strings(v, f"{path}.{k}")]
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate the BabyCoder exports.")
    ap.add_argument("--input", default="datasets/v1")
    ap.add_argument("--no-exec", action="store_true", help="skip execution-based checks")
    args = ap.parse_args()
    root = Path(args.input)
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    errors: Counter = Counter()
    examples: dict[str, str] = {}

    def fail(kind: str, rid: str):
        errors[kind] += 1
        examples.setdefault(kind, rid)

    data: dict[str, list[dict]] = {}
    for name, info in manifest["files"].items():
        path = root / info["path"]
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != info["sha256"]:
            fail(f"{name}:sha256_mismatch", info["path"])
        data[name] = list(read_jsonl(path))
        if len(data[name]) != info["rows"]:
            fail(f"{name}:row_count", info["path"])
    print("Rows:", {k: len(v) for k, v in data.items()})

    # schema, IDs, empty fields
    ids = Counter()
    for name, rows in data.items():
        if name == "rl_reference":
            continue
        v = validator(KIND[name])
        for r in rows:
            ids[r["id"]] += 1
            for e in v.iter_errors(r):
                fail(f"{name}:schema:{e.validator}", r["id"])
                break
            if empty_strings({k: x for k, x in r.items() if k != "provenance"}):
                fail(f"{name}:empty_field", r["id"])
    for i, n in ids.items():
        if n > 1:
            fail("duplicate_id", i)

    # leakage: families and source problems
    eval_rows = data["validation"] + data["test"]
    train_rows = data["cpt"] + data["sft"] + data["rl"]
    src = lambda r: (r["provenance"]["source"], r["provenance"]["source_id"])  # noqa: E731
    train_src = {src(r) for r in train_rows}
    train_fam = {r["family"] for r in train_rows if r["family"].lower() not in GENERIC_NAMES}
    train_code = {scope.structure_hash(r["response"]) for r in data["sft"]
                  if r["task_type"] in ("generate_function", "debug_code")}
    rl_ref = {r["id"]: r["response"] for r in data["rl_reference"]}
    train_code |= {scope.structure_hash(rl_ref[r["id"]]) for r in data["rl"]
                   if r["task_type"] in ("generate_function", "debug_code")}
    for r in eval_rows:
        if src(r) in train_src:
            fail("leak:source_problem", r["id"])
        if r["family"] in train_fam:
            fail("leak:family", r["id"])
        if r["task_type"] in ("generate_function", "debug_code") and scope.structure_hash(r["response"]) in train_code:
            fail("leak:code", r["id"])
    if {src(r) for r in data["validation"]} & {src(r) for r in data["test"]}:
        fail("leak:validation_test", "-")

    # scope + execution
    jobs, meta = [], []
    for name in ("sft", "rl", "validation", "test"):
        for r in data[name]:
            tt = r["task_type"]
            ref = rl_ref.get(r["id"]) if name == "rl" else r["response"]
            if ref is None:
                fail("rl:missing_reference", r["id"])
                continue
            if tt == "predict_output":
                code = r["program"]
            elif tt == "complete_code":
                code = reinsert(r["context"], r["placeholder"], ref)
            else:
                code = ref
            try:
                tree = ast.parse(code)
            except SyntaxError:
                fail(f"{name}:syntax", r["id"])
                continue
            if scope.check(tree):
                fail(f"{name}:scope", r["id"])
            if args.no_exec:
                continue
            if tt == "predict_output":
                jobs.append({"program": code})
                meta.append((name, r, "predict", ref))
                continue
            calls = [[t["args"], t.get("kwargs", {})] for t in r["tests"]]
            jobs.append({"code": code, "entry": r["entry_point"], "calls": calls})
            meta.append((name, r, "reference", None))
            if tt == "debug_code":
                jobs.append({"code": r["buggy_code"], "entry": r["entry_point"], "calls": calls})
                meta.append((name, r, "buggy", None))
    if jobs:
        print(f"Running {len(jobs)} checks...")
        with Pool(hashseed=0, timeout=scope.catalog()["limits"]["timeout_seconds"]) as pool:
            results = list(pool.map(jobs))
        for (name, r, kind, ref), res in zip(meta, results):
            if kind == "predict":
                if not res["ok"] or res["stdout"].rstrip("\n") != ref:
                    fail(f"{name}:predict_mismatch", r["id"])
            elif kind == "reference":
                if killed(res, r["tests"]):
                    fail(f"{name}:reference_fails", r["id"])
            elif kind == "buggy":
                if not killed(res, r["tests"]):
                    fail(f"{name}:bug_not_detected", r["id"])

    if errors:
        print("FAILURES:")
        for k, n in sorted(errors.items()):
            print(f"  {k}: {n} (e.g. {examples[k]})")
        sys.exit(1)
    print("OK: all checks pass.")


if __name__ == "__main__":
    main()
