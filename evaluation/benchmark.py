"""Evaluate a model on the BabyCoder benchmark (README steps 2 and 7).

All settings live in evaluation/benchmark_params.py. Edit them there, then run:
    python evaluation/benchmark.py

Steps:
  1. Load the problems of the split (datasets/v1/benchmark/<split>.jsonl) and the model.
  2. Build one prompt per problem (completion prompt or chat prompt, see build_prompt).
  3. Generate all answers, greedy decoding, in batches on the GPU.
  4. Extract the answer from each raw output (the code, the missing line or the printed output).
  5. Grade: syntax check, BabyPython scope check, then execution against the hidden tests.
  6. Print a summary (pass@1 overall, per level, per task type) and save everything to
     evaluation/results/<model>/<split>-<date>/ (predictions.jsonl + summary.json).

Grading (README step 7):
  generate_function / debug_code : the function must pass all tests
  complete_code                  : the line, inserted into the context, must make all tests pass
  predict_output                 : the answer must equal the program's output exactly
An answer counts as passed only if it parses and stays within BabyPython V1. Code outside the scope
is never executed: the executor has no OS-level isolation and relies on the scope check.
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Make the project packages importable: `data` (project root) and `call` (src/).
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from transformers import StoppingCriteria, StoppingCriteriaList  # noqa: E402

import benchmark_params as P  # noqa: E402  (evaluation/benchmark_params.py)
from call import load, resolve_model  # noqa: E402  (same loading code as src/call.py)
from data import scope  # noqa: E402  (BabyPython scope check)
from data.executor import Pool  # noqa: E402  (runs code in subprocesses with a timeout)
from data.generate import killed  # noqa: E402  (True if a result fails at least one test)
from data.validate import reinsert  # noqa: E402  (puts a line back in place of the placeholder)
from results_table import update_csv  # noqa: E402  (evaluation/results_table.py: rebuilds results.csv)

TASK_TYPES = ["generate_function", "debug_code", "complete_code", "predict_output"]

# Version of the prompt + answer extraction + grading code, saved with every run so that scores
# produced by different versions are never compared by mistake. Increase it whenever that code changes.
#  1: first version (helper functions cut off, repeated definitions kept)
#  2: helper functions allowed, stop at a redefinition of the main function, single-line chat answers
#  3: completion mode, single-line answers: the complete_code prompt no longer ends with the indentation
#     (the model writes it) and generation stops at the first newline *after* some text
#     (before, a model starting with a newline got an empty answer)
GRADER_VERSION = 3


# --------------------------------------------------------------------------- 2. prompts

# Chat mode: one sentence appended to the instruction to say how to format the answer.
ANSWER_HINTS = {
    "generate_function": "Answer with the complete function in a ```python code block.",
    "debug_code": "Answer with the complete corrected function in a ```python code block.",
    "complete_code": "Answer with the missing line only, in a ```python code block.",
    "predict_output": "Answer with the exact printed output only, in a ``` code block.",
}

# Completion mode: strings at which generation stops, per task type. A Base model does not know
# when its answer is over, so we stop it when it starts something else.
#  - functions: a new top-level line (print, comment, test...) ends the answer. A new `def` does not:
#    some problems need a helper function, written after the main one;
#  - missing line / printed output: the answer is a single line (see FirstLineDone below).
STOP_STRINGS = {
    "generate_function": ["\nclass ", "\nif ", "\nprint", "\n#", "\n```", "\nassert", '\n"""'],
    "debug_code": ["\nclass ", "\nif ", "\nprint", "\n#", "\n```", "\nassert", '\n"""'],
}
SINGLE_LINE = ("complete_code", "predict_output")


class FirstLineDone(StoppingCriteria):
    """Stops each sequence at the first newline that follows some text. A plain "\\n" stop string
    would also stop a model that starts its answer with a newline, leaving an empty answer."""

    def __init__(self, tokenizer, prompt_length: int):
        self.tokenizer, self.prompt_length = tokenizer, prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_length:], skip_special_tokens=True)
        return torch.tensor([bool(re.search(r"\S[^\n]*\n", t)) for t in texts], device=input_ids.device)


def as_comment(text: str) -> str:
    """Turn a multi-line text into Python comment lines."""
    return "\n".join(("# " + line).rstrip() for line in text.split("\n")) + "\n"


def def_line(row: dict) -> str:
    """The `def name(args):` line of the expected function. It is not a hint: the instruction
    already states it (in the text, or in the buggy code to fix)."""
    return "def " + scope.signature(ast.parse(row["response"]), row["entry_point"]) + ":\n"


def split_context(row: dict) -> tuple[list[str], int, str]:
    """For complete_code: context lines, index of the placeholder line, and its indentation."""
    lines = row["context"].split("\n")
    i = next(k for k, line in enumerate(lines) if line.strip() == row["placeholder"])
    return lines, i, lines[i][: len(lines[i]) - len(lines[i].lstrip())]


def build_prompt(row: dict, tokenizer) -> str:
    tt = row["task_type"]
    if P.CHAT:
        # Instruct model: the instruction as a user message, formatted by the chat template.
        text = row["instruction"] + ("\n\n" + ANSWER_HINTS[tt] if P.ANSWER_HINT else "")
        return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
    # Base model: a code file that the model only has to continue.
    if tt == "predict_output":
        # The program, then "# Output:" -> the model writes the output on the next comment line.
        return row["program"].rstrip("\n") + "\n\n# Output:\n# "
    head = as_comment(row["instruction"]) + "\n"
    if tt == "complete_code":
        # The instruction, then the function up to the missing line -> the model writes that line,
        # indentation included (a prompt ending with spaces confuses tokenizers that merge them).
        lines, i, _ = split_context(row)
        return head + "\n".join(lines[:i]) + "\n"
    # generate_function / debug_code: the instruction, then the def line -> the model writes the body.
    return head + def_line(row)


# --------------------------------------------------------------------------- 3. generation

@torch.inference_mode()
def generate_batch(tokenizer, model, prompts: list[str], stop: list[str] | None,
                   single_line: bool = False) -> tuple[list[str], list[bool]]:
    """Greedy generation for a batch of prompts. Returns the texts and whether each one hit MAX_NEW_TOKENS."""
    # Chat templates already contain the special start tokens: do not add them a second time.
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=not P.CHAT).to(model.device)
    extra = {"stop_strings": stop, "tokenizer": tokenizer} if stop else {}
    if single_line:
        extra["stopping_criteria"] = StoppingCriteriaList([FirstLineDone(tokenizer, enc["input_ids"].shape[1])])
    # Short-context models (GPT-2: 1024 positions): prompt + answer must fit in the context window,
    # so long prompts get a smaller answer budget. No effect on models whose context is long enough.
    context = getattr(model.config, "max_position_embeddings", None) or 10**9
    budget = min(P.MAX_NEW_TOKENS, context - enc["input_ids"].shape[1])
    out = model.generate(**enc, max_new_tokens=budget, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id, **extra)
    new = out[:, enc["input_ids"].shape[1]:]  # drop the prompt part
    texts = [tokenizer.decode(g, skip_special_tokens=True) for g in new]
    # Sequences that finished early are filled with padding; a sequence with no padding used all its tokens.
    truncated = [int((g != tokenizer.pad_token_id).sum()) >= budget for g in new]
    return texts, truncated


def generate_all(tokenizer, model, rows: list[dict]) -> tuple[list[str], list[bool], float]:
    """Generate an answer for every row, batching problems of the same task type and similar length."""
    prompts = [build_prompt(r, tokenizer) for r in rows]
    outputs, truncated = [""] * len(rows), [False] * len(rows)
    # Same task type in a batch -> same stop strings. Sorted by length -> little padding.
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["task_type"], len(prompts[i])))
    batches, current = [], []
    for i in order:
        if current and (len(current) == P.BATCH_SIZE or rows[current[0]]["task_type"] != rows[i]["task_type"]):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)

    t0 = time.perf_counter()
    done = 0
    for batch in batches:
        tt = rows[batch[0]]["task_type"]
        stop = None if P.CHAT or tt in SINGLE_LINE else list(STOP_STRINGS[tt])
        if stop:
            # Also stop when the model starts redefining the main function (see cut_function).
            # These strings are specific enough not to stop the other problems of the batch.
            stop += sorted({"\ndef " + rows[i]["entry_point"] + "(" for i in batch})
        texts, trunc = generate_batch(tokenizer, model, [prompts[i] for i in batch], stop,
                                      single_line=not P.CHAT and tt in SINGLE_LINE)
        for i, text, t in zip(batch, texts, trunc):
            outputs[i], truncated[i] = text, t
        done += len(batch)
        print(f"\r  generated {done}/{len(rows)} ({time.perf_counter() - t0:.0f}s)", end="", file=sys.stderr)
    print(file=sys.stderr)
    return outputs, truncated, time.perf_counter() - t0


# --------------------------------------------------------------------------- 4. answer extraction

FENCE = re.compile(r"```[^\n]*\n(.*?)(?:```|\Z)", re.S)  # ```lang ... ``` (also an unclosed block)
INLINE = re.compile(r"`([^`\n]+)`")                        # `inline code`


def keep_definitions(code: str, entry: str) -> str:
    """Keep only what the expected function needs: itself, the functions it calls (directly or
    through other helpers) and top-level constants (e.g. VOWELS = "aeiou").
    Drops example usage, prints, asserts and unrelated functions that models like to add."""
    tree = ast.parse(code)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    # Walk the call graph from the entry point to find the functions actually used.
    needed, todo = set(), [entry]
    while todo:
        name = todo.pop()
        if name in needed or name not in functions:
            continue
        needed.add(name)
        todo += [c.func.id for c in ast.walk(functions[name])
                 if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]

    def is_constant(node):
        try:
            ast.literal_eval(node.value)
            return True
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return False

    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in needed)
            or (isinstance(n, ast.Assign) and is_constant(n))]
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def cut_function(code: str, entry: str) -> str:
    """Completion mode: the answer is the function plus any following `def` blocks (helpers).
    It ends at the first non-empty line at column 0 that does not start a new helper function.
    Base models often redefine the same function again and again; since Python keeps the last
    definition, a new `def <entry>(` also ends the answer."""
    lines = code.split("\n")
    kept = [lines[0]]
    for line in lines[1:]:
        if line.strip() and not line[0].isspace():
            if not line.startswith("def ") or line.startswith(f"def {entry}("):
                break
        kept.append(line)
    text = "\n".join(kept)
    # An output cut at MAX_NEW_TOKENS can end in the middle of a helper: drop the trailing
    # function blocks until the code parses (the main function itself is never dropped).
    while True:
        try:
            ast.parse(text)
            return text
        except SyntaxError:
            i = text.rfind("\ndef ")
            if i <= 0:
                return text
            text = text[:i]


def extract_function(row: dict, output: str) -> str:
    if not P.CHAT:
        return cut_function(def_line(row) + output, row["entry_point"])
    # Chat: take the first code block that parses and defines the expected function.
    candidates = [b for b in FENCE.findall(output)] or [output]
    for c in candidates:
        try:
            tree = ast.parse(c)
        except SyntaxError:
            continue
        if row["entry_point"] in scope.function_names(tree):
            return c
    return candidates[0]


def extract_line(row: dict, output: str) -> str:
    if not P.CHAT:
        return next((line.strip() for line in output.split("\n") if line.strip()), "")
    # Chat: the answer is in the first code block (or inline `code`, or the whole text).
    blocks = FENCE.findall(output) or INLINE.findall(output) or [output]
    lines = [line.strip() for line in blocks[0].split("\n") if line.strip()]
    if len(lines) <= 1:
        return lines[0] if lines else ""
    # Several lines: models often repeat the whole function with the line filled in.
    # Take the first line that is not already in the context.
    known = {line.strip() for line in row["context"].split("\n")}
    return next((s for s in lines if s not in known and not s.startswith("#")), "")


def extract_output(output: str) -> str:
    if not P.CHAT:
        return next((line.rstrip() for line in output.split("\n") if line.strip()), "")
    blocks = FENCE.findall(output)
    if blocks:
        return blocks[0].strip("\n")
    inline = INLINE.findall(output)
    return inline[0] if len(inline) == 1 else output.strip()


# --------------------------------------------------------------------------- 5. grading

def grade(rows: list[dict], outputs: list[str]) -> list[dict]:
    """Return one record per problem: extracted answer, syntax/scope flags, pass or fail and why."""
    records, jobs, job_rows = [], [], []
    for row, output in zip(rows, outputs):
        tt = row["task_type"]
        rec = {"answer": None, "syntax_ok": None, "scope_ok": None, "passed": False, "error": None}
        records.append(rec)

        if tt == "predict_output":
            # Nothing to execute: compare the answer with the program's real output.
            rec["answer"] = extract_output(output)
            rec["passed"] = rec["answer"].strip() == row["response"].strip()
            rec["error"] = None if rec["passed"] else "wrong output"
            continue

        # Build the code to run: the function, or the context with the missing line put back.
        if tt == "complete_code":
            rec["answer"] = extract_line(row, output)
            code = reinsert(row["context"], row["placeholder"], rec["answer"])
        else:
            rec["answer"] = extract_function(row, output)
            code = rec["answer"]

        # Syntax: the code must parse.
        try:
            tree = ast.parse(code)
            if tt != "complete_code":
                code = keep_definitions(code, row["entry_point"])
                tree = ast.parse(code)
            rec["syntax_ok"] = True
        except (SyntaxError, ValueError, RecursionError):
            rec["syntax_ok"], rec["error"] = False, "syntax error"
            continue

        # Scope: only BabyPython V1 (no imports, no file or system access...). Out of scope -> not run.
        violations = scope.check(tree)
        rec["scope_ok"] = not violations
        if violations:
            rec["error"] = "out of scope: " + ", ".join(violations[:5])
            continue

        # Execution: call the function on every test input (done below, all jobs in parallel).
        calls = [[t["args"], t.get("kwargs", {})] for t in row["tests"]]
        jobs.append({"code": code, "entry": row["entry_point"], "calls": calls})
        job_rows.append((rec, row))

    timeout = scope.catalog()["limits"]["timeout_seconds"]
    with Pool(hashseed=0, timeout=timeout) as pool:
        for (rec, row), res in zip(job_rows, pool.map(jobs)):
            rec["passed"] = not killed(res, row["tests"])
            if not rec["passed"]:
                rec["error"] = res.get("error") if not res["ok"] else next(
                    (r.get("error", "wrong result") for t, r in zip(row["tests"], res["results"])
                     if not r["ok"] or "error" in r), "wrong result")
    return records


# --------------------------------------------------------------------------- 6. report

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a success rate k/n (Wilson score interval)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)  # clamp rounding noise (e.g. -0.0 when k = 0)


def rate(recs: list[dict]) -> dict:
    k, n = sum(r["passed"] for r in recs), len(recs)
    lo, hi = wilson(k, n)
    return {"n": n, "passed": k, "pass@1": k / n if n else 0.0, "ci95": [lo, hi]}


def summarize(records: list[dict]) -> dict:
    code = [r for r in records if r["task_type"] != "predict_output"]  # answers that are code
    groups = {"level": defaultdict(list), "task_type": defaultdict(list)}
    for r in records:
        groups["level"][r["level"]].append(r)
        groups["task_type"][r["task_type"]].append(r)
    return {
        "overall": rate(records),
        "syntax_ok": sum(bool(r["syntax_ok"]) for r in code) / max(1, len(code)),
        "scope_ok": sum(bool(r["scope_ok"]) for r in code) / max(1, len(code)),
        "truncated": sum(r["truncated"] for r in records),
        "by_level": {lvl: rate(rs) for lvl, rs in sorted(groups["level"].items())},
        "by_task_type": {tt: rate(groups["task_type"][tt]) for tt in TASK_TYPES if tt in groups["task_type"]},
    }


def print_summary(s: dict, model_name: str) -> None:
    def line(name, r):
        lo, hi = r["ci95"]
        return f"  {name:<18} {r['passed']:>4}/{r['n']:<4} {100 * r['pass@1']:5.1f}%   [{100 * lo:4.1f} - {100 * hi:4.1f}]"

    o = s["overall"]
    print(f"\n{model_name} on {P.SPLIT} ({'chat' if P.CHAT else 'completion'} prompts)")
    print(f"  {'':<18} {'passed':>9}   pass@1   95% CI")
    print(line("overall", o))
    print(f"  code answers: {100 * s['syntax_ok']:.1f}% valid syntax, {100 * s['scope_ok']:.1f}% within BabyPython; "
          f"{s['truncated']} outputs cut at MAX_NEW_TOKENS")
    print("by level")
    for lvl, r in s["by_level"].items():
        print(line(f"level {lvl}", r))
    print("by task type")
    for tt, r in s["by_task_type"].items():
        print(line(tt, r))


# --------------------------------------------------------------------------- main

def main() -> None:
    if P.SPLIT == "test" and not P.FINAL_TEST:
        raise SystemExit("SPLIT = 'test' is the final, single-use benchmark: set FINAL_TEST = True to confirm.")
    if P.GPU and not torch.cuda.is_available():
        raise SystemExit("GPU = True but PyTorch sees no GPU. Set GPU = False.")
    device = "cuda" if P.GPU else "cpu"
    load_dotenv(ROOT / ".env")

    # 1. Problems and model.
    rows = [json.loads(line) for line in (ROOT / f"datasets/v1/benchmark/{P.SPLIT}.jsonl").open(encoding="utf-8")]
    if P.LIMIT:
        rows = random.Random(0).sample(rows, min(P.LIMIT, len(rows)))
    path = resolve_model(P.MODEL)
    tokenizer, model = load(path, device)
    if P.CHAT and not tokenizer.chat_template:
        raise SystemExit("CHAT = True but this tokenizer has no chat template (Base model?). Set CHAT = False.")
    tokenizer.padding_side = "left"  # batched generation: prompts aligned on the right, next to the answer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"{path.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params, {model.dtype}, "
          f"{device} | {len(rows)} problems from {P.SPLIT}", file=sys.stderr)

    # 2-3. Prompts and generation.
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outputs, truncated, gen_seconds = generate_all(tokenizer, model, rows)

    # 4-5. Extraction and grading.
    print("  grading...", file=sys.stderr)
    graded = grade(rows, outputs)
    records = [{"id": r["id"], "level": r["difficulty"], "task_type": r["task_type"],
                "output": out, "truncated": t, **g}
               for r, out, t, g in zip(rows, outputs, truncated, graded)]

    # 6. Report.
    summary = summarize(records)
    summary["run"] = {
        "model": P.MODEL, "model_path": str(path), "split": P.SPLIT, "chat": P.CHAT,
        "grader_version": GRADER_VERSION,
        "answer_hint": P.ANSWER_HINT if P.CHAT else None, "max_new_tokens": P.MAX_NEW_TOKENS,
        "decoding": "greedy", "limit": P.LIMIT, "device": device, "dtype": str(model.dtype),
        "batch_size": P.BATCH_SIZE, "generation_seconds": round(gen_seconds, 1),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    out_dir = ROOT / "evaluation/results" / path.name / f"{P.SPLIT}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_summary(summary, path.name)
    print(f"generation: {gen_seconds:.0f}s | details: {out_dir.relative_to(ROOT)}")

    # Add this run to the table of all runs (evaluation/results.csv).
    print(f"all runs: {update_csv().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
