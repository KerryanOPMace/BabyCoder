"""Conversion des datasets externes bruts (datasets/external) en « problèmes » homogènes.

Un problème brut (dict) :
  source, source_id     provenance
  instruction           énoncé en anglais (None si la source n'en a pas)
  code                  solution de référence (code d'origine, non filtré)
  entry_point           fonction testée (None : déduite des asserts)
  alias                 autre nom de la fonction dans les tests (p. ex. `candidate`)
  asserts               asserts d'origine (vérifient la référence)
  calls                 appels extraits des asserts : [[args, kwargs], ...] encodés
  explanation           texte explicatif (leçons CPT), sinon None
  buggy_code            version buggée d'origine (debugging), sinon None
  contamination         élevée | moyenne (risque que les modèles de base l'aient vu)
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from data import values

FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def _parquet_rows(path: Path, columns=None):
    yield from pq.read_table(path, columns=columns).to_pylist()


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def split_markdown(text: str) -> tuple[list[str], str]:
    """Blocs de code Python et texte hors code d'une réponse markdown."""
    blocks = FENCE.findall(text or "")
    prose = FENCE.sub("", text or "").strip()
    return blocks, prose


# ---------------------------------------------------------------- asserts

def _literal(node):
    return values.encode(ast.literal_eval(node))


def extract_asserts(test_src: str, names: set[str]) -> tuple[list[str], list, str | None]:
    """Asserts de premier niveau (module ou corps de `def check(x)`).
    Renvoie (sources des asserts, appels [[args, kwargs]], alias éventuel)."""
    try:
        tree = ast.parse(test_src)
    except (SyntaxError, ValueError, RecursionError):
        return [], [], None
    alias = None
    stmts = list(tree.body)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "check" and n.args.args:
            alias = n.args.args[0].arg
            stmts += n.body
    names = set(names) | ({alias} if alias else set())
    srcs, calls = [], []
    for s in stmts:
        if not isinstance(s, ast.Assert):
            continue
        srcs.append(ast.unparse(s))
        found = [c for c in ast.walk(s.test) if isinstance(c, ast.Call)
                 and isinstance(c.func, ast.Name) and c.func.id in names]
        if len(found) != 1:
            continue
        c = found[0]
        try:
            args = [_literal(a) for a in c.args]
            kwargs = {k.arg: _literal(k.value) for k in c.keywords if k.arg}
            if len(kwargs) != len(c.keywords):
                continue
        except (ValueError, TypeError, SyntaxError, values.UnencodableValue, MemoryError, RecursionError):
            continue
        calls.append([args, kwargs])
    return srcs, calls, alias


def called_function(asserts: list[str]) -> str | None:
    """Nom de la fonction la plus appelée dans les asserts."""
    counts: dict[str, int] = {}
    for a in asserts:
        try:
            t = ast.parse(a)
        except SyntaxError:
            continue
        for c in ast.walk(t):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) \
                    and c.func.id not in ("abs", "len", "set", "sorted", "list", "round", "isinstance", "all", "any", "tuple", "str"):
                counts[c.func.id] = counts.get(c.func.id, 0) + 1
    return max(counts, key=counts.get) if counts else None


def _problem(**kw) -> dict:
    base = dict(instruction=None, code=None, entry_point=None, alias=None, asserts=[], calls=[],
                explanation=None, buggy_code=None, contamination="moyenne")
    base.update(kw)
    return base


def _with_tests(p: dict, test_src: str) -> dict:
    entry = p["entry_point"] or called_function([test_src])
    srcs, calls, alias = extract_asserts(test_src, {entry} if entry else set())
    p.update(entry_point=entry or called_function(srcs), asserts=srcs, calls=calls, alias=alias)
    return p


# ---------------------------------------------------------------- sources

def opc_educational(root: Path):
    src = "OpenCoder-LLM/opc-sft-stage2"
    path = root / "OpenCoder-LLM__opc-sft-stage2/educational_instruct/train-00000-of-00001.parquet"
    for i, r in enumerate(_parquet_rows(path, ["seq_id", "instruction", "code", "entry_point", "testcase"])):
        p = _problem(source=src, source_id=f"educational_instruct/{r['seq_id'] or i}",
                     instruction=r["instruction"], code=r["code"], entry_point=r["entry_point"])
        yield _with_tests(p, "\n".join(r["testcase"] or []))


def open_code_instruct(root: Path):
    src = "nvidia/OpenCodeInstruct"
    for path in sorted((root / "nvidia__OpenCodeInstruct/data").glob("*.parquet")):
        for r in _parquet_rows(path, ["id", "input", "output", "unit_tests", "average_test_score"]):
            if (r["average_test_score"] or 0) < 1.0:
                continue
            blocks, prose = split_markdown(r["output"])
            code = next((b for b in blocks if "def " in b), None)
            if code is None:
                continue
            try:
                tests = json.loads(r["unit_tests"]) if isinstance(r["unit_tests"], str) else (r["unit_tests"] or [])
            except json.JSONDecodeError:
                continue
            p = _problem(source=src, source_id=r["id"], instruction=r["input"], code=code,
                         explanation=prose or None)
            yield _with_tests(p, "\n".join(tests))


def mbpp(root: Path):
    src = "google-research-datasets/mbpp"
    for split in ("train", "validation", "test", "prompt"):
        for r in _parquet_rows(root / f"google-research-datasets__mbpp/full/{split}-00000-of-00001.parquet"):
            if (r["test_setup_code"] or "").strip():
                continue
            p = _problem(source=src, source_id=f"full/{r['task_id']}", instruction=r["text"],
                         code=r["code"], contamination="élevée")
            yield _with_tests(p, "\n".join(r["test_list"]))


def _docstring_of(prompt: str, entry: str) -> str | None:
    try:
        tree = ast.parse(prompt + "\n    pass")
    except SyntaxError:
        return None
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == entry:
            d = ast.get_docstring(n)
            return " ".join(d.split()) if d else None
    return None


def humaneval(root: Path):
    src = "openai/openai_humaneval"
    for r in _parquet_rows(root / "openai__openai_humaneval/openai_humaneval/test-00000-of-00001.parquet"):
        p = _problem(source=src, source_id=r["task_id"], instruction=_docstring_of(r["prompt"], r["entry_point"]),
                     code=r["prompt"] + r["canonical_solution"], entry_point=r["entry_point"],
                     contamination="élevée")
        yield _with_tests(p, r["test"])


def humanevalpack(root: Path):
    src = "bigcode/humanevalpack"
    for r in _parquet_rows(root / "bigcode__humanevalpack/python/test-00000-of-00001.parquet"):
        p = _problem(source=src, source_id=r["task_id"], instruction=" ".join((r["docstring"] or "").split()) or None,
                     code=r["declaration"] + r["canonical_solution"], entry_point=r["entry_point"],
                     buggy_code=r["declaration"] + r["buggy_solution"], contamination="élevée")
        yield _with_tests(p, r["test"])


def cruxeval(root: Path):
    src = "cruxeval-org/cruxeval"
    for r in _jsonl(root / "cruxeval-org__cruxeval/test.jsonl"):
        p = _problem(source=src, source_id=r["id"], code=r["code"], entry_point="f")
        yield _with_tests(p, f"assert f({r['input']}) == {r['output']}")


def _markdown_problem(src, sid, instruction, text):
    blocks, prose = split_markdown(text)
    defs = [b for b in blocks if "def " in b and "assert" not in b]
    if not defs:
        return None
    p = _problem(source=src, source_id=sid, instruction=instruction, code=defs[0], explanation=prose or None)
    tests = "\n".join(b for b in blocks if "assert" in b)
    return _with_tests(p, tests) if tests else p


def self_oss(root: Path):
    src = "bigcode/self-oss-instruct-sc2-exec-filter-50k"
    path = root / "bigcode__self-oss-instruct-sc2-exec-filter-50k/data/train-00000-of-00001.parquet"
    for r in _parquet_rows(path, ["id", "instruction", "response"]):
        p = _markdown_problem(src, str(r["id"]), r["instruction"], r["response"])
        if p:
            yield p


def magicoder(root: Path):
    src = "ise-uiuc/Magicoder-OSS-Instruct-75K"
    for r in _jsonl(root / "ise-uiuc__Magicoder-OSS-Instruct-75K/data-oss_instruct-decontaminated.jsonl"):
        if r["lang"] != "python":
            continue
        p = _markdown_problem(src, str(r["index"]), r["problem"], r["solution"])
        if p:
            yield p


def code_alpaca(root: Path):
    src = "sahil2801/CodeAlpaca-20k"
    rows = json.loads((root / "sahil2801__CodeAlpaca-20k/code_alpaca_20k.json").read_text("utf-8"))
    for i, r in enumerate(rows):
        if "def " not in r["output"]:
            continue
        instr = r["instruction"] + (f"\n\nInput: {r['input']}" if r["input"].strip() else "")
        yield _problem(source=src, source_id=str(i), instruction=instr, code=r["output"])


IMPORTERS = {
    "OpenCoder-LLM/opc-sft-stage2": opc_educational,
    "nvidia/OpenCodeInstruct": open_code_instruct,
    "google-research-datasets/mbpp": mbpp,
    "openai/openai_humaneval": humaneval,
    "bigcode/humanevalpack": humanevalpack,
    "cruxeval-org/cruxeval": cruxeval,
    "bigcode/self-oss-instruct-sc2-exec-filter-50k": self_oss,
    "ise-uiuc/Magicoder-OSS-Instruct-75K": magicoder,
    "sahil2801/CodeAlpaca-20k": code_alpaca,
}


def tinystories(root: Path, limit: int | None = None):
    """Histoires TinyStories (validation), séparées par <|endoftext|>."""
    text = (root / "roneneldan__TinyStories/TinyStories-valid.txt").read_text("utf-8")
    n = 0
    for i, story in enumerate(text.split("<|endoftext|>")):
        story = story.strip()
        if len(story) < 100:
            continue
        yield {"source": "roneneldan/TinyStories", "source_id": f"valid/{i}", "text": story}
        n += 1
        if limit and n >= limit:
            return
