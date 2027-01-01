"""Mutants and line masking (BabyCoder.md §4.6).

- mutants(code, rng, k): k variants of the code with a single change
  (operator, comparison, constant, `not`, and/or). Used to measure test
  robustness (mutation score) and to build debugging tasks.
- maskable_lines(code): simple lines that are candidates for completion tasks.
"""
from __future__ import annotations

import ast
import copy
import random

BINOP_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mult,
              ast.Mod: ast.FloorDiv, ast.Div: ast.Mult}
CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
            ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In}


def _sites(tree: ast.AST) -> list[tuple[str, int]]:
    """List of possible mutations as (kind, node index in ast.walk)."""
    sites = []
    for i, n in enumerate(ast.walk(tree)):
        if isinstance(n, ast.BinOp) and type(n.op) in BINOP_SWAP:
            sites.append(("binop", i))
        elif isinstance(n, ast.AugAssign) and type(n.op) in BINOP_SWAP:
            sites.append(("augassign", i))
        elif isinstance(n, ast.Compare) and type(n.ops[0]) in CMP_SWAP:
            sites.append(("compare", i))
        elif isinstance(n, ast.BoolOp):
            sites.append(("boolop", i))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            sites.append(("not", i))
        elif isinstance(n, ast.Constant) and type(n.value) is int and -100 <= n.value <= 100:
            sites.append(("const", i))
    return sites


class _Apply(ast.NodeTransformer):
    def __init__(self, kind: str, index: int):
        self.kind, self.index, self.i = kind, index, -1
        self.order = None

    def mutate(self, tree):
        nodes = list(ast.walk(tree))
        target = nodes[self.index]
        k = self.kind
        if k in ("binop", "augassign"):
            target.op = BINOP_SWAP[type(target.op)]()
        elif k == "compare":
            target.ops[0] = CMP_SWAP[type(target.ops[0])]()
        elif k == "boolop":
            target.op = ast.Or() if isinstance(target.op, ast.And) else ast.And()
        elif k == "const":
            target.value = target.value + 1
        elif k == "not":
            for parent in nodes:
                for field, value in ast.iter_fields(parent):
                    if value is target:
                        setattr(parent, field, target.operand)
                        return tree
                    if isinstance(value, list) and target in value:
                        value[value.index(target)] = target.operand
                        return tree
        return tree


def mutants(code: str, rng: random.Random, k: int = 3) -> list[dict]:
    tree = ast.parse(code)
    sites = _sites(tree)
    rng.shuffle(sites)
    out, seen = [], {code}
    for kind, idx in sites:
        t = copy.deepcopy(tree)
        t = _Apply(kind, idx).mutate(t)
        try:
            src = ast.unparse(ast.fix_missing_locations(t))
            ast.parse(src)
        except Exception:
            continue
        if src in seen:
            continue
        seen.add(src)
        out.append({"kind": kind, "code": src})
        if len(out) >= k:
            break
    return out


SIMPLE = (ast.Assign, ast.AugAssign, ast.Return, ast.Expr)


def maskable_lines(code: str) -> list[int]:
    """Line numbers (0-based) of simple single-line statements
    inside a function body."""
    tree = ast.parse(code)
    lines = []
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        for n in ast.walk(fn):
            if isinstance(n, SIMPLE) and n is not fn and n.lineno == n.end_lineno:
                if isinstance(n, ast.Return) and n.value is None:
                    continue
                lines.append(n.lineno - 1)
    return sorted(set(lines))


def mask(code: str, line: int, placeholder: str) -> tuple[str, str, str]:
    """(code with the line replaced by the placeholder, removed line without
    indentation, code with the line replaced by `pass`)."""
    rows = code.split("\n")
    target = rows[line]
    indent = target[: len(target) - len(target.lstrip())]
    masked = rows[:line] + [indent + placeholder] + rows[line + 1:]
    passed = rows[:line] + [indent + "pass"] + rows[line + 1:]
    return "\n".join(masked), target.strip(), "\n".join(passed)
