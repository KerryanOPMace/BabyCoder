"""Mutants et masquage de lignes (BabyCoder.md §4.6).

- mutants(code, rng, k) : k variantes du code avec une seule modification
  (opérateur, comparaison, constante, `not`, and/or). Servent à mesurer la
  robustesse des tests (mutation score) et à créer les tâches de debugging.
- maskable_lines(code) : lignes simples candidates pour les tâches de complétion.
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
    """Liste (type, index du nœud dans ast.walk) des mutations possibles."""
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
    """Numéros de lignes (0-based) d'instructions simples sur une seule ligne
    situées dans le corps d'une fonction."""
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
    """(code avec la ligne remplacée par le placeholder, ligne retirée sans
    indentation, code avec la ligne remplacée par `pass`)."""
    rows = code.split("\n")
    target = rows[line]
    indent = target[: len(target) - len(target.lstrip())]
    masked = rows[:line] + [indent + placeholder] + rows[line + 1:]
    passed = rows[:line] + [indent + "pass"] + rows[line + 1:]
    return "\n".join(masked), target.strip(), "\n".join(passed)
