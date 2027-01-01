"""Périmètre BabyPython V1 : canonicalisation, contrôle AST, concepts et niveau.

- canonicalize(code) : ne garde que les fonctions de premier niveau, retire
  docstrings et annotations de type, et réécrit le code avec ast.unparse
  (style uniforme, commentaires perdus).
- check(tree) : liste des violations du périmètre (vide = conforme).
- concepts(tree) / level(concepts) : concepts détectés et niveau 1–8.
- structure_hash(tree) : empreinte de l'AST avec identifiants renommés,
  pour la déduplication.

Le filtrage AST n'est pas une sandbox : il réduit ce que le code peut faire.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

CATALOG_PATH = Path(__file__).parent / "catalog" / "babypython_v1.yaml"


@lru_cache(maxsize=1)
def catalog() -> dict:
    return yaml.safe_load(CATALOG_PATH.read_text("utf-8"))


def _spec():
    c = catalog()
    methods = set().union(*map(set, c["methods"].values()))
    str_methods = set(c["methods"]["str"])
    dict_methods = set(c["methods"]["dict"]) - {"pop", "copy"}
    set_methods = set(c["methods"]["set"])
    list_methods = set(c["methods"]["list"])
    return c, set(c["builtins"]), methods, str_methods, dict_methods, set_methods, list_methods


ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.For, ast.While, ast.If, ast.Break, ast.Continue, ast.Pass, ast.Expr,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare, ast.Call, ast.keyword,
    ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Slice,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.comprehension,
    ast.JoinedStr, ast.FormattedValue,
    ast.Load, ast.Store,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)
PY_BUILTINS = set(dir(builtins))
NONFINITE = {"inf", "-inf", "+inf", "nan", "infinity", "-infinity"}


# ---------------------------------------------------------------- canonicalisation

class _StripAnnotations(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.returns = None
        node.type_params = []
        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            a.annotation = None
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:] or [ast.Pass()]
        node.body = body
        return node

    def visit_AnnAssign(self, node):
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def canonicalize(code: str) -> str | None:
    """Fonctions de premier niveau uniquement, sans docstrings ni annotations.
    Renvoie None si le code ne parse pas ou ne contient aucune fonction."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        return None
    tree = ast.Module(body=funcs, type_ignores=[])
    tree = ast.fix_missing_locations(_StripAnnotations().visit(tree))
    try:
        return ast.unparse(tree)
    except Exception:
        return None


def function_names(tree: ast.Module) -> list[str]:
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]


def signature(tree: ast.Module, name: str) -> str:
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return f"{name}({ast.unparse(fn.args)})"


# ---------------------------------------------------------------- contrôle

def check(tree: ast.AST, extra_names: frozenset = frozenset()) -> list[str]:
    """Violations du périmètre BabyPython V1. `extra_names` : noms appelables
    supplémentaires (p. ex. fonctions définies ailleurs dans l'exercice)."""
    c, allowed_builtins, methods, *_ = _spec()
    kw_ok = set(c["builtin_keywords"])
    pow_max = c["pow_max_exponent"]
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)} | set(extra_names)
    assigned = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    assigned |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments)
                 for a in n.posonlyargs + n.args + n.kwonlyargs}
    v: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            v.append(f"node:{type(node).__name__}")
            continue
        if isinstance(node, ast.FunctionDef):
            a = node.args
            if node.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
                v.append("function:signature")
            if any(isinstance(x, ast.FunctionDef) for b in node.body for x in ast.walk(b)):
                v.append("function:nested")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                v.append(f"name:{node.id}")
            elif node.id in PY_BUILTINS and node.id not in allowed_builtins \
                    and node.id not in defined and node.id not in assigned:
                v.append(f"builtin:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in methods:
                v.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id not in allowed_builtins and f.id not in defined:
                    v.append(f"call:{f.id}")
                user = f.id in defined
            elif isinstance(f, ast.Attribute):
                user = False
            else:
                v.append("call:indirect")
                continue
            if any(isinstance(a, ast.Starred) for a in node.args):
                v.append("call:starred")
            for k in node.keywords:
                if k.arg is None:
                    v.append("call:**kwargs")
                elif not user and k.arg not in kw_ok:
                    v.append(f"kwarg:{k.arg}")
                elif k.arg == "key" and not isinstance(k.value, ast.Name):
                    v.append("kwarg:key_expr")
            if isinstance(f, ast.Name) and f.id == "float" and node.args \
                    and isinstance(node.args[0], ast.Constant) \
                    and str(node.args[0].value).strip().lower() in NONFINITE:
                v.append("float:nonfinite")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            e = node.right
            if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
                e = e.operand
            if not (isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                    and not isinstance(e.value, bool) and abs(e.value) <= pow_max):
                v.append("pow:unbounded")
        elif isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Is, ast.IsNot)) and not (
                        isinstance(right, ast.Constant) and right.value is None):
                    v.append("compare:is_not_none")
        elif isinstance(node, ast.comprehension):
            if node.is_async or len(node.ifs) > 1:
                v.append("comprehension:complex")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (bytes, complex)) or node.value is Ellipsis:
                v.append(f"constant:{type(node.value).__name__}")
        elif isinstance(node, ast.FormattedValue):
            if node.conversion not in (-1,):
                v.append("fstring:conversion")
    for n in ast.walk(tree):
        if isinstance(n, ast.ListComp) and len(n.generators) > 1:
            v.append("comprehension:nested")
    return sorted(set(v))


# ---------------------------------------------------------------- concepts et niveau

def _is_recursive(tree: ast.Module) -> bool:
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn.name:
                return True
    return False


def concepts(tree: ast.Module) -> list[str]:
    _, _, _, str_m, dict_m, set_m, list_m = _spec()
    found: set[str] = set()
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) > 1:
        found.add("helper_function")
    if _is_recursive(tree):
        found.add("recursion")
    for node in ast.walk(tree):
        t = type(node)
        if t in (ast.Assign, ast.AugAssign):
            found.add("assign")
            if t is ast.Assign and any(isinstance(x, ast.Tuple) for x in node.targets):
                found.add("unpacking")
        elif t is ast.BinOp:
            found.add("arithmetic")
        elif t is ast.Compare:
            found.add("comparison")
        elif t is ast.Return:
            found.add("return")
        elif t is ast.If:
            found.add("if")
            if node.orelse:
                found.add("elif_else")
        elif t is ast.BoolOp or (t is ast.UnaryOp and isinstance(node.op, ast.Not)):
            found.add("boolean_ops")
        elif t is ast.IfExp:
            found.add("conditional_expr")
        elif t in (ast.For, ast.While):
            if t is ast.While:
                found.add("while")
            elif isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) \
                    and node.iter.func.id == "range":
                found.add("for_range")
            else:
                found.add("for_iter")
            if any(isinstance(x, (ast.For, ast.While)) for b in node.body for x in ast.walk(b)):
                found.add("nested_loops")
            if any(isinstance(x, ast.AugAssign) for b in node.body for x in ast.walk(b)):
                found.add("accumulator")
        elif t in (ast.Break, ast.Continue):
            found.add("break_continue")
        elif t is ast.List:
            found.add("list")
        elif t is ast.Tuple and isinstance(node.ctx, ast.Load):
            found.add("tuple")
        elif t is ast.Subscript:
            found.add("slicing" if isinstance(node.slice, ast.Slice) else "indexing")
        elif t is ast.Dict:
            found.add("dict")
        elif t is ast.Set:
            found.add("set")
        elif t is ast.ListComp:
            found.add("list_comprehension")
        elif t is ast.JoinedStr:
            found.add("fstring")
        elif t is ast.Constant and isinstance(node.value, str):
            found.add("string_literal")
        elif t is ast.arguments and node.defaults:
            found.add("default_param")
        elif t is ast.Call:
            f = node.func
            if node.keywords and isinstance(f, ast.Name) and f.id in {x.name for x in funcs}:
                found.add("keyword_call")
            if isinstance(f, ast.Name):
                name = f.id
                if name in ("int", "float", "str", "bool"):
                    found.add("conversion")
                elif name == "print":
                    found.add("print")
                elif name in ("min", "max", "sum"):
                    found.add("min_max_sum")
                elif name in ("enumerate", "zip"):
                    found.add("enumerate_zip")
                elif name in ("sorted", "reversed"):
                    found.add("sorting")
                elif name in ("list", "tuple"):
                    found.add(name)
                elif name == "dict":
                    found.add("dict")
                elif name == "set":
                    found.add("set")
                elif name in {x.name for x in funcs} and len(funcs) > 1:
                    found.add("helper_function")
            elif isinstance(f, ast.Attribute):
                m = f.attr
                if m in ("sort", "reverse"):
                    found.add("sorting")
                if m in str_m and m not in list_m:
                    found.add("str_methods")
                elif m in dict_m:
                    found.add("dict_methods")
                elif m in set_m:
                    found.add("set_methods")
                elif m in list_m:
                    found.add("list_methods")
    return sorted(found)


@lru_cache(maxsize=1)
def _concept_levels() -> dict[str, int]:
    return {cpt: int(lvl) for lvl, spec in catalog()["levels"].items() for cpt in spec["concepts"]}


def topic_of(level: int) -> str:
    return catalog()["levels"][level]["topic"]


def level(cpts: list[str], n_statements: int) -> int:
    """Niveau 1–7 du socle, ou 8 si un concept d'extension est présent."""
    lv = _concept_levels()
    if any(lv.get(c) == 8 for c in cpts):
        return 8
    base = max((lv.get(c, 1) for c in cpts), default=1)
    groups = {lv[c] for c in cpts if lv.get(c) in (2, 3, 5, 6)}
    comp = catalog()["composition"]
    markers = ("nested_loops" in cpts or "sorting" in cpts or "helper_function" in cpts
               or n_statements >= comp["min_statements"])
    if len(groups) >= comp["min_groups"] and markers:
        return 7
    return base


def n_statements(tree: ast.AST) -> int:
    return sum(isinstance(n, ast.stmt) and not isinstance(n, ast.FunctionDef) for n in ast.walk(tree))


# ---------------------------------------------------------------- empreinte structurelle

class _Rename(ast.NodeTransformer):
    def __init__(self):
        self.names: dict[str, str] = {}

    def _n(self, name: str) -> str:
        if name in PY_BUILTINS:
            return name
        return self.names.setdefault(name, f"v{len(self.names)}")

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        return node

    def visit_FunctionDef(self, node):
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node


def structure_hash(code: str) -> str:
    """Empreinte invariante au renommage des identifiants (constantes conservées)."""
    tree = _Rename().visit(ast.parse(code))
    return hashlib.sha1(ast.dump(tree, annotate_fields=False).encode()).hexdigest()[:16]
