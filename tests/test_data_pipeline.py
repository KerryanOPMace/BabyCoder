"""Tests unitaires du pipeline de données (CPU, rapides)."""
import ast
import random

import pytest

from data import importers, mutate, scope, values
from data.executor import Pool, run_job
from data.validate import reinsert


# ---------------------------------------------------------------- values

@pytest.mark.parametrize("v", [1, 1.5, "a", None, True, [1, (2, 3)], {"a": {1, 2}}, {1: "x"}, (), set()])
def test_encode_roundtrip(v):
    assert values.decode(values.encode(v)) == v


def test_encode_rejects_nonfinite_and_objects():
    with pytest.raises(values.UnencodableValue):
        values.encode(float("inf"))
    with pytest.raises(values.UnencodableValue):
        values.encode(object())


def test_equal_is_type_strict_with_float_tolerance():
    assert values.equal(0.1 + 0.2, 0.3)
    assert not values.equal(True, 1)
    assert not values.equal([1, 2], (1, 2))
    assert values.equal({1, 2}, {2, 1})


# ---------------------------------------------------------------- scope

def check(code):
    return scope.check(ast.parse(code))


def test_scope_accepts_fundamentals():
    code = (
        "def count_words(text, sep=' '):\n"
        "    counts = {}\n"
        "    for w in text.lower().split(sep):\n"
        "        if w not in counts:\n"
        "            counts[w] = 0\n"
        "        counts[w] += 1\n"
        "    return sorted(counts.items(), reverse=True)\n"
    )
    assert check(code) == []


@pytest.mark.parametrize("code,expected", [
    ("import os", "node:Import"),
    ("class A:\n    pass", "node:ClassDef"),
    ("def f(x):\n    return map(str, x)", "call:map"),
    ("def f(x):\n    return x.__class__", "attr:__class__"),
    ("def f(x):\n    return sorted(x, key=lambda y: -y)", "node:Lambda"),
    ("def f(x):\n    return 2 ** x", "pow:unbounded"),
    ("def f(x):\n    return x is 3", "compare:is_not_none"),
    ("def f(x):\n    try:\n        return 1\n    except Exception:\n        return 0", "node:Try"),
    ("def f():\n    return float('inf')", "float:nonfinite"),
    ("def f(*a):\n    return a", "function:signature"),
])
def test_scope_rejects(code, expected):
    assert expected in check(code)


def test_canonicalize_strips_docstrings_annotations_and_top_level_code():
    code = 'from typing import List\n\ndef f(x: List[int]) -> int:\n    """Doc."""\n    return len(x)\n\nprint(f([1]))\n'
    assert scope.canonicalize(code) == "def f(x):\n    return len(x)"


def test_levels():
    def lvl(code):
        t = ast.parse(code)
        return scope.level(scope.concepts(t), scope.n_statements(t))
    assert lvl("def f(a, b):\n    return a + b") == 1
    assert lvl("def f(a):\n    if a > 0:\n        return 1\n    return 0") == 2
    assert lvl("def f(n):\n    t = 0\n    for i in range(n):\n        t += i\n    return t") == 3
    assert lvl("def f(s):\n    return s.upper()") == 6
    assert lvl("def f(x):\n    return [y for y in x]") == 8
    assert lvl("def f(n):\n    return 1 if n == 0 else n * f(n - 1)") == 8


def test_structure_hash_ignores_names():
    a = "def add(x, y):\n    return x + y"
    b = "def plus(a, b):\n    return a + b"
    assert scope.structure_hash(a) == scope.structure_hash(b)
    assert scope.structure_hash(a) != scope.structure_hash("def add(x, y):\n    return x - y")


# ---------------------------------------------------------------- importers

def test_extract_asserts_with_check_alias():
    src = "def check(candidate):\n    assert candidate(1, k=2) == 3\n    assert abs(candidate(0.5) - 1) < 1e-6\n"
    asserts, calls, alias = importers.extract_asserts(src, {"f"})
    assert alias == "candidate" and len(asserts) == 2
    assert calls == [[[1], {"k": 2}], [[0.5], {}]]


def test_split_markdown():
    blocks, prose = importers.split_markdown("Intro\n```python\ndef f():\n    pass\n```\nOutro")
    assert blocks == ["def f():\n    pass\n"] and "Intro" in prose and "Outro" in prose


# ---------------------------------------------------------------- mutate

def test_mutants_differ_and_parse():
    code = "def f(a, b):\n    if a < b:\n        return a + 1\n    return b"
    ms = mutate.mutants(code, random.Random(0), 3)
    assert len(ms) == 3
    for m in ms:
        assert m["code"] != code
        ast.parse(m["code"])


def test_mask_and_reinsert():
    code = "def f(a):\n    b = a * 2\n    return b"
    lines = mutate.maskable_lines(code)
    assert lines == [1, 2]
    masked, missing, passed = mutate.mask(code, 1, "# TODO: missing line")
    assert missing == "b = a * 2" and "    pass" in passed
    assert reinsert(masked, "# TODO: missing line", missing) == code


# ---------------------------------------------------------------- executor

def test_run_job_in_process():
    r = run_job({"code": "def f(x):\n    return x * 2", "entry": "f", "asserts": ["assert f(2) == 4"],
                 "calls": [[[{"$tuple": [1]}], {}]]})
    assert r["asserts"] == [True]
    assert r["results"][0]["value"] == {"$tuple": [1, 1]}
    assert run_job({"program": "print(1 + 1)"})["stdout"] == "2\n"


def test_pool_timeout_recovers():
    jobs = [{"code": "def f():\n    while True:\n        pass", "entry": "f", "calls": [[[], {}]]},
            {"program": "print('ok')"}]
    with Pool(2, timeout=0.5) as pool:
        res = list(pool.map(jobs))
    assert res[0]["error"] == "timeout"
    assert res[1]["stdout"] == "ok\n"

