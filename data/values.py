"""Typed JSON encoding of Python values and structured comparison (BabyCoder.md §4.4).

JSON does not distinguish list/tuple/set, nor non-string keys. Encoding:
  int, finite float, str, bool, None, list -> native JSON
  dict with str keys                       -> JSON object
  tuple                                    -> {"$tuple": [...]}
  set                                      -> {"$set": [...]}   (sorted by repr, order not significant)
  dict with non-str keys                   -> {"$dict": [[k, v], ...]}
Any other value (non-finite float, object, generator...) is rejected.
"""
from __future__ import annotations

import math

TAGS = ("$tuple", "$set", "$dict")
REL_TOL = 1e-6
ABS_TOL = 1e-9


class UnencodableValue(ValueError):
    pass


def encode(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if not math.isfinite(v):
            raise UnencodableValue("non-finite float")
        return v
    if isinstance(v, list):
        return [encode(x) for x in v]
    if isinstance(v, tuple):
        return {"$tuple": [encode(x) for x in v]}
    if isinstance(v, set):
        return {"$set": sorted((encode(x) for x in v), key=repr)}
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v) and not any(k in TAGS for k in v):
            return {k: encode(x) for k, x in v.items()}
        return {"$dict": [[encode(k), encode(x)] for k, x in v.items()]}
    raise UnencodableValue(type(v).__name__)


def decode(v):
    if isinstance(v, list):
        return [decode(x) for x in v]
    if isinstance(v, dict):
        if len(v) == 1:
            (tag, inner), = v.items()
            if tag == "$tuple":
                return tuple(decode(x) for x in inner)
            if tag == "$set":
                return {decode(x) for x in inner}
            if tag == "$dict":
                return {decode(k): decode(x) for k, x in inner}
        return {k: decode(x) for k, x in v.items()}
    return v


def equal(a, b) -> bool:
    """Type-strict equality (bool != int), tolerance for floats,
    order ignored for sets."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return False
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    return a == b
