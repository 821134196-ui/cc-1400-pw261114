"""Null-aware (SQL three-valued logic) predicates over column batches.

Each predicate evaluates to a code per row:

* ``TRUE = 1``  -> row passes (selected by the operator)
* ``FALSE = 0`` -> row fails
* ``UNKNOWN = 2`` -> the predicate is null (e.g. ``NULL > 5``); WHERE-style
  filtering keeps only ``TRUE`` rows, so nulls are never silently kept.

``IS NULL`` / ``IS NOT NULL`` are two-valued null tests and therefore return
TRUE/FALSE even for null rows.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from .positions import Selection
from .types import Column

FALSE = 0
TRUE = 1
UNKNOWN = 2

_COMPARATORS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


class Predicate:
    """Base predicate.  Subclasses implement :meth:`tristate`."""

    def tristate(self, columns: Mapping[str, Column], n: int) -> bytearray:
        raise NotImplementedError

    def select(self, columns: Mapping[str, Column], n: int) -> Selection:
        codes = self.tristate(columns, n)
        return Selection(tuple(i for i, code in enumerate(codes) if code == TRUE))

    def refs(self) -> frozenset[str]:
        """Column names this predicate reads."""
        return frozenset()

    def __and__(self, other: "Predicate") -> "All":
        return All([self, other])

    def __or__(self, other: "Predicate") -> "Any":
        return Any([self, other])


class ColCmp(Predicate):
    """``column OP literal`` with null propagation."""

    def __init__(self, column: str, op: str, value: object) -> None:
        if op not in _COMPARATORS:
            raise ValueError(f"unsupported operator {op!r}; supported: {sorted(_COMPARATORS)}")
        self.column = column
        self.op = op
        self.value = value

    def refs(self) -> frozenset[str]:
        return frozenset({self.column})

    def tristate(self, columns: Mapping[str, Column], n: int) -> bytearray:
        if self.column not in columns:
            raise KeyError(f"predicate references unknown column {self.column!r}")
        col = columns[self.column]
        if col.nrows != n:
            raise ValueError(
                f"column {self.column!r} has {col.nrows} rows but batch has {n}"
            )
        compare = _COMPARATORS[self.op]
        out = bytearray(n)
        for i in range(n):
            if not col.valid.is_valid(i):
                out[i] = UNKNOWN
                continue
            try:
                ok = compare(col.values[i], self.value)
            except (TypeError, ValueError):
                # Type-mismatched comparison (e.g. str vs int) is not true.
                ok = False
            out[i] = TRUE if ok else FALSE
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return f"ColCmp({self.column!r} {self.op} {self.value!r})"


class IsNull(Predicate):
    def __init__(self, column: str, negate: bool = False) -> None:
        self.column = column
        self.negate = negate  # True => IS NOT NULL

    def refs(self) -> frozenset[str]:
        return frozenset({self.column})

    def tristate(self, columns: Mapping[str, Column], n: int) -> bytearray:
        col = columns[self.column]
        out = bytearray(n)
        for i in range(n):
            is_null = col.valid.is_null(i)
            wanted = (not is_null) if self.negate else is_null
            out[i] = TRUE if wanted else FALSE
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return f"{'IsNotNull' if self.negate else 'IsNull'}({self.column!r})"


def _combine_and(codes_list: Sequence[bytearray], n: int) -> bytearray:
    out = bytearray(n)
    for i in range(n):
        result = TRUE
        for codes in codes_list:
            c = codes[i]
            if c == FALSE:
                result = FALSE
                break
            if c == UNKNOWN:
                result = UNKNOWN
        out[i] = result
    return out


def _combine_or(codes_list: Sequence[bytearray], n: int) -> bytearray:
    out = bytearray(n)
    for i in range(n):
        result = FALSE
        for codes in codes_list:
            c = codes[i]
            if c == TRUE:
                result = TRUE
                break
            if c == UNKNOWN:
                result = UNKNOWN
        out[i] = result
    return out


class All(Predicate):
    """Conjunction (AND) with correct three-valued truth table."""

    def __init__(self, children: Sequence[Predicate]) -> None:
        self.children = list(children)
        if not self.children:
            raise ValueError("All requires at least one predicate")

    def refs(self) -> frozenset[str]:
        refs: set[str] = set()
        for c in self.children:
            refs |= c.refs()
        return frozenset(refs)

    def tristate(self, columns: Mapping[str, Column], n: int) -> bytearray:
        return _combine_and([c.tristate(columns, n) for c in self.children], n)

    def __repr__(self) -> str:  # pragma: no cover
        return "All(" + ", ".join(repr(c) for c in self.children) + ")"


class Any(Predicate):
    """Disjunction (OR) with correct three-valued truth table."""

    def __init__(self, children: Sequence[Predicate]) -> None:
        self.children = list(children)
        if not self.children:
            raise ValueError("Any requires at least one predicate")

    def refs(self) -> frozenset[str]:
        refs: set[str] = set()
        for c in self.children:
            refs |= c.refs()
        return frozenset(refs)

    def tristate(self, columns: Mapping[str, Column], n: int) -> bytearray:
        return _combine_or([c.tristate(columns, n) for c in self.children], n)

    def __repr__(self) -> str:  # pragma: no cover
        return "Any(" + ", ".join(repr(c) for c in self.children) + ")"


class Not(Predicate):
    """Logical NOT over tri-state results: TRUE<->FALSE, UNKNOWN stays."""

    def __init__(self, child: Predicate) -> None:
        self.child = child

    def refs(self) -> frozenset[str]:
        return self.child.refs()

    def tristate(self, columns: Mapping[str, Column], n: int) -> bytearray:
        inner = self.child.tristate(columns, n)
        out = bytearray(n)
        for i, code in enumerate(inner):
            if code == TRUE:
                out[i] = FALSE
            elif code == FALSE:
                out[i] = TRUE
            else:
                out[i] = UNKNOWN
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return f"Not({self.child!r})"
