"""Tests for column/null-mask primitives and SQL three-valued predicates."""

import unittest

from vecbatch.predicate import (
    FALSE,
    TRUE,
    UNKNOWN,
    All,
    Any,
    ColCmp,
    IsNull,
    Not,
)
from vecbatch.types import Column, NullMask


class TestNullMask(unittest.TestCase):
    def test_bitpacking_roundtrip(self):
        n = 37
        valid_flags = [i % 3 != 0 for i in range(n)]
        mask = NullMask(n, valid_flags)
        self.assertEqual(mask.n, n)
        self.assertEqual(mask.null_count, n - sum(valid_flags))
        for i, ok in enumerate(valid_flags):
            self.assertEqual(mask.is_valid(i), ok, f"row {i}")
            self.assertEqual(mask.is_null(i), not ok)
        self.assertEqual(mask.logical_bytes(), (n + 7) // 8)

    def test_all_valid_and_null_positions(self):
        m = NullMask.all_valid(10)
        self.assertEqual(m.null_count, 0)
        self.assertTrue(all(m.is_valid(i) for i in range(10)))
        m2 = NullMask.from_null_positions(10, [2, 9])
        self.assertTrue(m2.is_null(2) and m2.is_null(9))
        self.assertTrue(m2.is_valid(0) and m2.is_valid(8))

    def test_column_from_values_treats_none_as_null(self):
        col = Column.from_values("x", [1, None, 3, None], dtype="int64")
        self.assertEqual(col.null_count, 2)
        self.assertEqual(col.get(0), 1)
        self.assertIsNone(col.get(1))
        self.assertEqual(col.to_list(), [1, None, 3, None])

    def test_gather_preserves_nulls_and_order(self):
        col = Column.from_values("x", [10, 20, None, 40], dtype="int64")
        g = col.gather([3, 0, 2])
        self.assertEqual(g.to_list(), [40, 10, None])
        self.assertEqual(g.name, "x")
        self.assertEqual(g.dtype, "int64")

    def test_logical_bytes_additive_over_partitions(self):
        col = Column.from_values("x", [1, 2, 3, 4], dtype="int64")
        whole = col.logical_bytes()
        parts = col.gather([0, 1]).logical_bytes() + col.gather([2, 3]).logical_bytes()
        self.assertEqual(whole, parts)


class TestTriStatePredicates(unittest.TestCase):
    def setUp(self):
        # rows: 0 valid 10, 1 null, 2 valid 30, 3 valid 5
        self.col = Column.from_values("x", [10, None, 30, 5], dtype="int64")
        self.cols = {"x": self.col}
        self.n = 4

    def test_comparison_null_propagates_to_unknown(self):
        codes = ColCmp("x", ">", 5).tristate(self.cols, self.n)
        self.assertEqual(list(codes), [TRUE, UNKNOWN, TRUE, FALSE])
        sel = ColCmp("x", ">", 5).select(self.cols, self.n)
        self.assertEqual(sel.positions, (0, 2))

    def test_ne_with_null_is_unknown_not_true(self):
        # SQL: NULL <> 10 is UNKNOWN, so a WHERE clause must not keep it.
        codes = ColCmp("x", "!=", 10).tristate(self.cols, self.n)
        self.assertEqual(codes[1], UNKNOWN)
        sel = ColCmp("x", "!=", 10).select(self.cols, self.n)
        self.assertEqual(sel.positions, (2, 3))  # 30!=10, 5!=10

    def test_equality(self):
        sel = ColCmp("x", "==", 30).select(self.cols, self.n)
        self.assertEqual(sel.positions, (2,))

    def test_is_null_and_is_not_null_are_two_valued(self):
        self.assertEqual(IsNull("x").select(self.cols, self.n).positions, (1,))
        self.assertEqual(IsNull("x", negate=True).select(self.cols, self.n).positions,
                         (0, 2, 3))

    def test_and_truth_table(self):
        # x > 5  -> [T, U, T, F] ; x < 20 -> [T, U, F, T]
        p = All([ColCmp("x", ">", 5), ColCmp("x", "<", 20)])
        codes = p.tristate(self.cols, self.n)
        # row0: T&T=T ; row1: U&U=U ; row2: T&F=F ; row3: F&...=F
        self.assertEqual(list(codes), [TRUE, UNKNOWN, FALSE, FALSE])
        self.assertEqual(p.select(self.cols, self.n).positions, (0,))

    def test_or_truth_table(self):
        p = Any([ColCmp("x", "==", 5), IsNull("x")])
        codes = p.tristate(self.cols, self.n)
        # row0 F/F=F ; row1 (==5: U) OR IS NULL T => T ; row3 T/F=T
        self.assertEqual(list(codes), [FALSE, TRUE, FALSE, TRUE])
        self.assertEqual(p.select(self.cols, self.n).positions, (1, 3))

    def test_not_preserves_unknown(self):
        p = Not(ColCmp("x", ">", 5))
        codes = p.tristate(self.cols, self.n)
        self.assertEqual(list(codes), [FALSE, UNKNOWN, FALSE, TRUE])
        # WHERE NOT (x > 5) keeps only row 3; the null row stays excluded.
        self.assertEqual(p.select(self.cols, self.n).positions, (3,))

    def test_refs(self):
        p = All([ColCmp("a", "==", 1), Not(ColCmp("b", ">", 2)), IsNull("c")])
        self.assertEqual(p.refs(), frozenset({"a", "b", "c"}))

    def test_type_mismatch_is_false_not_crash(self):
        col = Column.from_values("s", ["a", "b", None], dtype="string")
        codes = ColCmp("s", ">", 5).tristate({"s": col}, 3)
        self.assertEqual(list(codes), [FALSE, FALSE, UNKNOWN])


if __name__ == "__main__":
    unittest.main()
