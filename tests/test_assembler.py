"""Tests for position mapping and out-of-order block assembly."""

import unittest

from vecbatch.positions import (
    BlockOverlap,
    ColumnAssembler,
    CoverageGap,
    Selection,
    merge_intervals,
)
from vecbatch.types import Block


def block(offset, values, arrival=0.0, seq=0, column="s", valid=None):
    return Block(column=column, row_offset=offset, values=list(values),
                 dtype="int64", valid=valid, arrival_at=arrival, seq=seq)


class TestSelection(unittest.TestCase):
    def test_sorts_and_dedupes(self):
        s = Selection((9, 1, 1, 4, 4, 0))
        self.assertEqual(s.positions, (0, 1, 4, 9))
        self.assertEqual(len(s), 4)
        self.assertIn(4, s)
        self.assertNotIn(5, s)
        self.assertEqual(s.rank_after(5), 3)  # positions < 5: 0,1,4

    def test_from_mask(self):
        self.assertEqual(Selection.from_mask([1, 0, 1, 0]).positions, (0, 2))


class TestMergeIntervals(unittest.TestCase):
    def test_merges_touching_and_overlapping(self):
        self.assertEqual(merge_intervals([(7, 10), (0, 4), (4, 7), (2, 6)]),
                         [(0, 10)])
        self.assertEqual(merge_intervals([(0, 2), (5, 7)]), [(0, 2), (5, 7)])


class TestColumnAssembler(unittest.TestCase):
    def test_out_of_order_assembly_aligns_to_global_positions(self):
        asm = ColumnAssembler("s", 10)
        # Deliver high-offset block first.
        asm.add(block(7, [100, None, 500], arrival=1.0, seq=0))
        asm.add(block(0, [1, 2, 3, 4], arrival=0.0, seq=1))
        asm.add(block(4, [250, 300, None], arrival=4.0, seq=2))

        self.assertTrue(asm.is_complete())
        self.assertEqual(asm.intervals, ((0, 10),))
        col = asm.assemble()
        self.assertEqual(col.to_list(),
                         [1, 2, 3, 4, 250, 300, None, 100, None, 500])

    def test_coverage_queries(self):
        asm = ColumnAssembler("s", 10)
        asm.add(block(7, [1, 2, 3]))  # covers [7, 10)
        self.assertTrue(asm.covered(7))
        self.assertTrue(asm.covered(9))
        self.assertFalse(asm.covered(6))
        self.assertFalse(asm.covered(0))
        self.assertTrue(asm.all_covered([7, 8, 9]))
        self.assertFalse(asm.all_covered([6, 7]))
        asm.add(block(0, [1, 2, 3, 4, 5, 6, 7]))  # covers [0, 7)
        self.assertTrue(asm.all_covered([0, 4, 6, 7, 9]))

    def test_take_at_positions(self):
        asm = ColumnAssembler("s", 10)
        asm.add(block(4, [250, 300, None]))
        gathered = asm.take([5, 4, 6])  # requested in any order; gather keeps order
        self.assertEqual(gathered.to_list(), [300, 250, None])

    def test_take_missing_raises_gap(self):
        asm = ColumnAssembler("s", 10)
        asm.add(block(0, [1, 2]))
        with self.assertRaises(CoverageGap):
            asm.take([0, 5])

    def test_overlap_rejected(self):
        asm = ColumnAssembler("s", 10)
        asm.add(block(0, [1, 2, 3]))
        with self.assertRaises(BlockOverlap):
            asm.add(block(2, [9, 9]))

    def test_out_of_bounds_rejected(self):
        asm = ColumnAssembler("s", 10)
        with self.assertRaises(ValueError):
            asm.add(block(8, [1, 2, 3]))  # ends at 11

    def test_wrong_column_rejected(self):
        asm = ColumnAssembler("s", 10)
        with self.assertRaises(ValueError):
            asm.add(block(0, [1], column="other"))

    def test_null_mask_from_block_preserved(self):
        from vecbatch.types import NullMask

        mask = NullMask(3, [True, False, True])
        asm = ColumnAssembler("s", 3)
        asm.add(block(0, [1, 2, 3], valid=mask))
        col = asm.take([0, 1, 2])
        self.assertEqual(col.to_list(), [1, None, 3])
        self.assertEqual(col.null_count, 1)


if __name__ == "__main__":
    unittest.main()
