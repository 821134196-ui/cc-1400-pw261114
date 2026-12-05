"""Operator contract tests on the hand-verifiable fixture.

Covers: cheap-first filtering, null handling in both phases, out-of-order
block delivery, strict output order, barrier-vs-segmented equivalence,
ordered-prefix segmented emission timing, block pruning and the field-read
log.
"""

import unittest

from vecbatch import check_matches_oracle
from vecbatch.budget import CancelToken
from vecbatch.operator import LateFilterOperator, Mode, OperatorConfig
from vecbatch.predicate import ColCmp
from vecbatch.scenario import run_scenario

from . import _fixtures as fx


def run_fixture(blocks, mode, max_rows=100, token=None, budget=None):
    source = fx.make_source(blocks)
    cfg = OperatorConfig(
        mode=Mode(mode),
        cheap_predicate=fx.cheap_predicate(),
        slow_predicate=fx.slow_predicate(),
        project=fx.project(),
        default_batch_size=max_rows,
    )
    op = LateFilterOperator(
        source, cfg, cancel=token if token is not None else CancelToken(), budget=budget
    )
    batches = []
    try:
        while True:
            b = op.pull(max_rows)
            if b is None:
                break
            batches.append(b)
    finally:
        op.close()
    return op, batches


class TestFixtureCorrectness(unittest.TestCase):
    def assertMatchesExpected(self, batches):
        positions = tuple(p for b in batches for p in b.positions)
        self.assertEqual(positions, fx.EXPECTED_POSITIONS)
        rows = [row for b in batches for row in b.to_rows()]
        self.assertEqual(rows, fx.EXPECTED_ROWS)
        for b in batches:
            self.assertTrue(
                all(b.positions[i] < b.positions[i + 1] for i in range(b.nrows - 1))
            )
            # Every output column is aligned with the position vector.
            for col in b.columns.values():
                self.assertEqual(col.nrows, b.nrows)

    def test_shuffled_blocks_both_modes_match_oracle(self):
        for mode in ("segmented", "barrier"):
            with self.subTest(mode=mode):
                op, batches = run_fixture(fx.shuffled_blocks(), mode)
                self.assertMatchesExpected(batches)
                st = op.stats
                # Block A covers no candidate -> received but skipped.
                self.assertEqual(st.blocks_received, 3)
                self.assertEqual(st.blocks_used, 2)  # B and C
                self.assertEqual(st.blocks_skipped, 1)  # A pruned
                self.assertEqual(st.n_cheap_survivors, 5)
                self.assertEqual(st.n_output_rows, 3)
                self.assertTrue(st.completed)

    def test_segmented_emits_ordered_prefix_before_straggler(self):
        op, batches = run_fixture(fx.staged_blocks(), "segmented", max_rows=100)
        self.assertEqual([b.positions for b in batches], [(4, 5), (9,)])
        self.assertAlmostEqual(batches[0].emitted_at, 2.0, places=6)
        self.assertAlmostEqual(batches[1].emitted_at, 8.0, places=6)
        self.assertEqual(op.stats.first_output_at, 2.0)
        # First segment carries exactly the two prefix survivors.
        self.assertEqual(batches[0].to_rows(), fx.EXPECTED_ROWS[:2])
        self.assertEqual(batches[1].to_rows(), fx.EXPECTED_ROWS[2:])

    def test_barrier_waits_for_whole_batch(self):
        op, batches = run_fixture(fx.staged_blocks(), "barrier", max_rows=100)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].positions, fx.EXPECTED_POSITIONS)
        # Everything is handed out only after the t=8 straggler block lands.
        self.assertAlmostEqual(batches[0].emitted_at, 8.0, places=6)
        self.assertEqual(op.stats.first_output_at, 8.0)

    def test_shuffled_tail_block_does_not_reorder_output(self):
        # C ([7,10)) arrives at t=1, before B ([4,7)) at t=4.  Segmented must
        # not emit positions 7..9 before the prefix 4..5 is complete.
        op, batches = run_fixture(fx.shuffled_blocks(), "segmented", max_rows=100)
        self.assertEqual([b.positions for b in batches], [fx.EXPECTED_POSITIONS])
        self.assertAlmostEqual(batches[0].emitted_at, 4.0, places=6)

    def test_batch_size_compression_splits_correctly(self):
        for mode in ("segmented", "barrier"):
            with self.subTest(mode=mode):
                op, batches = run_fixture(fx.shuffled_blocks(), mode, max_rows=1)
                self.assertEqual([b.nrows for b in batches], [1, 1, 1])
                self.assertMatchesExpected(batches)
                # Every chunk is a single row with correct provenance.
                self.assertEqual([b.positions[0] for b in batches], list(fx.EXPECTED_POSITIONS))

    def test_dynamic_shrink_between_pulls(self):
        source = fx.make_source(fx.staged_blocks())
        cfg = OperatorConfig(
            mode=Mode.SEGMENTED,
            cheap_predicate=fx.cheap_predicate(),
            slow_predicate=fx.slow_predicate(),
            project=fx.project(),
        )
        op = LateFilterOperator(source, cfg)
        try:
            b1 = op.pull(2)  # first ready segment has 2 rows -> exact
            self.assertEqual(b1.nrows, 2)
            b2 = op.pull(1)  # tail segment has 1 row
            self.assertEqual(b2.nrows, 1)
            self.assertIsNone(op.pull(1))
        finally:
            op.close()

    def test_field_read_log_only_touches_survivor_positions(self):
        op, batches = run_fixture(fx.shuffled_blocks(), "segmented")
        candidate_set = set(fx.EXPECTED_POSITIONS) | {4, 5, 7, 8, 9}  # cheap survivors
        slow_records = [r for r in op.read_log if r.field == "s"]
        self.assertTrue(slow_records)
        for rec in slow_records:
            if rec.positions is not None:
                self.assertTrue(
                    all(p in candidate_set for p in rec.positions),
                    f"slow read touched non-candidate position: {rec}",
                )
        # The pruned block A range [0,4) is never read.
        read_positions = {p for r in slow_records if r.positions for p in r.positions}
        self.assertFalse(any(0 <= p < 4 for p in read_positions))
        # Cheap predicate scanned the full cheap column (position-less read).
        cheap_pred_reads = [r for r in op.read_log if r.phase == "cheap-predicate"]
        self.assertTrue(any(r.field == "c" and r.positions is None for r in cheap_pred_reads))

    def test_null_only_columns_and_all_null_slow(self):
        # Every slow value null -> slow predicate excludes every candidate,
        # output is empty but completion is clean and ordering is trivial.
        blocks = [
            fx._block("s", 0, [None] * 5, arrival_at=1.0, seq=0),
            fx._block("s", 5, [None] * 5, arrival_at=2.0, seq=1),
        ]
        op, batches = run_fixture(blocks, "segmented")
        self.assertEqual(batches, [])
        self.assertEqual(op.stats.n_output_rows, 0)
        self.assertTrue(op.stats.completed)

    def test_no_predicates_passes_all_rows_in_order(self):
        source = fx.make_source(fx.shuffled_blocks())
        cfg = OperatorConfig(mode=Mode.SEGMENTED, project=["id", "c", "s"])
        op = LateFilterOperator(source, cfg)
        try:
            batches = list(op.stream(max_rows=4))
        finally:
            op.close()
        positions = tuple(p for b in batches for p in b.positions)
        # Cheap filter absent -> all 10 rows; blocks A/B/C all used.
        self.assertEqual(positions, tuple(range(10)))
        self.assertEqual(sum(b.nrows for b in batches), 10)

    def test_cheap_filter_kills_all_never_pumps_slow(self):
        # c max value in the fixture is 10, so c >= 100 kills every row.
        source = fx.make_source(fx.staged_blocks())
        cfg = OperatorConfig(
            mode=Mode.SEGMENTED,
            cheap_predicate=ColCmp("c", ">=", 100),
            slow_predicate=fx.slow_predicate(),
            project=fx.project(),
        )
        op = LateFilterOperator(source, cfg)
        try:
            batches = list(op.stream(max_rows=64))
            self.assertEqual(batches, [])
            self.assertEqual(op.stats.n_cheap_survivors, 0)
            # The slow feed is never even polled: no waiting on dead rows.
            self.assertEqual(op.stats.blocks_received, 0)
            # Only the cheap predicate read its cheap column.
            self.assertTrue(op.read_log)
            self.assertTrue(all(r.field != "s" for r in op.read_log))
            self.assertTrue(op.stats.completed)
        finally:
            op.close()

    def test_cheap_range_prunes_late_blocks(self):
        from vecbatch import build_scenario

        sc = build_scenario(
            seed=5, n_rows=1024, blocks_per_column=8,
            cheap_id_range=(0, 256),  # only the first two 128-row blocks
        )
        out = run_scenario(sc, "segmented", max_rows=128)
        self.assertEqual(check_matches_oracle(out, sc), [])
        # 2 slow columns x 8 blocks = 16 offered; only the 4 blocks covering
        # [0,256) (2 ranges x 2 columns) can touch survivors.
        self.assertEqual(out.stats.blocks_used, 4)
        # Every slow field read is confined to the cheap-passing range.
        for rec in out.read_log:
            if rec.field in sc.slow_names and rec.positions is not None:
                self.assertTrue(all(p < 256 for p in rec.positions), rec)


class TestScenarioHarness(unittest.TestCase):
    def test_build_scenario_reproducible_and_oracle_nonempty(self):
        from vecbatch import build_scenario

        a = build_scenario(seed=42, n_rows=256, blocks_per_column=4)
        b = build_scenario(seed=42, n_rows=256, blocks_per_column=4)
        self.assertEqual(a.expected_positions, b.expected_positions)
        self.assertGreater(len(a.expected_positions), 0)
        self.assertLess(len(a.expected_positions), a.n_rows)

    def test_harness_helper_matches(self):
        from vecbatch import build_scenario

        sc = build_scenario(seed=7, n_rows=256, blocks_per_column=4)
        out = run_scenario(sc, "segmented", max_rows=32)
        self.assertEqual(check_matches_oracle(out, sc), [])


if __name__ == "__main__":
    unittest.main()
