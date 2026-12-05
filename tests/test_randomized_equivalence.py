"""Seeded randomized equivalence: barrier and segmented must always produce
the oracle's rows in the oracle's order, under varied shapes, null rates,
block counts, arrival shuffles and downstream batch sizes (including shrink
schedules)."""

import unittest

from vecbatch import build_scenario, check_matches_oracle, run_scenario


class TestRandomizedEquivalence(unittest.TestCase):
    def test_many_seeds_and_shapes(self):
        configs = [
            # seed, n_rows, blocks_per_column, null_fraction, out_of_order, max_rows
            (0, 128, 1, 0.0, False, 7),
            (1, 128, 1, 0.1, True, 32),
            (2, 256, 2, 0.0, True, 64),
            (3, 256, 8, 0.2, True, 16),
            (4, 512, 4, 0.05, False, 100),
            (5, 512, 16, 0.1, True, 37),
            (6, 1000, 8, 0.0, True, 256),
            (7, 1000, 16, 0.15, False, 128),
            (8, 333, 3, 0.25, True, 1),
            (9, 777, 7, 0.08, True, 5),
            (10, 2048, 8, 0.06, True, 256),
            (11, 2048, 12, 0.12, True, 96),
        ]
        for seed, n, k, null_frac, ooo, max_rows in configs:
            with self.subTest(seed=seed, n=n, k=k):
                sc = build_scenario(
                    seed=seed,
                    n_rows=n,
                    blocks_per_column=k,
                    null_fraction=null_frac,
                    out_of_order=ooo,
                )
                for mode in ("segmented", "barrier"):
                    out = run_scenario(sc, mode, max_rows=max_rows)
                    problems = check_matches_oracle(out, sc)
                    self.assertEqual(
                        problems,
                        [],
                        msg=f"seed={seed} mode={mode}: {problems[:5]}",
                    )
                    # Both modes must agree with each other byte-for-byte on
                    # the concatenated result.
                seg = run_scenario(sc, "segmented", max_rows=max_rows)
                bar = run_scenario(sc, "barrier", max_rows=max_rows)
                self.assertEqual(seg.rows(), bar.rows())
                self.assertEqual(seg.positions, bar.positions)

    def test_shrink_schedules_across_seeds(self):
        schedules = [
            [64, 32, 16, 8, 4, 2, 1],
            [512, 256, 128, 64],
            [3, 3, 3, 1],
        ]
        for seed in range(8):
            sc = build_scenario(
                seed=100 + seed, n_rows=640, blocks_per_column=6, null_fraction=0.08
            )
            for si, sched in enumerate(schedules):
                with self.subTest(seed=seed, schedule=si):
                    out = run_scenario(sc, "segmented", size_schedule=sched)
                    self.assertEqual(check_matches_oracle(out, sc), [])
                    for i, b in enumerate(out.batches):
                        cap = sched[min(i, len(sched) - 1)]
                        self.assertLessEqual(b.nrows, cap)

    def test_cancel_variants_leave_budget_balanced(self):
        for seed in range(5):
            sc = build_scenario(seed=200 + seed, n_rows=800, blocks_per_column=8)
            for mode in ("segmented", "barrier"):
                out = run_scenario(sc, mode, max_rows=64, cancel_after_batches=2)
                self.assertTrue(out.cancelled)
                self.assertLessEqual(len(out.batches), 2)
                self.assertEqual(out.budget_snapshot["used_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
