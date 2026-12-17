import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evalharness.stats import (bootstrap_mean_ci, compare_paired,
                               regularized_incomplete_beta, t_two_sided_p)


class TestIncompleteBetaAndT(unittest.TestCase):
    def test_beta_endpoints_and_symmetry(self):
        self.assertEqual(regularized_incomplete_beta(2, 3, 0.0), 0.0)
        self.assertEqual(regularized_incomplete_beta(2, 3, 1.0), 1.0)
        # I_x(a,b) = 1 - I_{1-x}(b,a)
        lhs = regularized_incomplete_beta(2.5, 0.5, 0.3)
        rhs = 1 - regularized_incomplete_beta(0.5, 2.5, 0.7)
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_t_pvalue_against_known_table_values(self):
        # Standard t-table critical values: two-sided p should be ~alpha.
        self.assertAlmostEqual(t_two_sided_p(2.262, 9), 0.05, delta=0.002)
        self.assertAlmostEqual(t_two_sided_p(3.250, 9), 0.01, delta=0.002)
        self.assertAlmostEqual(t_two_sided_p(1.960, 10_000), 0.05, delta=0.002)
        self.assertAlmostEqual(t_two_sided_p(0.0, 10), 1.0, places=10)


class TestBootstrap(unittest.TestCase):
    def test_deterministic_under_seed(self):
        diffs = [1.0, 0.0, -1.0, 1.0, 0.0, 1.0] * 10
        self.assertEqual(bootstrap_mean_ci(diffs, seed=7),
                         bootstrap_mean_ci(diffs, seed=7))

    def test_constant_diffs_give_point_interval(self):
        self.assertEqual(bootstrap_mean_ci([0.5] * 20), (0.5, 0.5))

    def test_ci_brackets_true_mean_for_known_data(self):
        # diffs: half +1, half 0 -> true mean 0.5, CI must contain it and
        # exclude 0 at n=100 (SE of mean = 0.05).
        diffs = [1.0, 0.0] * 50
        lo, hi = bootstrap_mean_ci(diffs)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertGreater(lo, 0.3)


class TestComparePaired(unittest.TestCase):
    def test_identical_configs_no_difference(self):
        scores = [1.0, 0.0, 1.0, 1.0, 0.0] * 10
        c = compare_paired(scores, list(scores))
        self.assertEqual(c.mean_diff, 0.0)
        self.assertEqual((c.wins_b, c.losses_b, c.ties), (0, 0, 50))
        self.assertFalse(c.significant)
        self.assertEqual(c.p_value, 1.0)
        self.assertIn("No significant difference", c.statement())

    def test_uniform_improvement_is_significant(self):
        a = [0.0] * 40
        b = [1.0] * 40
        c = compare_paired(a, b)
        self.assertEqual(c.mean_diff, 1.0)
        self.assertEqual((c.ci_low, c.ci_high), (1.0, 1.0))
        self.assertTrue(c.significant)
        self.assertIn("BETTER", c.statement("base", "cand"))

    def test_known_synthetic_regression(self):
        # B loses exactly 20 of 100 cases A got right, wins none:
        # diffs are -1 (x20) and 0 (x80); mean -0.2, clearly significant.
        a = [1.0] * 100
        b = [0.0] * 20 + [1.0] * 80
        c = compare_paired(a, b)
        self.assertAlmostEqual(c.mean_diff, -0.2)
        self.assertEqual((c.wins_b, c.losses_b, c.ties), (0, 20, 80))
        self.assertLess(c.ci_high, 0.0)
        self.assertLess(c.p_value, 0.001)
        self.assertIn("WORSE", c.statement())

    def test_small_noisy_diff_not_significant(self):
        # B wins 6, loses 4, ties 90: mean +0.02 but CI must include 0.
        a = [0.0] * 6 + [1.0] * 4 + [1.0] * 90
        b = [1.0] * 6 + [0.0] * 4 + [1.0] * 90
        c = compare_paired(a, b)
        self.assertAlmostEqual(c.mean_diff, 0.02)
        self.assertLess(c.ci_low, 0.0)
        self.assertGreater(c.ci_high, 0.0)
        self.assertFalse(c.significant)

    def test_per_task_breakdown(self):
        c = compare_paired([1, 0, 1, 0], [1, 1, 0, 0],
                           tasks=["x", "x", "y", "y"], n_resamples=500)
        self.assertEqual(c.per_task["x"]["mean_diff"], 0.5)
        self.assertEqual(c.per_task["y"]["mean_diff"], -0.5)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compare_paired([1.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            compare_paired([], [])

    def test_t_stat_matches_hand_computation(self):
        # diffs [1,1,0,0]: mean .5, sd sqrt(1/3), t = .5/(sd/2) = sqrt(3)
        c = compare_paired([0, 0, 0, 0], [1, 1, 0, 0], n_resamples=500)
        self.assertAlmostEqual(c.t_stat, math.sqrt(3), places=10)


if __name__ == "__main__":
    unittest.main()
