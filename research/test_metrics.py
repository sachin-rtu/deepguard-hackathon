"""Cross-check formulas with exhaustive allocations of a tiny synthetic dataset."""

import unittest
from itertools import combinations
from statistics import mean

from metrics import CompressionGrid


def auc(genuine, fake):
    return mean((f > g) + 0.5 * (f == g) for f in fake for g in genuine)


class CompressionGridTests(unittest.TestCase):
    def setUp(self):
        self.grid = CompressionGrid(0.79, 0.83, 0.64, 0.61)

    def test_balanced_classes(self):
        self.assertAlmostEqual(self.grid.full_gap, 0.19)
        self.assertAlmostEqual(self.grid.fixed_total_gap(1), self.grid.full_gap)

    def test_equal_encodings(self):
        grid = CompressionGrid(0.67, 0.67, 0.67, 0.67)
        self.assertEqual(grid.fixed_total_gap(0.25), 0)

    def test_invalid_values(self):
        for value in (float("nan"), -0.25, 1.25):
            with self.assertRaises(ValueError):
                CompressionGrid(value, 0.9, 0.8, 0.6)
        for value in (float("nan"), 0, -1, 1.01):
            with self.assertRaises(ValueError):
                self.grid.fixed_total_gap(value)

    def test_exhaustive_assignment_with_ties(self):
        # Every assignment puts three of six clips at CRF 32.
        r23, r32 = [0.2, 0.4], [0.3, 0.65]
        f23, f32 = [0.2, 0.5, 0.7, 0.8], [0.1, 0.3, 0.45, 0.65]
        grid = CompressionGrid(
            auc(r23, f23), auc(r32, f23), auc(r23, f32), auc(r32, f32)
        )

        def expected(genuine, count):
            def evaluate(selected):
                values = [f32[i] if i in selected else f23[i] for i in range(4)]
                return auc(genuine, values)

            return mean(
                evaluate(selected) for selected in combinations(range(4), count)
            )

        self.assertAlmostEqual(
            grid.fixed_total_gap(0.5), expected(r32, 1) - expected(r23, 3)
        )


if __name__ == "__main__":
    unittest.main()
