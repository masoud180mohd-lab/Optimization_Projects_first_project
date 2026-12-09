"""Regression checks for rectangular walls and asymmetric crop counts."""

import unittest

import numpy as np

from src.v8.rect_join_v8 import _catalog
from src.v8.shrink_relax_v8 import _energy, neighbor_pairs
from src.v9.caps import _exact
from src.v9.interlock import endpoints
from src.v9.overhang import clipped_max


class RectangularPackingTests(unittest.TestCase):
    def test_panel_uses_clipped_tip(self):
        # The rightmost vertex of this diamond lies above the short panel.
        x = np.array([1.0, 2.0, 1.0, 0.0])
        y = np.array([0.0, 1.0, 2.0, 1.0])
        self.assertAlmostEqual(clipped_max(x, y, 0.4), 1.4)
        self.assertAlmostEqual(clipped_max(x, y, 1.3), 2.0)

    def test_tip_intervals_with_two_disjoint_conflicts(self):
        a = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        b = np.array([[2.0, 2.0, 0.0], [-3.0, 2.0, 0.0]])
        best, removed = endpoints(a, b, 2.0)
        self.assertAlmostEqual(best[0], 3.0000000225, places=9)
        self.assertTrue(np.isinf(best[1]))
        self.assertEqual(best[2], 2.0)
        self.assertEqual(len(set(removed[2])), 2)

    def test_rectangular_wall_gradient(self):
        state = np.array([0.91, 0.51, 0.17, 0.32, 0.19, -0.27, 0.62])
        pairs = neighbor_pairs(state[:-1].reshape(2, 3), 1.8)

        def cost(z):
            return _energy(z, 2, pairs, 0.04, 0.0002, 0.83, None, (1.4, 0.55))

        _, analytic = cost(state)
        eye = np.eye(len(state)) * 1e-6
        numeric = [(cost(state + e)[0] - cost(state - e)[0]) / 2e-6 for e in eye]
        np.testing.assert_allclose(analytic, numeric, rtol=2e-6, atol=2e-8)

    def test_independent_width_and_height_bins(self):
        rng = np.random.default_rng(27581)
        seq = [rng.uniform([1, 1], [4, 6], (n, 2)) for n in (21, 42, 57)]
        points = np.vstack(seq)
        starts = np.cumsum([0] + list(map(len, seq)))
        for fx, fy in ((0.3, 0.85), (0.85, 0.3), (0.57, 0.57)):
            indices, counts, _ = _catalog(points[:, 0], points[:, 1], starts, fx, fy)
            for a in range(1, 8):
                for c in range(1, 10):
                    brute = [
                        np.sum(np.all(p <= [a + fx + 1e-9, c + fy + 1e-9], axis=1))
                        for p in seq
                    ]
                    best = max(brute)
                    if best <= a * c:
                        self.assertEqual(indices[a, c, 0], -1)
                    else:
                        self.assertEqual(counts[a, c, 0], best)
                        self.assertEqual(brute[indices[a, c, 0]], best)

    def test_empty_and_oversize_caps(self):
        self.assertEqual(len(_exact(np.empty((0, 3)), 1.0, 0.2, 0.0)[1]), 0)
        level, pose = _exact(
            np.array([[0.5, 0.5, 0.0], [1.51, 0.5, 0.0]]), 1.5, 0.2, 0.0
        )
        self.assertEqual(level, np.inf)
        self.assertIsNone(pose)


if __name__ == "__main__":
    unittest.main()
