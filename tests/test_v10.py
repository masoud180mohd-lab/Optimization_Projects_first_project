"""Analytic curvature, pinwheel clearance, SAT events, seam rings and export."""

from __future__ import annotations

import unittest

import numpy as np

from src.v10.birth import capacity
from src.v10.common import REQUIRED, certified, encode
from src.v10.contact_switch import place
from src.v10.contacts import faces, model
from src.v10.continuation import fixed_box
from src.v10.freezone import zone
from src.v10.hull_surgery import supports
from src.v10.pinwheel import four, lanes, pocket
from src.v10.pivot import linear_translate
from src.v10.rolling import settle
from src.v10.transport import intervals, keep_set


class TestV10(unittest.TestCase):
    def test_mixed_integer_face_switch_is_safe(self):
        q = np.array([[0.55, 0.55, 0.05], [1.64, 0.65, -0.07], [1.52, 1.73, 0.1]])
        result = place(q, np.ones(3, dtype=bool), 2.5, 0.28, np.random.default_rng(11))
        self.assertIsNotNone(result)
        p, span = result
        self.assertLess(max(span), 2.5)
        raw, W = encode(p)
        self.assertGreaterEqual(certified((3, raw, W))["pair"], REQUIRED)

    def test_box_optimum_between_hull_edge_angles(self):
        hull = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]])
        angle = 0.213
        c, s = np.cos(angle), np.sin(angle)
        hull = hull @ np.array([[c, s], [-s, c]])
        length, t, _ = supports(hull)
        self.assertAlmostEqual(length, 5 / np.sqrt(2), places=12)
        self.assertAlmostEqual(t, angle + np.pi / 4, places=12)

    def test_variable_size_fixed_box_compiles_and_preserves_half_turn(self):
        q = np.array([[-0.43, 0.0, 0.04], [0.43, 0.0, 0.04]])
        p = fixed_box(q, 2.3, np.ones(2), 1.0, 35, 2)
        np.testing.assert_allclose(p[0, :2], -p[1, :2], atol=1e-9)
        self.assertGreater(np.linalg.norm(p[0, :2] - p[1, :2]), 0.86)

    def test_hole_capacity_and_raft_translation(self):
        q = np.array([[0.5, 0.5, 0.0], [2.0, 0.5, 0.0]])
        self.assertAlmostEqual(
            capacity(q, np.array([1.25, 0.5, 0.0]), np.array([0, 1]), 3.0), 0.5
        )
        packed, _ = linear_translate(q, np.array([0, 1]), trust=0.35)
        self.assertIsNotNone(packed)
        points, span = packed
        self.assertLess(max(span), 2.5000002)
        raw, W = encode(points)
        self.assertGreaterEqual(certified((2, raw, W))["pair"], REQUIRED)

    def test_exact_curvature(self):
        q = np.array([[-0.72, -0.34, 0.19], [0.20, -0.25, -0.27], [-0.34, 0.68, 0.53]])
        z = np.r_[q.ravel(), 2.1]
        rng = np.random.default_rng(19)
        edges = faces(q, rng)
        mu = np.full(16 * len(q) + 4 * len(edges[0]), 0.53)
        d = rng.normal(size=len(z))

        def evaluate(x):
            return model(x, *edges, mu, 3.2, d)

        _, g, h, _ = evaluate(z)
        step = 1e-7
        plus = evaluate(z + step * d)
        minus = evaluate(z - step * d)
        self.assertAlmostEqual(g @ d, (plus[0] - minus[0]) / (2 * step), places=6)
        np.testing.assert_allclose(
            h, (plus[1] - minus[1]) / (2 * step), rtol=2e-6, atol=2e-7
        )

    def test_ring_radius(self):
        q = np.zeros((8, 3))
        q[:, 0] = np.arange(8)
        q[0, 2] = 0.17
        self.assertEqual(zone(q, 2).tolist(), [True] * 3 + [False] * 5)
        self.assertEqual(zone(q, 4).tolist(), [True] * 5 + [False] * 3)

    def test_pinwheel_is_feasible_before_export_dilation(self):
        L = 10.98
        t = 0.24
        wall = four(pocket(L, t, 2.75, 0.25, 1), L)
        q = lanes(L, t, wall, 4, 0.5)
        self.assertGreater(len(q), len(wall))
        raw, W = encode(q)
        audit = certified((len(q), raw, W))
        self.assertLess(audit["L"], L + 3e-7)
        self.assertEqual(audit["ambiguous"], 0)
        self.assertGreaterEqual(min(audit["pair"], audit["wall"]), REQUIRED)

    def test_event_cover_changes_at_squeeze(self):
        q = np.array([[0.5, 0.5, 0.0], [1.65, 0.5, 0.0], [2.80, 0.5, 0.0]])
        v = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
        E, frames = intervals(q, v, 0.55)
        self.assertTrue(np.all(keep_set(3, E, frames, 0.2)))
        self.assertEqual(keep_set(3, E, frames, 0.45).sum(), 2)

    def test_oblique_settling(self):
        q = np.array([[0.5, 0.5, 0.0], [2.0, 0.6, 0.03], [1.0, 2.3, -0.22]])
        p = settle(q, 3.5, 0.24, 0.02, 0.0)
        self.assertEqual(len(p), 3)
        raw, W = encode(p)
        r = certified((3, raw, W))
        self.assertLess(r["L"], 3.5000003)
        self.assertGreaterEqual(r["pair"], REQUIRED)


if __name__ == "__main__":
    unittest.main()
