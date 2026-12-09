"""Original v11 geometry, gradients, contact forces, and decimal certificates."""

import math
import unittest

import numpy as np

from src.v8.shrink_relax_v8 import neighbor_pairs
from src.v10.common import REQUIRED, certified, encode, safe
from src.v11 import quench
from src.v11.channel import beam
from src.v11.common import eligible, phase, side
from src.v11.diagonal import migrate
from src.v11.fault_dp import compatible, rails
from src.v11.hopper import arch, network, worker
from src.v11.transplant import axis_cut


def grid(w, h, gap=0.0):
    x, y = np.meshgrid(np.arange(w) * (1 + gap) + 0.5, np.arange(h) * (1 + gap) + 0.5)
    return np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))


class TestV11(unittest.TestCase):
    def check_decimal(self, q):
        raw, W = encode(q)
        r = certified((len(q), raw, W))
        self.assertEqual(r["ambiguous"], 0)
        self.assertGreaterEqual(min(r["wall"], r["pair"]), REQUIRED)
        return r

    def test_quench_gradient_and_reduction(self):
        p = np.array([[0.43, 0.58, 0.17], [1.32, 0.70, -0.22], [0.72, 1.48, 0.08]])
        pairs = neighbor_pairs(p[:, :2], 1.72)
        E, g = quench.smooth_energy(p, 2.7, pairs, 0.001)
        for idx in np.ndindex(p.shape):
            dq = np.zeros_like(p)
            dq[idx] = 1.0e-6
            ep = quench.smooth_energy(p + dq, 2.7, pairs, 0.001)[0]
            em = quench.smooth_energy(p - dq, 2.7, pairs, 0.001)[0]
            self.assertAlmostEqual(g[idx], (ep - em) / 2e-6, places=6)
        result = quench.quench_box(p, 2.7, 280, 0.001)
        self.assertLess(
            quench.smooth_energy(
                result, 2.7, neighbor_pairs(result[:, :2], 1.72), 0.001
            )[0],
            E * 0.005,
        )
        self.check_decimal(result)

    def test_internal_period_both_directions(self):
        q = grid(4, 3)
        big = axis_cut(q, 0, 4.0, 1, 2.0, 1.3)
        self.assertEqual(len(big), 15)
        small = axis_cut(big, 0, 5.0, -1, 2.0, 1.3)
        self.assertEqual(len(small), 12)
        self.assertLess(side(small), 4.000001)
        self.check_decimal(small)
        self.check_decimal(big)
        diag = migrate(grid(4, 4), 4.0, -1, 0, False, 0.0, 6.0)
        self.assertEqual(len(diag), 9)
        self.check_decimal(diag)

    def test_curved_channel_assembly(self):
        L = 6.82
        shell = rails(L, 5, 5)
        options = np.array(
            [
                (z, math.cos(t), math.sin(t))
                for z in np.linspace(4.18, 5.46, 8)
                for t in (0.21, 0.46, 0.72)
            ]
        )
        q = beam(L, shell, options, 4)
        self.assertGreater(len(q), len(shell))
        self.assertTrue(compatible(shell, q[len(shell) :]))
        self.assertLess(self.check_decimal(q)["L"], L + 0.000001)

    def test_dual_arch_and_cavity(self):
        q = grid(3, 3, 0.001)
        load, edges, f, w = network(q, side(q))
        self.assertGreater(np.sum(f), 0.0)
        path = arch(q, load, edges, f, w)
        self.assertGreaterEqual(len(path), 3)
        self.assertGreater(np.min(load[path]), 0.0)
        # n=10 lies in the allowed band. The tighter eleven-square donor
        # unlocks a deletion even when an interior square is removed.
        q = grid(4, 3)[:-1]
        result = worker((11, q, {10: 4.15, 11: 4.01}, False))
        self.assertIn(10, result)
        self.assertLess(self.check_decimal(result[10])["L"], 4.15)

    def test_decimal_translation_and_phase(self):
        p = np.array([[0.5, 0.5, 0.0], [1.55, 0.54, 0.07], [0.50, 1.6, -0.08]])
        q = np.round(p, 16)
        self.assertLess(abs(self.check_decimal(q)["L"] - side(safe(q)[0])), 1e-11)
        self.assertTrue(eligible(812))
        self.assertGreater(phase(940), 0.62)
        self.assertFalse(eligible(940))
        self.assertEqual(phase(58), 0.60)
        self.assertFalse(eligible(58))
        self.assertFalse(eligible(15))
        self.assertFalse(eligible(100))

    def test_audit_rejects_unmarked_or_nonimproving_replacement(self):
        from src.v11.benchmark import audit_pair

        old, old_wall = encode(grid(4, 3, 0.1)[:-1])
        fresh, wall = encode(grid(4, 3)[:-1])
        _, before, after = audit_pair((11, old, fresh, wall))
        self.assertLess(after["L"], before["L"])
        self.assertEqual(after["ambiguous"], 0)
        self.assertEqual(audit_pair((11, old, old, None))[1]["hash"], before["hash"])
        with self.assertRaises(ValueError):
            audit_pair((11, old, fresh, None))
        with self.assertRaises(ValueError):
            audit_pair((11, fresh, old, old_wall))


if __name__ == "__main__":
    unittest.main()
