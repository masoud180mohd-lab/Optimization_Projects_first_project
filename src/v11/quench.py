"""Fixed-box cell-list FIRE, side bisection and bounded contact linearization.

The smooth maximum is a Huber rounding of max(a,b). SAT support and absolute
projection use differentiable abs. As epsilon tends to zero the penetration
converges to the exact unit-square SAT penetration. Certification uses exact
square geometry, independent of this surrogate.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.v8.contact_tiles_v8 import _step
from src.v8.shrink_relax_v8 import neighbor_pairs
from src.v10.common import GUARD, poses, safe
from src.v10.freezone import zone


@njit(cache=True)
def smooth_energy(q, L, pairs, eps):
    n = len(q)
    g = np.zeros_like(q)
    energy = 0.0
    c = np.cos(q[:, 2])
    s = np.sin(q[:, 2])
    for i in range(n):
        ac = math.hypot(c[i], eps)
        ass = math.hypot(s[i], eps)
        h = 0.5 * (ac + ass) + GUARD
        hp = 0.5 * c[i] * s[i] * (1 / ass - 1 / ac)
        for d in range(2):
            for sign in (-1.0, 1.0):
                pen = h + sign * (q[i, d] - L / 2) - L / 2
                if pen > 0:
                    energy += 0.5 * pen * pen
                    g[i, d] += sign * pen
                    g[i, 2] += hp * pen
    ds = np.empty(4)
    slope = np.empty((4, 4))
    for row in range(len(pairs)):
        i, j = pairs[row]
        dx = q[j, 0] - q[i, 0]
        dy = q[j, 1] - q[i, 1]
        if dx * dx + dy * dy > 2.001:
            continue
        cd = c[i] * c[j] + s[i] * s[j]
        sd = s[i] * c[j] - c[i] * s[j]
        ac = math.hypot(cd, eps)
        ass = math.hypot(sd, eps)
        support = 0.5 * (1 + ac + ass) + GUARD
        turn = 0.5 * cd * sd * (1 / ass - 1 / ac)
        for v in range(4):
            owner = i if v < 2 else j
            ax, ay = c[owner], s[owner]
            if v % 2:
                ax, ay = -ay, ax
            proj = ax * dx + ay * dy
            ds[v] = math.hypot(proj, eps)
            sign = proj / ds[v]
            slope[v, 0] = sign * ax
            slope[v, 1] = sign * ay
            slope[v, 2] = sign * (-ay * dx + ax * dy) if v < 2 else 0.0
            slope[v, 3] = sign * (-ay * dx + ax * dy) if v >= 2 else 0.0
        top = ds[0]
        for v in range(1, 4):
            diff = ds[v] - top
            if diff >= eps:
                top = ds[v]
                slope[0, :] = slope[v, :]
            elif diff > -eps:
                weight = 0.5 * (1 + diff / eps)
                top += 0.25 * (eps + diff) ** 2 / eps
                for d in range(4):
                    slope[0, d] += weight * (slope[v, d] - slope[0, d])
        pen = support - top
        if pen > 0:
            energy += 0.5 * pen * pen
            for d in range(2):
                g[i, d] += pen * slope[0, d]
                g[j, d] -= pen * slope[0, d]
            g[i, 2] += pen * (turn - slope[0, 2])
            g[j, 2] += pen * (-turn - slope[0, 3])
    return energy, g


@njit(cache=True)
def quench_box(poses, L_target, steps=180, eps=1e-4):
    if L_target <= 0 or eps <= 0:
        raise ValueError("Positive target box and smoothing required")
    q = poses.copy()
    ref = q[:, :2].copy()
    pairs = neighbor_pairs(ref, 1.72)
    vel = np.zeros_like(q)
    dt = 0.12
    mix = 0.12
    streak = 0
    best = q.copy()
    low = np.inf
    for _ in range(steps):
        if np.max((q[:, 0] - ref[:, 0]) ** 2 + (q[:, 1] - ref[:, 1]) ** 2) > 0.145**2:
            ref = q[:, :2].copy()
            pairs = neighbor_pairs(ref, 1.72)
        energy, g = smooth_energy(q, L_target, pairs, eps)
        if energy < low:
            low = energy
            best[:] = q
        if energy < 1e-20:
            break
        vel -= dt * g
        power = -np.sum(vel * g)
        if power <= 0:
            vel[:] = 0.0
            dt = max(0.01, dt * 0.5)
            mix = 0.12
            streak = 0
        else:
            vel = (1 - mix) * vel - mix * g * math.sqrt(
                np.sum(vel * vel) / max(1e-30, np.sum(g * g))
            )
            streak += 1
            if streak > 6:
                dt = min(0.34, dt * 1.07)
                mix *= 0.985
        q += vel * min(dt, 0.075 / max(1e-20, np.max(np.abs(vel))))
    return best


def contact(q, steps=2):
    best = v7._packing(q)
    rng = np.random.default_rng(114701 + len(q))
    for it in range(steps):
        base = poses(best)
        free = np.ones(len(q), bool) if len(q) < 100 else zone(base, 1 + it % 2)
        delta = _step(
            best,
            (0.035, 0.012, 0.004)[it % 3],
            3.0 + it % 3,
            rng,
            free,
            time_limit=1.2 if len(q) > 350 else 2.0,
        )
        if delta is None:
            continue
        for t in (1.0, 0.4, 0.15, 0.055):
            p = v7._packing(base + t * delta)
            if p.side_length < best.side_length - 1e-10:
                best = p
                break
    return safe(poses(best))[0]


def compact(q, limit, step=0.024, steps=110, lp=True):
    best, span = safe(q)
    L = max(span)
    # Even a newly assembled overlapping seed starts at its *geometric* span;
    # contact dilation can be arbitrarily pessimistic at this point.
    from .common import side

    origin = side(q)
    low = min(origin, limit) - step
    high = min(origin, limit) + 0.002
    start = q.copy()
    for it in range(3):
        target = (low + high) / 2
        if it == 0:
            h = 0.5 * (abs(np.cos(start[:, 2])) + abs(np.sin(start[:, 2])))
            start[:, :2] -= np.min(start[:, :2] - h[:, None], axis=0)
            start[:, :2] *= (target - 1) / max(1e-8, origin - 1)
        p = quench_box(start, target, steps, (0.00018, 0.00004, 0.000008)[it])
        feasible, span = safe(p)
        test = max(span)
        if test < L:
            best, L = feasible, test
        if test < target + 0.00001:
            high = target
            start = feasible.copy()
        else:
            low = target
            start = p
    if lp and L < limit + 0.024:
        alt = contact(best)
        if side(alt) < L:
            best = alt
    return best
