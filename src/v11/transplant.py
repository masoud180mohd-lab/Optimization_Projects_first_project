"""Duplicate or excise a unit period at a movable internal fault.

Each half retains an optional collar crossing the cut. A maximum independent
set of its bipartite SAT conflict graph chooses the seam square by square.
An unbounded collar allows a staircase to migrate across several domains.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src.v8.mosaic_v8 import splice

from .common import eligible, retain, side
from .quench import compact


@njit(cache=True)
def axis_cut(q, axis, extent, direction, cut, collar, mirror=False, other_extent=0.0):
    new = extent + direction
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    x = q[:, axis]
    a = q[(x <= cut + collar) & (x + h <= new + 2e-8)].copy()
    b = q[
        (x >= cut - collar)
        & (x + direction - h >= -2e-8)
        & (x + direction + h <= new + 2e-8)
    ].copy()
    b[:, axis] += direction
    if mirror:
        b[:, 1 - axis] = other_extent - b[:, 1 - axis]
        b[:, 2] *= -1.0
    return splice(a, b)


def cuts(q, axis, L):
    xs = q[:, axis]
    w = 0.12 + np.abs(np.sin(2 * q[:, 2]))
    test = np.arange(0.55, L - 0.25, 0.29)
    cost = (np.maximum(0, 0.68 - abs(test[:, None] - xs)) * w).sum(1)
    keep = []
    for i in np.argsort(cost, kind="stable"):
        if all(abs(test[i] - t) > max(1.3, 0.19 * L) for t in keep):
            keep.append(test[i])
        if len(keep) == 3:
            break
    return [*keep, L / 2]


@njit(cache=True)
def slot_clear(q, x, y, a, L):
    c, s = math.cos(a), math.sin(a)
    h = 0.5 * (abs(c) + abs(s))
    clearance = min(x - h, y - h, L - x - h, L - y - h)
    for j in range(len(q)):
        dx = x - q[j, 0]
        dy = y - q[j, 1]
        if dx * dx + dy * dy > 2.09:
            continue
        u, v = math.cos(q[j, 2]), math.sin(q[j, 2])
        rhs = 0.5 * (1.0 + abs(c * u + s * v) + abs(c * v - s * u))
        d = max(
            abs(c * dx + s * dy),
            abs(c * dy - s * dx),
            abs(u * dx + v * dy),
            abs(u * dy - v * dx),
        )
        clearance = min(clearance, d - rhs)
    return clearance


@njit(cache=True)
def insert_slots(q, L, max_deficit=0.025):
    out = np.empty((len(q) + 2, 3))
    out[: len(q)] = q
    n = len(q)
    for _ in range(2):
        best = -max_deficit
        xx = yy = aa = 0.0
        for j in range(n):
            a = out[j, 2]
            c, s = math.cos(a), math.sin(a)
            for p, r in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                x = out[j, 0] + p * c - r * s
                y = out[j, 1] + p * s + r * c
                if min(x, y, L - x, L - y) < 0.49:
                    continue
                val = slot_clear(out[:n], x, y, a, L)
                if val > best + 1e-9:
                    best = val
                    xx = x
                    yy = y
                    aa = a
        if best <= -max_deficit + 1e-9:
            break
        out[n, 0] = xx
        out[n, 1] = yy
        out[n, 2] = aa
        n += 1
    return out[:n]


def best_axis(q, axis, L, d, other, wide):
    trials = []
    for c in cuts(q, axis, L):
        for collar in (0.72, 2.1) if wide else (1.25,):
            p = axis_cut(q, axis, L, d, c, collar, False, other)
            trials.append(p)
    for mirror in (False, True):
        trials.append(axis_cut(q, axis, L, d, L / 2, L, mirror, other))
    trials.sort(key=lambda p: -len(p))
    # Different first cuts can tie in count and expose different second faults.
    winners = []
    seen = set()
    for p in trials:
        key = (
            len(p),
            round(float(p[:, 1 - axis].sum()), 4),
            round(float(p[:, axis].sum()), 4),
        )
        if key in seen:
            continue
        seen.add(key)
        winners.append(p)
        if len(winners) == (4 if wide else 2):
            break
    return winners


def worker(job):
    n, q, bounds, wide = job
    L = side(q)
    k = math.isqrt(n)
    out = {}
    seeds = {}
    for d in (-1, 1):
        kk = k + d
        ns = [kk * kk + (n - k * k) + d * dm for dm in (0, 1, 2)]
        ns = [m for m in ns if eligible(m) and math.isqrt(m) == kk]
        if not ns or max(bounds[m] for m in ns) < L + d - 0.035:
            continue
        for axis in (0, 1):
            for p in best_axis(q, axis, L, d, L, wide):
                for v in best_axis(p, 1 - axis, L, d, L + d, False):
                    # A count may spill into a nearby eligible remainder.
                    use = [
                        m
                        for m in range(max(2, len(v) - 2), min(1000, len(v)) + 1)
                        if eligible(m) and math.isqrt(m) == kk
                    ]
                    for m in sorted(set(ns + use)):
                        if m > len(v) or m < len(v) - 5:
                            continue
                        h = 0.5 * (abs(np.cos(v[:, 2])) + abs(np.sin(v[:, 2])))
                        order = (
                            np.argsort(
                                np.max(v[:, :2] + h[:, None], axis=1), kind="stable"
                            )
                            if m < len(v)
                            else slice(None)
                        )
                        sub = v[order][:m]
                        retain(out, sub, bounds)
                        if side(sub) < bounds[m] + 0.012 and m in ns and m not in seeds:
                            seeds[m] = sub
                if wide and p is not None:
                    best = best_axis(p, 1 - axis, L, d, L + d, False)[0]
                    if any(
                        len(best) < m <= len(best) + 2 and bounds[m] > L + d - 0.018
                        for m in ns
                    ):
                        enlarged = insert_slots(best, L + d)
                        for m in ns:
                            if len(best) < m <= len(enlarged) and m not in seeds:
                                seeds[m] = enlarged[:m].copy()
    for m in sorted(seeds, key=lambda j: bounds[j] - side(seeds[j]), reverse=True)[
        : 2 if wide else 1
    ]:
        retain(out, compact(seeds[m], bounds[m], steps=52, lp=wide), bounds)
    return {j: q for j, (_, q) in out.items()}
