"""Retune the fractional side while transplanting a diagonal fault between orders."""

from __future__ import annotations

import math

from .common import eligible, retain, side
from .diagonal import migrate, shoulders
from .profile_join import join
from .quench import compact, quench_box


def worker(job):
    n, q, bounds, deep = job
    k = math.isqrt(n)
    L = side(q)
    out = {}
    seeds = {}
    for jump in (-11, -8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8, 11):
        kk = k + jump
        if not 3 <= kk <= 31:
            continue
        ns = [m for m in range(kk * kk + 1, min(1001, (kk + 1) ** 2)) if eligible(m)]
        for delta in (-0.042, -0.014, 0.016):
            box = L + jump + delta
            if not kk + 0.04 < box < kk + 1.0:
                continue
            wanted = [m for m in ns if bounds[m] > box - 0.008]
            if not wanted:
                continue
            fill = shoulders(box, -1) if jump > 0 else None
            for axis in (0, 1):
                for mirror in (False, True):
                    p = migrate(q, L, jump + delta, axis, mirror, 0.0, 2 * box)
                    for eps in (0.0, 0.016) if jump > 0 else (0.0,):
                        v = join(p, fill, eps) if jump > 0 else p
                        if not len(v):
                            continue
                        for m in wanted:
                            if len(v) - 2 <= m <= len(v):
                                sub = v[:m]
                                if eps == 0:
                                    retain(out, sub, bounds)
                                merit = side(sub) + 0.5 * eps
                                if merit < seeds.get(m, (math.inf, None))[0]:
                                    seeds[m] = merit, sub
    if deep:
        pool = sorted(seeds, key=lambda m: bounds[m] - seeds[m][0], reverse=True)[:2]
        for m in pool:
            p = seeds[m][1]
            if seeds[m][0] > bounds[m] + 0.006:
                continue
            p = quench_box(p, min(side(p), bounds[m]), 95, 0.0001)
            retain(out, compact(p, bounds[m], steps=72), bounds)
    return {m: p for m, (_, p) in out.items()}
