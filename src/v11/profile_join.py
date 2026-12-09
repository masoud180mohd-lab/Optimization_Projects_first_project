"""Join donor staircases at non-rectangular interfaces with a soft contact collar.

For each trial tight side, rank two-sided diagonal and kinked half profiles by
their count. Bipartite SAT matching permits a bounded initial penetration,
equivalent to using smaller squares in the conflict graph. Restoring unit
size with the fixed-box quench allows neighboring rafts to interlock.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src.v8.mosaic_v8 import splice

from .common import eligible, retain, side
from .quench import compact, quench_box


@njit(cache=True)
def clipped(q, S, L, mode, eps):
    p = q.copy()
    if mode & 1:
        tmp = p[:, 0].copy()
        p[:, 0] = p[:, 1]
        p[:, 1] = tmp
        p[:, 2] *= -1
    if mode & 2:
        p[:, 0] = S - p[:, 0]
        p[:, 2] *= -1
    if mode & 4:
        p[:, 1] = S - p[:, 1]
        p[:, 2] *= -1
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    return p[(p[:, 0] + h <= L + eps) & (p[:, 1] + h <= L + eps)]


@njit(cache=True)
def join(A, B, eps):
    a = A.copy()
    b = B.copy()
    a[:, :2] /= 1 - eps
    b[:, :2] /= 1 - eps
    p = splice(a, b)
    p[:, :2] *= 1 - eps
    return p


@njit(cache=True)
def profile(q, L, slope, bend, cut, collar):
    z = q[:, 0] + slope * q[:, 1] + bend * np.abs(q[:, 1] - 0.5 * L)
    return q[z <= cut + collar]


def jobs(best, bounds):
    jobs = []
    for k in range(5, 32):
        candidates = []
        for K in range(max(3, k - 3), min(31, k + 3) + 1):
            members = [n for n in best if math.isqrt(n) == K and eligible(n)]
            members.sort(reverse=True)
            seen = set()
            for n in members:
                frac = bounds[n] - K
                if abs(frac - 1) < 1e-7:
                    continue
                key = round(frac * 60)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append((best[n], bounds[n], K))
        jobs.append((min(1000, (k + 1) ** 2 - 1), k, bounds, candidates))
    return jobs


def worker(job):
    _, k, bounds, donors = job
    ns = [n for n in range(max(30, k * k + 1), min(1001, (k + 1) ** 2)) if eligible(n)]
    if not ns:
        return {}
    fractions = sorted(
        {0.679, 0.694, 0.779, 0.798, 0.847, 0.893, 0.92, 0.949, 0.972, 0.995}
        | {round(bounds[n] - k - 0.014, 3) for n in ns if 0.53 < bounds[n] - k < 0.999}
    )
    out = {}
    bestseed = {}
    for f in fractions:
        L = k + f
        target = [n for n in ns if L < bounds[n] - 0.00001]
        if not target:
            continue
        candidates = []
        for K in range(max(3, k - 3), min(31, k + 3) + 1):
            ds = sorted(
                [x for x in donors if x[2] == K], key=lambda x: abs(x[1] - K - f)
            )
            for q, S, _ in ds[: 4 if K == k else 2]:
                for mode in (0, 2, 4, 6, 1, 3):
                    p = clipped(q, S, L, mode, 0.012)
                    if len(p) > 0.25 * k * k:
                        candidates.append(p)
        if not candidates:
            continue
        for slope, bend, offset in (
            (1.0, 0.0, 0.0),
            (0.5, 0.0, 0.08),
            (0.0, 0.75, -0.06),
            (1.0, -0.6, 0.03),
        ):
            center = (1 + slope) * 0.5 * L
            # Opposite profiles are rotated around the trial box center.
            arms = []
            for sign in (1, -1):
                t = center + sign * offset * L
                stats = []
                for idx, p in enumerate(candidates):
                    z = p[:, 0] + slope * p[:, 1] + sign * bend * abs(p[:, 1] - 0.5 * L)
                    count = np.count_nonzero(z < t)
                    # Include samples just across the seam in the tie break.
                    stats.append(
                        (
                            count + 0.47 * np.count_nonzero((z >= t) & (z < t + 0.58)),
                            idx,
                        )
                    )
                indices = sorted(stats, reverse=True)[:4]
                arms.append(
                    [
                        profile(candidates[idx], L, slope, sign * bend, t, 0.75)
                        for _, idx in indices
                    ]
                )
            for a in arms[0]:
                for src in arms[1]:
                    b = src.copy()
                    b[:, :2] = L - b[:, :2]
                    for eps in (0.0, 0.022):
                        v = join(a, b, eps)
                        possible = [n for n in target if len(v) - 2 <= n <= len(v)]
                        if not possible:
                            continue
                        h = 0.5 * (abs(np.cos(v[:, 2])) + abs(np.sin(v[:, 2])))
                        order = np.argsort(
                            np.max(v[:, :2] + h[:, None], axis=1), kind="stable"
                        )
                        for m in possible:
                            p = v[order[:m]]
                            if eps == 0:
                                retain(out, p, bounds)
                            # Rank weakly intersecting assemblies without
                            # applying global center dilation proportional to k.
                            trial = side(p) + eps * 0.35
                            if trial < bestseed.get(m, (math.inf, None))[0] - 1e-6:
                                bestseed[m] = trial, p
    for n, (_, p) in bestseed.items():
        L = min(bounds[n] - 0.0002, side(p))
        p = quench_box(p, L, 180, 8e-5)
        retain(out, compact(p, bounds[n], step=0.028, steps=145, lp=True), bounds)
    return {n: p for n, (_, p) in out.items()}
