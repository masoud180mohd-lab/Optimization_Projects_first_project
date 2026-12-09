"""Transfer a diagonal fault period directly over one or more grid orders.

Two opposite anchored copies of the donor differ by (d,-d). This keeps the
two long staircase faces registered. Each seam can wander independently; SAT
matching then recovers the two missing upright shoulders in the enlarged box.
For negative d, first clip both copies to the new outer walls.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src.v8.mosaic_v8 import splice

from .common import eligible, retain, side
from .quench import compact


@njit(cache=True)
def clip(q, L):
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    keep = (
        (q[:, 0] >= h - 1e-9)
        & (q[:, 1] >= h - 1e-9)
        & (q[:, 0] + h <= L + 1e-9)
        & (q[:, 1] + h <= L + 1e-9)
    )
    return q[keep]


@njit(cache=True)
def shoulders(L, mode):
    k = int(L)
    p = np.empty((k * k, 3))
    n = 0
    for i in range(k):
        for j in range(k):
            if i + j >= k - 1 + mode:
                continue
            p[n, 0] = i + 0.5
            p[n, 1] = j + 0.5
            p[n, 2] = 0.0
            n += 1
    a = p[:n].copy()
    b = a.copy()
    b[:, :2] = L - b[:, :2]
    return splice(a, b)


@njit(cache=True)
def migrate(q, L, d, axis, mirror, t, collar):
    p = q.copy()
    if axis:
        p[:, 0] = L - p[:, 0]
        p[:, 2] *= -1
    a = p.copy()
    a[:, 1] += d
    b = p.copy()
    if mirror:
        temp = b[:, 0].copy()
        b[:, 0] = b[:, 1]
        b[:, 1] = temp
        b[:, 2] *= -1
    b[:, 0] += d
    A = clip(a, L + d)
    B = clip(b, L + d)
    # The new corners prefer the copy on their own side of the period.
    A = A[A[:, 0] - A[:, 1] < t + collar]
    B = B[B[:, 0] - B[:, 1] > t - collar]
    return splice(A, B)


def worker(job):
    n, q, bounds, deep = job
    k = math.isqrt(n)
    L = side(q)
    out = {}
    seeds = {}
    for d in (-5, -3, -2, -1, 1, 2, 3, 5):
        kk = k + d
        box = L + d
        if kk < 3 or kk > 31:
            continue
        lo = kk * kk + max(1, math.floor(0.02 * (2 * kk + 1)))
        hi = min(1000, kk * kk + math.ceil(0.60 * (2 * kk + 1)) - 1)
        wanted = [
            n for n in range(lo, hi + 1) if eligible(n) and bounds[n] > box - 0.012
        ]
        if not wanted:
            continue
        fill = [shoulders(box, 0), shoulders(box, -2)]
        maxsize = 0
        winner = None
        for axis in (0, 1):
            for mir in (False, True):
                for t, collar in (
                    (0.0, box * 2),
                    (-0.27 * box, 1.25),
                    (0.27 * box, 1.25),
                ):
                    b = migrate(q, L, d, axis, mir, t, collar)
                    if d < 0:
                        options = [b]
                    else:
                        options = [splice(fill[0], b), splice(b, fill[1])]
                    for p in options:
                        if len(p) > maxsize:
                            maxsize = len(p)
                            winner = p
        if winner is None:
            continue
        h = 0.5 * (abs(np.cos(winner[:, 2])) + abs(np.sin(winner[:, 2])))
        for key in (
            np.max(winner[:, :2] + h[:, None], axis=1),
            np.max(-winner[:, :2] + h[:, None], axis=1),
        ):
            order = np.argsort(key, kind="stable")
            for m in wanted:
                if maxsize - 5 <= m <= maxsize:
                    p = winner[order[:m]]
                    retain(out, p, bounds)
                    if m not in seeds and side(p) < bounds[m] + 0.006:
                        seeds[m] = p
    if deep:
        for m in sorted(seeds, key=lambda z: bounds[z] - side(seeds[z]), reverse=True)[
            :2
        ]:
            retain(out, compact(seeds[m], bounds[m], steps=85, lp=True), bounds)
    return {m: p for m, (_, p) in out.items()}
