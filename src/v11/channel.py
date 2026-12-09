"""Continuous first-contact placement along a diagonal staircase channel.

A state is a chain of independently turned squares. For a trial transverse
coordinate and bearing, intersect the four separating-axis slabs of every
rail or active predecessor with the longitudinal line. Jump to the end of a
forbidden interval until the first feasible center is found. Each beam retains
several distinct contact configurations at the same cardinality.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src.v8.mosaic_v8 import splice

from .common import eligible, retain, side
from .quench import compact

ROOT = math.sqrt(2.0)


@njit(cache=True)
def exclusion(z, c, s, t0, z0, u, v):
    rhs = 0.5 * (1 + abs(c * u + s * v) + abs(c * v - s * u))
    lo = -1e5
    hi = 1e5
    for ax, ay in ((c, s), (-s, c), (u, v), (-v, u)):
        A = (ax - ay) / ROOT
        B = (ax + ay) * (z - z0) / ROOT
        if abs(A) < 1e-12:
            if abs(B) >= rhs - 1e-10:
                return 1.0, 0.0
        else:
            p = (-rhs - B) / A
            r = (rhs - B) / A
            lo = max(lo, min(p, r))
            hi = min(hi, max(p, r))
    return t0 + lo, t0 + hi


@njit(cache=True)
def intervals(L, rail, options):
    m = len(options)
    n = len(rail)
    starts = np.empty((m, n))
    ends = np.empty((m, n))
    count = np.zeros(m, np.int64)
    bounds = np.empty((m, 2))
    for j in range(m):
        z, c, s = options[j]
        h = 0.5 * (abs(c) + abs(s))
        bounds[j, 0] = max(ROOT * h - z, z - ROOT * (L - h))
        bounds[j, 1] = -bounds[j, 0]
        lower = np.empty(n)
        upper = np.empty(n)
        num = 0
        for x, y, a in rail:
            T = (x - y) / ROOT
            Z = (x + y) / ROOT
            if abs(z - Z) > 1.415:
                continue
            l, r = exclusion(z, c, s, T, Z, math.cos(a), math.sin(a))
            if r > l + 1e-9:
                lower[num] = l
                upper[num] = r
                num += 1
        for i in np.argsort(lower[:num]):
            k = count[j]
            if k and lower[i] < ends[j, k - 1] - 1e-9:
                ends[j, k - 1] = max(ends[j, k - 1], upper[i])
            else:
                starts[j, k] = lower[i]
                ends[j, k] = upper[i]
                count[j] += 1
    return starts, ends, count, bounds


@njit(cache=True)
def beam(L, rail, opts, width):
    starts, ends, counts, box = intervals(L, rail, opts)
    maxdepth = math.ceil(8 * L)
    states = np.zeros((width, maxdepth, 2))
    alive = 1
    m = len(opts)
    winner = np.empty((0, 3))
    for depth in range(maxdepth):
        keys = np.full((width * m), np.inf)
        candidates = np.zeros(width * m)
        for b in range(alive):
            for j in range(m):
                z, c, s = opts[j]
                t = (
                    box[j, 0]
                    if depth == 0
                    else max(box[j, 0], states[b, depth - 1, 0] + 1e-7)
                )
                cap = box[j, 1]
                while t <= cap + 1e-10:
                    first = t
                    # Merged open intervals; touching their endpoints is allowed.
                    k = np.searchsorted(ends[j, : counts[j]], t + 1e-9)
                    if k < counts[j] and starts[j, k] < t - 1e-9:
                        t = ends[j, k]
                    for h in range(depth - 1, -1, -1):
                        T = states[b, h, 0]
                        if t - T > 1.415:
                            break
                        u = int(states[b, h, 1])
                        Z, C, S = opts[u]
                        if abs(z - Z) > 1.415:
                            continue
                        lo, hi = exclusion(z, c, s, T, Z, C, S)
                        if lo + 1e-9 < t < hi - 1e-9:
                            t = hi
                    if t <= first + 1e-11:
                        break
                if t <= cap + 1e-10:
                    i = b * m + j
                    candidates[i] = t
                    # Penalize longitudinal space still occupied by the tail.
                    keys[i] = t + 0.16 * (abs(c - s) + abs(c + s)) / ROOT
        chosen = np.empty(width, np.int64)
        kept = 0
        for i in np.argsort(keys):
            if not np.isfinite(keys[i]):
                break
            dup = False
            j = i % m
            for l in range(kept):
                u = chosen[l]
                if (
                    abs(candidates[u] - candidates[i]) < 0.034
                    and abs(opts[j, 0] - opts[u % m, 0]) < 0.09
                    and abs(opts[j, 1] - opts[u % m, 1]) < 0.075
                ):
                    dup = True
                    break
            if dup:
                continue
            chosen[kept] = i
            kept += 1
            if kept == width:
                break
        if kept == 0:
            break
        nxt = states.copy()
        for b in range(kept):
            i = chosen[b]
            nxt[b, :depth] = states[i // m, :depth]
            nxt[b, depth, 0] = candidates[i]
            nxt[b, depth, 1] = i % m
        alive = kept
        states = nxt
        winner = np.empty((depth + 1, 3))
        for h in range(depth + 1):
            t = states[0, h, 0]
            z, c, s = opts[int(states[0, h, 1])]
            winner[h, 0] = (z + t) / ROOT
            winner[h, 1] = (z - t) / ROOT
            winner[h, 2] = math.atan2(s, c)
    return np.vstack((rail, winner))


def worker(job):
    from .fault_dp import rails

    _, k, bounds = job
    ns = [n for n in range(max(30, k * k + 1), min(1001, (k + 1) ** 2)) if eligible(n)]
    out = {}
    seeds = {}
    for f in (
        0.675,
        0.69,
        0.702,
        0.774,
        0.793,
        0.811,
        0.819,
        0.88,
        0.924,
        0.955,
        0.986,
    ):
        L = k + f
        for gap in (0, 1, 2, 3):
            a = k - gap // 2
            d = k - (gap + 1) // 2
            rail = rails(L, a, d)
            # Only corner staircase boundary cells can constrain this channel.
            low = a / ROOT
            high = (2 * L - d) / ROOT
            angles = np.array(
                [
                    0.0,
                    0.11,
                    0.245,
                    math.atan(1 / 3),
                    math.atan(0.45),
                    0.56,
                    0.68,
                    math.pi / 4,
                ]
            )
            angles = np.unique(np.r_[angles, -angles])
            z = np.linspace(low, high, max(3, int((high - low) * 8) + 1))
            opts = np.array(
                [(zz, math.cos(t), math.sin(t)) for zz in z for t in angles]
            )
            p = beam(L, rail, opts, 14)
            x, y = np.meshgrid(np.arange(k) + 0.5, np.arange(k) + 0.5)
            caps = np.column_stack((x.ravel(), y.ravel(), np.zeros(k * k)))
            cap = caps[caps[:, 0] + caps[:, 1] < k * 0.80]
            cap[:, 0] = L - cap[:, 0]
            caps = np.vstack(
                (cap, np.column_stack((L - cap[:, 0], L - cap[:, 1], cap[:, 2])))
            )
            p = splice(p, caps)
            for n in ns:
                if not len(p) - 2 <= n <= len(p) or bounds[n] < L - 0.014:
                    continue
                sub = p[:n]
                retain(out, sub, bounds)
                if side(sub) < seeds.get(n, (math.inf, None))[0]:
                    seeds[n] = side(sub), sub
    for n, (_, p) in seeds.items():
        retain(out, compact(p, bounds[n], steps=130), bounds)
    return {n: p for n, (_, p) in out.items()}
