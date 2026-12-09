"""Global oblique settling and angle changes after deleting load-bearing clusters.

In a coordinate frame with axis e, keep each perpendicular coordinate fixed.
The container clips the center to one interval. Any already placed square
removes another open interval, obtained from all four SAT inequalities. The
leftmost admissible center gives an exact one-particle move in that direction.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7
from src.contact_lp import refine
from src.v8.mosaic_v8 import splice

from .common import BASE, WORK, certified, dump, encode, identity, poses, safe
from .contacts import solve
from .pinwheel import lanes


@njit(cache=True)
def limits(A, B, low, high):
    if abs(A) < 1e-12:
        if B < low - 1e-10 or B > high + 1e-10:
            return 1e6, -1e6
        return -1e6, 1e6
    x, y = (low - B) / A, (high - B) / A
    return min(x, y), max(x, y)


@njit(cache=True)
def settle(q, L, phi, turn, perp_shift, order_skew=0.0):
    ex, ey = math.cos(phi), math.sin(phi)
    u = q[:, 0] * ex + q[:, 1] * ey
    vs = q[:, 1] * ex - q[:, 0] * ey + perp_shift
    order = np.argsort(u + order_skew * vs)
    out = np.empty_like(q)
    n = 0
    saved_u = np.empty(len(q))
    saved_v = np.empty(len(q))
    cs = np.empty((len(q), 2))
    lo = np.empty(len(q))
    hi = np.empty(len(q))
    for orig in order:
        v = vs[orig]
        theta = q[orig, 2]
        best = 1e8
        winning = 0.0
        pos = 0.0
        for variant in range(3 if turn else 1):
            t = theta + (0.0 if variant == 0 else turn if variant == 1 else -turn)
            c, s = math.cos(t), math.sin(t)
            h = 0.5 * (abs(c) + abs(s))
            l1, h1 = limits(ex, -ey * v, h, L - h)
            l2, h2 = limits(ey, ex * v, h, L - h)
            start = max(l1, l2)
            end = min(h1, h2)
            if start > end + 1e-10:
                continue
            count = 0
            for j in range(n):
                dv = v - saved_v[j]
                if abs(dv) > 1.415:
                    continue
                C, S = cs[j]
                support = 0.5 * (1 + abs(c * C + s * S) + abs(s * C - c * S))
                left, right = -1e6, 1e6
                for nx, ny in ((c, s), (-s, c), (C, S), (-S, C)):
                    a = nx * ex + ny * ey
                    b = (-nx * ey + ny * ex) * dv
                    if abs(a) < 1e-12:
                        if abs(b) >= support - 1e-10:
                            right = -1e6
                            break
                    else:
                        x, y = (-support - b) / a, (support - b) / a
                        left = max(left, min(x, y))
                        right = min(right, max(x, y))
                if left < right - 1e-10:
                    lo[count], hi[count] = saved_u[j] + left, saved_u[j] + right
                    count += 1
            for a in np.argsort(lo[:count]):
                if start <= lo[a] + 1e-10:
                    break
                start = max(start, hi[a])
            reach = (
                start
                + 0.5 * (abs(ex * c + ey * s) + abs(ey * c - ex * s))
                + 0.002 * abs(t - theta)
            )
            if start <= end + 1e-10 and reach < best - 1e-10:
                best, winning, pos = reach, t, start
        if best < 1e8:
            out[n, 0] = ex * pos - ey * v
            out[n, 1] = ey * pos + ex * v
            out[n, 2] = winning
            saved_u[n] = pos
            saved_v[n] = v
            cs[n, 0] = math.cos(winning)
            cs[n, 1] = math.sin(winning)
            n += 1
    return out[:n]


def _global(job):
    k, f, donors = job
    L = k + f - 2.5e-6
    fitted = []
    for p in donors:
        q = poses(p)
        if p.side_length <= L:
            fitted.append(q)
    best = max(fitted, key=len) if fitted else np.empty((0, 3))
    for idx, p in enumerate(donors):
        q = poses(p)
        shift = L - p.side_length
        phases = np.array([0.5, 0.0]) if idx % 2 else np.array([1.0, 0.5])
        for mode in range(3):
            work = q.copy()
            if mode == 0:
                work[:, :2] += shift * phases
            elif mode == 1:
                work[:, :2] += shift * (q[:, :2] > p.side_length * 0.5)
            else:
                work[:, :2] += shift * q[:, :2] / p.side_length
            for phi in (0.0, np.pi / 2, np.pi + 0.115, np.pi * 1.5 - 0.115):
                x = settle(work, L, phi, (0.035 if mode == 2 else 0.0), 0.0)
                if len(x) + k * 2 < len(best):
                    continue
                merged = splice(best, x) if len(best) else x
                if len(merged) >= len(best):
                    best = merged
    for theta in (0.10, 0.24, 0.46, 0.66):
        q = lanes(L, theta, best, 4, 0.5)
        if len(q) > len(best):
            best = q
    return k, f, best


def _small(job):
    parent, neighbors = job
    n = parent.n
    rng = np.random.default_rng(190141 + n)
    best = poses(parent)
    limit = parent.side_length
    beam = [(limit, best)]
    for start in range(28 if n < 91 else 14):
        donor = neighbors[start % len(neighbors)]
        q = poses(donor)
        L = donor.side_length
        if start % 4 == 0:
            L, q = beam[int(rng.integers(len(beam)))]
        elif len(q) > n:
            # Excise a short path of closely touching squares, then let rows slip.
            dist, idx = cKDTree(q[:, :2]).query(q[:, :2], k=min(7, len(q)))
            center = np.argmin(dist[:, -1] + rng.uniform(-0.6, 0.6, len(q)))
            removed = idx[center, : len(q) - n]
            q = np.delete(q, removed, axis=0)
        for j in range(9):
            theta = rng.choice(q[:, 2])
            phi = (j % 4) * np.pi / 2 + (
                0.0 if j % 3 == 0 else theta if j % 3 == 1 else rng.uniform(-0.42, 0.42)
            )
            x = settle(
                q,
                L + 0.004,
                phi,
                0.0 if j % 3 == 0 else rng.choice([0.025, 0.075, 0.16]),
                0.0,
                rng.uniform(-0.07, 0.07),
            )
            if len(x) != n:
                continue
            x, span = safe(x)
            size = max(span)
            if size <= L + 0.0001:
                q, L = x, size
        if L < limit + 0.04 and all(abs(L - s) > 1e-6 for s, _ in beam):
            beam.append((L, q))
            beam.sort(key=lambda e: e[0])
            del beam[4:]
    for L, q in beam[:3]:
        if L > limit + 0.018:
            continue
        q, L = solve(q, rng)
        p = refine(v7._packing(q), steps=18, seed=3981 + n)
        if p is not None and p.side_length < L:
            q = poses(p)
        q, span = safe(q)
        if max(span) < limit - 1e-9:
            best, limit = q, max(span)
    return n, (limit, best) if limit < parent.side_length - 1e-9 else None


def main():
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mode", choices=("screen", "global", "small"), required=True)
    args = ap.parse_args()
    identity(args.baseline)
    layouts, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    out = {}
    logs = []
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "small":
            jobs = [
                (layouts[n], [layouts[m] for m in range(n, n + 6)])
                for n in range(10, 181)
                if math.isqrt(n) ** 2 != n
            ]
            for n, p in pool.map(_small, jobs):
                if p is not None:
                    out[n] = p
        else:
            fs = (
                (0.9998,)
                if args.mode == "screen"
                else (0.56, 0.68, 0.765, 0.825, 0.875, 0.915, 0.95, 0.975, 0.99)
            )
            jobs = []
            for f in fs:
                for k in range(10, 32):
                    L = k + f - 2.5e-6
                    eligible = [
                        p
                        for n, p in layouts.items()
                        if k * k - 2 * k <= n <= min(1000, (k + 2) ** 2)
                        and np.max(abs(np.sin(2 * p.angles))) > 1e-5
                    ]
                    below = sorted(
                        (p for p in eligible if p.side_length <= L), key=lambda p: -p.n
                    )
                    above = sorted(
                        (p for p in eligible if p.side_length > L),
                        key=lambda p: p.side_length,
                    )
                    donors = (
                        below[:3]
                        + above[:9]
                        + above[9:22:3]
                        + [layouts[min(1000, (k + 1) ** 2)]]
                    )
                    jobs.append((k, f, donors))
            for k, f, q in pool.map(_global, jobs):
                if args.mode == "screen":
                    raw, W = encode(q)
                    r = certified((len(q), raw, W))
                    if r["L"] > k + 0.9998:
                        raise ValueError("Oversized rolling screen")
                    logs.append(
                        ["transport", k, len(q), r["L"], (len(q) - k * k) / (2 * k + 1)]
                    )
                for n in range(min(1000, len(q)), max(k * k, len(q) - 4), -1):
                    t, span = safe(q[:n])
                    if max(span) < min(bounds[n], out.get(n, (np.inf,))[0]) - 1e-9:
                        out[n] = max(span), t
    dump(WORK / ("rolling-" + args.mode + ".npz"), {"roll_" + args.mode: out})
    if logs:
        (WORK / "rolling-phase.json").write_text(json.dumps(logs), encoding="utf8")
    print("Oblique settling", args.mode, len(out), "wins", flush=True)


if __name__ == "__main__":
    main()
