"""Optimize the common diagonal shift, allowing up to two tip-square removals.

For each cross-tip pair, the four SAT overlap inequalities intersect in an open
interval of container side L. Contacts change only at the interval endpoints.
At each tested endpoint a vertex cover of size at most two is found by branching
only on the endpoints of an uncovered conflict edge.
"""

from __future__ import annotations

import argparse
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.v8 import rect_join_v8 as rect

from .bricks import save
from .catalog import load
from .cutjoin import _tips
from .overhang import panel_extents


@njit(cache=True)
def shortlist(tips, floors, idx, bounds):
    K = 8
    ranks = np.full((1001, K), 1e6)
    rows = np.full((1001, K, 5), -1, np.int32)
    levels = np.full((1001, K), np.inf)
    for k in range(4, 32):
        for a in range(1, k // 2 + 1):
            b = k - a
            for c in range(1, k):
                d = k - c
                for s1 in range(1, 1 + a + c):
                    for m1 in range(2):
                        j = idx[a, c, s1, m1]
                        if j < 0:
                            continue
                        for s2 in range(1, 1 + b + d):
                            n = k * k + s1 + s2
                            if n > 1002:
                                continue
                            for m2 in range(2):
                                i = idx[b, d, s2, m2]
                                if i < 0:
                                    continue
                                floor = max(floors[a, c, s1, m1], floors[b, d, s2, m2])
                                level = k + floor + 3e-8
                                if level >= bounds[min(n, 1000)] - 5e-8:
                                    continue
                                score = level + 0.20 * max(
                                    0.0, tips[a, c, s1, m1] + tips[b, d, s2, m2] - floor
                                )
                                g = min(n, 1000)
                                w = np.argmax(ranks[g])
                                if score >= ranks[g, w] - 1e-10:
                                    continue
                                same = False
                                for z in range(K):
                                    r = rows[g, z]
                                    if (
                                        r[0] == j
                                        and r[1] == i
                                        and r[2] == k
                                        and r[3] == a
                                        and r[4] == c
                                    ):
                                        same = True
                                        break
                                if same:
                                    continue
                                ranks[g, w] = score
                                levels[g, w] = level
                                rows[g, w, 0] = j
                                rows[g, w, 1] = i
                                rows[g, w, 2] = k
                                rows[g, w, 3] = a
                                rows[g, w, 4] = c
    return rows, levels


@njit(cache=True)
def endpoints(A, B, level):
    size = len(A) * len(B)
    edge = np.zeros((size, 2), np.int32)
    limits = np.zeros((size, 2))
    trials = np.full(size + 1, 1e6)
    trials[0] = level
    count = 0
    for i in range(len(A)):
        x, y, theta = A[i]
        c, s = math.cos(theta), math.sin(theta)
        for j in range(len(B)):
            u, v, angle = B[j]
            e, g = math.cos(angle), math.sin(angle)
            support = 0.5 * (1 + abs(c * e + s * g) + abs(s * e - c * g)) + 2.2e-8
            left, right = -1e6, 1e6
            for nx, ny in ((c, s), (-s, c), (e, g), (-g, e)):
                p = nx * (x + u) + ny * (y + v)
                w = nx + ny
                if abs(w) < 1e-13:
                    if abs(p) >= support:
                        right = -1e6
                        break
                else:
                    lo = (p - support) / w
                    hi = (p + support) / w
                    left = max(left, min(lo, hi))
                    right = min(right, max(lo, hi))
            if right <= max(left, level):
                continue
            limits[count, 0] = left
            limits[count, 1] = right
            edge[count, 0] = i
            edge[count, 1] = len(A) + j
            count += 1
            trials[count] = right + 5e-10
    best = np.full(3, np.inf)
    erase = np.full((3, 2), -1, np.int32)
    for side in np.sort(trials[: count + 1]):
        if side >= best[0]:
            break
        active = np.flatnonzero((limits[:count, 0] < side) & (side < limits[:count, 1]))
        if len(active) == 0:
            best[0] = side
            continue
        z = active[0]
        for first in edge[z]:
            second_edge = -1
            for q in active:
                if edge[q, 0] != first and edge[q, 1] != first:
                    second_edge = q
                    break
            if second_edge < 0:
                if side < best[1]:
                    best[1] = side
                    erase[1, 0] = first
                continue
            if side >= best[2]:
                continue
            for other in edge[second_edge]:
                ok = True
                for q in active:
                    i, j = edge[q]
                    if first != i and first != j and other != i and other != j:
                        ok = False
                        break
                if ok:
                    best[2] = side
                    erase[2, 0] = first
                    erase[2, 1] = other
                    break
    return best, erase


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--library", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--overhang",
        action="store_true",
        help="Clip motif vertices to the finite adjacent upright panels.",
    )
    args = ap.parse_args()
    load(args.baseline, args.library)
    clipped = panel_extents(rect.poses, rect.high) if args.overhang else None
    bounds = np.full(1001, np.inf)
    for n, val in rect.bounds.items():
        bounds[n] = val
    wins = {}
    for weight in (0.5, 0.25, 0.75):
        support = np.empty(len(rect.high))
        for lo in range(0, len(support), 150000):
            sl = slice(lo, lo + 150000)
            p = rect.poses[sl]
            C, S = np.cos(p[:, 2]), np.sin(p[:, 2])
            support[sl] = (
                weight * p[:, 0]
                + (1 - weight) * p[:, 1]
                + 0.5
                * (
                    abs(weight * C + (1 - weight) * S)
                    + abs((1 - weight) * C - weight * S)
                )
            )
        fractions = (
            0.5859,
            0.675,
            0.735,
            0.79,
            0.84,
            0.88,
            0.91,
            0.94,
            0.96,
            0.975,
            0.985,
            0.994,
            0.9998,
        )
        if args.overhang:
            fractions += (1.00001, 1.025, 1.065, 1.11, 1.17)
        for f in fractions:
            tips, floors, idx = _tips(
                rect.high, rect.starts, support, weight, f, clipped
            )
            rows, levels = shortlist(tips, floors, idx, bounds)

            @lru_cache(maxsize=1200)
            def crop(j, a, c, f=f):
                sl = slice(rect.starts[j], rect.starts[j + 1])
                mask = np.all(rect.high[sl] <= [a + f + 1e-9, c + f + 1e-9], axis=1)
                q = rect.poses[sl][mask]
                # Either complementary donor reaches at most its integer span + f.
                tip = np.flatnonzero(
                    np.all(
                        rect.high[sl][mask] > [a - f - 0.00001, c - f - 0.00001], axis=1
                    )
                )
                return q, tip

            for n, z in zip(*np.where(rows[:, :, 0] >= 0)):
                j, i, k, a, c = rows[n, z]
                b, d = k - a, k - c
                A, ia = crop(j, a, c)
                B, ib = crop(i, b, d)
                levels_out, erase = endpoints(A[ia], B[ib], levels[n, z])
                full = len(A) + len(B) + a * d + b * c
                for loss, (side, removed) in enumerate(zip(levels_out, erase)):
                    size = min(1000, full - loss)
                    if side >= bounds[size] - 4e-8:
                        continue
                    omitA = [ia[r] for r in removed if 0 <= r < len(ia)]
                    omitB = [ib[r - len(ia)] for r in removed if r >= len(ia)]
                    left = np.delete(A, omitA, axis=0)
                    right = np.delete(B, omitB, axis=0)
                    right[:, :2] = side - right[:, :2]
                    lower = rect._panel(b, c)
                    lower[:, 0] = side - lower[:, 0]
                    upper = rect._panel(a, d)
                    upper[:, 1] = side - upper[:, 1]
                    q = v7._packing(np.vstack((left, right, lower, upper))[:size])
                    if q.side_length >= bounds[size] - 2e-8:
                        continue
                    p = v7._certify(q)
                    if p is not None and p.side_length < bounds[size] - 1e-9:
                        bounds[size] = p.side_length
                        name = "overhang" if args.overhang else "interlock"
                        if not args.library:
                            name = "crop_" + name
                        wins[f"{name}_{size}"] = np.column_stack((p.xs, p.ys, p.angles))
            crop.cache_clear()
        print(
            "Tip interval sweep", weight, "cumulative witnesses", len(wins), flush=True
        )
    save(args.out, wins)


if __name__ == "__main__":
    main()
