"""Join opposite rectangular motifs across an exact separating line.

For a unit-sum positive normal u, let h(P)=max u.(center+corner).
Rotating the opposite motif Q by 180 degrees about the box center puts
its closest vertex at projection L-h(Q). Thus L >= h(P)+h(Q) suffices.
The catalogue retains different surpluses even when a higher-count crop
exists. For each surplus it compares a short tip with a balanced tip/box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.v8 import rect_join_v8 as rect

from .bricks import save
from .catalog import load


@njit(cache=True)
def _tips(high, starts, support, direction, f, clipped=None):
    size = (32, 32, 64, 2)
    costs = np.full(size, 1000.0)
    tips = np.full(size, 1000.0)
    floors = np.full(size, 1000.0)
    index = np.full(size, -1, np.int32)
    for j in range(len(starts) - 1):
        count = np.zeros((32, 32), np.int32)
        reach = np.zeros((32, 32))
        right = np.zeros((32, 32))
        top = np.zeros((32, 32))
        for v in range(starts[j], starts[j + 1]):
            x, y = high[v]
            a = max(1, int(np.ceil(x - f - 1e-9)))
            c = max(1, int(np.ceil(y - f - 1e-9)))
            if a >= 32 or c >= 32:
                continue
            count[a, c] += 1
            if clipped is None:
                right[a, c] = max(right[a, c], x)
                top[a, c] = max(top[a, c], y)
            else:
                # Beyond the end of each full upright panel its neighbor may
                # occupy part of the shared corner. Prefix maxima carry a
                # vertex's clipped reach to every larger eligible crop.
                cx, cy = int(np.ceil(x)), int(np.ceil(y))
                for h in range(c, min(32, max(c, cy) + 1)):
                    val = x if h >= cy else clipped[v, cy - h - 1]
                    right[a, h] = max(right[a, h], val)
                for w in range(a, min(32, max(a, cx) + 1)):
                    val = y if w >= cx else clipped[v, 2 + cx - w - 1]
                    top[w, c] = max(top[w, c], val)
            reach[a, c] = max(reach[a, c], support[v])
        total = starts[j + 1] - starts[j]
        for a in range(1, 32):
            for c in range(1, min(32, 1 + (total - 1) // a)):
                count[a, c] += count[a - 1, c] + count[a, c - 1] - count[a - 1, c - 1]
                reach[a, c] = max(reach[a, c], reach[a - 1, c], reach[a, c - 1])
                right[a, c] = max(right[a, c], right[a - 1, c], right[a, c - 1])
                top[a, c] = max(top[a, c], top[a - 1, c], top[a, c - 1])
                s = count[a, c] - a * c
                if s <= 0 or s >= 64:
                    continue
                floor = max(0.0, right[a, c] - a, top[a, c] - c)
                tip = reach[a, c] - direction * a - (1 - direction) * c
                for mode in range(2):
                    cost = (
                        tip + 1e-7 * floor
                        if mode == 0
                        else max(floor, 2 * tip) + 1e-7 * (floor + tip)
                    )
                    if cost < costs[a, c, s, mode] - 1e-11:
                        costs[a, c, s, mode] = cost
                        tips[a, c, s, mode] = tip
                        floors[a, c, s, mode] = floor
                        index[a, c, s, mode] = j
    return tips, floors, index


@njit(cache=True)
def _best(tips, floors, index, bounds):
    sides = bounds.copy()
    recipes = np.full((1001, 7), -1, np.int32)
    for k in range(4, 32):
        for a in range(1, 1 + k // 2):
            b = k - a
            for c in range(1, k):
                d = k - c
                for s1 in range(1, 1 + a + c):
                    for m1 in range(2):
                        j = index[a, c, s1, m1]
                        if j < 0:
                            continue
                        for s2 in range(1, 1 + b + d):
                            n = min(1000, k * k + s1 + s2)
                            for m2 in range(2):
                                i = index[b, d, s2, m2]
                                if i < 0:
                                    continue
                                side = (
                                    k
                                    + max(
                                        floors[a, c, s1, m1],
                                        floors[b, d, s2, m2],
                                        tips[a, c, s1, m1] + tips[b, d, s2, m2],
                                    )
                                    + 8e-9
                                )
                                if side < sides[n] - 3e-8:
                                    sides[n] = side
                                    recipes[n, 0] = j
                                    recipes[n, 1] = i
                                    recipes[n, 2] = k
                                    recipes[n, 3] = a
                                    recipes[n, 4] = c
                                    recipes[n, 5] = s1
                                    recipes[n, 6] = s2
    return sides, recipes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--library", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    load(args.baseline, args.library)
    bounds = np.full(1001, np.inf)
    for n, side in rect.bounds.items():
        bounds[n] = side
    winners = {}
    for weight in (0.5, 0.25, 0.75, 0.12, 0.88):
        support = np.empty(len(rect.high))
        for lo in range(0, len(support), 150_000):
            sl = slice(lo, lo + 150_000)
            p = rect.poses[sl]
            x, y = weight, 1 - weight
            C, S = np.cos(p[:, 2]), np.sin(p[:, 2])
            support[sl] = (
                x * p[:, 0]
                + y * p[:, 1]
                + 0.5 * (abs(x * C + y * S) + abs(y * C - x * S))
            )
        for f in (
            0.55,
            0.62,
            0.7072,
            0.7679,
            0.8285,
            0.87,
            0.91,
            0.94,
            0.97,
            0.985,
            0.9998,
        ):
            tips, floors, index = _tips(rect.high, rect.starts, support, weight, f)
            sides, recipes = _best(tips, floors, index, bounds)
            for n in np.flatnonzero(recipes[:, 0] >= 0):
                j, i, k, a, c, s1, s2 = recipes[n]
                side = sides[n]
                b, d = k - a, k - c

                def crop(j, a, c, s, f=f):
                    sl = slice(rect.starts[j], rect.starts[j + 1])
                    kept = np.all(rect.high[sl] <= [a + f + 1e-9, c + f + 1e-9], axis=1)
                    q = rect.poses[sl][kept].copy()
                    if len(q) != a * c + s:
                        raise ValueError("Wrong tip crop")
                    return q

                A = crop(j, a, c, s1)
                B = crop(i, b, d, s2)
                B[:, :2] = side - B[:, :2]
                C = rect._panel(b, c)
                C[:, 0] = side - C[:, 0]
                D = rect._panel(a, d)
                D[:, 1] = side - D[:, 1]
                p = v7._packing(np.vstack((A, B, C, D))[:n])
                if p.side_length < bounds[n] - 3e-8:
                    checked = v7._certify(p)
                    if checked is not None and checked.side_length < bounds[n] - 1e-9:
                        bounds[n] = checked.side_length
                        winners[f"{'' if args.library else 'crop_'}tipcut_{n}"] = (
                            np.column_stack((checked.xs, checked.ys, checked.angles))
                        )
        print(
            "Separating normal",
            weight,
            "cumulative witnesses",
            len(winners),
            flush=True,
        )
    save(args.out, winners)


if __name__ == "__main__":
    main()
