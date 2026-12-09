"""Join two rectangular motifs at an internal corner between two upright panels.

At L=k+f split the integer width as a+b=k and height as c+d=k.
Catalog crops of original packings in (a+f) by (c+f) rectangles. For the
opposite corner query the complementary (b+f) by (d+f) rectangle. A prefix
sum counts units wholly contained in every crop, simultaneously. The joined
motifs can touch only at their facing tips. An exact SAT interval sweep gives
the smallest feasible L for each tested pair of frozen motifs.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7

try:
    from .diagonal_join_v8 import _required
    from .mosaic_v8 import _transform, splice
except ImportError:
    from diagonal_join_v8 import _required
    from mosaic_v8 import _transform, splice


@njit(cache=True)
def _catalog(xh, yh, starts, f, height_fraction=None):
    fy = f if height_fraction is None else height_fraction
    count = np.zeros((32, 32, 2), np.int64)
    index = np.full((32, 32, 2), -1, np.int64)
    floor = np.full((32, 32, 2), 2.0)
    contact = np.full((32, 32), 10, np.int64)
    for idx in range(len(starts) - 1):
        tab = np.zeros((32, 32), np.int64)
        topx = np.zeros((32, 32))
        topy = np.zeros((32, 32))
        for j in range(starts[idx], starts[idx + 1]):
            a = max(0, math.ceil(xh[j] - f - 1e-9))
            c = max(0, math.ceil(yh[j] - fy - 1e-9))
            if a < 32 and c < 32:
                tab[a, c] += 1
                topx[a, c] = max(topx[a, c], xh[j])
                topy[a, c] = max(topy[a, c], yh[j])
        available = starts[idx + 1] - starts[idx]
        for a in range(1, 32):
            # Even the complete donor cannot beat an a*c panel past this limit.
            # The previous row of the prefix sum covers at least this many cells.
            for c in range(1, min(32, 1 + (available - 1) // a)):
                tip = tab[a, c]
                tab[a, c] += tab[a - 1, c] + tab[a, c - 1] - tab[a - 1, c - 1]
                topx[a, c] = max(topx[a, c], topx[a - 1, c], topx[a, c - 1])
                topy[a, c] = max(topy[a, c], topy[a - 1, c], topy[a, c - 1])
                n = tab[a, c]
                if n <= a * c:
                    continue
                lb = max(0.0, topx[a, c] - a, topy[a, c] - c)
                if n > count[a, c, 0] or (
                    n == count[a, c, 0] and lb < floor[a, c, 0] - 1e-8
                ):
                    index[a, c, 0], count[a, c, 0], floor[a, c, 0] = idx, n, lb
                if n > count[a, c, 1] or (
                    n == count[a, c, 1]
                    and (
                        tip < contact[a, c]
                        or (tip == contact[a, c] and lb < floor[a, c, 1] - 1e-8)
                    )
                ):
                    index[a, c, 1], count[a, c, 1], floor[a, c, 1] = idx, n, lb
                    contact[a, c] = tip
    return index, count, floor


def _panel(width, height):
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))


def _load(file):
    global poses, starts, high, bounds
    layouts, bounds = v7._read_submission(file, keep=range(1, 1001))
    entries = []
    for p in layouts.values():
        if np.max(abs(np.sin(2 * p.angles))) < 0.001:
            continue
        raw = np.column_stack((p.xs, p.ys, p.angles))
        for t in range(8):
            q = _transform(raw, p.side_length, t)
            radius = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
            q[:, :2] -= np.min(q[:, :2] - radius[:, None], axis=0)
            entries.append(q)
    starts = np.cumsum([0] + [len(q) for q in entries])
    poses = np.vstack(entries)
    rad = 0.5 * (abs(np.cos(poses[:, 2])) + abs(np.sin(poses[:, 2])))
    high = poses[:, :2] + rad[:, None]


def _search(f, catalog=None):
    index, cnt, lb = catalog if catalog is not None else _catalog(high[:, 0], high[:, 1], starts, f)
    wins = {}

    @lru_cache(maxsize=4096)
    def crop(idx, a, c):
        sl = slice(starts[idx], starts[idx + 1])
        mask = (high[sl, 0] <= a + f + 1e-9) & (high[sl, 1] <= c + f + 1e-9)
        q = poses[sl][mask].copy()
        tip = q.copy()
        tip[:, :2] = [a + f, c + f] - q[:, :2]
        rad = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
        return q, tip[np.all(tip[:, :2] - rad[:, None] <= 2 * f + 1e-7, axis=1)]

    def bound(n):
        return wins[n].side_length if n in wins else bounds[n]

    for k in range(4, 32):
        for a in range(1, k // 2 + 1):
            b = k - a
            for c in range(1, k):
                d = k - c
                for j in (0, 1):
                    ii = index[a, c, j]
                    if ii < 0 or j and ii == index[a, c, 0]:
                        continue
                    for l in (0, 1):
                        jj = index[b, d, l]
                        if jj < 0 or l and jj == index[b, d, 0]:
                            continue
                        full = cnt[a, c, j] + cnt[b, d, l] + a * d + b * c
                        n = min(full, 1000)
                        lower = max(lb[a, c, j], lb[b, d, l])
                        if k + lower >= bound(n) - 2e-7:
                            continue
                        A, ta = crop(ii, a, c)
                        B, tb = crop(jj, b, d)
                        side = k + 2 * f - _required(ta, tb, 2 * f - lower) + 3e-10
                        for match, L in ((False, side), (True, k + lower + 3e-10)):
                            if L >= bound(n) - 2e-7:
                                continue
                            other = B.copy()
                            other[:, :2] = L - other[:, :2]
                            joined = (
                                splice(A, other) if match else np.vstack((A, other))
                            )
                            total = min(len(joined) + a * d + b * c, 1000)
                            if L >= bound(total) - 2e-7:
                                continue
                            bottom = _panel(b, c)
                            bottom[:, 0] = L - bottom[:, 0]
                            top = _panel(a, d)
                            top[:, 1] = L - top[:, 1]
                            trial = np.vstack((joined, bottom, top))[:total]
                            p = v7._certify(v7._packing(trial))
                            if p is not None and p.side_length < bound(total) - 1e-8:
                                p.source = "rectangular diagonal join"
                                wins[total] = p
    return wins


@njit(cache=True)
def optimistic_chain_surplus(counts):
    """Upper bound within this crop catalogue when every pair of tips can overlap."""
    dp = np.full((32, 32), -10000, np.int64)
    dp[0, 0] = 0
    for a in range(1, 32):
        for c in range(1, 32):
            for i in range(1, a + 1):
                for j in range(1, c + 1):
                    gain = max(0, counts[i, j, 0] - i * j)
                    dp[a, c] = max(dp[a, c], dp[a - i, c - j] + gain)
    result = np.empty(32, np.int64)
    for k in range(32):
        result[k] = dp[k, k]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--ceiling",
        action="store_true",
        help="Print the optimistic maximum phase at side k+0.9998",
    )
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.ceiling:
        _load(args.baseline)
        _, counts, _ = _catalog(high[:, 0], high[:, 1], starts, 0.9998)
        cap = optimistic_chain_surplus(counts)
        for k in range(10, 32):
            print(k, int(cap[k]), f"{cap[k] / (2 * k + 1):.6f}")
        return
    if args.out is None:
        ap.error("--out is required for a search")
    wins = {}
    fs = (
        0.52,
        0.56,
        0.59,
        0.62,
        0.65,
        0.68,
        0.71,
        0.74,
        0.77,
        0.80,
        0.83,
        0.86,
        0.89,
        0.92,
        0.94,
        0.96,
        0.98,
        0.9998,
    )
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_load, initargs=(args.baseline,)
    ) as pool:
        for f, group in zip(fs, pool.map(_search, fs), strict=True):
            for n, p in group.items():
                if n not in wins or p.side_length < wins[n].side_length:
                    wins[n] = p
            print(f, len(group), len(wins), flush=True)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )


if __name__ == "__main__":
    main()
