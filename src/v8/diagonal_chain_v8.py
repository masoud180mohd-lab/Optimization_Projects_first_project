"""A rectangular-motif dynamic program with any number of interior tilted blocks.

At side k+f a sequence of diagonal boxes has integer widths a_i, heights c_i,
each summing to k, with an extra f on each dimension of each diagonal box.
Off-diagonal cells are upright integer panels. Consecutive boxes share just
one f-by-f corner. A cut line in that corner separates their square sets.
The DP maximizes sum(count_i - a_i*c_i) over widths, heights and cut lines.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7

try:
    from . import rect_join_v8 as rectangle
except ImportError:
    import rect_join_v8 as rectangle


def _cuts():
    return np.array(
        [
            (x, y, t)
            for x, y in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (0.25, 0.75), (0.75, 0.25))
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
    )


@njit(cache=True)
def _dp(weight):
    size = weight.shape[-1]
    scores = np.full((32, 32, size), -10000, np.int32)
    via = np.full((32, 32, size, 3), -1, np.int32)
    scores[0, 0, :] = 0
    for a in range(32):
        for c in range(32):
            for x in range(1, 32 - a):
                for y in range(1, 32 - c):
                    for first in range(size):
                        old = scores[a, c, first]
                        if old < 0:
                            continue
                        for last in range(size):
                            s = old + weight[x, y, first, last]
                            if s > scores[a + x, c + y, last]:
                                scores[a + x, c + y, last] = s
                                via[a + x, c + y, last, 0] = x
                                via[a + x, c + y, last, 1] = y
                                via[a + x, c + y, last, 2] = first
    return scores, via


def _cutloss(q, w, h, f, cuts, flip):
    # A square completely outside the shared corner imposes no constraint.
    # The square's minimum support along the cut normal is a safe certificate.
    xy = np.array([w, h]) - q[:, :2] if flip else q[:, :2]
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    rad = 0.5 * (abs(c) + abs(s))
    ids = np.flatnonzero(np.all(xy - rad[:, None] < f - 1e-10, axis=1))
    ux, uy = cuts[:, 0], cuts[:, 1]
    r = 0.5 * (
        abs(c[ids, None] * ux + s[ids, None] * uy)
        + abs(c[ids, None] * uy - s[ids, None] * ux)
    )
    bound = xy[ids] @ cuts[:, :2].T - r
    threshold = (1 - cuts[:, 2]) if flip else cuts[:, 2]
    bad = (bound < f * threshold - 1e-10) & (threshold > 0)
    return ids, bad


def _recipe(idx, a, c, mode, f):
    if idx < 0:
        raw = rectangle._panel(a, c)
    else:
        sl = slice(rectangle.starts[idx], rectangle.starts[idx + 1])
        mask = np.all(rectangle.high[sl] <= [a + f + 1e-9, c + f + 1e-9], axis=1)
        raw = rectangle.poses[sl][mask]
    q = raw.copy()
    radius = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
    low = np.min(q[:, :2] - radius[:, None], axis=0)
    high = np.max(q[:, :2] + radius[:, None], axis=0)
    span = high - low
    q[:, :2] -= low
    if mode & 1:
        q[:, 0] = span[0] - q[:, 0]
        q[:, 2] = -q[:, 2]
    if mode & 2:
        q[:, 1] = span[1] - q[:, 1]
        q[:, 2] = -q[:, 2]
    q[:, 2] %= math.pi / 2
    q[:, :2] += (np.array([a + f, c + f]) - span) * np.array(
        [(mode >> 2) & 1, (mode >> 3) & 1]
    )
    return q


def _search(f, catalog=None):
    ix, _counts, _ = catalog if catalog is not None else rectangle._catalog(
        rectangle.high[:, 0], rectangle.high[:, 1], rectangle.starts, f
    )
    cuts = _cuts()
    S = len(cuts)
    weight = np.full((32, 32, S, S), -10000, np.int16)
    chosen = np.full((32, 32, S, S), -1, np.int32)
    for a in range(1, 32):
        for c in range(1, 32):
            ids = set(ix[a, c])
            if min(a, c) > 1:
                ids.discard(-1)
            for idx in sorted(ids):
                for mode in range(16):
                    q = _recipe(idx, a, c, mode, f)
                    i, lower = _cutloss(q, a + f, c + f, f, cuts, False)
                    j, upper = _cutloss(q, a + f, c + f, f, cuts, True)
                    loss = lower.sum(axis=0)[:, None] + upper.sum(axis=0)[None, :]
                    common, li, uj = np.intersect1d(
                        i, j, assume_unique=True, return_indices=True
                    )
                    if len(common):
                        loss -= lower[li].astype(int).T @ upper[uj].astype(int)
                    net = len(q) - a * c - loss
                    better = net > weight[a, c]
                    weight[a, c][better] = net[better]
                    chosen[a, c][better] = (idx + 1) * 16 + mode
    scores, via = _dp(weight)
    wins = {}
    for k in range(4, 32):
        last = int(np.argmax(scores[k, k]))
        total = min(1000, k * k + int(scores[k, k, last]))
        if total <= k * k or k + f >= rectangle.bounds[total] - 1e-7:
            continue
        path = []
        x = y = k
        while x > 0:
            a, c, first = via[x, y, last]
            recipe = chosen[a, c, first, last]
            q = _recipe(recipe // 16 - 1, a, c, recipe % 16, f)
            i, low = _cutloss(q, a + f, c + f, f, cuts, False)
            j, up = _cutloss(q, a + f, c + f, f, cuts, True)
            use = np.ones(len(q), bool)
            use[i[low[:, first]]] = False
            use[j[up[:, last]]] = False
            q = q[use]
            path.append((int(a), int(c), q))
            x, y, last = x - a, y - c, first
        path.reverse()
        rows = []
        xoff = np.cumsum([0] + [a for a, c, q in path])
        yoff = np.cumsum([0] + [c for a, c, q in path])
        for i, (a, c, q) in enumerate(path):
            for j, (_, d, _) in enumerate(path):
                cell = q.copy() if i == j else rectangle._panel(a, d)
                cell[:, :2] += [xoff[i] + f * (i > j), yoff[j] + f * (i < j)]
                rows.append(cell)
        pose = np.vstack(rows)
        for n in range(k * k + 1, total + 1):
            if k + f < rectangle.bounds[n] - 1e-7:
                p = v7._certify(v7._packing(pose[:n]))
                if p is not None and p.side_length < rectangle.bounds[n] - 1e-8:
                    p.source = "diagonal motif chain"
                    wins[n] = p
    return wins


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    fs = (
        0.5356,
        0.5626,
        0.5859,
        0.61,
        0.62,
        0.65,
        0.68,
        0.7072,
        0.74,
        0.7679,
        0.80,
        0.8285,
        0.85,
        0.86799,
        0.89,
        0.91,
        0.93,
        0.95,
        0.969,
        0.982,
        0.997,
    )
    wins = {}
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=rectangle._load, initargs=(args.baseline,)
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
