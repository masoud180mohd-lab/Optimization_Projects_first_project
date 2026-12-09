"""Cross two independently cropped tilted domains and let their shoulders interlock.

A 2-D prefix count indexes movable rectangular windows cut from v10 motifs.
The second matrix records the *actual* limiting extent of each window. Joining
two complementary samples leaves a facing pair of staircase tips. A collar
admits their facing vertices into the opposite shoulder before full compaction.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numba import njit

from src.v8.mosaic_v8 import _transform, splice
from src.v8.rect_join_v8 import _panel

from .common import eligible, read, retain, side
from .quench import compact

FRACTIONS = (
    0.64,
    0.688,
    0.706,
    0.778,
    0.797,
    0.822,
    0.858,
    0.891,
    0.916,
    0.941,
    0.959,
    0.977,
    0.992,
)


@njit(cache=True)
def capture(q, x0, y0):
    h = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    p = q[(q[:, 0] - h >= x0 - 2e-8) & (q[:, 1] - h >= y0 - 2e-8)].copy()
    p[:, 0] -= x0
    p[:, 1] -= y0
    return p


@njit(cache=True)
def update(p, idx, tables, levels, codes, fs):
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    for fi in range(len(fs)):
        f = fs[fi]
        num = np.zeros((32, 32), np.int32)
        X = np.zeros((32, 32))
        Y = np.zeros((32, 32))
        for j in range(len(p)):
            x, y = p[j, 0] + h[j], p[j, 1] + h[j]
            a = max(1, math.ceil(x - f - 1e-9))
            b = max(1, math.ceil(y - f - 1e-9))
            if a > 31 or b > 31:
                continue
            num[a, b] += 1
            X[a, b] = max(X[a, b], x)
            Y[a, b] = max(Y[a, b], y)
        for a in range(1, 32):
            for b in range(1, min(32, 1 + (len(p) - 1) // a)):
                num[a, b] += num[a - 1, b] + num[a, b - 1] - num[a - 1, b - 1]
                X[a, b] = max(X[a, b], X[a - 1, b], X[a, b - 1])
                Y[a, b] = max(Y[a, b], Y[a - 1, b], Y[a, b - 1])
                count = num[a, b]
                if count <= a * b:
                    continue
                ht = max(X[a, b] - a, Y[a, b] - b)
                if count > tables[fi, a, b] or (
                    count == tables[fi, a, b] and ht < levels[fi, a, b] - 1e-8
                ):
                    tables[fi, a, b] = count
                    levels[fi, a, b] = ht
                    codes[fi, a, b] = idx


@lru_cache(maxsize=1)
def build():
    best, bounds = read()
    entries = []
    fs = np.array(FRACTIONS)
    tables = np.zeros((len(fs), 32, 32), dtype=np.int32)
    levels = np.ones_like(tables, dtype=float)
    codes = np.full_like(tables, -1)
    picked = set()
    for n in sorted(best, reverse=True):
        k = math.isqrt(n)
        L = bounds[n]
        key = (k, round((L - k) * 150))
        if not eligible(n) or L - k > 0.99999 or key in picked:
            continue
        picked.add(key)
        for t in range(8):
            q = _transform(best[n], L, t)
            rad = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
            low = q[:, :2] - rad[:, None]
            # Translate the lower crop edges to genuine unit-support events.
            # Offset crops can use internal registers absent at the donor walls.
            for px, py in ((0.0, 0.0), (1.15, 0.0), (0.0, 1.55), (2.2, 1.2)):
                x = float(
                    np.min(low[:, 0][low[:, 0] >= px - 0.0000001], initial=math.inf)
                )
                y = float(
                    np.min(low[:, 1][low[:, 1] >= py - 0.0000001], initial=math.inf)
                )
                if not math.isfinite(x + y):
                    continue
                sub = capture(q, x, y)
                if len(sub) < 4:
                    continue
                update(sub, len(entries), tables, levels, codes, fs)
                entries.append((n, t, x, y))
    return best, bounds, tables, levels, codes, entries


def worker(job):
    _, k, bounds = job
    best, old, T, levels, ids, archive = build()

    @lru_cache(maxsize=256)
    def crop(index, a, c, fi):
        n, t, x, y = archive[index]
        q = capture(_transform(best[n], old[n], t), x, y)
        h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
        return q[
            (q[:, 0] + h <= a + FRACTIONS[fi] + 1e-9)
            & (q[:, 1] + h <= c + FRACTIONS[fi] + 1e-9)
        ]

    plans = {}
    for a in range(1, k // 2 + 1):
        for c in range(1, k):
            b, d = k - a, k - c
            for fi in range(len(FRACTIONS)):
                for fj in range(max(0, fi - 2), min(len(FRACTIONS), fi + 3)):
                    i, j = ids[fi, a, c], ids[fj, b, d]
                    if i < 0 or j < 0:
                        continue
                    n = int(T[fi, a, c] + T[fj, b, d] + a * d + b * c)
                    if not eligible(n) or math.isqrt(n) != k:
                        continue
                    target = k + max(levels[fi, a, c], levels[fj, b, d]) + 0.000001
                    if target > bounds[n] + 0.032:
                        continue
                    row = (target, int(i), int(j), a, c, fi, fj)
                    pool = plans.setdefault(n, {})
                    key = (int(i), int(j), a, c)
                    if key not in pool or row < pool[key]:
                        pool[key] = row
    out = {}
    seeds = {}
    for n, table in plans.items():
        for L, i, j, a, c, fi, fj in sorted(table.values())[:20]:
            b, d = k - a, k - c
            A = crop(i, a, c, fi)
            B = crop(j, b, d, fj)
            if len(A) + len(B) + a * d + b * c != n:
                continue
            bottom = _panel(b, c)
            top = _panel(a, d)
            for delta in (0.0, 0.022):
                u = min(L, bounds[n] - 0.001) - delta
                bot = bottom.copy()
                bot[:, 0] = u - bot[:, 0]
                cap = top.copy()
                cap[:, 1] = u - cap[:, 1]
                second = B.copy()
                second[:, :2] = u - second[:, :2]
                joined = splice(A, second)
                if len(joined) == len(A) + len(B):
                    full = np.vstack((joined, bot, cap))
                    if side(full) < bounds[n]:
                        retain(out, full, bounds)
                p = np.vstack((A, second, bot, cap))
                # Local collar stress distinguishes tips of equal bounding size.
                from src.v8.shrink_relax_v8 import neighbor_pairs

                from .quench import smooth_energy

                cost = smooth_energy(p, u, neighbor_pairs(p[:, :2], 1.45), 0.0001)[0]
                rank = u + 2.4 * math.sqrt(cost)
                beam = seeds.setdefault(n, [])
                if rank > bounds[n] + 0.07 or any(
                    abs(rank - v) < 0.000001 for v, _, _ in beam
                ):
                    continue
                beam.append((rank, u, p))
                beam.sort(key=lambda x: x[0])
                del beam[2:]
    for n, beam in seeds.items():
        for _, L, p in beam:
            from .quench import quench_box

            q = quench_box(p, L, 175, 0.00015)
            retain(out, compact(q, bounds[n], steps=125), bounds)
    return {n: p for n, (_, p) in out.items()}
