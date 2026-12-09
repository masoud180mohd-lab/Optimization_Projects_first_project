"""Finite rectangular rows with independently chosen vertical phases and bearings.

A period T repeats a square in its own column. For a pair of columns, intersect
the four open SAT exclusion intervals in horizontal displacement for every
relevant vertical image. Placing the next column beyond the largest forbidden
right endpoint is sufficient. A DP then minimizes width for each count and
last phase. Non-neighbor columns are separated by at least sqrt(2).
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from .bricks import safe, save


@njit(cache=True)
def _spacing(t, u, dy, T):
    c, s = math.cos(t), math.sin(t)
    e, g = math.cos(u), math.sin(u)
    support = 0.5 * (1 + abs(c * e + s * g) + abs(c * g - s * e))
    right = math.sqrt(0.5) + 3e-9
    for image in range(-2, 3):
        y = dy + image * T
        if abs(y) > 1.415:
            continue
        lo, hi = -2.0, 2.0
        for nx, ny in ((c, s), (-s, c), (e, g), (-g, e)):
            if abs(nx) < 1e-12:
                if abs(ny * y) >= support - 1e-11:
                    lo, hi = 1.0, 0.0
                    break
            else:
                a, b = (-support - ny * y) / nx, (support - ny * y) / nx
                lo = max(lo, min(a, b))
                hi = min(hi, max(a, b))
        if lo < hi - 1e-10:
            right = max(right, hi + 3e-9)
    return right


@njit(cache=True)
def _solve(W, H, m, t, Q, mode, anchor):
    T = (1 + 3e-9) / math.cos(t)
    angles = np.full(m, t)
    if mode == 1:
        angles[m // 2 :] = -t
    if mode == 2:
        angles[0] = 0.0
        angles[-1] = 0.0
    if mode == 3:
        angles[0] = t / 2
        angles[-1] = t / 2
    if mode == 4:
        angles[::2] = -t
    rad = 0.5 * (np.abs(np.cos(angles)) + np.abs(np.sin(angles)))
    ys = np.zeros((m, Q))
    counts = np.zeros((m, Q), np.int64)
    low = 10000
    for i in range(m):
        for j in range(Q):
            y = anchor + j * T / Q
            y += math.ceil((rad[i] - y) / T - 1e-11) * T
            ys[i, j] = y
            count = max(0, 1 + math.floor((H - rad[i] - y) / T + 1e-10))
            counts[i, j] = count
            low = min(low, count)
    counts -= low
    spread = np.max(counts)
    rng = 1 + m * spread
    dp = np.full((Q, rng), 1e9)
    via = np.full((m, Q, rng), -1, np.int16)
    steps = np.zeros((m, Q))
    for j in range(Q):
        dp[j, counts[0, j]] = rad[0]
    for i in range(1, m):
        for d in range(Q):
            steps[i, d] = _spacing(angles[i - 1], angles[i], d * T / Q, T)
        nxt = np.full_like(dp, 1e9)
        for j in range(Q):
            for prev in range(Q):
                dx = steps[i, (j - prev) % Q]
                for v in range(1 + i * spread):
                    x = dp[prev, v] + dx
                    newv = v + counts[i, j]
                    if x < nxt[j, newv]:
                        nxt[j, newv] = x
                        via[i, j, newv] = prev
        dp = nxt
    for v in range(rng - 1, -1, -1):
        end = np.argmin(dp[:, v])
        if dp[end, v] + rad[-1] > W:
            continue
        total = v + m * low
        q = np.empty((total, 3))
        used = 0
        x = dp[end, v]
        left = v
        for i in range(m - 1, -1, -1):
            h = counts[i, end]
            for r in range(low + h):
                q[used, 0], q[used, 1], q[used, 2] = x, ys[i, end] + r * T, angles[i]
                used += 1
            if i:
                prev = via[i, end, left]
                x -= steps[i, (end - prev) % Q]
                left -= h
                end = prev
        return q
    return np.empty((0, 3))


@njit(cache=True)
def _find(a, c, f):
    W, H = a + f - 2e-6, c + f - 2e-6
    best = np.empty((0, 3))
    m = a + 1
    t0 = math.atan2(1.0, m) + math.acos(W / math.hypot(m, 1))
    for Q in (16, 24, 33):
        for d in range(1, Q // 2):
            t = 0.5 * math.asin(2 * d / Q)
            if t < t0 - 0.10 or t > t0 + 0.20:
                continue
            h = 0.5 * (math.cos(t) + math.sin(t))
            for mode in (0, 1, 2, 3, 4):
                for anchor in (h, H - h, 0.5):
                    q = _solve(W, H, m, t, Q, mode, anchor)
                    if len(q) > len(best):
                        best = q
    return best


def _job(a):
    records = {}
    for c in range(a + 1, 32):
        for idx, f in enumerate((0.9998, 0.97, 0.91, 0.82, 0.70)):
            q = _find(a, c, f)
            if len(q) <= a * c:
                continue
            q, span = safe(q)
            if max(span - [a, c]) <= f:
                records[f"columns_{a}_{c}_{idx}"] = q
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for entry in pool.map(_job, range(2, 13)):
            out.update(entry)
    save(args.out, out)
    print("Independently staggered bricks", len(out), flush=True)


if __name__ == "__main__":
    main()
