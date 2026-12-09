"""Build finite columns whose internal vertical gaps vary from one square to the next.

Fix horizontal centers and orientations. Intersect each preceding square's four
SAT exclusions with the next vertical center line. Greedy filling is exact for
one new column with fixed obstacles. A beam retains alternative offsets, counts
and reflection directions so the following column can exploit different slots.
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
def _interval(t, u, dx):
    c, s = math.cos(t), math.sin(t)
    e, g = math.cos(u), math.sin(u)
    h = 0.5 * (1 + abs(c * e + s * g) + abs(c * g - s * e))
    lo, hi = -2.0, 2.0
    for nx, ny in ((c, s), (-s, c), (e, g), (-g, e)):
        if abs(ny) < 1e-12:
            if abs(nx * dx) >= h - 1e-11:
                return 1.0, 0.0
        else:
            l, r = (-h - nx * dx) / ny, (h - nx * dx) / ny
            lo = max(lo, min(l, r))
            hi = min(hi, max(l, r))
    return lo, hi


@njit(cache=True)
def _fill(prev, used, lo, hi, H, r, step, alpha, extra):
    out = np.empty(40)
    x = r + extra
    n = 0
    for j in range(used + 1):
        end = min(H - r, prev[j] + lo) if j < used else H - r
        add = max(0, 1 + math.floor((end - x) / step + 1e-10))
        if add:
            shift = alpha * (end - x - (add - 1) * step)
            for i in range(add):
                out[n] = x + shift + i * step
                n += 1
            x = out[n - 1] + step
        if j < used and lo < hi:
            x = max(x, prev[j] + hi)
    return out, n


@njit(cache=True)
def _trial(W, H, m, t, mode, wiggle):
    beam = 9
    angles = np.full(m, t)
    if mode == 1:
        angles[m // 2 :] *= -1
    if mode == 2:
        angles[0] = 0.0
        angles[-1] = 0.0
    if mode == 3:
        angles[0] = t * 0.65
        angles[-1] = t * 0.65
    radius = 0.5 * (np.cos(angles) + np.abs(np.sin(angles)))
    xs = np.linspace(radius[0], W - radius[-1], m)
    for i in range(1, m - 1):
        xs[i] += wiggle * math.sin(math.pi * i / (m - 1))
    if np.min(np.diff(xs)) < 0.707108:
        return np.empty((0, 3))
    rows = np.zeros((beam, m, 40))
    lens = np.zeros((beam, m), np.int64)
    scores = np.zeros(beam, np.int64)
    step = 1 / math.cos(angles[0]) + 2e-9
    count = 1 + math.floor((H - 2 * radius[0]) / step)
    for b in range(beam):
        n = count - int(b >= 6)
        slack = H - 2 * radius[0] - (n - 1) * step
        for j in range(n):
            rows[b, 0, j] = radius[0] + slack * ((b % 6) / 5) + j * step
        lens[b, 0] = scores[b] = n
    for i in range(1, m):
        l, h = _interval(angles[i - 1], angles[i], xs[i] - xs[i - 1])
        step = 1 / math.cos(angles[i]) + 2e-9
        cand = np.zeros((beam * 12, 40))
        ns = np.zeros(beam * 12, np.int64)
        rank = np.full(beam * 12, -1e6)
        src = np.zeros(beam * 12, np.int64)
        used = 0
        for b in range(beam):
            prev = rows[b, i - 1]
            size = lens[b, i - 1]
            rev = prev.copy()
            for j in range(size):
                rev[j] = H - prev[size - 1 - j]
            for d in range(2):
                first, last = (l, h) if d == 0 else (-h, -l)
                for alpha in (0.0, 0.5, 1.0):
                    for offset in (0.0, 0.24):
                        ps, n = _fill(
                            prev if d == 0 else rev,
                            size,
                            first,
                            last,
                            H,
                            radius[i],
                            step,
                            alpha,
                            offset,
                        )
                        for j in range(n):
                            cand[used, j] = ps[j] if d == 0 else H - ps[n - 1 - j]
                        ns[used] = n
                        src[used] = b
                        rank[used] = (
                            scores[b] + n + 0.05 * math.sin((used + 1) * 0.913 + i)
                        )
                        used += 1
        order = np.argsort(-rank)
        new = np.zeros_like(rows)
        newlen = np.zeros_like(lens)
        newscore = np.zeros_like(scores)
        seen = np.zeros(beam, np.int64)
        k = 0
        for v in order:
            key = ns[v]
            for j in range(ns[v]):
                key = (key * 131 + round(cand[v, j] * 150)) % 999999937
            if key in seen[:k]:
                continue
            seen[k] = key
            b = src[v]
            new[k] = rows[b]
            newlen[k] = lens[b]
            newscore[k] = scores[b] + ns[v]
            new[k, i] = cand[v]
            newlen[k, i] = ns[v]
            k += 1
            if k == beam:
                break
        for k2 in range(k, beam):
            new[k2] = new[0]
            newlen[k2] = newlen[0]
            newscore[k2] = newscore[0]
        rows, lens, scores = new, newlen, newscore
    b = np.argmax(scores)
    q = np.empty((scores[b], 3))
    n = 0
    for i in range(m):
        for j in range(lens[b, i]):
            q[n, 0], q[n, 1], q[n, 2] = xs[i], rows[b, i, j], angles[i]
            n += 1
    return q


def _job(a):
    result = {}
    for f in (0.9998, 0.97, 0.91):
        W = a + f - 2e-6
        m = a + 1
        t0 = math.atan2(1.0, m) + math.acos(W / math.hypot(m, 1))
        for c in range(max(a + 1, 14), 32 - a + 1):
            H = c + f - 2e-6
            best = np.empty((0, 3))
            for off in (-0.06, -0.03, -0.012, 0.00001, 0.009, 0.026, 0.05, 0.09):
                for mode in range(4):
                    for wiggle in (0.0, 0.032, -0.032):
                        q = _trial(W, H, m, t0 + off, mode, wiggle)
                        if len(q) > len(best):
                            best = q
            if len(best) > a * c:
                q, span = safe(best)
                if max(span - [a, c]) <= f:
                    result[f"stagger_{a}_{c}_{round(f * 10000)}"] = q
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(_job, range(3, 11)):
            out.update(group)
    save(args.out, out)
    print("Nonuniform finite columns", len(out), flush=True)


if __name__ == "__main__":
    main()
