"""Screen feasible pinwheel counts, then sweep tighter containers."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

from src.v8 import rect_join_v8 as rect
from src.v9.bricks import _lanes, _phase

from .common import BASE, WORK, certified, dump, encode, identity, retain
from .pinwheel import search

FRACTIONS = (
    0.49,
    0.56,
    0.62,
    0.675,
    0.7072,
    0.75,
    0.80,
    0.8285,
    0.86,
    0.89,
    0.92,
    0.945,
    0.97,
    0.985,
    0.995,
    0.9998,
)


@njit(cache=True)
def oblique(W, H):
    if min(W, H) <= 1.0000001:
        return np.empty((0, 3))
    best = np.empty((0, 3))
    for i in range(1, 41):
        t = i * math.pi / 82
        n, v = _phase(W, H, t)
        if n > len(best):
            best = _lanes(W, H, t, v, 0.5, 0, 0)
    return best


def windmill(L, cache):
    k = math.floor(L)
    f = L - k
    options = [0.0, f * 0.5, f, (1 + f) * 0.5, 0.35, 0.72, 0.90, 0.985]
    widths = sorted(
        {
            round(j + u, 9)
            for j in range(1, math.ceil(L / 2))
            for u in options
            if 1 <= j + u <= (L - 1) / 2
        }
    )
    # Cyclically stagger all four cuts. Opposite arms may have unequal thickness.
    result = []
    for w in widths:
        for h in widths:
            if h < w:
                continue
            A = cache(round(L - w, 9), h)
            B = cache(round(L - h, 9), w)
            cx, cy = round(L - 2 * w, 9), round(L - 2 * h, 9)
            core = cache(cx, cy)
            N = 2 * (len(A) + len(B)) + len(core)
            if not result or N > result[0]:
                result = [N, (w, h, A, B, core)]
    _, (w, h, A, B, core) = result
    right = B.copy()
    right[:, :2] = np.column_stack((L - B[:, 1], B[:, 0]))
    top = A.copy()
    top[:, :2] = L - A[:, :2]
    left = right.copy()
    left[:, :2] = L - right[:, :2]
    C = core.copy()
    C[:, :2] += [w, h]
    return np.vstack((A, right, top, left, C))


def rectangles():
    @lru_cache(maxsize=256)
    def table(x, y):
        return rect._catalog(rect.high[:, 0], rect.high[:, 1], rect.starts, x, y)[0][
            :, :, 0
        ]

    @lru_cache(maxsize=12000)
    def tile(W, H):
        a, c = math.floor(W + 1e-10), math.floor(H + 1e-10)
        q = rect._panel(a, c)
        if a == 0 or c == 0:
            return q
        ix = table(round(W - a, 7), round(H - c, 7))[a, c]
        if ix >= 0:
            sl = slice(rect.starts[ix], rect.starts[ix + 1])
            p = rect.poses[sl][np.all(rect.high[sl] <= [W + 1e-9, H + 1e-9], axis=1)]
            if len(p) > len(q):
                q = p
        p = oblique(W, H)
        return p if len(p) > len(q) else q

    return tile


def _job(job):
    k, f, screen = job
    L = k + f - 2.5e-6
    return (
        k,
        f,
        [
            (name, search(L, gr, screen))
            for name, gr in (("sliding", False), ("graded", True))
        ],
    )


def _record(k, f, items, groups, screen, bounds, logs):
    for name, q in items:
        n = len(q)
        if screen:
            raw, W = encode(q)
            r = certified((n, raw, W))
            if r["L"] > k + 0.9998:
                raise ValueError((name, k, r["L"]))
            logs.append([name, k, n, r["L"], (n - k * k) / (2 * k + 1)])
        # Removing top-right extremes can beat smaller cases on both axes.
        h = (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2]))) / 2
        order = np.argsort(np.max(q[:, :2] + h[:, None], axis=1), kind="stable")
        for size in range(min(n, 1000), max(79, k * k - 1, n - 2 * k - 1), -1):
            if size < 80:
                break
            crop = q[order[:size]]
            span = (crop[:, :2] + h[order[:size], None]).max(0) - (
                crop[:, :2] - h[order[:size], None]
            ).min(0)
            if max(span) < bounds[size] - 1e-8:
                retain(groups[name], size, crop, bounds[size] - 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--screen", action="store_true")
    args = ap.parse_args()
    identity(args.baseline)
    WORK.mkdir(exist_ok=True)
    rect._load(args.baseline)
    sizes = range(10, 32) if args.screen else range(9, 32)
    fs = (0.9998,) if args.screen else FRACTIONS
    groups = {name: {} for name in ("sliding", "graded", "windmill")}
    logs = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(k, f, args.screen) for f in fs for k in sizes]
        futures = pool.map(_job, jobs)
        for f in fs:
            cache = rectangles()
            for k in sizes:
                L = k + f - 2.5e-6
                q = windmill(L, cache)
                _record(k, f, [("windmill", q)], groups, args.screen, rect.bounds, logs)
            cache.cache_clear()
            for _ in sizes:
                k, frac, items = next(futures)
                _record(k, frac, items, groups, args.screen, rect.bounds, logs)
            print(
                "Global fraction",
                f,
                {name: len(values) for name, values in groups.items()},
                flush=True,
            )
    dump(WORK / ("screen.npz" if args.screen else "global.npz"), groups)
    if args.screen:
        (WORK / "phase.json").write_text(json.dumps(logs), encoding="utf8")
        print("Certified phase", max(logs, key=lambda v: v[-1]), flush=True)


if __name__ == "__main__":
    main()
