"""Tighten competitive v8 rectangular crops at several widths before joining them."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.v8 import rect_join_v8 as rect

from .bricks import normalize, safe, save
from .relax import continuous, polish


def jobs():
    best = {}
    for f in (0.555, 0.67, 0.735, 0.79, 0.85, 0.91, 0.96, 0.9998):
        index, counts, _ = rect._catalog(
            rect.high[:, 0], rect.high[:, 1], rect.starts, f
        )
        for a in range(2, 11):
            for c in range(a + 1, 25):
                j, n = index[a, c, 0], counts[a, c, 0]
                if j < 0 or n > 240:
                    continue
                sl = slice(rect.starts[j], rect.starts[j + 1])
                mask = np.all(rect.high[sl] <= [a + f + 1e-9, c + f + 1e-9], axis=1)
                q, span = normalize(rect.poses[sl][mask])
                key = (a, c, n)
                side = max(span - [a, c])
                if key not in best or side < best[key][0]:
                    best[key] = side, q
    # Split evenly across widths, favoring high surplus per total integer span.
    result = []
    for a in range(2, 11):
        subset = [key for key in best if key[0] == a]
        subset.sort(key=lambda t: (-(t[2] - t[0] * t[1]) / (t[0] + t[1]), t))
        result.extend((key, best[key]) for key in subset[:32])
    return result


def worker(job):
    (a, c, n), (initial, q) = job
    rng = np.random.default_rng(9937 + 1009 * a + 37 * c + n)
    best, bound = polish(q, a, c, rng, 15)
    # The second start releases a row of contacts under an aspect-ratio change.
    start = q.copy()
    start[:, 0] *= 1.018
    start[:, 1] /= 1.018
    trial, span = continuous(start, a, c, rng)
    if max(span - [a, c]) < bound + 0.028:
        trial, value = polish(trial, a, c, rng, 10)
        if value < bound:
            best, bound = trial, value
    if bound < initial - 2e-7:
        return {f"trim_{a}_{c}_{n}": safe(best)[0]}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    rect._load(args.baseline)
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(worker, jobs(), chunksize=2):
            out.update(result)
    save(args.out, out)
    print("Tightened crop witnesses", len(out), flush=True)


if __name__ == "__main__":
    main()
