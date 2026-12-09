"""Small square topologies made of a rectangular insertion and two tilted domains."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src import shrink_relax_v7 as v7
from src.contact_lp import refine
from src.v8.mosaic_v8 import splice

from .bricks import normalize, save
from .catalog import records
from .relax import add_sites, continuous, perturb

TARGETS = (
    11,
    18,
    19,
    *range(26, 30),
    *range(38, 42),
    *range(51, 56),
    *range(65, 72),
    *range(82, 90),
)


def lattice(L, t, shift):
    h = math.ceil(L) + 2
    xx, yy = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1))
    xy = np.column_stack((xx.ravel(), yy.ravel())) + shift
    c, s = math.cos(t), math.sin(t)
    xy = xy @ np.array([[c, s], [-s, c]]) + L / 2
    rad = 0.5 * (abs(c) + abs(s))
    xy = xy[np.all((xy >= rad) & (xy <= L - rad), axis=1)]
    return np.column_stack((xy, np.full(len(xy), t)))


def _worker(job):
    inc, bricks, trials = job
    n = inc.n
    L = inc.side_length
    rng = np.random.default_rng(9719 + 65537 * n)
    parent = np.column_stack((inc.xs, inc.ys, inc.angles))
    best = inc
    finalists = []
    for i in range(trials):
        if i % 5 == 0:
            q = perturb(parent, rng, 2 + i % 2)
        else:
            if bricks:
                anchor, span = normalize(bricks[rng.integers(len(bricks))])
                anchor[:, :2] += (L - span) * rng.integers(2, size=2)
            else:
                anchor = parent[: max(1, n // 3)].copy()
            angles = rng.uniform(0.07, 0.65, 2) * np.array([-1, 1])
            A = lattice(L, angles[0], rng.uniform(-0.5, 0.5, 2))
            B = lattice(L, angles[1], rng.uniform(-0.5, 0.5, 2))
            # Pick a stepped interface; splice resolves contacts across its two sides.
            lo = rng.uniform(0.25, 0.7) * L
            A = A[A[:, 0] + 0.35 * A[:, 1] <= lo + 0.18 * L]
            B = B[B[:, 0] + 0.35 * B[:, 1] >= lo - 0.18 * L]
            q = splice(anchor, splice(A, B))
            q = add_sites(q, n, np.array([L, L]), rng)
            if i % 3 == 0:
                q = perturb(q, rng, 3)
        pose, span = continuous(q, 0, 0, rng, deep=True, soften=i % 2 == 0)
        p = v7._packing(pose)
        if p.side_length < best.side_length + 0.012:
            finalists.append(p)
        if p.side_length < best.side_length:
            best = p
    for p in sorted(finalists, key=lambda x: x.side_length)[:3]:
        result = refine(p, steps=25, seed=9719)
        if result is not None and result.side_length < best.side_length:
            best = result
    if best.side_length < inc.side_length - 1e-9:
        p = v7._certify(best)
        if p is not None:
            return {f"defect_{n}": np.column_stack((p.xs, p.ys, p.angles))}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--library", type=Path, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    targets = [n for n in range(10, 121) if math.isqrt(n) ** 2 != n]
    ps, _ = v7._read_submission(args.baseline, keep=targets)
    poolbricks = [
        (q, normalize(q)[1]) for _, q in records(args.library) if len(q) <= 95
    ]
    jobs = []
    for n in targets:
        fit = [
            q
            for q, span in poolbricks
            if 0.12 * n < len(q) < 0.75 * n and max(span) < ps[n].side_length
        ]
        if len(fit) > 160:
            fit = fit[:: math.ceil(len(fit) / 160)]
        jobs.append((ps[n], fit, 40 if n in TARGETS else 6))
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(_worker, jobs):
            results.update(group)
    save(args.out, results)
    print("Small-n defect winners", len(results), flush=True)


if __name__ == "__main__":
    main()
