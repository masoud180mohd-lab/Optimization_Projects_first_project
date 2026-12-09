"""Release selected neighboring packings through a changing rectangular aspect ratio."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7
from src.contact_lp import refine
from src.v8.shrink_relax_v8 import _relax

from .bricks import normalize, save
from .defects import TARGETS
from .nonlinear import solve


def _worker(job):
    inc, neighbors = job
    n = inc.n
    rng = np.random.default_rng(802723 + n)
    best = inc
    finalists = []
    for i in range(45 if n in TARGETS else 6):
        donor = neighbors[i % len(neighbors)]
        pose = np.column_stack((donor.xs, donor.ys, donor.angles))
        extra = len(pose) - n
        if extra:
            # Deleting a group sharing a contact changes the local arrangement.
            j = rng.integers(len(pose))
            if i % 2 and np.any(abs(np.sin(2 * pose[:, 2])) > 0.1):
                j = rng.choice(np.flatnonzero(abs(np.sin(2 * pose[:, 2])) > 0.1))
            ids = np.atleast_1d(cKDTree(pose[:, :2]).query(pose[j, :2], k=extra)[1])
            pose = np.delete(pose, ids, axis=0)
        q, span = normalize(pose)
        q[:, :2] -= span / 2
        z = np.r_[q.ravel(), max(span)]
        skew = rng.uniform(0.14, 0.92) * (-1 if i % 2 else 1)
        for a, pr, eps, steps, shape in (
            (skew, 0.12, 0.0012, 160, 0.88 if i % 3 else 0.58),
            (skew, 0.025, 0.0003, 130, 1.0),
            (0.5 * skew, 0.05, 0.0004, 130, 1.0),
            (0.0, 0.018, 0.00018, 180, 1.0),
            (0.0, 0.0005, 0.00001, 240, 1.0),
        ):
            z = _relax(z, n, pr, eps, steps, shape, None, (float(a), float(-a)))
        p = v7._packing(z[:-1].reshape(-1, 3))
        if p.side_length < inc.side_length + 0.05:
            finalists.append(p)
        if p.side_length < best.side_length:
            best = p
    walls = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    for rank, p in enumerate(sorted(finalists, key=lambda x: x.side_length)[:3]):
        if n <= 40 and (rank == 0 or n in TARGETS):
            pose, _ = solve(
                np.column_stack((p.xs, p.ys, p.angles)),
                p.side_length,
                walls,
                np.zeros(4),
                np.array([0.0, 1.0, 0.0, 1.0]),
                rounds=2,
                seed=n + rank,
            )
            q = v7._packing(pose)
            if q.side_length < p.side_length:
                p = q
        q = refine(p, steps=22, seed=7501)
        if q is not None and q.side_length < p.side_length:
            p = q
        if p.side_length < best.side_length:
            best = p
    if best.side_length < inc.side_length - 1e-9:
        q = v7._certify(best)
        if q is not None:
            return {f"aspect_{n}": np.column_stack((q.xs, q.ys, q.angles))}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    ps, _ = v7._read_submission(args.baseline, keep=range(10, 127))
    jobs = [
        (ps[n], [ps[m] for m in range(n, n + 6)])
        for n in range(10, 121)
        if math.isqrt(n) ** 2 != n
    ]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(_worker, jobs):
            out.update(group)
    save(args.out, out)
    print("Aspect-continuation witnesses", len(out), flush=True)


if __name__ == "__main__":
    main()
