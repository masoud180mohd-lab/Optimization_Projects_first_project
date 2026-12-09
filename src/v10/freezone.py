"""Shifted contact meshes with independent three-degree-of-freedom seam bands."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7
from src.v8.contact_tiles_v8 import _step

from .common import BASE, WORK, dump, identity, poses, safe


def zone(q, rings):
    xy = q[:, :2]
    i, j = cKDTree(xy).query_pairs(1.46, output_type="ndarray").T
    free = abs(np.sin(2 * q[:, 2])) > 1e-6
    d = abs(xy[i] - xy[j])
    deviation = abs(d - np.rint(d))
    seam = (deviation.max(1) > 0.07) & (d.max(1) < 1.12) & (d.min(1) < 0.89)
    free[i[seam]] = True
    free[j[seam]] = True
    for _ in range(rings):
        touched = free[i] | free[j]
        free[i[touched]] = True
        free[j[touched]] = True
    return free


def polish(p, cycles=1, time_limit=None):
    rng = np.random.default_rng(100037 + p.n)
    best = p
    for _ in range(cycles):
        for r, tile, trust in (
            (2, 3.0, 0.045),
            (3, 5.0, 0.022),
            (4, 7.0, 0.009),
            (2, 2.0, 0.0035),
            (4, 4.0, 0.04),
            (3, 3.5, 0.012),
        ):
            q = poses(best)
            delta = _step(best, trust, tile, rng, zone(q, r), time_limit=time_limit)
            if delta is None:
                continue
            for alpha in (1.0, 0.5, 0.2, 0.08, 0.032):
                trial = v7._packing(q + alpha * delta)
                if trial.side_length < best.side_length - 2e-10:
                    best = trial
                    break
    return best


def worker(p):
    q = polish(p)
    w, span = safe(poses(q))
    if max(span) < p.side_length - 1e-9:
        return p.n, (max(span), w)
    return p.n, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    identity(args.baseline)
    ps, _ = v7._read_submission(args.baseline, keep=range(151, 1001))
    inputs = [p for p in ps.values() if np.max(abs(np.sin(2 * p.angles))) > 1e-6]
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (n, pair) in enumerate(pool.map(worker, inputs)):
            if pair is not None:
                results[n] = pair
            if (i + 1) % 70 == 0:
                print(
                    "Free-zone LP",
                    i + 1,
                    "of",
                    len(inputs),
                    "wins",
                    len(results),
                    flush=True,
                )
    dump(WORK / "freezone.npz", {"freezone": results})


if __name__ == "__main__":
    main()
