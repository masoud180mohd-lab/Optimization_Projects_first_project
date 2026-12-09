"""Open a compact contact cluster, plant two/three angular domains, then regrow."""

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
from src.v9.vacancies import _slot

from .common import BASE, WORK, dump, identity, poses, safe
from .contacts import solve

TARGETS = {
    10,
    11,
    12,
    13,
    14,
    18,
    19,
    20,
    21,
    22,
    *range(26, 34),
    *range(38, 43),
    *range(51, 57),
    *range(66, 73),
    *range(83, 91),
    *range(103, 111),
    125,
    127,
    149,
    151,
    176,
}


def plant(q, side, n, rng, iteration):
    count = min(len(q) - 2, int(rng.integers(3, 9)))
    removed_extra = len(q) - n
    count = max(count, removed_extra + 1)
    xy = q[:, :2]
    tree = cKDTree(xy)
    degree = np.array([len(row) for row in tree.query_ball_point(xy, 1.15)])
    if iteration % 4 == 0:
        wall = np.min(np.minimum(xy, side - xy), axis=1)
        anchor = np.argmax(degree + rng.uniform(0, 2, len(q)) - 0.6 * wall)
    else:
        tilted = abs(np.sin(2 * q[:, 2]))
        anchor = np.argmax(0.25 * degree + tilted + rng.uniform(0, 3.0, len(q)))
    normal = np.array([math.cos(iteration * 0.86), math.sin(iteration * 0.86)])
    delta = xy - xy[anchor]
    priority = np.sum(delta * delta, axis=1) + (delta @ normal) ** 2 * (iteration % 4)
    ids = np.argsort(priority)[:count]
    keep = np.delete(q, ids, axis=0)
    spread = xy[ids].std(axis=0) + 0.45
    center = xy[ids].mean(axis=0)
    theta = rng.uniform(0.08, 0.73)
    bearings = np.array([-theta, theta, rng.uniform(-0.18, 0.18)])
    if iteration % 2:
        bearings = bearings[:2]
    for z in range(count - removed_extra):
        pts = rng.normal(center, 0.85 * spread, (360, 2))
        if iteration % 3 == 1:
            pts[:80] = rng.uniform(0.5, side - 0.5, (80, 2))
        # A staggered raft grows along exact unit displacements from neighboring
        # centers; a domain switch changes its candidate face normals.
        member = keep[rng.integers(len(keep), size=160)]
        a = bearings[z % len(bearings)] + (np.pi / 2) * rng.integers(4, size=160)
        pts[-160:] = (
            member[:, :2]
            + np.column_stack((np.cos(a), np.sin(a)))
            + rng.normal(0, 0.08, (160, 2))
        )
        phi = np.full(len(pts), bearings[z % len(bearings)]) + rng.normal(
            0, 0.095, len(pts)
        )
        sites = np.column_stack((np.clip(pts, 0.45, side - 0.45), phi))
        keep = np.vstack((keep, _slot(keep, sites, side)))
    return keep, count - removed_extra


def regrow(q, side, num, rng, iteration):
    n = len(q)
    q = q.copy()
    q[:, :2] -= side / 2
    z = np.r_[q.ravel(), side - 0.02]
    sizes = np.ones(n)
    aspect = rng.uniform(-0.65, 0.65) if iteration % 3 else 0.0
    for size, shape, pr, eps, steps, skew in (
        (0.52, 0.59, 0.13, 0.002, 95, aspect),
        (0.77, 0.83, 0.07, 0.0008, 120, aspect * 0.7),
        (0.94, 0.97, 0.035, 0.0003, 120, 0.0),
        (1.0, 1.0, 0.010, 0.0001, 190, 0.0),
        (1.0, 1.0, 0.00032, 0.000005, 220, 0.0),
    ):
        sizes[-num:] = size
        z = _relax(z, n, pr, eps, steps, shape, sizes, (skew, -skew))
    return safe(z[:-1].reshape(-1, 3))


def worker(job):
    inc, donors = job
    n = inc.n
    rng = np.random.default_rng(1008167 + n)
    best, L = safe(poses(inc))
    limit = inc.side_length
    beam = [(max(L), best)]
    for i in range(64 if n in TARGETS else 10):
        if i % 3 == 0:
            side, q = beam[int(rng.integers(len(beam)))]
        else:
            donor = donors[i % len(donors)]
            side = donor.side_length
            q = poses(donor)
        seed, num = plant(q, side, n, rng, i)
        q, span = regrow(seed, side, num, rng, i)
        length = max(span)
        if length < limit + 0.13 and all(abs(length - old) > 2e-6 for old, _ in beam):
            beam.append((length, q))
            beam.sort(key=lambda entry: entry[0])
            del beam[6:]
    for rank, (_, q) in enumerate(beam[: 4 if n in TARGETS else 2]):
        candidate, length = solve(q, rng, deep=rank == 0 and n in TARGETS)
        p = v7._packing(candidate)
        polished = refine(p, steps=15, seed=10007 + n + rank)
        if polished is not None and polished.side_length < length:
            candidate = poses(polished)
        candidate, span = safe(candidate)
        if max(span) < limit - 2e-10:
            best, limit = candidate, max(span)
    return n, (limit, best) if limit < inc.side_length - 1e-9 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    identity(args.baseline)
    layouts, _ = v7._read_submission(args.baseline, keep=range(10, 185))
    jobs = [
        (layouts[n], [layouts[m] for m in range(n, n + 5)])
        for n in range(10, 181)
        if math.isqrt(n) ** 2 != n
    ]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (n, p) in enumerate(pool.map(worker, jobs)):
            if p is not None:
                out[n] = p
            if (i + 1) % 30 == 0:
                print(
                    "Cluster/curvature",
                    i + 1,
                    "of",
                    len(jobs),
                    "wins",
                    len(out),
                    flush=True,
                )
    dump(WORK / "surgery.npz", {"surgery": out})


if __name__ == "__main__":
    main()
