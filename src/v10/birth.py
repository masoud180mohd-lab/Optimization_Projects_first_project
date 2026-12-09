"""Grow a new square in a measured hole and release the squares bordering it."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7
from src.contact_lp import refine
from src.v8.shrink_relax_v8 import _relax

from .common import BASE, WORK, dump, identity, poses, safe
from .contacts import solve
from .continuation import fixed_box
from .surgery import TARGETS


@njit(cache=True)
def capacity(q, p, near, L):
    x, y, phi = p
    c, s = math.cos(phi), math.sin(phi)
    size = min(1.12, 2 * min(x, y, L - x, L - y) / (abs(c) + abs(s)))
    for j in near:
        if j >= len(q):
            continue
        dx, dy = x - q[j, 0], y - q[j, 1]
        a, b = math.cos(q[j, 2]), math.sin(q[j, 2])
        cross = abs(a * c + b * s) + abs(a * s - b * c)
        own = 2 * max(abs(dx * c + dy * s), abs(dy * c - dx * s)) - cross
        other = (2 * max(abs(dx * a + dy * b), abs(dy * a - dx * b)) - 1) / cross
        size = min(size, max(own, other))
    return size


@njit(cache=True)
def values(q, sites, neighbors, L):
    result = np.zeros(len(sites))
    for i in range(len(sites)):
        result[i] = capacity(q, sites[i], neighbors[i], L)
    return result


def sites(q, L, rng, count):
    grid = np.arange(0.38, L - 0.3, 0.32)
    xx, yy = np.meshgrid(grid, grid)
    xy = np.column_stack((xx.ravel(), yy.ravel())) + rng.uniform(
        -0.1, 0.1, (xx.size, 2)
    )
    tree = cKDTree(q[:, :2])
    # At maximal tested side 1.12, all possibly limiting particles lie inside
    # radius 1.51. Use a radius query even in atypically crowded start states.
    lists = tree.query_ball_point(xy, 1.55)
    pad = max(1, max(map(len, lists)))
    ids = np.full((len(xy), pad), len(q), np.int32)
    for i, row in enumerate(lists):
        ids[i, : len(row)] = row
    best = np.full(len(xy), -1e6)
    angle = np.zeros(len(xy))
    for a in (0.0, 0.12, 0.29, 0.48, np.pi / 4, -0.14, -0.34, -0.57):
        pts = np.column_stack((xy, np.full(len(xy), a)))
        r = values(q, pts, ids, L)
        better = r > best
        best[better] = r[better]
        angle[better] = a
    result = []
    for i in np.argsort(-best):
        pt = np.array([*xy[i], angle[i]])
        if any(np.linalg.norm(pt[:2] - v[:2]) < 0.82 for _, v in result):
            continue
        close = np.array(tree.query_ball_point(pt[:2], 2.25), dtype=np.int32)
        val = capacity(q, pt, close, L)
        for step in (0.095, 0.04, 0.017, 0.007):
            for _ in range(3):
                prev = val
                for d in range(3):
                    for sign in (-1, 1):
                        trial = pt.copy()
                        trial[d] += sign * step
                        new = capacity(q, trial, close, L)
                        if new > val + 1e-8:
                            pt, val = trial, new
                if val == prev:
                    break
        result.append((val, pt))
        if len(result) == count:
            break
    return sorted(result, key=lambda e: -e[0])


def worker(job):
    n, lim, donors = job
    rng = np.random.default_rng(1723477 + n)
    best = None
    small = n <= 180
    for did, p in enumerate(donors):
        m = n - len(p.xs)
        q0 = poses(p)
        D = p.side_length
        if not 0 < m <= 2:
            continue
        for it in range(2 if small else 1):
            target = (
                min(lim - 0.003, D + max(0.016, 0.94 * (lim - D)))
                if lim > D + 0.006
                else lim - 0.008
            )
            q = q0.copy()
            h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
            if it == 0:
                q[:, :2] = (q[:, :2] - 0.5 * D) * (
                    (target - 1) / (D - 1)
                ) + 0.5 * target
            else:
                q[:, :2] += (target - D) * (q[:, :2] > D / 2)
            q[:, :2] = np.clip(q[:, :2], h[:, None], target - h[:, None])
            holes = sites(q, target, rng, (9 if n in TARGETS else 5) if small else 4)
            for j, (room, pt) in enumerate(holes):
                seed = np.vstack((q, pt))
                if m == 2:
                    other = next(
                        (v for _, v in holes if np.linalg.norm(v[:2] - pt[:2]) > 1.35),
                        None,
                    )
                    if other is None:
                        continue
                    seed = np.vstack((seed, other))
                seed[:, :2] -= target / 2
                sizes = np.ones(n)
                distance = np.linalg.norm(seed[: len(q), :2] - seed[-1, :2], axis=1)
                nearby = np.argsort(distance)[: 3 + j % 6]
                for newborn, neighbor, shape, steps in (
                    (max(0.30, min(0.75, room)), 0.88, 0.97, 115),
                    (0.80, 0.91, 1.0, 150),
                    (0.94, 0.97, 1.0, 170),
                    (1.0, 1.0, 1.0, 260),
                ):
                    sizes[-m:] = newborn
                    if j % 2:
                        sizes[nearby] = neighbor
                    seed = fixed_box(seed, target, sizes, shape, steps, 1)
                z = np.r_[seed.ravel(), target]
                for pr, eps, steps in (
                    (0.035, 0.0003, 150),
                    (0.002, 0.00003, 180),
                    (0.00008, 0.000002, 210),
                ):
                    z = _relax(z, n, pr, eps, steps)
                trial, span = safe(z[:-1].reshape(-1, 3))
                if max(span) > lim + 0.018:
                    continue
                if small:
                    trial, L = solve(trial, rng)
                    final = refine(v7._packing(trial), steps=16, seed=n + 113)
                    if final is not None and final.side_length < L:
                        trial = poses(final)
                trial, span = safe(trial)
                if max(span) < lim - 1e-9:
                    best, lim = trial, max(span)
    return n, None if best is None else (lim, best)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    identity(args.baseline)
    ps, b = v7._read_submission(args.baseline, keep=range(1, 1001))
    sizes = {n for n in range(10, 181) if math.isqrt(n) ** 2 != n}
    for k in range(13, 32):
        ls = [
            n
            for n in range(k * k + 1, min(1000, (k + 1) ** 2 - 1) + 1)
            if b[n] >= k + 0.9998
        ]
        sizes.update(ls[:2])
    jobs = [(n, b[n], [ps[n - 1], ps[n - 2]]) for n in sorted(sizes)]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (n, res) in enumerate(pool.map(worker, jobs)):
            if res is not None:
                out[n] = res
            if (i + 1) % 45 == 0:
                print(
                    "Hole growth", i + 1, "of", len(jobs), len(out), "wins", flush=True
                )
    dump(WORK / "birth.npz", {"birth": out})


if __name__ == "__main__":
    main()
