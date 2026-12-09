"""Fixed-box inertial relaxation after symmetric defect surgery and raft bending."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from src import shrink_relax_v7 as v7
from src.contact_lp import refine
from src.v8.shrink_relax_v8 import RADIUS, SKIN, _energy, _relax, neighbor_pairs
from src.v9.vacancies import _slot

from .common import BASE, WORK, dump, identity, poses, safe
from .contacts import solve
from .surgery import TARGETS


def symmetric_start(q, order, rng):
    n = len(q)
    extra = n % order
    if extra > 1:
        return q, 1
    m = n // order
    xy = q[:, :2]
    ids = np.arange(n)
    center = np.empty((0, 3))
    if extra:
        j = np.argmin(np.sum(xy**2, axis=1))
        ids = np.delete(ids, j)
        center = np.array([[0.0, 0.0, q[j, 2]]])
    p = q[ids].copy()
    # Fold the points into one angular sector, then form equal-size clusters.
    phase = rng.uniform(-np.pi, np.pi)
    phi = (np.arctan2(p[:, 1], p[:, 0]) - phase) % (2 * np.pi)
    sector = np.floor(phi * order / (2 * np.pi))
    ang = -sector * 2 * np.pi / order
    x = p[:, 0] * np.cos(ang) - p[:, 1] * np.sin(ang)
    y = p[:, 0] * np.sin(ang) + p[:, 1] * np.cos(ang)
    folded = np.column_stack((x, y))
    seeds = folded[np.argsort(sector, kind="stable")[:m]].copy()
    for _ in range(5):
        cost = np.sum((folded[:, None] - seeds[None, :]) ** 2, axis=2)
        _, assigned = linear_sum_assignment(np.repeat(cost, order, axis=1))
        groups = assigned // order
        for j in range(m):
            seeds[j] = folded[groups == j].mean(axis=0)
    orientations = np.array(
        [np.angle(np.mean(np.exp(4j * p[groups == j, 2]))) / 4 for j in range(m)]
    )
    orbit = []
    for j in range(order):
        a = 2 * np.pi * j / order
        c, s = math.cos(a), math.sin(a)
        orbit.append(
            np.column_stack((seeds @ np.array([[c, s], [-s, c]]), orientations))
        )
    return np.vstack((*orbit, center)), order


@njit(cache=True)
def fixed_box(q, L, sizes, shape, steps, order):
    n = len(q)
    m = n // order
    z = np.empty(3 * n + 1)
    z[:-1] = q.ravel()
    z[-1] = L
    vel = np.zeros_like(z)
    dt = 0.07
    mix = 0.12
    positive = 0
    ref = q[:, :2].copy()
    pairs = neighbor_pairs(ref, RADIUS + SKIN)
    for it in range(steps):
        p = z[:-1].reshape(n, 3)
        moved = False
        for i in range(n):
            dx = p[i, 0] - ref[i, 0]
            dy = p[i, 1] - ref[i, 1]
            if dx * dx + dy * dy > SKIN * SKIN / 4:
                moved = True
                break
        if moved:
            ref = p[:, :2].copy()
            pairs = neighbor_pairs(ref, RADIUS + SKIN)
        val, g = _energy(z, n, pairs, 0.0, 0.00015, shape, sizes)
        if val < 1e-13:
            break
        force = -g
        force[-1] = 0.0
        if order > 1:
            for i in range(m):
                fx = fy = ft = 0.0
                for j in range(order):
                    a = j * 2 * math.pi / order
                    c, s = math.cos(a), math.sin(a)
                    k = 3 * (i + m * j)
                    fx += c * force[k] + s * force[k + 1]
                    fy += -s * force[k] + c * force[k + 1]
                    ft += force[k + 2]
                for j in range(order):
                    a = j * 2 * math.pi / order
                    c, s = math.cos(a), math.sin(a)
                    k = 3 * (i + m * j)
                    force[k] = (c * fx - s * fy) / order
                    force[k + 1] = (s * fx + c * fy) / order
                    force[k + 2] = ft / order
            if n % order:
                force[-4] = force[-3] = 0.0
        vel += dt * force
        if np.dot(vel, force) > 0:
            positive += 1
            vel = (1 - mix) * vel + mix * force * np.sqrt(
                np.dot(vel, vel) / max(1e-30, np.dot(force, force))
            )
            if positive > 5:
                dt = min(0.19, 1.07 * dt)
                mix *= 0.985
        else:
            vel[:] = 0.0
            dt = max(0.012, 0.5 * dt)
            mix = 0.12
            positive = 0
        dz = dt * vel
        z += dz * min(1.0, 0.06 / max(1e-12, np.max(np.abs(dz))))
    return z[:-1].reshape(n, 3)


def stress(q, L):
    xy = q[:, :2]
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    h = 0.5 * (abs(c) + abs(s))
    w = np.sum(np.maximum(abs(xy) + h[:, None] - L / 2 + 0.035, 0), axis=1)
    for i, j in neighbor_pairs(xy, 1.48):
        d = xy[i] - xy[j]
        r = 0.5 * (1 + abs(c[i] * c[j] + s[i] * s[j]) + abs(c[i] * s[j] - s[i] * c[j]))
        sep = max(
            abs(d @ [c[i], s[i]]),
            abs(d @ [-s[i], c[i]]),
            abs(d @ [c[j], s[j]]),
            abs(d @ [-s[j], c[j]]),
        )
        val = max(0.0, 0.035 + r - sep)
        w[i] += val
        w[j] += val
    return w


def worker(job):
    inc, donors = job
    n = inc.n
    rng = np.random.default_rng(867031 + n)
    best = poses(inc)
    limit = inc.side_length
    trials = 42 if n in TARGETS else 9
    beam = []
    for i in range(trials):
        donor = donors[i % len(donors)]
        D = donor.side_length
        q = poses(donor)
        q[:, :2] -= D / 2
        if len(q) > n:
            pressure = stress(q * (np.array([0.96, 0.96, 1.0])), D * 0.96)
            order = np.argsort(-pressure - rng.uniform(0, 0.2, len(q)))
            q = np.delete(q, order[: len(q) - n], axis=0)
        while len(q) < n:
            sites = np.column_stack(
                (rng.uniform(0.5, D - 0.5, (500, 2)), rng.uniform(-0.75, 0.75, 500))
            )
            base = q.copy()
            base[:, :2] += D / 2
            new = _slot(base, sites, D).copy()
            new[:2] -= D / 2
            q = np.vstack((q, new))
        if i % 3 == 0:
            # Bend a raft continuously so neighboring units acquire a fan of angles.
            u = q[:, 0].copy()
            v = q[:, 1].copy()
            curvature = rng.uniform(0.08, 0.28) * rng.choice([-1, 1])
            q[:, 0] = (1 / curvature - v) * np.sin(curvature * u)
            q[:, 1] = (
                v * np.cos(curvature * u)
                + 2 * np.sin(curvature * u / 2) ** 2 / curvature
            )
            q[:, 2] += curvature * u
        target = limit - rng.uniform(0.006, 0.068)
        q[:, :2] *= target / D
        order = 4 if n % 4 <= 1 and i % 2 == 0 else 2
        if i % 4 != 3:
            q, order = symmetric_start(q, order, rng)
        else:
            order = 1
        sizes = np.ones(n)
        m = n // order
        ids = np.arange(n) % m == rng.integers(m)
        for b, shape, factor, steps in (
            (0.62, 0.66, 1.015, 140),
            (0.85, 0.87, 1.0, 170),
            (1.0, 1.0, 1.0, 300),
            (1.0, 1.0, 1.004, 220),
        ):
            sizes[ids] = b
            q = fixed_box(q, target * factor, sizes, shape, steps, order)
        q, span = safe(q)
        L = max(span)
        if all(abs(L - x) > 1e-6 for x, _ in beam):
            beam.append((L, q))
            beam.sort(key=lambda e: e[0])
            del beam[5:]
    for L, q in beam:
        q = q.copy()
        q[:, :2] -= L / 2
        z = np.r_[q.ravel(), L]
        for pr, eps, steps in (
            (0.028, 0.0004, 210),
            (0.005, 0.00006, 240),
            (0.00006, 0.000002, 280),
        ):
            z = _relax(z, n, pr, eps, steps)
        p, box = safe(z[:-1].reshape(-1, 3))
        if max(box) > limit + 0.035:
            continue
        p, L = solve(p, rng, deep=True)
        res = refine(v7._packing(p), steps=20, seed=1931 + n)
        if res is not None and res.side_length < L:
            p = poses(res)
        p, box = safe(p)
        if max(box) < limit - 1e-9:
            best, limit = p, max(box)
    return n, (limit, best) if limit < inc.side_length - 1e-9 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    identity(args.baseline)
    ps, _ = v7._read_submission(args.baseline, keep=range(7, 185))
    jobs = [
        (ps[n], [ps[n + d] for d in (0, 1, -1, 2, -2, 3, -3, 4)])
        for n in range(10, 181)
        if math.isqrt(n) ** 2 != n
    ]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (n, p) in enumerate(pool.map(worker, jobs)):
            if p is not None:
                out[n] = p
            if (i + 1) % 50 == 0:
                print(
                    "Symmetry continuation",
                    i + 1,
                    "of",
                    len(jobs),
                    len(out),
                    "wins",
                    flush=True,
                )
    dump(WORK / "continuation.npz", {"continuation": out})


if __name__ == "__main__":
    main()
