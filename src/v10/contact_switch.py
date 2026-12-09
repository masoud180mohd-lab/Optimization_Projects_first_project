"""Allow a cluster to change separating axes in a finite rotation step.

With orientations held at their new trial values, each oriented SAT separation
is a half-plane in the translations. Near the moving cluster a bounded MILP
chooses the face instead of requiring the incumbent contact branch to survive.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7
from src.contact_lp import refine

from .common import BASE, GUARD, WORK, dump, identity, poses, safe
from .contacts import solve
from .surgery import TARGETS


def place(q, free, limit, trust, rng, nodes=20):
    p = q[:, :2]
    a = q[:, 2]
    n = len(a)
    cells = np.floor((p + rng.uniform(0, 2.5, 2)) / 2.5).astype(int)
    cells[free, 0] = -1 - np.arange(free.sum())
    _, group = np.unique(cells, axis=0, return_inverse=True)
    side_col = 2 * (int(group.max()) + 1)
    nvars = side_col + 1
    rows = []
    cols = []
    vals = []
    lo = []
    hi = []

    def constraint(columns, values, lower, upper):
        rows.extend([len(lo)] * len(columns))
        cols.extend(columns)
        vals.extend(values)
        lo.append(lower)
        hi.append(upper)

    r = (abs(np.cos(a)) + abs(np.sin(a))) * 0.5
    for i in range(n):
        for d in range(2):
            g = 2 * group[i] + d
            constraint([g], [1.0], r[i] - p[i, d], np.inf)
            constraint([g, side_col], [1.0, -1.0], -np.inf, -(p[i, d] + r[i]))
    axis = np.stack(
        (
            np.column_stack((np.cos(a), np.sin(a))),
            np.column_stack((-np.sin(a), np.cos(a))),
        ),
        axis=1,
    )
    pairs = cKDTree(p).query_pairs(
        math.sqrt(2) * (1 + 2 * trust) + 1e-6, output_type="ndarray"
    )
    for i, j in pairs:
        h = (
            0.5 * (1.0 + abs(math.cos(a[i] - a[j])) + abs(math.sin(a[i] - a[j])))
            + GUARD
        )
        normals = np.concatenate((axis[i], axis[j]))
        proj = normals @ (p[j] - p[i])
        normals *= np.where(proj >= 0.0, 1.0, -1.0)[:, None]
        slack = abs(proj) - h
        if group[i] == group[j]:
            if max(slack) < -2.0e-8:
                return None
            continue
        maxmove = 2 * trust * np.sum(abs(normals), axis=1)
        if np.any(slack >= maxmove):
            continue
        usable = []
        for v in np.argsort(-slack, kind="stable"):
            if slack[v] < -maxmove[v] - 1e-10:
                continue
            if any(np.abs(normals[v] - normals[z]).max() < 1e-9 for z in usable):
                continue
            usable.append(v)
        if not usable:
            return None
        if not (free[i] or free[j]):
            usable = usable[:1]
        bits = []
        for v in usable:
            x, y = normals[v]
            col = [2 * group[i], 2 * group[i] + 1, 2 * group[j], 2 * group[j] + 1]
            val = [x, y, -x, -y]
            rhs = slack[v]
            if len(usable) > 1:
                big = maxmove[v] - slack[v] + 1e-9
                bits.append(nvars)
                col.append(nvars)
                val.append(big)
                rhs += big
                nvars += 1
            constraint(col, val, -np.inf, rhs)
        if bits:
            constraint(bits, [1.0] * len(bits), 1.0, 1.0)
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(lo), nvars)).tocsc()
    obj = np.zeros(nvars)
    obj[side_col] = 1.0
    binary = nvars - side_col - 1
    low = np.r_[np.full(side_col, -trust), math.sqrt(n), np.zeros(binary)]
    high = np.r_[np.full(side_col, trust), limit, np.ones(binary)]
    sol = milp(
        obj,
        integrality=np.r_[np.zeros(side_col + 1), np.ones(binary)],
        bounds=Bounds(low, high),
        constraints=LinearConstraint(matrix, lo, hi),
        options={"node_limit": nodes, "mip_rel_gap": 1e-7},
    )
    if sol.x is None:
        return None
    trial = q.copy()
    trial[:, :2] += sol.x[:side_col].reshape(-1, 2)[group]
    return safe(trial)


def worker(job):
    inc, donors = job
    n = inc.n
    rng = np.random.default_rng(728911 + n)
    best = poses(inc)
    limit = inc.side_length
    beam = []
    for it in range(20 if n <= 45 else 9):
        donor = donors[it % len(donors)]
        q = poses(donor)
        xy = q[:, :2]
        theta = q[:, 2]
        signal = abs(np.sin(2 * theta))
        anchor = int(np.argmax(signal + rng.uniform(0, 2.5, len(q))))
        d = np.linalg.norm(xy - xy[anchor], axis=1)
        order = np.argsort(d, kind="stable")
        omit = len(q) - n
        if omit:
            mask = np.ones(len(q), dtype=bool)
            mask[order[rng.choice(min(10, len(q)), omit, replace=False)]] = False
            q = q[mask]
            d = d[mask]
            order = np.argsort(d, kind="stable")
        size = int(rng.integers(3, min(n, 9)))
        group = order[:size]
        if it % 5:
            mag = rng.choice([0.035, 0.085, 0.16, 0.29, 0.45])
            if it % 3 == 0:
                q[group, 2] *= -1.0
            elif it % 3 == 1:
                q[group, 2] += mag * rng.choice([-1.0, 1.0], size)
            else:
                q[group, 2] = np.linspace(-mag, mag, size)
        result = place(q, d < max(d[group]) + 1.1, limit + 0.19, 0.28, rng)
        if result is None:
            continue
        trial, span = result
        L = max(span)
        if L < limit - 1e-9:
            best, limit = trial, L
        if L < inc.side_length + 0.085 and all(
            abs(L - prev) > 1e-6 for prev, _ in beam
        ):
            beam.append((L, trial))
            beam.sort(key=lambda x: x[0])
            del beam[2:]
    for _, trial in beam:
        q, L = solve(trial, rng, deep=False)
        res = refine(v7._packing(q), steps=12, seed=21101 + n)
        if res is not None and res.side_length < L:
            q = poses(res)
        q, span = safe(q)
        if max(span) < limit - 1e-9:
            best, limit = q, max(span)
    return n, (limit, best) if limit < inc.side_length - 1e-9 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    identity(args.baseline)
    ps, _ = v7._read_submission(args.baseline, keep=range(10, 181))
    jobs = [
        (ps[n], [ps[n + i] for i in (0, 1, 2)])
        for n in sorted(TARGETS)
        if n + 2 <= 180 and math.isqrt(n) ** 2 != n
    ]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (n, res) in enumerate(pool.map(worker, jobs), 1):
            if res is not None:
                out[n] = res
            if i % 14 == 0:
                print(
                    "SAT branch changes",
                    i,
                    "of",
                    len(jobs),
                    len(out),
                    "wins",
                    flush=True,
                )
    dump(WORK / "switch.npz", {"switch": out})


if __name__ == "__main__":
    main()
