"""Dual-loaded contact paths, localized shear kicks and cavity deletion."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from src.v10.birth import sites
from src.v10.common import GUARD

from .common import eligible, phase, retain, side
from .quench import compact, contact


def network(q, L):
    """Translation LP with a common side; return physical pair and wall duals."""
    n = len(q)
    a = q[:, 2]
    p = q[:, :2]
    axes = np.stack(
        (
            np.column_stack((np.cos(a), np.sin(a))),
            np.column_stack((-np.sin(a), np.cos(a))),
        ),
        axis=1,
    )
    i, j = cKDTree(p).query_pairs(1.57, output_type="ndarray").T
    normals = np.concatenate((axes[i], axes[j]), axis=1)
    proj = np.einsum("ijk,ik->ij", normals, p[j] - p[i])
    row = np.arange(len(i))
    which = np.argmax(abs(proj), axis=1)
    normal = normals[row, which] * np.where(proj[row, which] >= 0, 1.0, -1.0)[:, None]
    h = 0.5 * (1.0 + abs(np.cos(a[i] - a[j])) + abs(np.sin(a[i] - a[j])))
    slack = abs(proj[row, which]) - h - GUARD
    near = slack < 0.15
    i, j, normal, slack = i[near], j[near], normal[near], slack[near]
    ids = np.arange(n)
    sidevar = 2 * n
    r = np.arange(len(i))
    rows = [np.tile(r, 4)]
    cols = [np.r_[2 * i, 2 * i + 1, 2 * j, 2 * j + 1]]
    vals = [np.r_[normal[:, 0], normal[:, 1], -normal[:, 0], -normal[:, 1]]]
    rhs = list(slack)
    wall = 0.5 * (abs(np.cos(a)) + abs(np.sin(a)))
    for d in range(2):
        for sign in (-1.0, 1.0):
            r = np.arange(len(rhs), len(rhs) + n)
            rows.append(r)
            cols.append(2 * ids + d)
            vals.append(np.full(n, sign))
            if sign == 1.0:
                rows.append(r)
                cols.append(np.full(n, sidevar))
                vals.append(-np.ones(n))
            rhs.extend(-sign * p[:, d] - wall)
    mat = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(rhs), sidevar + 1),
    ).tocsr()
    obj = np.zeros(sidevar + 1)
    obj[-1] = 1.0
    res = linprog(
        obj,
        A_ub=mat,
        b_ub=rhs,
        bounds=[(-0.045, 0.045)] * sidevar + [(math.sqrt(n), L + 0.09)],
        method="highs",
        options={"time_limit": 1.5, "primal_feasibility_tolerance": 1e-9},
    )
    if not res.success:
        return np.zeros(n), np.empty((0, 2), int), np.empty(0), np.zeros((4, n))
    dual = np.abs(res.ineqlin.marginals)
    f = dual[: len(i)]
    w = dual[len(i) :].reshape(4, n)
    total = (
        np.bincount(i, weights=f, minlength=n)
        + np.bincount(j, weights=f, minlength=n)
        + w.sum(0)
    )
    return total, np.column_stack((i, j)), f, w


def arch(q, load, edges, f, w):
    n = len(q)
    best = np.array([], dtype=int)
    cost = math.inf
    for a, b in ((0, 1), (2, 3)):
        l = np.flatnonzero(w[a] > 1e-8)
        r = np.flatnonzero(w[b] > 1e-8)
        sel = f > 1e-8
        if not (len(l) and len(r) and np.any(sel)):
            continue
        u, v = edges[sel].T
        x = np.r_[u, v, np.full(len(l), n), r]
        y = np.r_[v, u, l, np.full(len(r), n + 1)]
        z = np.r_[
            1 / (f[sel] + 0.002),
            1 / (f[sel] + 0.002),
            1 / (w[a, l] + 0.002),
            1 / (w[b, r] + 0.002),
        ]
        graph = coo_matrix((z, (x, y)), shape=(n + 2, n + 2)).tocsr()
        dist, prev = dijkstra(graph, indices=n, return_predecessors=True)
        if dist[-1] < cost:
            path = []
            i = prev[-1]
            while i != n:
                path.append(i)
                i = prev[i]
            best = np.array(path, dtype=int)
            cost = dist[-1]
    return best


def deletion_ids(q, load):
    xy = q[:, :2]
    L = side(q)
    interior = np.min(np.minimum(xy, L - xy), axis=1)
    seam = abs(np.sin(2 * q[:, 2]))
    choices = [
        np.argmin(load - 0.00001 * interior),
        np.argmax(load),
        np.argmax(seam - 0.15 * load),
        np.argmin(np.min(xy, axis=1) + np.max(xy, axis=1)),
    ]
    return list(dict.fromkeys(map(int, choices)))


def worker(job):
    n, q, bounds, kick = job
    L = side(q)
    load, pairs, force, w = network(q, L)
    rng = np.random.default_rng(89391 + n)
    out = {}
    if eligible(n - 1) and L < bounds[n - 1] + 0.018:
        for idx in deletion_ids(q, load)[: 4 if n <= 180 else 2]:
            p = np.delete(q, idx, axis=0)
            if side(p) < bounds[n - 1]:
                retain(out, p, bounds)
            # Push near neighbors into the vacancy, leaving outer units intact.
            d = q[idx, :2] - p[:, :2]
            p[:, :2] += 0.09 * d * np.exp(-np.sum(d * d, axis=1) / 3.0)[:, None]
            retain(
                out,
                compact(p, bounds[n - 1], step=0.035, steps=100 if n < 180 else 62),
                bounds,
            )
    if kick:
        path = arch(q, load, pairs, force, w)
        if len(path) == 0:
            path = np.array([np.argmax(load)])
        center = q[path[len(path) // 2], :2]
        xy = q[:, :2]
        d = cKDTree(xy[path]).query(xy)[0]
        mask = np.exp(-0.55 * d * d)
        for j in range(3 if n <= 180 else 2):
            p = q.copy()
            sign = (-1) ** j
            p[:, 2] += (
                sign * mask * (0.045 + 0.09 * np.tanh((xy[:, 0] - center[0]) / 2))
            )
            p[:, 0] += 0.09 * sign * mask * np.tanh((xy[:, 1] - center[1]) * 0.7)
            if j == 2 and np.any(load < 1e-8):
                ix = int(
                    np.argmin(load - 0.000001 * np.min(np.minimum(xy, L - xy), axis=1))
                )
                voids = sites(np.delete(q, ix, axis=0), L, rng, 3)
                different = [
                    v for v in voids if np.linalg.norm(v[1][:2] - xy[ix]) > 0.85
                ]
                if different:
                    p[ix] = different[0][1]
            retain(out, compact(p, bounds[n], steps=135 if n <= 180 else 75), bounds)
        retain(out, contact(q, steps=3), bounds)
    return {n: p for n, (_, p) in out.items()}


def jobs(best, bounds, original):
    sizes = [n for n in best if eligible(n) and 0.04 < phase(n) < 0.58 and n >= 10]
    # Select by score-weighted excess separately within each remainder band.
    ranked = set()
    for k in range(3, 32):
        family = [n for n in sizes if math.isqrt(n) == k]
        ranked.update(
            sorted(family, key=lambda n: bounds[n] / math.sqrt(n) - 1, reverse=True)[:5]
        )
    ranked.update(n for n in sizes if n <= 152 or bounds[n] < original[n] - 1e-6)
    work = ranked | {
        n
        for n in best
        if eligible(n) and eligible(n - 1) and bounds[n] < bounds[n - 1] + 1e-6
    }
    return [(n, best[n], bounds, n in ranked) for n in work]
