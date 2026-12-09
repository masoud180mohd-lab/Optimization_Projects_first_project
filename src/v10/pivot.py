"""Rotate whole rafts exactly, translate them by LP, and remove load-bearing units.

At a finite trial angle, a chosen SAT separation is linear in the two raft
translations. Removing internal contacts of rigid components is exact. LP
duals identify individual squares on tight walls and inter-raft faces for
the deletion branch. Every accepted pose is remeasured using full unit SAT.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7

from .common import BASE, GUARD, WORK, dump, identity, poses, safe


def partition(q, L, mode):
    p = q[:, :2]
    ang = q[:, 2]
    i, j = cKDTree(p).query_pairs(1.46, output_type="ndarray").T
    co, si = np.cos(ang[i]), np.sin(ang[i])
    d = p[j] - p[i]
    u = abs(d[:, 0] * co + d[:, 1] * si)
    v = abs(d[:, 1] * co - d[:, 0] * si)
    diff = abs(np.sin(2 * (ang[i] - ang[j])))
    aligned = (diff < 0.002) & (np.maximum(u, v) < 1.035)
    tilted = abs(np.sin(2 * ang)) > 0.002
    registration = p - 0.5
    other = L - p - 0.5
    left = abs(registration - np.rint(registration))
    right = abs(other - np.rint(other))
    wall = np.where(abs(left - right) < 1e-6, p > L / 2, right < left)
    ordinary = ~tilted[i] & ~tilted[j]
    aligned &= (~ordinary) | np.all(wall[i] == wall[j], axis=1)
    if mode == 1:
        # Break the longest tilted rows into independently pivoting rafts.
        band = np.floor((p[:, 0] + p[:, 1] + 0.7) / max(3.0, L * 0.28))
        aligned &= ordinary | (band[i] == band[j])
    g = coo_matrix(
        (np.ones(np.sum(aligned)), (i[aligned], j[aligned])), shape=(len(q), len(q))
    )
    _, gid = connected_components(g, directed=False)
    piv = np.column_stack(
        [np.bincount(gid, weights=p[:, d]) / np.bincount(gid) for d in range(2)]
    )
    return gid, piv


def linear_translate(q, gid, trust=0.16):
    m = int(gid.max()) + 1
    n = len(q)
    side_col = 2 * m
    p = q[:, :2]
    a = q[:, 2]
    rad = 0.5 * (abs(np.cos(a)) + abs(np.sin(a)))
    I, J = (
        cKDTree(p)
        .query_pairs(
            math.sqrt(2) + 2 * math.sqrt(2) * trust + 1e-6, output_type="ndarray"
        )
        .T
    )
    ix = gid[I] != gid[J]
    I, J = I[ix], J[ix]
    co, si = np.cos(a), np.sin(a)
    ax = np.stack((co, si), axis=1)
    ay = np.stack((-si, co), axis=1)
    axis = np.stack((ax[I], ay[I], ax[J], ay[J]), axis=1)
    dis = np.einsum("nki,ni->nk", axis, p[J] - p[I])
    col = np.argmax(abs(dis), axis=1)
    row = np.arange(len(I))
    norm = axis[row, col] * np.where(dis[row, col] >= 0, 1.0, -1.0)[:, None]
    h = 0.5 * (1 + abs(np.cos(a[I] - a[J])) + abs(np.sin(a[I] - a[J])))
    slack = abs(dis[row, col]) - h - GUARD
    mask = slack < 2.83 * trust
    I, J, norm, slack = I[mask], J[mask], norm[mask], slack[mask]
    # Identical constraints between parallel rafts are dominated by the
    # tightest one. Retain its physical endpoints for dual-guided surgery.
    key = np.column_stack((gid[I], gid[J], np.round(norm, 9)))
    ix = np.argsort(slack, kind="stable")
    _, unique = np.unique(key[ix], axis=0, return_index=True)
    ix = ix[unique]
    I, J, norm, slack = I[ix], J[ix], norm[ix], slack[ix]
    row = np.arange(len(I))
    rows = [np.tile(row, 4)]
    cols = [np.r_[2 * gid[I], 2 * gid[I] + 1, 2 * gid[J], 2 * gid[J] + 1]]
    vals = [np.r_[norm[:, 0], norm[:, 1], -norm[:, 0], -norm[:, 1]]]
    rhs = list(slack)
    owners = list(I)
    partners = list(J)
    for d in range(2):
        for s in (-1.0, 1.0):
            v = s * p[:, d] + rad
            order = np.argsort(-v, kind="stable")
            _, pos = np.unique(gid[order], return_index=True)
            ids = order[pos]
            nr = np.arange(len(rhs), len(rhs) + len(ids))
            rows.append(nr)
            cols.append(2 * gid[ids] + d)
            vals.append(np.full(len(ids), s))
            if s > 0:
                rows.append(nr)
                cols.append(np.full(len(ids), side_col))
                vals.append(-np.ones(len(ids)))
            rhs.extend(-v[ids])
            owners.extend(ids)
            partners.extend(ids)
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(rhs), side_col + 1),
    ).tocsr()
    objective = np.zeros(side_col + 1)
    objective[-1] = 1.0
    result = linprog(
        objective,
        A_ub=A,
        b_ub=rhs,
        bounds=[(-trust, trust)] * side_col + [(math.sqrt(n), None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        return None, np.zeros(n)
    dual = abs(result.ineqlin.marginals)
    load = np.bincount(owners, weights=dual, minlength=n) + np.bincount(
        partners, weights=dual, minlength=n
    )
    pose = q.copy()
    pose[:, :2] += result.x[:-1].reshape(-1, 2)[gid]
    return safe(pose), load


def rotate(q, gid, piv, angles):
    d = q[:, :2] - piv[gid]
    t = angles[gid]
    c, s = np.cos(t), np.sin(t)
    p = q.copy()
    p[:, 0] = piv[gid, 0] + d[:, 0] * c - d[:, 1] * s
    p[:, 1] = piv[gid, 1] + d[:, 0] * s + d[:, 1] * c
    p[:, 2] += t
    return p


def optimize(q, initial, rng, tries):
    best, box = safe(q)
    limit = max(box)
    stress = np.zeros(len(q))
    for mode in range(2):
        gid, piv = partition(best, limit, mode)
        cnt = np.bincount(gid)
        m = len(cnt)
        tilted = np.bincount(gid, weights=abs(np.sin(2 * best[:, 2]))) / cnt > 0.01
        candidates = np.argsort(-(cnt * (0.07 + tilted) + rng.uniform(0, 0.5, m)))
        seed = best.copy()
        for i in range(tries):
            angle = np.zeros(m)
            if i:
                mag = (0.018, 0.047, 0.007, 0.083)[((i - 1) // 2) % 4] * (
                    -1 if i % 2 else 1
                )
                if i < 5:
                    angle[tilted] = mag
                elif i < 9:
                    angle[candidates[0]] = mag
                elif i < 13:
                    angle[tilted] = np.sign(piv[tilted, 0] - limit / 2) * mag
                else:
                    angle[candidates[(i // 2) % min(7, m)]] = mag
            frame = rotate(seed, gid, piv, angle)
            answer, pressure = linear_translate(frame, gid)
            if answer is None:
                continue
            if i == 0:
                stress += pressure
            trial, span = answer
            if max(span) < limit - 1e-9:
                best, limit = trial, max(span)
        if limit > initial + 0.1:
            break
    return best, limit, stress


def worker(job):
    parent, b = job
    n = parent.n
    rng = np.random.default_rng(49157 + n)
    q = poses(parent)
    small = n <= 181
    out = {}
    p, L, load = optimize(q, parent.side_length, rng, 20 if small else 8)
    if L < b[n] - 1e-9:
        out[n] = L, p
    # Cutting either endpoint of an active inequality can unlock a different
    # pivot. Keep geographically distinct high-load members as independent starts.
    ids = []
    for i in np.argsort(-load, kind="stable"):
        if all(np.linalg.norm(p[i, :2] - p[j, :2]) > 0.9 for j in ids):
            ids.append(i)
        if len(ids) == (6 if small else 3):
            break
    for i in ids:
        crop = np.delete(p, i, axis=0)
        trial, size, pressure = optimize(crop, b[n - 1], rng, 6 if small else 3)
        if size < min(b[n - 1], out.get(n - 1, (np.inf,))[0]) - 1e-9:
            out[n - 1] = size, trial
        if small and n - 2 >= 10:
            remove = np.argmax(pressure)
            cropped = np.delete(trial, remove, axis=0)
            alt, side, _ = optimize(cropped, b[n - 2], rng, 4)
            if side < min(b[n - 2], out.get(n - 2, (np.inf,))[0]) - 1e-9:
                out[n - 2] = side, alt
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    identity(args.baseline)
    ps, b = v7._read_submission(args.baseline, keep=range(1, 1001))
    jobs = [
        (p, b)
        for n, p in ps.items()
        if n >= 11 and np.max(abs(np.sin(2 * p.angles))) > 0.001
    ]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(worker, jobs)):
            for n, (L, p) in part.items():
                if L < out.get(n, (np.inf,))[0]:
                    out[n] = L, p
            if (i + 1) % 100 == 0:
                print(
                    "Raft pivots", i + 1, "of", len(jobs), len(out), "wins", flush=True
                )
    dump(WORK / "pivot.npz", {"pivot": out})


if __name__ == "__main__":
    main()
