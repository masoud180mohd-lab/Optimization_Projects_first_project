"""Contact-LP on translated upright tiles and individually moving tilted units.

Uses the project's contact faces and first-order corner constraints. Tying the
translations within each upright tile reduces the dimension of a large LP.
Only inequalities provably slack throughout the trust region are screened out.
Every accepted step is checked against the nonlinear unit-square geometry.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from src import contact_lp as lp
from src import shrink_relax_v7 as v7


def _step(p, trust, tile, rng, free=None, time_limit=None):
    n = p.n
    xy = np.column_stack((p.xs, p.ys))
    angle = p.angles
    tilted = abs(np.sin(2 * angle)) > 1e-6 if free is None else free
    cells = np.floor((xy + rng.uniform(0, tile, 2)) / tile).astype(int)
    cells[tilted, 0] = -1 - np.arange(tilted.sum())
    _, gid = np.unique(cells, axis=0, return_inverse=True)
    grp = int(gid.max()) + 1
    turn = 2 * grp + np.cumsum(tilted) - 1
    turn[~tilted] = 0
    side_col = 2 * grp + int(np.sum(tilted))
    corners, i, j, axes, projs, _ = lp._geometry(
        xy, angle, math.sqrt(2) * (1 + 2 * trust) + 1e-6
    )
    active = gid[i] != gid[j]
    i, j, axes, projs = i[active], j[active], axes[active], projs[active]
    selected = np.argmax(abs(projs) + rng.uniform(0, 1e-11, projs.shape), axis=1)
    row = np.arange(len(i))
    reverse = selected >= 2
    owner, other = np.where(reverse, j, i), np.where(reverse, i, j)
    sign = np.where(projs[row, selected] >= 0, 1.0, -1.0) * np.where(reverse, -1.0, 1.0)
    norm = axes[row, selected] * sign[:, None]
    tangent = lp._perp(norm)
    offs = xy[other, None] - xy[owner, None] + corners[other]
    rhs = np.einsum("ni,nji->nj", norm, offs) - 0.5 - lp.GAP - lp.PAD
    rows = []
    cols = []
    vals = []
    bounds = []
    size = 0
    max_side = min(trust, 0.08)

    def block(rhs, terms):
        nonlocal size
        coeff = [np.broadcast_to(v, rhs.shape) for col, v in terms]
        possible = sum(
            abs(v) * (max_side if np.ndim(col) == 0 and col == side_col else trust)
            for (col, _), v in zip(terms, coeff)
        )
        needed = rhs < possible + 1e-10
        if not needed.any():
            return
        indices = np.arange(size, size + int(needed.sum()))
        bounds.append(rhs[needed])
        size += len(indices)
        for (col, _), v in zip(terms, coeff):
            numbers = v[needed]
            keep = numbers != 0
            rows.append(indices[keep])
            cols.append(np.broadcast_to(col, rhs.shape)[needed][keep])
            vals.append(numbers[keep])

    block(
        rhs,
        [
            (gid[owner, None], norm[:, 0, None]),
            (grp + gid[owner, None], norm[:, 1, None]),
            (gid[other, None], -norm[:, 0, None]),
            (grp + gid[other, None], -norm[:, 1, None]),
            (
                turn[owner, None],
                -tilted[owner, None].astype(float)
                * np.einsum("ni,nji->nj", tangent, offs),
            ),
            (
                turn[other, None],
                -tilted[other, None].astype(float)
                * np.einsum("ni,nji->nj", norm, lp._perp(corners[other])),
            ),
        ],
    )
    for dim in range(2):
        coord = xy[:, None, dim] + corners[:, :, dim]
        vel = lp._perp(corners)[:, :, dim] * tilted[:, None]
        pos = (dim * grp + gid)[:, None]
        block(coord, [(pos, -1.0), (turn[:, None], -vel)])
        block(
            p.side_length - coord, [(pos, 1.0), (turn[:, None], vel), (side_col, -1.0)]
        )
    mat = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(size, side_col + 1),
    ).tocsr()
    obj = np.zeros(side_col + 1)
    obj[-1] = 1.0
    options = {"primal_feasibility_tolerance": 1e-9}
    if time_limit is not None:
        options["time_limit"] = time_limit
    res = linprog(
        obj,
        A_ub=mat,
        b_ub=np.concatenate(bounds),
        bounds=[(-trust, trust)] * side_col
        + [(max(-max_side, math.sqrt(n) - p.side_length), 0.0)],
        method="highs",
        options=options,
    )
    if not res.success:
        return None
    return np.column_stack((res.x[gid], res.x[grp + gid], res.x[turn] * tilted))


def refine(p, steps=9, seed=8531):
    rng = np.random.default_rng(seed + p.n)
    best = v7._packing(np.column_stack((p.xs, p.ys, p.angles)))
    for i in range(steps):
        delta = _step(best, (0.04, 0.012, 0.003)[i % 3], (3.0, 4.0, 2.0)[i % 3], rng)
        if delta is None:
            continue
        pose = np.column_stack((best.xs, best.ys, best.angles))
        for scale in (1.0, 0.4, 0.16, 0.064):
            q = v7._packing(pose + scale * delta)
            if q.side_length < best.side_length - 1e-9:
                best = q
                break
    if best.side_length < p.side_length - 1e-9:
        return v7._certify(best)
    return None
