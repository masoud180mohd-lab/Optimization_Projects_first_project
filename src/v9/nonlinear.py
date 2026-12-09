"""Analytic nonlinear corner constraints for small rectangular end caps and defects."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src import contact_lp as lp


def _contact_round(z, n, normals, constants, rates, rng):
    pose = z[:-1].reshape(-1, 3)
    _, i, j, _, projection, _ = lp._geometry(pose[:, :2], pose[:, 2], 2.05)
    ax = np.argmax(abs(projection) + rng.uniform(0, 1e-11, projection.shape), axis=1)
    idx = np.arange(len(i))
    rev = ax >= 2
    own = np.where(rev, j, i)
    other = np.where(rev, i, j)
    direction = np.where(projection[idx, ax] >= 0, 1.0, -1.0) * np.where(rev, -1.0, 1.0)
    rows = 4 * (n * len(normals) + len(i))
    pairrow = np.arange(4 * len(i)).reshape(-1, 4) + 4 * n * len(normals)
    wallrow = np.arange(4 * n).reshape(-1, 4)
    ids = 3 * np.arange(n)[:, None]
    g = np.zeros((rows, len(z)))
    last = None
    slack = None

    def evaluate(v):
        nonlocal last, slack
        if last is not None and np.array_equal(last, v):
            return slack
        last = v.copy()
        p = v[:-1].reshape(-1, 3)
        xy = p[:, :2]
        u = np.column_stack((np.cos(p[:, 2]), np.sin(p[:, 2])))
        w = lp._perp(u)
        frame = np.stack((u, w), axis=1)
        corner = lp.CORNERS @ frame
        velocity = lp._perp(corner)
        allpoints = corner + xy[:, None, :]
        slack = np.empty(rows)
        for k, normal in enumerate(normals):
            block = wallrow + k * n * 4
            slack[block] = constants[k] + rates[k] * v[-1] - allpoints @ normal - 2.5e-8
            g[block, ids] = -normal[0]
            g[block, ids + 1] = -normal[1]
            g[block, ids + 2] = -(velocity @ normal)
            g[block, -1] = rates[k]
        face = frame[own, ax % 2] * direction[:, None]
        tangent = lp._perp(face)
        offset = allpoints[other] - xy[own, None, :]
        slack[pairrow] = np.einsum("pi,pki->pk", face, offset) - 0.500000025
        po = 3 * own[:, None]
        pt = 3 * other[:, None]
        for d in range(2):
            g[pairrow, po + d] = -face[:, d, None]
            g[pairrow, pt + d] = face[:, d, None]
        g[pairrow, po + 2] = np.einsum("pi,pki->pk", tangent, offset)
        g[pairrow, pt + 2] = np.einsum("pi,pki->pk", face, velocity[other])
        return slack

    def jac(v):
        evaluate(v)
        return g

    objective = np.zeros(len(z))
    objective[-1] = 1.0
    trust = 0.20
    limits = list(zip(z - trust, z + trust))
    limits[-1] = (z[-1] - 0.45, z[-1] + 0.8)
    res = minimize(
        lambda v: v[-1],
        z,
        jac=lambda v: objective,
        bounds=limits,
        constraints={"type": "ineq", "fun": evaluate, "jac": jac},
        method="SLSQP",
        options={"maxiter": 45, "ftol": 3e-10},
    )
    if np.min(evaluate(res.x)) < -5e-7:
        return None
    return res.x


def solve(q, level, normals, constants, rates, rounds=2, seed=0):
    """Minimize level under v.(center+corner) <= b+rate*level for each wall."""
    rng = np.random.default_rng(seed)
    n = len(q)
    z = np.r_[q.ravel(), level]
    for _ in range(rounds):
        candidate = _contact_round(z, n, normals, constants, rates, rng)
        if candidate is None:
            break
        z = candidate
    return z[:-1].reshape(-1, 3), z[-1]
