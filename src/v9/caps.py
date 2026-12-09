"""Optimize the two triangular ends of a periodic, multi-lane rectangular brick.

Each full transverse row has m units; adjacent rows translate by (0,sec(t)).
A lower cap lies below the first row's lower face. Its reflected upper partner
may have a different count. Repeating central rows changes only the length.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize

from src.v8.shrink_relax_v8 import RADIUS, _energy, neighbor_pairs

from .bricks import safe, save


@njit(cache=True)
def _cost(z, W, t, x0, pressure, eps, shape):
    p = z[:-1].reshape(-1, 3)
    dummy = z.copy()
    dummy[-1] = 10000.0
    val, grad = _energy(dummy, len(p), neighbor_pairs(p, RADIUS), 0.0, eps, shape)
    c, s = math.cos(t), math.sin(t)
    val += pressure * z[-1]
    grad[-1] = pressure
    for i in range(len(p)):
        x, y, a = p[i]
        for nx, ny, limit, ceiling in (
            (-1.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, W, 0.0),
            (0.0, -1.0, 0.0, 0.0),
            (-s, c, c * z[-1] - s * x0 - 0.5, 1.0),
        ):
            ac = nx * math.cos(a) + ny * math.sin(a)
            si = -nx * math.sin(a) + ny * math.cos(a)
            A = math.sqrt(ac * ac + eps * eps)
            B = math.sqrt(si * si + eps * eps)
            h = 0.5 * (1 + shape * (A + B - 1))
            pen = x * nx + y * ny + h - limit
            if pen <= 0:
                continue
            val += pen * pen
            grad[3 * i] += 2 * pen * nx
            grad[3 * i + 1] += 2 * pen * ny
            grad[3 * i + 2] += pen * shape * (ac * si / A - si * ac / B)
            grad[-1] -= 2 * pen * c * ceiling
    return val, grad


def _exact(q, W, t, x0):
    if not len(q):
        return 0.5 * (math.cos(t) + math.sin(t)), q.copy()
    q, span = safe(q)
    if span[0] > W + 1e-10:
        return math.inf, None
    q[:, 0] += W - span[0]
    c, s = math.cos(t), math.sin(t)
    relative = q[:, 2] - t
    h = 0.5 * (abs(np.cos(relative)) + abs(np.sin(relative)))
    height = max((q[:, 1] * c - s * (q[:, 0] - x0) + h + 0.5 + 3e-8) / c)
    return max(height, 0.5 * (c + s) + 3e-8), q


def _seed(a, n, t, W, rng, style):
    c, s = math.cos(t), math.sin(t)
    if style % 3 == 0:
        xs, ys = np.meshgrid(np.arange(a) + 0.5, np.arange(1 + n // a + 3) + 0.5)
        x = xs.ravel() + W - a
        y = ys.ravel()
        ids = np.argsort(y - x * s / c + rng.uniform(-0.17, 0.17, len(x)))[:n]
        q = np.column_stack((x[ids], y[ids], np.zeros(n)))
    else:
        ang = t if style % 3 == 1 else rng.uniform(-0.55, 0.55)
        ca, sa = math.cos(ang), math.sin(ang)
        rr = np.arange(-n - 2, n + 3)
        x, y = np.meshgrid(rr, rr)
        xx = ca * x - sa * y + W / 2 + rng.uniform(-0.5, 0.5)
        yy = sa * x + ca * y + rng.uniform(-0.5, 0.5)
        h = 0.5 * (abs(ca) + abs(sa))
        use = (xx >= h - 0.18) & (xx <= W - h + 0.18) & (yy >= h - 0.15)
        X, Y = xx[use], yy[use]
        ids = np.argsort(Y - X * s / c + rng.uniform(-0.12, 0.12, len(X)))[:n]
        q = np.column_stack((X[ids], Y[ids], np.full(len(ids), ang)))
    return q


def _cap(a, n, t, W, x0, rng):
    best = math.inf
    pose = None
    for i in range(5):
        q = _seed(a, n, t, W, rng, i)
        if len(q) != n:
            continue
        if i >= 3 and pose is not None:
            q = pose.copy() + rng.normal(0, 0.08, pose.shape)
        z = np.r_[q.ravel(), max(q[:, 1]) + 0.4]
        for pressure, eps, shape, steps in (
            (0.085, 0.002, 0.78, 85),
            (0.006, 0.0002, 1.0, 130),
            (0.00003, 0.000001, 1.0, 170),
        ):
            z = minimize(
                _cost,
                z,
                args=(W - 2e-6, t, x0, pressure, eps, shape),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": steps, "ftol": 1e-15, "gtol": 1e-10},
            ).x
        trial = z[:-1].reshape(-1, 3)
        q, span = safe(trial)
        # A slight conservative width in the numerical objective leaves clearance
        # for the final exact arithmetic; an oversize cap is discarded.
        if span[0] > W:
            continue
        height, candidate = _exact(q, W, t, x0)
        if height < best:
            best, pose = height, candidate
    return best, pose


def _job(job):
    a, f = job
    W = a + f - 2e-6
    m = a + 1
    ang = math.atan2(1.0, m) + math.acos(W / math.hypot(m, 1)) + 1e-6
    c, s = math.cos(ang), math.sin(ang)
    x0 = (W - (m - 1) * c) / 2
    rng = np.random.default_rng(17609 + a * 101 + round(f * 10000))
    caps = [(0.5 * (c + s) + 3e-8, np.empty((0, 3)))]
    for n in range(1, 2 * a + 3):
        caps.append(_cap(a, n, ang, W, x0, rng))
    records = {}
    for h in range(a + 1, 32):
        top = 0
        best = None
        for lo, (y0, low) in enumerate(caps):
            if low is None:
                continue
            for hi, (y1, high) in enumerate(caps):
                if high is None:
                    continue
                B = 1 + math.floor((h + f - 2e-6 - y0 - y1 - (m - 1) * s) * c)
                if B < 2:
                    continue
                cnt = lo + hi + B * m
                height = y0 + y1 + (m - 1) * s + (B - 1) / c
                if cnt > top or (cnt == top and height < best[-1]):
                    top = cnt
                    best = (lo, hi, B, height)
        if top <= a * h:
            continue
        lo, hi, B, H = best
        ids, j = np.meshgrid(np.arange(m), np.arange(B))
        i = ids.ravel()
        j = j.ravel()
        middle = np.column_stack(
            (x0 + i * c, caps[lo][0] + i * s + j / c, np.full(len(i), ang))
        )
        upper = caps[hi][1].copy()
        upper[:, :2] = [W, H] - upper[:, :2]
        q, span = safe(np.vstack((caps[lo][1], middle, upper)))
        if max(span - [a, h]) <= f + 1e-9:
            records[f"cap_{a}_{h}_{round(f * 10000)}"] = q
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    records = {}
    jobs = [
        (a, f)
        for f in (0.9998, 0.97, 0.91, 0.82, 0.70)
        for a in (3, 4, 5, 6, 7, 8, 9, 10)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(_job, jobs):
            records.update(group)
    save(args.out, records)
    print("Independent end caps", len(records), flush=True)


if __name__ == "__main__":
    main()
