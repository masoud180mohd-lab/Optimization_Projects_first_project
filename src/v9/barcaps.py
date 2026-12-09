"""Construct wedge end caps from short, independently rotated rigid rows.

A state stores the rows already placed. For each possible next bar, all pair
SAT exclusions in the vertical translation form open intervals. Place the bar
above the occupied intervals. A beam minimizes the intercept of the tilted
roof separately for every cap count; the two end caps may have unequal sizes.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from .bricks import safe, save
from .nonlinear import solve


@njit(cache=True)
def _top(A, B):
    la, t, x, _ = A
    lb, u, y, _ = B
    dx = y - x
    c, s = math.cos(t), math.sin(t)
    e, g = math.cos(u), math.sin(u)
    lo, hi = -100.0, 100.0
    for nx, ny in ((c, s), (-s, c), (e, g), (-g, e)):
        h = 0.5 * (
            la * abs(nx * c + ny * s)
            + abs(-nx * s + ny * c)
            + lb * abs(nx * e + ny * g)
            + abs(-nx * g + ny * e)
        )
        if abs(ny) < 1e-12:
            if abs(dx * nx) >= h - 1e-12:
                return -1e4
        else:
            l, r = (-h - nx * dx) / ny, (h - nx * dx) / ny
            lo = max(lo, min(l, r))
            hi = min(hi, max(l, r))
    return hi + 1e-8 if lo < hi - 1e-10 else -1e4


@njit(cache=True)
def _beam(types, t, x0, limit, beam):
    M = len(types)
    c, s = math.cos(t), math.sin(t)
    lift = np.empty((M, M))
    roof = np.empty(M)
    for i in range(M):
        length, u, x, h = types[i]
        roof[i] = (
            s * (x0 - x)
            + 0.5
            + 0.5 * (length * abs(math.sin(u - t)) + abs(math.cos(u - t)))
        ) / c
        for j in range(M):
            lift[i, j] = _top(types[i], types[j])
    val = np.full((limit + 1, beam), 1e4)
    val[0, 0] = 0.0
    ids = np.zeros((limit + 1, beam, limit), np.int32)
    cy = np.zeros((limit + 1, beam, limit))
    depth = np.zeros((limit + 1, beam), np.int32)
    for count in range(limit):
        for k in range(beam):
            if val[count, k] > 999:
                continue
            dep = depth[count, k]
            for new in range(M):
                nn = count + int(types[new, 0])
                if nn > limit:
                    continue
                y = types[new, 3]
                for h in range(dep):
                    y = max(y, cy[count, k, h] + lift[ids[count, k, h], new])
                level = max(val[count, k], y + roof[new])
                worst = np.argmax(val[nn])
                if level >= val[nn, worst] - 1e-9:
                    continue
                if np.min(np.abs(val[nn] - level)) < 3e-5:
                    continue
                val[nn, worst] = level
                depth[nn, worst] = dep + 1
                ids[nn, worst, :dep] = ids[count, k, :dep]
                ids[nn, worst, dep] = new
                cy[nn, worst, :dep] = cy[count, k, :dep]
                cy[nn, worst, dep] = y
    return val, ids, cy, depth


def _job(job):
    a, f = job
    W = a + f - 2e-6
    m = a + 1
    t = math.atan2(1.0, m) + math.acos(W / math.hypot(m, 1)) + 1e-6
    c, s = math.cos(t), math.sin(t)
    x0 = (W - (m - 1) * c) / 2
    types = []
    for length in range(1, m + 2):
        angles = {
            0.0,
            t,
            -t,
            math.pi / 4,
            -math.pi / 4,
            math.atan(0.5),
            -math.atan(0.5),
            t / 2,
            -t / 2,
            1.45 * t,
            -1.45 * t,
        }
        if W < math.hypot(length, 1):
            u = math.atan2(1.0, length) + math.acos(W / math.hypot(length, 1)) + 1e-6
            if u < math.pi / 3:
                angles.update([u, -u])
        for u in sorted(angles):
            dx = (length * abs(math.cos(u)) + abs(math.sin(u))) / 2
            dy = (length * abs(math.sin(u)) + abs(math.cos(u))) / 2
            if dx * 2 > W:
                continue
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                types.append((length, u, dx + frac * (W - 2 * dx), dy))
    types = np.array(types)
    limit = 2 * m + 2
    val, ids, cy, depth = _beam(types, t, x0, limit, 18)
    caps = [((c + s) / 2 + 3e-8, np.empty((0, 3)))]
    normals = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [-s, c]])
    constants = np.array([0.0, W, 0.0, -s * x0 - 0.5])
    rates = np.array([0.0, 0.0, 0.0, c])
    for n in range(1, limit + 1):
        best = math.inf
        pose = None
        for k in np.argsort(val[n])[:2]:
            if val[n, k] > 999:
                continue
            parts = []
            for h in range(depth[n, k]):
                length, u, x, _ = types[ids[n, k, h]]
                off = np.arange(int(length)) - (length - 1) / 2
                parts.append(
                    np.column_stack(
                        (
                            x + off * math.cos(u),
                            cy[n, k, h] + off * math.sin(u),
                            np.full(len(off), u),
                        )
                    )
                )
            q = np.vstack(parts)
            opt, _ = solve(q, val[n, k], normals, constants, rates, rounds=2, seed=n)
            for test in (opt, q):
                unit, sp = safe(test)
                if sp[0] > W + 1e-8:
                    continue
                unit[:, 0] += W - sp[0]
                angle = unit[:, 2] - t
                height = max(
                    (c + s) / 2 + 3e-8,
                    np.max(
                        unit[:, 1]
                        + (
                            s * (x0 - unit[:, 0])
                            + 0.5
                            + 0.5 * (abs(np.cos(angle)) + abs(np.sin(angle)))
                            + 3e-8
                        )
                        / c
                    ),
                )
                if height < best:
                    best, pose = height, unit
        caps.append((best, pose))
    out = {}
    for b in range(a + 1, 32):
        choice = None
        top = (0, 0.0)
        for i, (lo, lower) in enumerate(caps):
            if lower is None:
                continue
            for j, (hi, upper) in enumerate(caps):
                if upper is None:
                    continue
                B = 1 + math.floor((b + f - 2e-6 - hi - lo - (m - 1) * s) * c)
                H = lo + hi + (m - 1) * s + (B - 1) / c
                if B > 0 and (i + j + B * m, -H) > top:
                    top = (i + j + B * m, -H)
                    choice = (lo, lower, upper, B, H)
        if choice is None or top[0] <= a * b:
            continue
        lo, lower, upper, B, H = choice
        ix, iy = np.meshgrid(np.arange(m), np.arange(B))
        x, y = ix.ravel(), iy.ravel()
        mid = np.column_stack((x0 + x * c, lo + x * s + y / c, np.full(len(x), t)))
        p = upper.copy()
        p[:, :2] = [W, H] - p[:, :2]
        q, sp = safe(np.vstack((lower, mid, p)))
        if max(sp - [a, b]) <= f:
            out[f"barcap_{a}_{b}_{round(f * 10000)}"] = q
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = {}
    jobs = [
        (a, f) for f in (0.9998, 0.985, 0.95, 0.89, 0.80, 0.68) for a in range(3, 11)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(_job, jobs):
            out.update(group)
    save(args.out, out)
    print("Rigid-row optimized wedge bricks", len(out), flush=True)


if __name__ == "__main__":
    main()
