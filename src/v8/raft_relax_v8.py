"""Release tilted rafts inside a wall-anchored staircase.

Group side-by-side tilted units into short rigid rafts. A reduced-coordinate
optimizer translates and rotates each raft; upright coordinates move with
their original wall grids when the container side changes. New starts twist
the rafts in alternating domains or extend a raft by one unit. An unrestricted
certification of every square follows the reduced search.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from src import shrink_relax_v7 as v7
from src.contact_lp import refine

try:
    from .shrink_relax_v8 import RADIUS, _energy, neighbor_pairs
except ImportError:
    from shrink_relax_v8 import RADIUS, _energy, neighbor_pairs


def _model(pose, L, axis, cap, bridge):
    n = len(pose)
    pos = pose[:, :2]
    rotated = abs(np.sin(2 * pose[:, 2])) > 0.025
    ids = np.flatnonzero(rotated)
    if not len(ids):
        return None
    parent = np.arange(n)
    size = np.ones(n, int)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(pos[ids]).query_pairs(1.14, output_type="ndarray"):
        i, j = ids[i], ids[j]
        if abs(math.sin(2 * (pose[i, 2] - pose[j, 2]))) > 0.055:
            continue
        t = pose[i, 2] + axis * math.pi / 2
        dx, dy = pos[i] - pos[j]
        if abs(-dx * math.sin(t) + dy * math.cos(t)) > 0.14:
            continue
        a, b = find(i), find(j)
        if a != b and size[a] + size[b] <= cap:
            parent[b] = a
            size[a] += size[b]
    groups = [
        np.array([i for i in ids if find(i) == r])
        for r in sorted({find(i) for i in ids})
    ]
    if bridge:
        # Let selected upright units directly touching the tilted zone move
        # independently. Distant wall grids remain exact rigid grids.
        dist, _ = cKDTree(pos[ids]).query(pos)
        extra = np.flatnonzero(~rotated & (dist < 1.21))
        groups.extend(np.array([i]) for i in extra)
    gid = np.full(n, -1, np.int64)
    offset = pose.copy()
    centered = pos - L / 2
    centers = []
    for g, ii in enumerate(groups):
        center = centered[ii].mean(axis=0)
        centers.append((center[0], center[1], 0.0))
        offset[ii, :2] = centered[ii] - center
        gid[ii] = g
    fixed = gid < 0
    offset[fixed, :2] = centered[fixed]
    loc = pos - 0.5
    le = abs(loc - np.rint(loc))
    ri = abs((L - 1 - loc) - np.rint(L - 1 - loc))
    anchors = np.where(ri < le, 0.5, -0.5)
    # Ignore remote obstacle/obstacle contacts during minimization; restore
    # them for every physical candidate and its full SAT clearance check.
    ds, _ = cKDTree(pos[~fixed]).query(pos)
    active = ~fixed | (ds < 2.8)
    z = np.r_[np.array(centers).ravel(), L]
    return z, gid, offset, anchors, active


@njit(cache=True)
def _realize(z, L, gid, offset, anchors):
    out = offset.copy()
    c = np.cos(z[2:-1:3])
    s = np.sin(z[2:-1:3])
    for i, g in enumerate(gid):
        if g < 0:
            out[i, 0] += anchors[i, 0] * (z[-1] - L)
            out[i, 1] += anchors[i, 1] * (z[-1] - L)
        else:
            dx, dy = offset[i, 0], offset[i, 1]
            out[i, 0] = z[3 * g] + c[g] * dx - s[g] * dy
            out[i, 1] = z[3 * g + 1] + s[g] * dx + c[g] * dy
            out[i, 2] += z[3 * g + 2]
    return out


@njit(cache=True)
def _objective(z, L, gid, offset, anchors, pressure, eps, shape):
    p = _realize(z, L, gid, offset, anchors)
    nb = neighbor_pairs(p, RADIUS)
    # Internal contacts of a rigid raft are invariant under its rotation.
    used = 0
    for h in range(len(nb)):
        i, j = nb[h]
        if gid[i] != gid[j] or gid[i] < 0:
            nb[used, 0], nb[used, 1] = i, j
            used += 1
    val, grad = _energy(
        np.append(p.ravel(), z[-1]), len(p), nb[:used], pressure, eps, shape
    )
    out = np.zeros_like(z)
    out[-1] = grad[-1]
    for i, g in enumerate(gid):
        gx, gy, gt = grad[3 * i : 3 * i + 3]
        if g < 0:
            out[-1] += gx * anchors[i, 0] + gy * anchors[i, 1]
        else:
            out[3 * g] += gx
            out[3 * g + 1] += gy
            out[3 * g + 2] += (
                gt + gy * (p[i, 0] - z[3 * g]) - gx * (p[i, 1] - z[3 * g + 1])
            )
    return val, out


@njit(cache=True)
def _descent(z, L, gid, off, anc, p, eps, shape, steps):
    mem = 6
    dx = np.zeros((mem, len(z)))
    dg = np.zeros_like(dx)
    rho = np.zeros(mem)
    coef = np.zeros(mem)
    head, used = 0, 0
    f, g = _objective(z, L, gid, off, anc, p, eps, shape)
    for _ in range(steps):
        d = g.copy()
        for i in range(used):
            j = (head - 1 - i) % mem
            coef[j] = rho[j] * np.dot(dx[j], d)
            d -= coef[j] * dg[j]
        if used:
            j = (head - 1) % mem
            d *= np.dot(dx[j], dg[j]) / max(1e-30, np.dot(dg[j], dg[j]))
        for i in range(used - 1, -1, -1):
            j = (head - 1 - i) % mem
            d += dx[j] * (coef[j] - rho[j] * np.dot(dg[j], d))
        slope = np.dot(g, d)
        if slope <= 1e-22:
            d = g.copy()
            slope = np.dot(g, g)
            used = 0
        step = min(1.0, 0.22 / max(1e-15, np.max(np.abs(d))))
        for _ in range(22):
            q = z - step * d
            f1, g1 = _objective(q, L, gid, off, anc, p, eps, shape)
            if f1 <= f - 1e-4 * step * slope:
                break
            step *= 0.5
        else:
            break
        delta, change = q - z, g1 - g
        curve = np.dot(delta, change)
        if curve > 1e-21:
            dx[head], dg[head], rho[head] = delta, change, 1 / curve
            head = (head + 1) % mem
            used = min(mem, used + 1)
        z, f, g = q, f1, g1
    return z


def _extend(parent, n, rng):
    base = np.column_stack((parent.xs, parent.ys, parent.angles))
    if n == len(base):
        return base
    tilted = base[abs(np.sin(2 * base[:, 2])) > 0.025]
    if not len(tilted):
        return None
    candidates = []
    for x, y, t in tilted:
        for a in (t, t + np.pi / 2, t + np.pi, t + 1.5 * np.pi):
            candidates.append((x + math.cos(a), y + math.sin(a), t))
    sites = np.array(candidates)
    for _ in range(n - len(base)):
        xy = sites[:, :2]
        nearest, _ = cKDTree(base[:, :2]).query(xy)
        wall = np.minimum(xy, parent.side_length - xy).min(axis=1)
        score = np.minimum(nearest, np.maximum(0, wall) + 0.25) + rng.uniform(
            -0.19, 0.19, len(sites)
        )
        best = np.argmax(score)
        base = np.vstack((base, sites[best]))
    return base


def _worker(job):
    inc, parent, trials, seed = job
    rng = np.random.default_rng(seed + inc.n * 4861)
    best = inc
    finalist = []
    for j in range(trials):
        base = parent if parent.n != inc.n or j % 3 else best
        pose = _extend(base, inc.n, rng)
        if pose is None:
            continue
        L = base.side_length
        model = _model(pose, L, j % 2, (3, 8, 40)[(j // 2) % 3], (j // 3) % 2 == 1)
        if model is None:
            continue
        z, gid, off, anc, sel = model
        ix = gid[sel]
        ox = off[sel]
        ax = anc[sel]
        if j % 4:
            groups = z[:-1].reshape(-1, 3)
            wave = (groups[:, 0] - groups[:, 1]) / max(1, L)
            groups[:, 2] += rng.uniform(-0.35, 0.35) * wave + rng.normal(
                0, 0.045, len(groups)
            )
        z = _descent(z, L, ix, ox, ax, 0.10, 0.001, 0.87 if j % 4 == 2 else 1.0, 160)
        if z[-1] > inc.side_length + 0.10:
            continue
        z = _descent(z, L, ix, ox, ax, 0.012, 0.00013, 1.0, 220)
        if z[-1] > inc.side_length + 0.01:
            continue
        z = _descent(z, L, ix, ox, ax, 0.0005, 0.000007, 1.0, 280)
        candidate = v7._packing(_realize(z, L, gid, off, anc))
        if candidate.side_length < inc.side_length + 0.004:
            finalist.append(candidate)
            if candidate.side_length < best.side_length:
                best = candidate
    if finalist:
        p = min(finalist, key=lambda p: p.side_length)
        if p.side_length < inc.side_length - 1e-8 or inc.n <= 150:
            q = refine(p, steps=28, seed=seed)
            if q is not None and q.side_length < best.side_length:
                best = q
    if best.side_length < inc.side_length - 1e-8:
        checked = v7._certify(best)
        if checked is not None:
            checked.source = (
                "extended hinged rafts"
                if inc.n != parent.n
                else "wall-anchored hinged rafts"
            )
            return checked
    return None


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--k", nargs="+", type=int)
    args = parser.parse_args()
    ps, _ = v7._read_submission(args.baseline, keep=range(1, 1001))
    jobs = []
    for k in args.k or range(3, 32):
        rotated = [
            n
            for n, p in ps.items()
            if math.isqrt(n) == k and np.any(abs(np.sin(2 * p.angles)) > 0.025)
        ]
        if not rotated:
            continue
        for n in rotated:
            if n <= 350 or n in rotated[-4:] or n % 4 == 0:
                jobs.append((ps[n], ps[n], 12 if n <= 150 else 4, 8893))
        top = max(rotated)
        for n in range(top + 1, min(1001, top + 4, (k + 1) ** 2)):
            jobs.append((ps[n], ps[top], 12, 8893))
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for p in pool.map(_worker, jobs):
            if p is not None:
                wins[p.n] = p
                print(p.n, p.side_length, flush=True)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )


if __name__ == "__main__":
    main()
