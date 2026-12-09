"""Original bucketed Verlet-list relaxation and buckled-grid restarts for v8.

The pair list uses square cells of edge R+skin and stores only pairs within
that radius. Rebuild after any center travels skin/2. Each trial of the line
search uses its own coverage check, including rejected trials. With bounded
local density the list takes O(n) space and work; coincident starts can be
quadratic. Coordinates may extend outside the trial container.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7
from src.contact_lp import refine

RADIUS = math.sqrt(2.0001)
SKIN = 0.34


@njit(cache=True)
def neighbor_pairs(xy, radius):
    n = len(xy)
    width = max(3, math.ceil(math.sqrt(n)))
    heads = np.full(width * width, -1)
    links = np.empty(n, np.int64)
    result = np.empty((max(32, 10 * n), 2), np.int64)
    used = 0
    for i in range(n):
        x, y = xy[i, 0], xy[i, 1]
        ix, iy = math.floor(x / radius), math.floor(y / radius)
        for a in range(ix - 1, ix + 2):
            for b in range(iy - 1, iy + 2):
                j = heads[(a % width) * width + b % width]
                while j >= 0:
                    dx, dy = x - xy[j, 0], y - xy[j, 1]
                    if dx * dx + dy * dy <= radius * radius:
                        if used == len(result):
                            larger = np.empty((used * 2, 2), np.int64)
                            larger[:used] = result
                            result = larger
                        result[used, 0], result[used, 1] = i, j
                        used += 1
                    j = links[j]
        cell = (ix % width) * width + iy % width
        links[i] = heads[cell]
        heads[cell] = i
    return result[:used]


@njit(cache=True)
def _moved(z, reference):
    for i in range(len(reference)):
        dx, dy = z[3 * i] - reference[i, 0], z[3 * i + 1] - reference[i, 1]
        if dx * dx + dy * dy > SKIN * SKIN * 0.25:
            return True
    return False


@njit(cache=True)
def _energy(
    z: np.ndarray,
    n: int,
    neighbors: np.ndarray,
    pressure: float,
    eps: float,
    shape: float = 1.0,
    sizes=None,
    wall_offsets=(0.0, 0.0),
) -> tuple[float, np.ndarray]:
    """Return pressure * side plus squared wall and pair penetrations, and its gradient."""
    pose = z[:-1].reshape(n, 3)
    grad = np.zeros((n, 3))
    side = z[-1]
    energy = pressure * side
    gside = pressure
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    for i in range(n):
        x, y, _t = pose[i]
        ci, si = c[i], s[i]
        ac, ass = math.sqrt(ci * ci + eps * eps), math.sqrt(si * si + eps * eps)
        radius = 0.5 * (1 - shape + shape * (ac + ass))
        deriv = 0.5 * shape * ci * si * (1 / ass - 1 / ac)
        if sizes is not None:
            radius *= sizes[i]
            deriv *= sizes[i]
        for dim in range(2):
            v = pose[i, dim]
            pen = abs(v) + radius - 0.5 * (side + wall_offsets[dim])
            if pen > 0:
                energy += pen * pen
                grad[i, dim] += math.copysign(2 * pen, v)
                grad[i, 2] += 2 * pen * deriv
                gside -= pen
    for index in range(len(neighbors)):
        i, j = neighbors[index]
        x, y = pose[i, 0], pose[i, 1]
        ci, si = c[i], s[i]
        dx, dy = x - pose[j, 0], y - pose[j, 1]
        if dx * dx + dy * dy > 2.0001:
            continue
        cj, sj = c[j], s[j]
        a, b = ci * dx + si * dy, ci * dy - si * dx
        d, e = cj * dx + sj * dy, cj * dy - sj * dx
        cd, sd = ci * cj + si * sj, si * cj - ci * sj
        ac, ass = math.sqrt(cd * cd + eps * eps), math.sqrt(sd * sd + eps * eps)
        wi = 1.0 if sizes is None else sizes[i]
        wj = 1.0 if sizes is None else sizes[j]
        # Subtract the owner's support before comparing axes of unequal squares.
        shift = 0.5 * (wj - wi) * (1 - ac - ass)
        owner = i
        proj, tangent, nx, ny = a, b, ci, si
        if abs(b) > abs(proj):
            proj, tangent, nx, ny = b, -a, -si, ci
        if abs(d) - shift > abs(proj):
            owner, proj, tangent, nx, ny = j, d, e, cj, sj
        if abs(e) > abs(proj) + (shift if owner == i else 0.0):
            owner, proj, tangent, nx, ny = j, e, -d, -sj, cj
        own, other = (wi, wj) if owner == i else (wj, wi)
        radial = math.sqrt(max(1e-26, dx * dx + dy * dy))
        half = (
            0.5 * (1 + ac + ass) if sizes is None else 0.5 * (own + other * (ac + ass))
        )
        pen = shape * (half - abs(proj)) + (1 - shape) * (0.5 * (wi + wj) - radial)
        if pen <= 0:
            continue
        energy += pen * pen
        force = -shape * math.copysign(2 * pen, proj)
        torque = other * shape * pen * cd * sd * (1 / ass - 1 / ac)
        radial_force = -2 * pen * (1 - shape) / radial
        fx, fy = force * nx + radial_force * dx, force * ny + radial_force * dy
        grad[i, 0] += fx
        grad[i, 1] += fy
        grad[j, 0] -= fx
        grad[j, 1] -= fy
        grad[i, 2] += torque
        grad[j, 2] -= torque
        grad[owner, 2] += force * tangent
    return energy, np.append(grad.ravel(), gside)


@njit(cache=True)
def _relax(
    z: np.ndarray,
    n: int,
    pressure: float,
    eps: float,
    steps: int,
    shape: float = 1.0,
    sizes=None,
    wall_offsets=(0.0, 0.0),
) -> np.ndarray:
    """Limited-memory BFGS with Armijo backtracking, in independent coordinates."""
    mem = 7
    ds = np.zeros((mem, len(z)))
    dg = np.zeros_like(ds)
    rho = np.zeros(mem)
    alpha = np.zeros(mem)
    used = 0
    head = 0
    reference = z[:-1].reshape(n, 3)[:, :2].copy()
    neighbors = neighbor_pairs(reference, RADIUS + SKIN)
    val, grad = _energy(z, n, neighbors, pressure, eps, shape, sizes, wall_offsets)
    for _ in range(steps):
        direction = grad.copy()
        for h in range(used):
            idx = (head - 1 - h) % mem
            alpha[idx] = rho[idx] * np.dot(ds[idx], direction)
            direction -= alpha[idx] * dg[idx]
        if used:
            idx = (head - 1) % mem
            direction *= np.dot(ds[idx], dg[idx]) / max(1e-30, np.dot(dg[idx], dg[idx]))
        for h in range(used - 1, -1, -1):
            idx = (head - 1 - h) % mem
            direction += ds[idx] * (alpha[idx] - rho[idx] * np.dot(dg[idx], direction))
        slope = np.dot(grad, direction)
        if slope <= 1e-24:
            direction = grad.copy()
            slope = np.dot(grad, grad)
            used = 0
        if slope < 1e-23:
            break
        scale = min(1.0, 0.35 / max(1e-15, np.max(np.abs(direction))))
        for _ in range(24):
            trial = z - scale * direction
            if _moved(trial, reference):
                reference = trial[:-1].reshape(n, 3)[:, :2].copy()
                neighbors = neighbor_pairs(reference, RADIUS + SKIN)
            newval, newgrad = _energy(trial, n, neighbors, pressure, eps, shape, sizes, wall_offsets)
            if newval <= val - 1e-4 * scale * slope:
                break
            scale *= 0.5
        else:
            break
        dz, dy = trial - z, newgrad - grad
        curvature = np.dot(dz, dy)
        if curvature > 1e-20:
            ds[head], dg[head], rho[head] = dz, dy, 1 / curvature
            head = (head + 1) % mem
            used = min(mem, used + 1)
        z, val, grad = trial, newval, newgrad
    return z


def buckled_grid(n, side, rng):
    """Shear a k by k+1 rack; insert or remove individual cells to reach n."""
    k = math.isqrt(n)
    heights = np.full(k + 1, k, dtype=int)
    delta = n - k * (k + 1)
    if delta:
        heights[rng.choice(k + 1, abs(delta), replace=False)] += int(np.sign(delta))
    frequency = rng.integers(1, 4) * np.pi / (k + 1)
    phase = rng.uniform(-np.pi, np.pi)
    amplitude = rng.uniform(0.18, 0.63)
    rows = []
    for i, h in enumerate(heights):
        x = i - k / 2
        bend = amplitude * math.sin(frequency * i + phase)
        for j in range(h):
            y = j - (h - 1) / 2
            twist = math.sin(2 * np.pi * y / max(2, h) + phase)
            rows.append(
                (
                    x + 0.4 * bend * twist,
                    y + bend,
                    0.4 * bend * math.cos(frequency * i + phase) + 0.18 * twist,
                )
            )
    pose = np.array(rows)
    pose += rng.normal(0, 0.025, pose.shape)
    return np.r_[pose.ravel(), side - 0.12]


def _cluster(p, rng, kind):
    """Split an incumbent into tilted domains and counter-rotate the domains."""
    z = v7._from_packing(p)
    pose = z[:-1].reshape(-1, 3)
    pts = pose[:, :2]
    if kind == 0:
        anchors = pts[
            rng.choice(len(pts), rng.integers(2, min(6, len(pts))), replace=False)
        ]
        labels = np.sum((pts[:, None] - anchors) ** 2, axis=2).argmin(axis=1)
    else:
        t = rng.uniform(-np.pi, np.pi)
        coord = pts @ np.array([math.cos(t), math.sin(t)])
        labels = np.floor((coord - coord.min()) / rng.uniform(1.2, 3.8)).astype(int)
    amplitude = rng.uniform(0.09, 0.52)
    for g in np.unique(labels):
        sel = labels == g
        center = np.mean(pts[sel], axis=0)
        d = pts[sel] - center
        t = (-1.0) ** g * amplitude * rng.uniform(0.4, 1)
        c, s = math.cos(t), math.sin(t)
        pts[sel] = center + np.column_stack(
            (c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1])
        )
        pose[sel, 2] += t
    z[-1] -= 0.10
    return z


def _pocket(p, rng):
    """Insert one unit into an opening, or excavate one unit at a crowded seam."""
    pose = v7._from_packing(p)[:-1].reshape(-1, 3)
    extent = (p.side_length - 1) / 2
    samples = rng.uniform(-extent, extent, (110, 2))
    dist = np.max(abs(samples[:, None, :] - pose[None, :, :2]), axis=2)
    point = samples[dist.min(axis=1).argmax()]
    nearby = np.argsort(np.sum((pose[:, :2] - point) ** 2, axis=1))[: min(8, p.n)]
    pick = rng.choice(nearby)
    pose[pick, :2] = point
    pose[nearby, 2] += rng.uniform(-0.65, 0.65, len(nearby))
    return np.r_[pose.ravel(), p.side_length - 0.1]


def improve(inc, restarts=None, seed=8039):
    """Return a certified improved Packing, or None, from a project's incumbent.

    The default search budget depends on size and remainder. Independent
    calls are deterministic for a fixed numerical environment and seed.
    """
    n = inc.n
    trials = budget(n) if restarts is None else restarts
    rng = np.random.default_rng(seed + 65537 * n)
    best = inc
    archive = [inc]
    finalist = []
    for i in range(trials):
        branch = i % 8
        parent = best if i % 3 == 0 else archive[rng.integers(len(archive))]
        if branch in (0, 1):
            z = buckled_grid(n, inc.side_length, rng)
            family = "buckled rack"
        elif branch in (2, 3):
            z = _pocket(parent, rng)
            family = "multi-angle pocket"
        elif branch == 4:
            z = v7._from_packing(parent)
            z[:-1] += rng.normal(0, 0.007, len(z) - 1)
            family = "incumbent compression"
        else:
            z = _cluster(parent, rng, branch % 2)
            family = "cluster hop"
        if branch != 4:
            shape = rng.uniform(0.20, 0.83)
            z = _relax(z, n, 0.22, 0.004, 125, shape)
            z = _relax(z, n, 0.16, 0.002, 125, (1 + shape) / 2)
        z = _relax(z, n, 0.13, 0.001, 160)
        if z[-1] > best.side_length + 0.12:
            continue
        z = _relax(z, n, 0.009, 0.00012, 230)
        chk = v7._packing(z[:-1].reshape(n, 3))
        chk.source = family
        if chk.side_length < best.side_length + 0.16 and all(
            abs(chk.side_length - q.side_length) > 0.001 for q in archive
        ):
            archive.append(chk)
            archive = sorted(archive, key=lambda q: q.side_length)[:9]
        if z[-1] > best.side_length + 0.008:
            continue
        z = _relax(z, n, 0.0005, 0.000008, 320)
        cand = v7._packing(z[:-1].reshape(n, 3))
        cand.source = family
        if cand.side_length < inc.side_length + 0.006:
            finalist.append(cand)
            if cand.side_length < best.side_length:
                best = cand
    for cand in sorted(finalist, key=lambda q: q.side_length)[:2]:
        polished = refine(cand, steps=32, seed=seed, safety_gap=2e-8)
        if polished is not None and polished.side_length < best.side_length:
            polished.source = cand.source + " + contact"
            best = polished
    if best.side_length >= inc.side_length - 1e-8:
        return None
    checked = v7._certify(best)
    if checked is not None:
        checked.source = best.source
    return checked


def budget(n):
    k = math.isqrt(n)
    mid = n - k * k <= k + 1
    if n <= 120:
        return (128 if n <= 45 else 64) if mid else 12
    return (20 if n <= 250 else 12) if mid else 4


def _worker(job):
    return improve(*job)


def profile(n=350, repeats=150):
    """Compare identical dense and bucketed objectives on a buckled test layout."""
    from timeit import repeat

    rng = np.random.default_rng(2791)
    z = buckled_grid(n, math.ceil(math.sqrt(n)), rng)
    xy = z[:-1].reshape(n, 3)[:, :2]
    neighbors = neighbor_pairs(xy, RADIUS + SKIN)
    dense = lambda: v7._energy(z, n, 1, 0.13, 0.001, 0.67)
    sparse = lambda: _energy(z, n, neighbors, 0.13, 0.001, 0.67)
    rebuilt = lambda: _energy(
        z, n, neighbor_pairs(xy, RADIUS + SKIN), 0.13, 0.001, 0.67
    )
    full, g = dense()
    local, h = sparse()
    rebuilt()
    if abs(full - local) > 1e-8 or np.max(abs(g - h)) > 1e-8:
        raise ArithmeticError("Dense and hashed objectives disagree")
    print(f"n={n}, dense pairs {n * (n - 1) // 2}, neighbor list {len(neighbors)}")
    print(
        f"Energy difference {abs(full - local):.3e}, gradient infinity difference {np.max(abs(g - h)):.3e}"
    )
    for name, fn in (("dense", dense), ("cached", sparse), ("rebuilt", rebuilt)):
        print(
            f"{name}: {min(repeat(fn, number=repeats, repeat=5)) * 1e6 / repeats:.2f} microseconds/evaluation"
        )


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=8039)
    parser.add_argument("--n", nargs="+", type=int)
    args = parser.parse_args()
    if args.profile:
        profile()
        return
    if args.baseline is None or args.out is None:
        parser.error("--baseline and --out are required for a search")
    targets = sorted(set(args.n or range(10, 351)))
    packings, _ = v7._read_submission(args.baseline, keep=targets)
    jobs = [
        (packings[n], budget(n), args.seed) for n in targets if math.isqrt(n) ** 2 != n
    ]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, p in zip(jobs, pool.map(_worker, jobs, chunksize=1)):
            if p is not None:
                wins[p.n] = p
                print(p.n, p.source, format(p.side_length, ".12f"), flush=True)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in wins.items())
    )


if __name__ == "__main__":
    main()
