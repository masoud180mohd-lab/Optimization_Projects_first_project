"""Original multi-angle shrink-and-relax solver for Squares in Squares, n=2..150.

Pressure contracts a free square box. Each unit has a center and an angle.
The optimizer first escapes contact networks using a disk-like surrogate,
vacancy moves, reflected arrangements and softly intersecting tilted blocks.
Every final relaxation uses the square separating-axis penalty. Uniform center
dilation, the repository Contact-LP and decimal-level validation give the result.
"""

from __future__ import annotations

import math
import multiprocessing
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numba import njit

from src.constructive import DEFAULT_SAFETY_GAP, Packing, normalize_packing
from src.contact_lp import refine
from src.validator import validate_puzzle

DEFAULT_V7_TARGETS = (
    11,
    17,
    28,
    29,
    37,
    39,
    41,
    50,
    54,
    69,
    70,
    87,
    88,
    102,
    107,
    123,
    129,
    130,
    146,
)


@njit(cache=True)
def _expand(z: np.ndarray, n: int, order: int) -> np.ndarray:
    """Expand independent variables into cyclic orbits about the box center."""
    pose = np.zeros((n, 3))
    groups = n // order
    for g in range(groups):
        x, y, t = z[3 * g : 3 * g + 3]
        for j in range(order):
            idx = g * order + j
            pose[idx, 0], pose[idx, 1], pose[idx, 2] = x, y, t
            if order == 2:
                x, y = -x, -y
            else:
                x, y = -y, x
    if groups * order < n:
        pose[-1, 2] = z[-2]
    return pose


@njit(cache=True)
def _energy(
    z: np.ndarray,
    n: int,
    order: int,
    pressure: float,
    eps: float,
    shape: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Return pressure * side plus squared wall and pair penetrations, and its gradient."""
    pose = _expand(z, n, order)
    grad = np.zeros((n, 3))
    side = z[-1]
    energy = pressure * side
    gside = pressure
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    for i in range(n):
        x, y, t = pose[i]
        ci, si = c[i], s[i]
        ac, ass = math.sqrt(ci * ci + eps * eps), math.sqrt(si * si + eps * eps)
        radius = 0.5 * (1 - shape + shape * (ac + ass))
        deriv = 0.5 * shape * ci * si * (1 / ass - 1 / ac)
        for dim in range(2):
            v = pose[i, dim]
            pen = abs(v) + radius - 0.5 * side
            if pen > 0:
                energy += pen * pen
                grad[i, dim] += math.copysign(2 * pen, v)
                grad[i, 2] += 2 * pen * deriv
                gside -= pen
        for j in range(i):
            dx, dy = x - pose[j, 0], y - pose[j, 1]
            if dx * dx + dy * dy > 2.0001:
                continue
            cj, sj = c[j], s[j]
            a, b = ci * dx + si * dy, ci * dy - si * dx
            d, e = cj * dx + sj * dy, cj * dy - sj * dx
            owner = i
            proj, tangent, nx, ny = a, b, ci, si
            if abs(b) > abs(proj):
                proj, tangent, nx, ny = b, -a, -si, ci
            if abs(d) > abs(proj):
                owner, proj, tangent, nx, ny = j, d, e, cj, sj
            if abs(e) > abs(proj):
                owner, proj, tangent, nx, ny = j, e, -d, -sj, cj
            cd, sd = ci * cj + si * sj, si * cj - ci * sj
            ac, ass = math.sqrt(cd * cd + eps * eps), math.sqrt(sd * sd + eps * eps)
            radial = math.sqrt(max(1e-26, dx * dx + dy * dy))
            pen = shape * (0.5 * (1 + ac + ass) - abs(proj)) + (1 - shape) * (
                1 - radial
            )
            if pen <= 0:
                continue
            energy += pen * pen
            force = -shape * math.copysign(2 * pen, proj)
            torque = shape * pen * cd * sd * (1 / ass - 1 / ac)
            radial_force = -2 * pen * (1 - shape) / radial
            fx, fy = force * nx + radial_force * dx, force * ny + radial_force * dy
            grad[i, 0] += fx
            grad[i, 1] += fy
            grad[j, 0] -= fx
            grad[j, 1] -= fy
            grad[i, 2] += torque
            grad[j, 2] -= torque
            grad[owner, 2] += force * tangent
    out = np.zeros_like(z)
    for g in range(n // order):
        for j in range(order):
            x, y, t = grad[g * order + j]
            if order == 2 and j == 1:
                x, y = -x, -y
            elif order == 4:
                for _ in range(j):
                    x, y = y, -x
            out[3 * g] += x
            out[3 * g + 1] += y
            out[3 * g + 2] += t
    if n % order:
        out[-2] = grad[-1, 2]
    out[-1] = gside
    return energy, out


@njit(cache=True)
def _angle_project(grad: np.ndarray, labels: np.ndarray) -> None:
    n = len(labels)
    total = np.zeros(n)
    count = np.zeros(n)
    for i in range(n):
        j = labels[i]
        if j >= 0:
            total[j] += grad[3 * i + 2]
            count[j] += 1
    for i in range(n):
        j = labels[i]
        grad[3 * i + 2] = total[j] / count[j] if j >= 0 else 0.0


@njit(cache=True)
def _fold(grad: np.ndarray, n: int, pairs: int) -> None:
    if pairs < 0:
        return
    for j in range(pairs):
        a, b = 6 * j, 6 * j + 3
        x = (grad[a] + grad[b + 1]) * 0.5
        y = (grad[a + 1] + grad[b]) * 0.5
        t = (grad[a + 2] - grad[b + 2]) * 0.5
        grad[a], grad[a + 1], grad[a + 2] = x, y, t
        grad[b], grad[b + 1], grad[b + 2] = y, x, -t
    for j in range(2 * pairs, n):
        i = 3 * j
        grad[i] = grad[i + 1] = 0.5 * (grad[i] + grad[i + 1])
        grad[i + 2] = 0.0


@njit(cache=True)
def _relax(
    z: np.ndarray,
    n: int,
    order: int,
    pressure: float,
    eps: float,
    steps: int,
    pairs: int = -1,
    shape: float = 1.0,
    labels=None,
) -> np.ndarray:
    """Limited-memory BFGS with Armijo backtracking, in independent coordinates."""
    mem = 7
    ds = np.zeros((mem, len(z)))
    dg = np.zeros_like(ds)
    rho = np.zeros(mem)
    alpha = np.zeros(mem)
    used = 0
    head = 0
    val, grad = _energy(z, n, order, pressure, eps, shape)
    _fold(grad, n, pairs)
    if labels is not None:
        _angle_project(grad, labels)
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
            newval, newgrad = _energy(trial, n, order, pressure, eps, shape)
            _fold(newgrad, n, pairs)
            if labels is not None:
                _angle_project(newgrad, labels)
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


def _from_packing(p: Packing) -> np.ndarray:
    x, y, a, side = normalize_packing(p.xs, p.ys, p.angles)
    return np.r_[np.column_stack((x - side / 2, y - side / 2, a)).ravel(), side]


def _mirror_start(p: Packing, rng: np.random.Generator, iteration: int):
    pose = _from_packing(p)[:-1].reshape(-1, 3).copy()
    if iteration & 1:
        pose[:, 0] *= -1
        pose[:, 2] *= -1
    if iteration & 2:
        pose[:, [0, 1]] = pose[:, [1, 0]]
        pose[:, 2] *= -1
    x, y = pose[:, :2].T
    sep = x - y
    desired = np.count_nonzero(abs(sep) < 0.32)
    diagonal = int(np.clip(desired + ((p.n - desired) % 2), p.n % 2, p.n))
    pairs = (p.n - diagonal) // 2
    fixed = np.argsort(abs(sep), kind="stable")[:diagonal]
    pool = np.ones(p.n, bool)
    pool[fixed] = False
    ii = np.flatnonzero(pool)
    ids = ii[np.argsort(sep[ii], kind="stable")[::-1][:pairs]]
    half = pose[ids].copy()
    axis_angle = half[:, 2]
    w = np.minimum(1.0, 2.5 * abs(np.sin(2 * axis_angle)))
    phase = (half[:, 0] - half[:, 1]) / p.side_length
    amplitude = rng.uniform(-0.38, 0.38)
    half[:, 2] += w * (phase * amplitude + rng.normal(0, 0.045, pairs))
    half[:, :2] += rng.normal(0, 0.06, (pairs, 2))
    reflected = half[:, [1, 0, 2]].copy()
    reflected[:, 2] *= -1
    result = np.empty((p.n, 3))
    result[: 2 * pairs : 2] = half
    result[1 : 2 * pairs : 2] = reflected
    result[2 * pairs :, :2] = np.mean(pose[fixed, :2], axis=1)[:, None]
    result[2 * pairs :, 2] = np.round(pose[fixed, 2] / (np.pi / 4)) * (np.pi / 4)
    return np.r_[result.ravel(), p.side_length - 0.095], pairs


@njit(cache=True)
def _scale(pose: np.ndarray, gap: float) -> float:
    """Smallest uniform center dilation satisfying all separating-axis gaps."""
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    scale = 1.0
    for i in range(len(pose)):
        for j in range(i):
            dx, dy = pose[i, 0] - pose[j, 0], pose[i, 1] - pose[j, 1]
            if dx * dx + dy * dy > 2.01:
                continue
            d = max(
                abs(dx * c[i] + dy * s[i]),
                abs(dy * c[i] - dx * s[i]),
                abs(dx * c[j] + dy * s[j]),
                abs(dy * c[j] - dx * s[j]),
            )
            if d < 1e-8:
                return 1e12
            h = 0.5 * (
                1 + abs(c[i] * c[j] + s[i] * s[j]) + abs(s[i] * c[j] - c[i] * s[j])
            )
            scale = max(scale, (h + gap) / d)
    return scale


def _packing(pose: np.ndarray) -> Packing:
    scale = _scale(pose, DEFAULT_SAFETY_GAP + 3e-10)
    x, y, a, L = normalize_packing(pose[:, 0] * scale, pose[:, 1] * scale, pose[:, 2])
    return Packing(len(x), x, y, a, L, "v7_shrink_relax")


def _orbit_start(n: int, order: int, side: float, rng: np.random.Generator) -> np.ndarray:
    groups = n // order
    if rng.random() < 0.55:
        k = math.ceil(math.sqrt(n)) + rng.integers(0, 2)
        v = np.arange(k) - (k - 1) * 0.5
        x, y = np.meshgrid(v, v)
        keep = (x > 0) & (y >= 0) if order == 4 else ((x > 0) | ((x == 0) & (y > 0)))
        points = np.column_stack((x[keep], y[keep]))
    else:
        points = np.empty((0, 2))
    if len(points) >= groups:
        points = points[rng.choice(len(points), groups, replace=False)].copy()
        points += rng.normal(0, 0.14, points.shape)
    else:
        extent = (side - 1) / 2
        points = np.empty((groups, 2))
        occupied = np.zeros((1 if n % order else 0, 2))
        for i in range(groups):
            sample = rng.uniform(0, extent, (32, 2))
            if order == 2:
                sample[:, 1] = rng.uniform(-extent, extent, len(sample))
            images = sample.copy()
            distance = np.full(len(sample), 1e6)
            for _ in range(1, order):
                images = (
                    -images
                    if order == 2
                    else np.column_stack((-images[:, 1], images[:, 0]))
                )
                distance = np.minimum(distance, np.sum((images - sample) ** 2, axis=1))
            for v in occupied:
                distance = np.minimum(distance, np.sum((sample - v) ** 2, axis=1))
            point = sample[np.argmax(distance)]
            points[i] = point
            for _ in range(order):
                occupied = np.vstack((occupied, point))
                point = -point if order == 2 else np.array([-point[1], point[0]])
    angles = rng.uniform(-0.65, 0.65, groups)
    z = np.column_stack((points, angles)).ravel()
    if n % order:
        z = np.append(z, rng.uniform(0, np.pi / 4))
    return np.append(z, side - 0.12)


def _vacancies(n: int, side: float, rng: np.random.Generator) -> np.ndarray:
    """Start a fault through a grid by spreading missing cells across both axes."""
    h = math.ceil(math.sqrt(n))
    mask = np.ones((h, h), bool)
    row = rng.permutation(h)
    if rng.random() < 0.55:
        col = (row * rng.choice([-1, 1]) + rng.integers(h)) % h
    else:
        col = rng.permutation(h)
    count = min(h, h * h - n)
    mask[row[:count], col[:count]] = False
    if h * h - n > count:
        ids = rng.choice(np.flatnonzero(mask), h * h - n - count, replace=False)
        mask.ravel()[ids] = False
    y, x = np.nonzero(mask)
    fx = np.cumsum(~mask, axis=1)[y, x] - 0.5 * (~mask).sum(axis=1)[y]
    fy = np.cumsum(~mask, axis=0)[y, x] - 0.5 * (~mask).sum(axis=0)[x]
    x = x - (h - 1) / 2 - rng.uniform(0.25, 0.95) * fx
    y = y - (h - 1) / 2 - rng.uniform(0.25, 0.95) * fy
    return np.r_[np.column_stack((x, y, rng.normal(0, 0.33, n))).ravel(), side - 0.1]


def _disturb(p: Packing, rng: np.random.Generator, amplitude: float) -> np.ndarray:
    """Rotate a neighborhood coherently or move a square into an interior void."""
    z = _from_packing(p)
    pose = z[:-1].reshape(-1, 3)
    pts = pose[:, :2]
    center = pts[rng.integers(p.n)].copy()
    if rng.random() < 0.38:
        free = rng.uniform(-0.5 * (z[-1] - 1), 0.5 * (z[-1] - 1), (90, 2))
        crowd = np.min(np.max(abs(free[:, None, :] - pts[None, :, :]), axis=2), axis=1)
        hole = free[crowd.argmax()]
        distances = np.linalg.norm(pts - hole, axis=1)
        near = np.flatnonzero((distances > 0.5) & (distances < 2.8))
        if len(near):
            idx = rng.choice(near)
            pts[idx] = hole
            pose[idx, 2] += rng.uniform(-0.78, 0.78)
            center = hole
    delta = pts - center
    weight = np.exp(-np.sum(delta * delta, axis=1) / rng.uniform(1.4, 7.0))
    angles = rng.uniform(-1, 1) * amplitude * weight
    c, s = np.cos(angles), np.sin(angles)
    pts[:] = center + np.column_stack(
        (c * delta[:, 0] - s * delta[:, 1], s * delta[:, 0] + c * delta[:, 1])
    )
    pose[:, 2] += angles
    pose += weight[:, None] * rng.normal(0, 0.17 * amplitude, pose.shape)
    z[-1] -= 0.16
    return z


@njit(cache=True)
def _min_gap(pose: np.ndarray) -> float:
    """Minimum SAT clearance. Pairs farther than 1.5 cannot affect a 2e-8 check."""
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    gap = np.inf
    for i in range(len(pose)):
        for j in range(i):
            dx, dy = pose[i, 0] - pose[j, 0], pose[i, 1] - pose[j, 1]
            if dx * dx + dy * dy > 2.25:
                continue
            extent = 0.5 * (
                1 + abs(c[i] * c[j] + s[i] * s[j]) + abs(c[i] * s[j] - s[i] * c[j])
            )
            distance = max(
                abs(dx * c[i] + dy * s[i]),
                abs(dy * c[i] - dx * s[i]),
                abs(dx * c[j] + dy * s[j]),
                abs(dy * c[j] - dx * s[j]),
            )
            gap = min(gap, distance - extent)
    return gap


def _certify(p: Packing) -> Packing | None:
    raw = tuple([format(v, ".16f") for v in col] for col in (p.xs, p.ys, p.angles))
    pose = np.column_stack([np.asarray(col, float) for col in raw])
    if not np.all(np.isfinite(pose)) or _min_gap(pose) < DEFAULT_SAFETY_GAP:
        return None
    res = validate_puzzle(p.n, *pose.T, raw_strings=raw)
    if res.valid and res.ambiguous_pairs_checked == 0 and res.side_length is not None:
        return Packing(p.n, *pose.T, res.side_length, "v7_shrink_relax")
    return None


def _finish(
    incumbent: Packing,
    best: Packing,
    shortlist: list[Packing],
    steps: int,
    seed: int,
) -> Packing | None:
    candidates = [best]
    for p in sorted(shortlist, key=lambda t: t.side_length)[:2]:
        polished = refine(p, steps=steps, seed=seed, safety_gap=DEFAULT_SAFETY_GAP)
        if polished is not None:
            candidates.append(polished)
    for p in sorted(candidates, key=lambda t: t.side_length):
        if p.side_length >= incumbent.side_length - 1e-8:
            break
        checked = _certify(p)
        if checked is not None and checked.side_length < incumbent.side_length - 1e-8:
            return checked
    return None


def _fan_task(args):
    incumbent, starts, seed = args
    n = incumbent.n
    rng = np.random.default_rng(seed + n * 2971)
    best = incumbent
    shortlist = []
    for p in starts:
        for i in range(8):
            z, pairs = _mirror_start(p, rng, i)
            z = _relax(z, n, 1, 0.18, 0.003, 250, pairs)
            if z[-1] > best.side_length + 0.05:
                continue
            z = _relax(z, n, 1, 0.018, 0.00045, 350, pairs)
            if z[-1] > best.side_length + 0.008:
                continue
            z = _relax(z, n, 1, 0.0013, 0.000025, 450, pairs)
            trial = _packing(_expand(z, n, 1))
            if trial.side_length < best.side_length + 0.01:
                shortlist.append(trial)
                if trial.side_length < best.side_length:
                    best = trial
    return n, _finish(incumbent, best, shortlist, 42, seed)


@njit(cache=True)
def _defect(
    n: int,
    L: float,
    p: int,
    q: int,
    theta: float,
    cx: float,
    cy: float,
    write_pose: bool,
) -> tuple[float, np.ndarray]:
    """Allow a few shell contacts to penetrate a solid block at the restart side."""
    k = int(math.sqrt(n))
    f = L - k
    c, s = math.cos(theta), math.sin(theta)
    rx, ry = 0.5 * (p * c + q * s), 0.5 * (p * s + q * c)
    wall = max(0.0, abs(cx) + rx - L / 2) ** 2 + max(0.0, abs(cy) + ry - L / 2) ** 2
    gaps = np.zeros(k * k)
    pts = np.empty((k * k, 2))
    for i in range(k):
        for j in range(k):
            x, y = i - (k - 1) * 0.5, j - (k - 1) * 0.5
            dx, dy = x - cx, y - cy
            u, v = c * dx + s * dy, c * dy - s * dx
            h = 0.5 * (1 - f)
            g = abs(dx) - rx - h
            nx, ny = dx, dy
            vertical = abs(dy) - ry - h
            val = abs(u) - p / 2 - h * (c + s)
            val2 = abs(v) - q / 2 - h * (c + s)
            g = max(g, vertical)
            if val > g:
                g = val
                nx, ny = c * u, s * u
            if val2 > g:
                g = val2
                nx, ny = -s * v, c * v
            idx = i * k + j
            gaps[idx] = g
            pts[idx, 0] = x + math.copysign(0.5 * f, nx)
            pts[idx, 1] = y + math.copysign(0.5 * f, ny)
    keep = n - p * q
    idx = np.argsort(gaps)
    penalty = wall
    for a in range(k * k - keep, k * k):
        g = min(0.0, gaps[idx[a]])
        penalty += g * g
    pose = np.zeros((n if write_pose else 0, 3))
    if write_pose:
        for i in range(p):
            for j in range(q):
                u, v = i - (p - 1) * 0.5, j - (q - 1) * 0.5
                a = i * q + j
                pose[a, 0], pose[a, 1], pose[a, 2] = (
                    cx + c * u - s * v,
                    cy + s * u + c * v,
                    theta,
                )
        for j in range(keep):
            pose[p * q + j, :2] = pts[idx[-j - 1]]
    return penalty, pose


@njit(cache=True)
def _defect_recipes(n: int, L: float) -> np.ndarray:
    """Rank original oblique blocks by the squared shell penetration at a trial side."""
    k = int(math.sqrt(n))
    result = np.empty(((2 * k + 4) * (k + 2) * 3, 6))
    cnt = 0
    for p in range(1, 2 * k + 4):
        for q in range(1, min(k + 1, p) + 1):
            if p * q < n - k * k or p * q >= n:
                continue
            for lo, hi in ((10, 25), (25, 40), (40, 46)):
                best = 0.23
                record = np.zeros(3)
                for deg in range(lo, hi, 5):
                    theta = math.radians(deg)
                    c, s = math.cos(theta), math.sin(theta)
                    if p * c + q * s > L + 0.5 or p * s + q * c > L + 0.5:
                        continue
                    for u in range(-2, 3):
                        for v in range(3):
                            cx, cy = u * 0.24, v * 0.24
                            loss, _ = _defect(n, L, p, q, theta, cx, cy, False)
                            if loss < best:
                                best = loss
                                record[0], record[1], record[2] = theta, cx, cy
                if best < 0.23:
                    result[cnt, 0], result[cnt, 1], result[cnt, 2] = best, p, q
                    result[cnt, 3:] = record
                    cnt += 1
    return result[:cnt]


def _defect_task(args):
    incumbent, seed = args
    n = incumbent.n
    rng = np.random.default_rng(seed + 607 * n)
    L = incumbent.side_length - 0.07
    entries = _defect_recipes(n, L)
    best = incumbent
    shortlist = []
    for row in entries[np.argsort(entries[:, 0], kind="stable")][:22]:
        _, p, q, t, x, y = row
        _, pose = _defect(n, L, int(p), int(q), t, x, y, True)
        for trial in range(3):
            start = pose.copy()
            if trial:
                a = int(p * q)
                along = np.linspace(-1, 1, int(p)).repeat(int(q))
                start[:a, 2] += (
                    along * (-1 if trial == 1 else 1) * rng.uniform(0.09, 0.32)
                )
            start += rng.normal(0, 0.018, start.shape)
            z = _relax(np.r_[start.ravel(), L], n, 1, 0.22, 0.004, 230)
            if z[-1] > best.side_length + 0.06:
                continue
            z = _relax(z, n, 1, 0.015, 0.0005, 270)
            if z[-1] > best.side_length + 0.008:
                continue
            z = _relax(z, n, 1, 0.001, 0.00002, 350)
            candidate = _packing(_expand(z, n, 1))
            if candidate.side_length < best.side_length + 0.008:
                shortlist.append(candidate)
                if candidate.side_length < best.side_length:
                    best = candidate
    return n, _finish(incumbent, best, shortlist, 36, seed)


def _melt_task(args):
    """Change the contact graph in a disk-like surrogate, then restore square SAT."""
    inc, trials, seed = args
    n = inc.n
    rng = np.random.default_rng(seed + n * 18593)
    best = inc
    shortlist = []
    for i in range(trials):
        order = 1
        if i % 6 == 1:
            order = 4 if n % 4 < 2 else 2
            z = _orbit_start(n, order, best.side_length, rng)
        elif i % 6 == 2:
            z = _vacancies(n, best.side_length, rng)
        elif i % 6 == 3:
            h = math.ceil(math.sqrt(n)) + (i // 6) % 2
            side = inc.side_length
            x, y = np.meshgrid(np.arange(h), np.arange(h))
            xs = x + 0.5 * (y % 2)
            pts = np.column_stack((xs.ravel(), (np.sqrt(3) * 0.5 * y).ravel()))
            pts -= pts.mean(axis=0)
            ranks = np.max(abs(pts), axis=1) + rng.normal(0, 0.35, len(pts))
            pts = pts[np.argsort(ranks)[:n]]
            z = np.r_[
                np.column_stack((pts, rng.uniform(0, np.pi / 2, n))).ravel(), side - 0.2
            ]
        else:
            z = _disturb(best, rng, rng.uniform(0.18, 1.2))
        first = rng.uniform(0.05, 0.72)
        z = _relax(z, n, order, 0.28, 0.008, 145, -1, first)
        z = _relax(z, n, order, 0.20, 0.005, 180, -1, (1 + first) / 2)
        z = _relax(z, n, order, 0.17, 0.004, 185)
        if z[-1] > best.side_length + 0.045:
            continue
        z = _relax(z, n, order, 0.014, 0.0004, 290)
        if z[-1] > best.side_length + 0.008:
            continue
        z = _relax(z, n, order, 0.001, 0.00002, 340)
        p = _packing(_expand(z, n, order))
        if p.side_length < best.side_length + 0.008:
            shortlist.append(p)
            if p.side_length < best.side_length:
                best = p
    return n, _finish(inc, best, shortlist, 35, seed)


def _hinges(pose: np.ndarray, rng: np.random.Generator, trial: int):
    """Tie rotations within oblique columns, retaining independent translations."""
    pose = pose.copy()
    n = len(pose)
    mask = abs(np.sin(2 * pose[:, 2])) > 0.17
    ids = np.flatnonzero(mask)
    labels = np.full(n, -1, np.int64)
    pose[~mask, 2] = 0.0
    if not len(ids):
        return pose, labels
    theta = np.median(pose[ids, 2] % (0.5 * np.pi))
    theta += trial % 2 * 0.5 * np.pi
    coords = pose[ids, 0] * math.cos(theta) + pose[ids, 1] * math.sin(theta)
    bins = np.rint((coords - coords.min()) / (1.0 + (trial // 2) % 2)).astype(int)
    if trial % 5 == 4:
        bins = np.arange(len(ids))
    tilt = np.exp(4j * pose[ids, 2])
    twist = rng.uniform(-0.34, 0.34)
    for j in np.unique(bins):
        use = bins == j
        members = ids[use]
        phase = np.angle(tilt[use].mean()) * 0.25
        rotation = (
            twist * (np.mean(coords[use]) - coords.mean()) / max(1.0, np.ptp(coords))
        )
        pose[members, 2] = phase + rotation + rng.normal(0, 0.028)
        labels[members] = members[0]
    return pose, labels


def _hinge_task(args):
    inc, seed = args
    n = inc.n
    rng = np.random.default_rng(seed + 631 * n)
    L = inc.side_length - 0.065
    rows = _defect_recipes(n, L)
    starts = [_from_packing(inc)[:-1].reshape(-1, 3)]
    for row in rows[np.argsort(rows[:, 0], kind="stable")][:15]:
        _, p, q, t, x, y = row
        starts.append(_defect(n, L, int(p), int(q), t, x, y, True)[1])
    best = inc
    shortlist = []
    for pose in starts:
        for trial in range(5):
            initial, labels = _hinges(pose, rng, trial)
            if np.all(labels < 0):
                break
            z = np.r_[initial.ravel(), L]
            z = _relax(z, n, 1, 0.15, 0.002, 200, -1, 1.0, labels)
            if z[-1] > best.side_length + 0.06:
                continue
            z = _relax(z, n, 1, 0.018, 0.00015, 300, -1, 1.0, labels)
            z = _relax(z, n, 1, 0.006, 0.00008, 250)
            if z[-1] > best.side_length + 0.005:
                continue
            z = _relax(z, n, 1, 0.0005, 0.000008, 350)
            p = _packing(_expand(z, n, 1))
            if p.side_length < best.side_length + 0.008:
                shortlist.append(p)
                if p.side_length < best.side_length:
                    best = p
    return n, _finish(inc, best, shortlist, 40, seed)


def _arch_task(args):
    inc, seed = args
    n = inc.n
    L = inc.side_length - 0.06
    rows = _defect_recipes(n, L)
    starts = [inc]
    for row in rows[np.argsort(rows[:, 0], kind="stable")][:10]:
        _, p, q, t, x, y = row
        _, pose = _defect(n, L, int(p), int(q), t, x, y, True)
        xs, ys, angles, side = normalize_packing(*pose.T)
        starts.append(Packing(n, xs, ys, angles, side, "v7_arch_seed"))
    return _fan_task((inc, starts, seed))


def _symmetric_disk_task(args):
    """Anneal reflection orbits from fresh grid vacancies and off-grid donor kicks."""
    inc, trials, seed = args
    n = inc.n
    best = inc
    rng = np.random.default_rng(seed + 3637 * n)
    shortlist = []
    for i in range(trials):
        if i % 4 == 0:
            start = best
        else:
            if i % 4 == 1:
                raw = _disturb(inc, rng, rng.uniform(0.25, 1.8))[:-1].reshape(-1, 3)
            elif i % 4 == 2:
                raw = _vacancies(n, inc.side_length, rng)[:-1].reshape(-1, 3)
            else:
                raw = _expand(_orbit_start(n, 2, inc.side_length, rng), n, 2)
            x, y, a, L = normalize_packing(*raw.T)
            start = Packing(n, x, y, a, L, "reflection restart")
        z, pairs = _mirror_start(start, rng, i)
        z[-1] = inc.side_length - 0.13
        z = _relax(z, n, 1, 0.24, 0.006, 165, pairs, rng.uniform(0.12, 0.70))
        z = _relax(z, n, 1, 0.15, 0.004, 230, pairs)
        if z[-1] > best.side_length + 0.04:
            continue
        z = _relax(z, n, 1, 0.012, 0.0004, 260, pairs)
        if z[-1] > best.side_length + 0.008:
            continue
        z = _relax(z, n, 1, 0.0012, 0.00002, 340, pairs)
        z = _relax(z, n, 1, 0.0006, 0.00001, 180)
        p = _packing(_expand(z, n, 1))
        if p.side_length < best.side_length + 0.008:
            shortlist.append(p)
            if p.side_length < best.side_length:
                best = p
    return n, _finish(inc, best, shortlist, 40, seed)


def _jobs(incumbents, targets, seed):
    """Allocate the deeper restarts to the lower half of each grid remainder cycle."""
    for n in sorted(targets):
        if not 2 <= n <= 150 or math.isqrt(n) ** 2 == n:
            continue
        inc = incumbents[n]
        k = math.isqrt(n)
        mid = n - k * k <= k + 1
        trials = (448 if n < 31 else 128 if n <= 77 else 54) if mid else 4
        yield "disk", inc, trials, seed + 2102
        if mid:
            if 5 <= n <= 73:
                yield "disk", inc, 640 if n < 31 else 112, seed + 1010
                yield "reflected disk", inc, 180 if n < 31 else 72, seed
            yield "free columns", inc, 0, seed
            yield "linked columns", inc, 0, seed
            yield "mirror", inc, 0, seed


def _worker(job):
    name, inc, trials, seed = job
    if name == "disk":
        n, p = _melt_task((inc, trials, seed))
    elif name == "reflected disk":
        n, p = _symmetric_disk_task((inc, trials, seed))
    elif name == "free columns":
        n, p = _defect_task((inc, seed))
    elif name == "linked columns":
        n, p = _hinge_task((inc, seed))
    else:
        n, p = _arch_task((inc, seed))
    if p is not None:
        p.source = f"v7 {name} seed {seed}"
    return n, p


def _warm_numba() -> None:
    z = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 2.5], dtype=np.float64)
    _energy(z, 2, 1, 0.1, 0.01, 1.0)
    _relax(z, 2, 1, 0.1, 0.01, 2, -1, 1.0, np.array([-1, -1], dtype=np.int64))
    pose = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    _scale(pose, DEFAULT_SAFETY_GAP)
    _min_gap(pose)
    _defect(5, 2.7, 1, 1, 0.4, 0.0, 0.0, True)
    _defect_recipes(5, 2.7)


def generate(incumbents, *, ns=None, workers=1, seed=7109):
    """Return a dict of certified Packing improvements over the supplied originals."""
    targets = {n for n in incumbents if 2 <= n <= 150} if ns is None else set(ns)
    if workers < 1 or any(n < 1 or n > 1000 for n in targets):
        raise ValueError("Expected positive workers and puzzle sizes in 1..1000")
    for n in targets:
        if 2 <= n <= 150 and (n not in incumbents or incumbents[n].n != n):
            raise ValueError(f"Missing original packing for n={n}")
    _warm_numba()
    jobs = list(_jobs(incumbents, targets, seed))
    jobs.sort(key=lambda j: j[1].n * max(j[2], 25), reverse=True)
    wins: dict[int, Packing] = {}
    if workers > 1 and len(jobs) >= 2:
        with multiprocessing.Pool(processes=workers) as pool:
            results = pool.map(_worker, jobs, chunksize=1)
    else:
        results = [_worker(j) for j in jobs]
    for n, p in results:
        if p is not None and (n not in wins or p.side_length < wins[n].side_length):
            wins[n] = p
    return {n: wins[n] for n in sorted(wins)}


def search_shrink_relax(
    packings: Mapping[int, Packing],
    target_ns: Sequence[int] | None = DEFAULT_V7_TARGETS,
    workers: int | None = None,
    seed: int = 7109,
    v5_seed_csv: str | Path | None = Path("submissions/submission_v5.csv"),
) -> dict[int, Packing]:
    """Run v7 multi-angle shrink-and-relax on selected puzzle sizes in 2..150."""
    targets = (
        {n for n in packings if 2 <= n <= 150}
        if target_ns is None
        else {int(n) for n in target_ns if 2 <= int(n) <= 150}
    )
    if not targets:
        return {}

    starts = {n: packings[n] for n in targets if n in packings}
    if v5_seed_csv is not None:
        v5_path = Path(v5_seed_csv)
        if v5_path.is_file():
            v5_packings, _ = _read_submission(v5_path, keep=targets)
            starts.update(v5_packings)

    num_workers = workers if workers is not None else min(os.cpu_count() or 1, 8)
    candidates = generate(starts, ns=targets, workers=num_workers, seed=seed)
    return {
        n: p
        for n, p in sorted(candidates.items())
        if n in packings and p.side_length < packings[n].side_length - 1e-9
    }


def _read_submission(path, keep=()):
    import pandas as pd

    coords = ["x", "y", "angle"]
    frame = pd.read_csv(
        path, usecols=["n", "square_id", *coords], dtype={c: str for c in coords}
    )
    packings = {}
    bounds = {}
    keep = set(keep)
    for n, group in frame.groupby("n"):
        n = int(n)
        group = group.sort_values("square_id")
        if not np.array_equal(group.square_id, np.arange(n)):
            raise ValueError(f"Invalid or missing square IDs at n={n} in {path}")
        x, y, t, side = normalize_packing(group.x, group.y, group.angle)
        if not np.isfinite(side):
            raise ValueError(f"Nonfinite coordinates at n={n} in {path}")
        bounds[n] = side
        if n in keep:
            packings[n] = Packing(n, x, y, t, side, "user submission")
    if set(bounds) != set(range(1, 1001)):
        raise ValueError(f"Expected all 1000 puzzles in {path}")
    return packings, bounds


def _write_winners(path, wins):
    import csv

    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "n", "square_id", "x", "y", "angle"])
        for n, p in sorted(wins.items()):
            for i, row in enumerate(zip(p.xs, p.ys, p.angles, strict=True)):
                writer.writerow(
                    [n * (n - 1) // 2 + i, n, i, *(format(v, ".16f") for v in row)]
                )


def _verify_winners(path):
    import pandas as pd

    frame = pd.read_csv(path, dtype={c: str for c in ("x", "y", "angle")})
    wins = {}
    for n, g in frame.groupby("n"):
        g = g.sort_values("square_id")
        if not np.array_equal(g.square_id, np.arange(n)):
            raise ValueError(f"Incomplete or duplicate winner at n={n}")
        literals = tuple(g[col].tolist() for col in ("x", "y", "angle"))
        pose = np.array(literals, dtype=float).T.copy()
        result = validate_puzzle(n, *pose.T, raw_strings=literals)
        if (
            not result.valid
            or result.ambiguous_pairs_checked
            or result.side_length is None
            or _min_gap(pose) < DEFAULT_SAFETY_GAP
        ):
            raise ValueError(f"Failed certification at n={n}: {result}")
        wins[n] = Packing(n, *pose.T, result.side_length, "decimal replay")
    return wins


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("submissions/submission_v5.csv"),
        help="Original full submission used to seed the search",
    )
    parser.add_argument(
        "--prior", type=Path, help="Additional full baseline, e.g. submission_v6.csv"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--n", nargs="+", type=int, help="Search only these puzzle sizes"
    )
    parser.add_argument("--seed", type=int, default=7109)
    parser.add_argument(
        "--write-winners", type=Path, help="Write the certified replacement rows"
    )
    parser.add_argument(
        "--write-full",
        type=Path,
        help="Export all 1000 puzzles, enforce the clearance on inherited rows too, and certify the file",
    )
    parser.add_argument(
        "--verify-winners",
        type=Path,
        help="Recheck a generated winners CSV and score its full-range merge",
    )
    args = parser.parse_args()
    inputs = {
        path.resolve()
        for path in (args.baseline, args.prior, args.verify_winners)
        if path
    }
    outputs = [path.resolve() for path in (args.write_winners, args.write_full) if path]
    if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
        parser.error("Choose distinct input and output paths")
    targets = set(range(2, 151)) if args.n is None else set(args.n)
    keep = range(1, 1001) if args.write_full else targets
    starts, base = _read_submission(args.baseline, keep)
    inherited = starts.copy() if args.write_full else {}
    prior = base.copy()
    if args.prior:
        earlier, other = _read_submission(args.prior, keep if args.write_full else ())
        prior = {n: min(base[n], other[n]) for n in base}
        if args.write_full:
            inherited.update({n: p for n, p in earlier.items() if other[n] <= base[n]})
    now = time.perf_counter()
    if args.verify_winners:
        if args.n:
            parser.error("--verify-winners uses all sizes in the supplied patch")
        candidates = _verify_winners(args.verify_winners)
    else:
        candidates = generate(starts, ns=targets, workers=args.workers, seed=args.seed)
    wins = {n: p for n, p in candidates.items() if p.side_length < prior[n] - 1e-8}
    if args.write_winners:
        _write_winners(args.write_winners, wins)
        checked = _verify_winners(args.write_winners)
        if wins.keys() != checked.keys() or any(
            abs(checked[n].side_length - p.side_length) > 1e-12 for n, p in wins.items()
        ):
            raise ArithmeticError(
                "Winner sides changed after writing and reading the CSV"
            )
    print(
        f"Original {args.baseline.name} | prior {args.prior.name if args.prior else args.baseline.name}"
    )
    print("   n       prior side         v7 side       score gain    clearance")
    min_gap = np.inf
    for n, p in sorted(wins.items()):
        gap = _min_gap(np.column_stack((p.xs, p.ys, p.angles)))
        min_gap = min(min_gap, gap)
        print(
            f"{n:4d}  {prior[n]:15.11f} {p.side_length:15.11f} {(prior[n] - p.side_length) / math.sqrt(n):14.11f}  {gap:.10e}"
        )

    def score(bounds):
        return math.fsum(
            max(0.0, side / math.sqrt(n) - 1.0) for n, side in bounds.items()
        )

    merged = prior | {n: p.side_length for n, p in wins.items()}
    own = base | {
        n: p.side_length for n, p in candidates.items() if p.side_length < base[n]
    }
    print(
        f"Across n=1..1000 | validated v7 replacements {len(wins)} | ambiguous pairs in replacements 0"
    )
    print(
        f"Required clearance {DEFAULT_SAFETY_GAP:.1e} | minimum near-pair clearance {min_gap:.12e}"
    )
    print(f"Original score             {score(base):.12f}")
    print(f"Prior score                {score(prior):.12f}")
    print(f"Final merged score         {score(merged):.12f}")
    print(f"V7 incremental gain        {score(prior) - score(merged):.12f}")
    print(f"Total gain from original   {score(base) - score(merged):.12f}")
    print(f"V7 patch alone on original {score(base) - score(own):.12f}")
    if args.write_full:
        full = inherited | wins
        adjusted = 0
        for n, p in inherited.items():
            if n in wins:
                continue
            pose = np.column_stack((p.xs, p.ys, p.angles))
            if _min_gap(pose) < DEFAULT_SAFETY_GAP + 5e-13:
                full[n] = _packing(pose)
                adjusted += 1
        _write_winners(args.write_full, full)
        verified = _verify_winners(args.write_full)
        if set(verified) != set(range(1, 1001)):
            raise ArithmeticError("The exported full submission is incomplete")
        certified_score = score({n: p.side_length for n, p in verified.items()})
        clearance = min(
            _min_gap(np.column_stack((p.xs, p.ys, p.angles))) for p in verified.values()
        )
        print(f"Full exported CSV          {args.write_full.name}")
        print(
            f"Certified puzzles          {len(verified)} | ambiguous pairs 0 | minimum near-pair clearance {clearance:.12e}"
        )
        print(
            f"Inherited layouts padded   {adjusted} | score cost {certified_score - score(merged):.12f}"
        )
        print(f"Fully certified score      {certified_score:.12f}")
        print(f"Certified gain over prior  {score(prior) - certified_score:.12f}")
        print(f"Certified gain over v5     {score(base) - certified_score:.12f}")
    print(f"Elapsed seconds {time.perf_counter() - now:.2f}")


if __name__ == "__main__":
    main()
