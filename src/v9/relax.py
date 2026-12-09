"""Rectangular shrink-and-relax and a trust-region contact LP.

The scalar objective f controls the two independent spans W=a+f and H=c+f.
The gradient of either wall's penetration with respect to f is -1/2.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src import contact_lp
from src.v8.shrink_relax_v8 import _relax

from .bricks import GAP, normalize, safe, save


def rack(a, c, n, rng):
    # Punch a wandering channel through an overfull grid. Neighboring rows
    # shear in opposite directions towards the vacancies.
    w, h = a + 1, c + 1
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    x, y = xx.ravel().astype(float), yy.ravel().astype(float)
    phase = rng.uniform(0, 2 * np.pi)
    wave = np.sin(phase + 2 * np.pi * y / h) * rng.uniform(0.3, 0.55) * w
    seam = (w - 1) / 2 + wave
    order = np.argsort(abs(x - seam) + rng.uniform(-0.8, 0.8, len(x)))
    ids = order[max(0, len(x) - n) :]
    sgn = np.sign(seam[ids] - x[ids])
    px = x[ids] + rng.uniform(0.1, 0.45) * sgn
    py = y[ids] + rng.uniform(0.15, 0.45) * np.sin(2 * np.pi * x[ids] / w + phase)
    angle = rng.uniform(0.1, 0.5) * sgn * np.cos(2 * np.pi * y[ids] / h + phase)
    return np.column_stack((px, py, angle))


def add_sites(p, n, box, rng):
    q, _ = normalize(p)
    if len(q) > n:
        return q[np.argsort(q[:, 1] + 0.14 * q[:, 0])[:n]]
    while len(q) < n:
        pts = rng.uniform(0.5, np.maximum(0.51, box - 0.5), (max(80, 3 * len(q)), 2))
        d, j = cKDTree(q[:, :2]).query(pts)
        i = np.argmax(d + rng.normal(0, 0.07, len(d)))
        q = np.vstack((q, [*pts[i], q[j[i], 2] + rng.uniform(-0.4, 0.4)]))
    return q


def perturb(q, rng, domains):
    q = q.copy()
    normal = np.array([math.cos(domains * 0.64), math.sin(domains * 0.64)])
    s = q[:, :2] @ normal
    labels = np.minimum(
        domains - 1, ((s - s.min()) * domains / max(1e-12, np.ptp(s))).astype(int)
    )
    for j in range(domains):
        ids = labels == j
        if not np.any(ids):
            continue
        theta = (-1) ** j * rng.uniform(0.07, 0.43)
        c, sn = math.cos(theta), math.sin(theta)
        xy = q[ids, :2]
        q[ids, :2] = (xy - xy.mean(0)) @ np.array([[c, sn], [-sn, c]]) + xy.mean(0)
        q[ids, 2] += theta
    return q


def continuous(q, a, c, rng, deep=False, soften=False):
    q, span = normalize(q)
    q[:, :2] -= span / 2
    f = max(span - [a, c])
    z = np.r_[q.ravel(), f - 0.035]
    offsets = (float(a), float(c))
    sizes = np.ones(len(q))
    sizes[-1] = 0.65 if soften else 1.0
    for shape, p, eps, steps in (
        (rng.uniform(0.45, 0.78), 0.20, 0.003, 100),
        (0.9, 0.085, 0.001, 95),
        (1.0, 0.012, 0.00015, 155),
        (1.0, 0.00055, 0.000006, 180),
    ):
        z = _relax(z, len(q), p, eps, steps * (2 if deep else 1), shape, sizes, offsets)
        sizes[-1] = min(1.0, sizes[-1] + 0.2)
    return safe(z[:-1].reshape(-1, 3))


def polish(q, a, c, rng, steps=12):
    best, span = safe(q)
    old = max(span - [a, c])
    trust = 0.045
    for _ in range(steps):
        delta = contact_lp._step(
            best[:, :2], best[:, 2], old, trust, rng, GAP, (float(a), float(c))
        )
        changed = False
        if delta is not None:
            for scale in (1.0, 0.4, 0.16, 0.064):
                test, span = safe(best + scale * delta)
                f = max(span - [a, c])
                if f < old - 3e-10:
                    best, old, changed = test, f, True
                    break
        trust = min(0.07, 1.15 * trust) if changed else trust * 0.5
        if trust < 0.0002:
            break
    return best, old


def _worker(job):
    a, c, crop, lane, seed = job
    rng = np.random.default_rng(seed + 1009 * a + 19001 * c)
    samples = {}
    start = max(a * c + 1, len(crop), len(lane))
    for n in sorted({max(a * c + 1, start - 2), start, start + 1, start + 2}):
        best = None
        bound = 1.18
        for i in range(6):
            donor = (crop, lane)[i % 2]
            if i % 3 == 0 or not len(donor):
                q = rack(a, c, n, rng)
            else:
                q = add_sites(donor, n, np.array([a + 1.0, c + 1.0]), rng)
                if i >= 3:
                    q = perturb(q, rng, 2 + i % 2)
            if len(q) != n:
                continue
            p, span = continuous(q, a, c, rng, soften=i % 3 == 1)
            f = max(span - [a, c])
            if f < bound:
                best, bound = p, f
        if best is not None and bound < 1.045:
            best, bound = polish(best, a, c, rng, 10)
            if bound <= 0.9998:
                samples[f"relax_{a}_{c}_{n}"] = best
    return samples


def main():
    from src.v8 import rect_join_v8 as rect

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--lanes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    rect._load(args.baseline)
    ix, _, _ = rect._catalog(rect.high[:, 0], rect.high[:, 1], rect.starts, 0.9998)
    by_shape = {}
    with np.load(args.lanes) as data:
        for key in data:
            _, a, c, _ = key.split("_")
            q = data[key]
            shape = (int(a), int(c))
            if shape not in by_shape or len(q) > len(by_shape[shape]):
                by_shape[shape] = q
    jobs = []
    for a in range(2, 17):
        for c in range(a + 1, 17):
            idx = ix[a, c, 0]
            crop = np.empty((0, 3))
            if idx >= 0:
                sl = slice(rect.starts[idx], rect.starts[idx + 1])
                mask = np.all(
                    rect.high[sl] <= [a + 0.999800001, c + 0.999800001], axis=1
                )
                crop = rect.poses[sl][mask].copy()
            jobs.append((a, c, crop, by_shape.get((a, c), crop), 9163))
    records = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for batch in pool.map(_worker, jobs):
            records.update(batch)
    save(args.out, records)
    print("Continuous rectangular witnesses", len(records), flush=True)


if __name__ == "__main__":
    main()
