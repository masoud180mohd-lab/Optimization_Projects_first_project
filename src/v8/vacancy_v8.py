"""Move a vacancy, then grow one unit or a coherent band back to full size."""

from __future__ import annotations

import math

import numpy as np
from src import shrink_relax_v7 as v7
from src.contact_lp import refine

try:
    from .shrink_relax_v8 import _relax, buckled_grid
except ImportError:
    from shrink_relax_v8 import _relax, buckled_grid


def _birth(parent, n, side, rng, trial):
    pose = v7._from_packing(parent)[:-1].reshape(-1, 3).copy()
    # The partially grown unit can enter a void which an immediate full unit
    # would jam. Residual squares spread continuously while it grows.
    if len(pose) >= n:
        center = pose[rng.integers(len(pose)), :2]
        order = np.argsort(np.sum((pose[:, :2] - center) ** 2, axis=1))
        pose = np.delete(pose, order[: len(pose) - n + 1], axis=0)
    extent = (side - 1) / 2
    samples = rng.uniform(-extent, extent, (144, 2))
    if trial % 2:
        angle = rng.uniform(-np.pi, np.pi)
        samples[:48] = pose[rng.integers(len(pose), size=48), :2] + rng.uniform(
            0.3, 1.0, (48, 1)
        ) * [math.cos(angle), math.sin(angle)]
        samples[:48] = np.clip(samples[:48], -extent, extent)
    d = samples[:, None, :] - pose[None, :, :2]
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    free = np.min(
        np.maximum(
            abs(c * d[:, :, 0] + s * d[:, :, 1]), abs(c * d[:, :, 1] - s * d[:, :, 0])
        ),
        axis=1,
    )
    ranked = np.argsort(free)[-min(9, len(samples)) :]
    point = samples[rng.choice(ranked)]
    pose = np.vstack((pose, [point[0], point[1], rng.uniform(-0.78, 0.78)]))
    delta = np.linalg.norm(pose[:, :2] - point, axis=1)
    weight = np.exp(-(delta**2) / 2.3)
    pose[:, 2] += rng.normal(0, 0.35, n) * weight
    deficit = 0.20 * weight
    deficit[-1] = rng.uniform(0.52, 0.90)
    return np.r_[pose.ravel(), side - 0.10], deficit


def _worker(job):
    inc, smaller, larger, trials = job
    n = inc.n
    rng = np.random.default_rng(811337 + n)
    best = inc
    shortlist = []
    for trial in range(trials):
        if trial % 4 < 2:
            parent = smaller if trial % 4 == 0 else larger
            z, deficit = _birth(parent, n, inc.side_length, rng, trial)
        else:
            z = (
                buckled_grid(n, inc.side_length, rng)
                if trial % 4 == 2
                else v7._from_packing(best)
            )
            pose = z[:-1].reshape(n, 3)
            theta = rng.uniform(0, np.pi)
            along = pose[:, :2] @ np.array([math.cos(theta), math.sin(theta)])
            center = rng.uniform(along.min() * 0.7, along.max() * 0.7)
            deficit = rng.uniform(0.22, 0.64) * np.exp(
                -(((along - center) / rng.uniform(0.6, 1.8)) ** 2)
            )
            pose[:, 2] += rng.normal(0, 0.42, n) * deficit
        for remain, pressure, shape in (
            (1.0, 0.19, 0.68),
            (0.48, 0.16, 0.90),
            (0.16, 0.14, 1.0),
        ):
            z = _relax(z, n, pressure, 0.002, 165, shape, 1 - remain * deficit)
        z = _relax(z, n, 0.12, 0.001, 190)
        if z[-1] > best.side_length + 0.07:
            continue
        z = _relax(z, n, 0.012, 0.0002, 265)
        if z[-1] > best.side_length + 0.009:
            continue
        z = _relax(z, n, 0.00065, 0.00001, 360)
        p = v7._packing(z[:-1].reshape(n, 3))
        if p.side_length < inc.side_length + 0.008:
            shortlist.append(p)
            if p.side_length < best.side_length:
                best = p
    for p in sorted(shortlist, key=lambda p: p.side_length)[:2]:
        q = refine(p, steps=38, seed=8113)
        if q is not None and q.side_length < best.side_length:
            best = q
    if best.side_length < inc.side_length - 1e-8:
        checked = v7._certify(best)
        if checked is not None:
            checked.source = "vacancy growth"
            return checked
    return None


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    ps, _ = v7._read_submission(args.baseline, keep=range(9, 252))
    jobs = []
    for n in range(10, 251):
        k = math.isqrt(n)
        if 0 < n - k * k <= k + 1:
            trials = 160 if n < 42 else 64 if n <= 120 else 8
            jobs.append((ps[n], ps[n - 1], ps[n + 1], trials))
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
