"""Move one or two vacancies across an incumbent, then regrow the displaced units."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.contact_lp import refine
from src.v8.shrink_relax_v8 import _relax

from .bricks import normalize, save
from .defects import TARGETS


@njit(cache=True)
def _slot(fixed, sites, side):
    # Rank potential insertion centers by worst signed SAT slack, including walls.
    best = -1e10
    winner = 0
    cosines = np.cos(fixed[:, 2])
    sines = np.sin(fixed[:, 2])
    for t in range(len(sites)):
        x, y, theta = sites[t]
        c, s = math.cos(theta), math.sin(theta)
        slack = min(x, y, side - x, side - y) - (abs(c) + abs(s)) * 0.5
        for i in range(len(fixed)):
            if slack <= best:
                break
            dx, dy = x - fixed[i, 0], y - fixed[i, 1]
            if dx * dx + dy * dy > 3.3:
                continue
            a, b = cosines[i], sines[i]
            support = 0.5 * (1 + abs(a * c + b * s) + abs(b * c - a * s))
            sep = max(
                abs(dx * c + dy * s),
                abs(dy * c - dx * s),
                abs(dx * a + dy * b),
                abs(dy * a - dx * b),
            )
            slack = min(slack, sep - support)
        if slack > best:
            best, winner = slack, t
    return sites[winner]


def rearrange(q, side, rng, iteration):
    # Remove a short connected run. Demand the first insertion be somewhere else.
    first = rng.integers(len(q))
    order = np.argsort(np.linalg.norm(q[:, :2] - q[first, :2], axis=1))
    howmany = 1 + iteration % 3
    fixed = np.delete(q, order[:howmany], axis=0)
    old = q[first, :2]
    for j in range(howmany):
        samples = 650
        angles = rng.choice(q[:, 2], samples) + rng.normal(0, 0.22, samples)
        points = rng.uniform(0.5, side - 0.5, (samples, 2))
        anchors = fixed[rng.integers(len(fixed), size=samples // 2)]
        phi = anchors[:, 2] + np.pi / 2 * rng.integers(4, size=len(anchors))
        d = np.column_stack((np.cos(phi), np.sin(phi)))
        offset = rng.uniform(-0.75, 0.75, len(anchors))
        points[: len(anchors)] = (
            anchors[:, :2] + d + offset[:, None] * d[:, ::-1] * [-1, 1]
        )
        sites = np.column_stack((points, angles))
        if j == 0:
            sites = sites[np.linalg.norm(points - old, axis=1) > 0.85]
        candidate = _slot(fixed, sites, side)
        fixed = np.vstack((fixed, candidate))
    return fixed, howmany


def worker(inc):
    n = inc.n
    rng = np.random.default_rng(890013 + n)
    start = np.column_stack((inc.xs, inc.ys, inc.angles))
    best = inc
    samples = [(inc.side_length, start)]
    for i in range(64 if n in TARGETS else 14):
        side, q = samples[rng.integers(len(samples))]
        pose, number = rearrange(q, side, rng, i)
        pose[:, :2] -= side / 2
        z = np.r_[pose.ravel(), side]
        size = np.ones(n)
        for particle, shape, pressure, eps, steps in (
            (0.58, 0.86, 0.065, 0.0009, 150),
            (0.83, 0.95, 0.032, 0.0005, 145),
            (1.0, 1.0, 0.018, 0.0002, 210),
            (1.0, 1.0, 0.00025, 0.000004, 260),
        ):
            size[-number:] = particle
            z = _relax(z, n, pressure, eps, steps, shape, size)
        p = v7._packing(z[:-1].reshape(-1, 3))
        if p.side_length < best.side_length + 0.012 and (
            i % 3 == 0 or p.side_length < best.side_length
        ):
            cand = refine(p, steps=16, seed=9821 + i)
            if cand is not None and cand.side_length < p.side_length:
                p = cand
        if p.side_length < best.side_length:
            best = p
        if p.side_length < inc.side_length + 0.085 and all(
            abs(level - p.side_length) > 2e-6 for level, _ in samples
        ):
            q, _ = normalize(np.column_stack((p.xs, p.ys, p.angles)))
            samples.append((p.side_length, q))
            samples.sort(key=lambda entry: entry[0])
            del samples[5:]
    if best.side_length < inc.side_length - 1e-9:
        checked = v7._certify(best)
        if checked is not None:
            return {
                f"vacancy_{n}": np.column_stack(
                    (checked.xs, checked.ys, checked.angles)
                )
            }
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    targets = [n for n in range(10, 121) if math.isqrt(n) ** 2 != n]
    layouts, _ = v7._read_submission(args.baseline, keep=targets)
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(worker, [layouts[n] for n in targets]):
            out.update(group)
    save(args.out, out)
    print("Vacancy regrowth winners", len(out), flush=True)


if __name__ == "__main__":
    main()
