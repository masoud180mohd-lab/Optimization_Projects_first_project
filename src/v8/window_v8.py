"""Find the smallest translated square window around any retained donor subset.

At a fixed lower-left corner and orientation, sort each eligible unit by the
side required to contain it. Every prefix is a feasible window. Sweep sampled
extremal coordinates in the frame of the box and in dominant lattice frames.
This also tests multi-square deletions whose intermediate sizes would lose.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7


@njit(cache=True)
def _anchors(lo, side):
    ordered = np.sort(lo)
    cuts = [ordered[0]]
    for i in range(1, len(lo)):
        distance = ordered[i] - cuts[-1]
        if distance > (0.055 if ordered[i] - ordered[0] <= 2.1 else max(0.5, side / 9)):
            cuts.append(ordered[i])
    return cuts


@njit(cache=True)
def _sweep(q, best, plans, frame):
    radius = 0.5 * (np.abs(np.cos(q[:, 2])) + np.abs(np.sin(q[:, 2])))
    xlo, ylo = q[:, 0] - radius, q[:, 1] - radius
    xhi, yhi = q[:, 0] + radius, q[:, 1] + radius
    span = max(np.max(xhi) - np.min(xlo), np.max(yhi) - np.min(ylo))
    for x in _anchors(xlo, span):
        for y in _anchors(ylo, span):
            sides = np.maximum(xhi - x, yhi - y)
            for i in range(len(q)):
                if xlo[i] < x - 1e-10 or ylo[i] < y - 1e-10:
                    sides[i] = 1e6
            ordered = np.sort(sides)
            for z in range(9, len(q)):
                L = ordered[z]
                if L > 1e5:
                    break
                n = z + 1
                if L < best[n] - 2e-7:
                    best[n] = L
                    plans[n, 0], plans[n, 1], plans[n, 2] = frame, x, y


def _rotated(p, theta, code):
    x, y = p.xs, p.ys
    c, s = math.cos(theta), math.sin(theta)
    q = np.column_stack((x * c + y * s, y * c - x * s, p.angles - theta))
    for d in range(2):
        if code & (1 << d):
            q[:, d] *= -1
            q[:, 2] *= -1
    q[:, 2] %= math.pi / 2
    return q


def _worker(job):
    donors, base = job
    best = base.copy()
    wins = {}
    for p in donors:
        tilted = p.angles[abs(np.sin(2 * p.angles)) > 0.02]
        angles, counts = np.unique(np.round(tilted, 4), return_counts=True)
        directions = [0.0] + angles[np.argsort(-counts)[:2]].tolist()
        frames = [(t, code) for t in directions for code in range(4)]
        plans = np.full((1001, 3), -1.0)
        # Keep the true certified incumbent across donors.
        trial = best.copy()
        for i, (t, code) in enumerate(frames):
            _sweep(_rotated(p, t, code), trial, plans, i)
        for n in np.flatnonzero(plans[:, 0] >= 0):
            fr, x, y = plans[n]
            q = _rotated(p, *frames[int(fr)])
            radius = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
            use = (q[:, 0] - radius >= x - 1e-10) & (q[:, 1] - radius >= y - 1e-10)
            cells = q[use]
            need = np.maximum(cells[:, 0] - x, cells[:, 1] - y) + radius[use]
            subset = cells[np.argsort(need, kind="stable")[:n]]
            if len(subset) != n:
                continue
            cand = v7._certify(v7._packing(subset))
            if cand is not None and cand.side_length < best[n] - 1e-8:
                cand.source = (
                    "rotated subset window"
                    if frames[int(fr)][0]
                    else "multi-square deletion window"
                )
                wins[n] = cand
                best[n] = cand.side_length
    return wins


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    ps, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    base = np.array([0.0] + [bounds[n] for n in range(1, 1001)])
    donors = [
        p for p in ps.values() if p.n >= 10 and np.any(abs(np.sin(2 * p.angles)) > 0.02)
    ]
    jobs = [(donors[i : i + 10], base) for i in range(0, len(donors), 10)]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, group in enumerate(pool.map(_worker, jobs), 1):
            for n, p in group.items():
                if n not in wins or p.side_length < wins[n].side_length:
                    wins[n] = p
            if i % 10 == 0:
                print(i, len(jobs), len(wins), flush=True)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )


if __name__ == "__main__":
    main()
