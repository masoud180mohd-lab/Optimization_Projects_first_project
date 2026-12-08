"""Transfer an irregular v7 interior across scales using two adaptive seams.

For each axis anchor two copies to opposite walls of the new interval.
Trim units protruding from either copy, then find the maximum compatible
union by bipartite matching. Repeat on the perpendicular axis. Reflection
changes both the contact geometry and the path taken by the two seams.
The copies contain only squares from the supplied, locally generated input.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from src import shrink_relax_v7 as v7

try:
    from .mosaic_v8 import splice
except ImportError:
    from mosaic_v8 import splice


def _seam(pose, axis, before, after, reflect):
    offset = after - before
    radius = 0.5 * (np.abs(np.cos(pose[:, 2])) + np.abs(np.sin(pose[:, 2])))
    first = pose[pose[:, axis] + radius <= after + 1e-10]
    other = pose.copy()
    if reflect:
        other[:, axis] = before - other[:, axis]
        other[:, 2] = (-other[:, 2]) % (math.pi / 2)
    other[:, axis] += offset
    other = other[
        (other[:, axis] - radius >= -1e-10) & (other[:, axis] + radius <= after + 1e-10)
    ]
    return splice(first, other)


def _group(job):
    donors, bounds, jumps = job
    wins = {}
    for p in donors:
        side = p.side_length
        pose = np.column_stack((p.xs, p.ys, p.angles))
        radius = 0.5 * (np.abs(np.cos(pose[:, 2])) + np.abs(np.sin(pose[:, 2])))
        pose[:, :2] -= np.min(pose[:, :2] - radius[:, None], axis=0)
        for jump in jumps:
            trial = side + jump
            if trial < 3 or trial >= 32:
                continue
            k = math.floor(trial)
            cap = min((k + 1) ** 2 - 1, 1000)
            needed = next(
                (n for n in range(k * k + 1, cap + 1) if bounds[n] > trial + 1e-7),
                cap + 1,
            )
            if needed > cap:
                continue
            for axis in (0, 1):
                for mirror in (False, True):
                    slab = _seam(pose, axis, side, trial, mirror)
                    for other_mirror in (False, True):
                        joint = _seam(slab, 1 - axis, side, trial, other_mirror)
                        for n in range(needed, min(len(joint), cap) + 1):
                            old = wins[n].side_length if n in wins else bounds[n]
                            if trial >= old - 1e-7:
                                continue
                            candidate = v7._certify(v7._packing(joint[:n]))
                            if (
                                candidate is not None
                                and candidate.side_length < old - 1e-8
                            ):
                                candidate.source = "adaptive interior seams"
                                wins[n] = candidate
    return wins


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--radius", type=int, default=8)
    args = parser.parse_args()
    layouts, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    donors = [
        p
        for p in layouts.values()
        if p.n >= 12 and np.any(np.abs(np.sin(2 * p.angles)) > 0.01)
    ]
    jumps = [t for t in range(-args.radius, args.radius + 1) if t]
    jobs = [(donors[i : i + 8], bounds, jumps) for i in range(0, len(donors), 8)]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch, group in enumerate(pool.map(_group, jobs), 1):
            for n, p in group.items():
                if n not in wins or p.side_length < wins[n].side_length:
                    wins[n] = p
            if batch % 10 == 0:
                print(batch, len(jobs), len(wins), flush=True)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )


if __name__ == "__main__":
    main()
