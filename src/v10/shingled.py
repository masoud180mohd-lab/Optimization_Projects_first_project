"""Four overlapping windmill arms with an independently packed central opening.

The arm lengths may run past the nominal end of the neighboring arm. Opposite
arms are paired, and a bipartite conflict solve trims their four junctions.
The remaining central region is filled from its actual square boundaries.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.v8 import rect_join_v8 as rect
from src.v8.mosaic_v8 import splice

from .common import BASE, WORK, certified, dump, encode, identity, poses, safe
from .global_search import rectangles
from .pinwheel import lanes, rotate


@njit(cache=True)
def arms(q, L):
    b = rotate(q, L)
    top = rotate(b, L)
    left = rotate(top, L)
    # The cyclic copies can overlap each other at a shared tip. Opposite
    # copies too are reconciled before the adjacent pairs meet.
    pair = splice(q, top)
    other = splice(b, left)
    return splice(pair, other)


def winner(k, L, library, ps, dense):
    seeds = []
    for a in range(1, 1 + k // 2):
        for fw in (0.56, 0.78, 0.92, 0.99975):
            w = a + fw
            if 2 * w > L - 0.85:
                continue
            for extra in (-0.45, 0.15, 0.55, 0.95, 1.45):
                length = L - w + extra
                if length >= L or length <= w:
                    continue
                q = library(round(length, 8), round(w, 8))
                for flip in range(4):
                    p = q.copy()
                    if flip & 1:
                        p[:, 0] = length - p[:, 0]
                        p[:, 2] *= -1
                    if flip & 2:
                        p[:, 1] = w - p[:, 1]
                        p[:, 2] *= -1
                    outer = arms(p, L)
                    aperture = L - 2 * w
                    # Balance attainable center area with actual perimeter count;
                    # retain distinct arm widths to avoid selecting one shape.
                    merit = len(outer) + aperture**2 + 0.12 * aperture
                    seeds.append((merit, a, aperture, outer))
    seeds.sort(key=lambda x: -x[0])
    beam = []
    quota = {}
    for _, a, aperture, outer in seeds:
        if quota.get(a, 0) >= 3:
            continue
        quota[a] = quota.get(a, 0) + 1
        beam.append((aperture, outer))
        if len(beam) >= 22:
            break
    best = np.empty((0, 3))
    for aperture, outer in beam:
        for theta in (
            (0.073, 0.15, 0.26, 0.39, 0.56, 0.77) if dense else (0.095, 0.23, 0.49)
        ):
            p = lanes(L, theta, outer, 4, 0.0)
            if len(p) > len(best):
                best = p
        grid = int(aperture)
        for side in (grid, grid + 1):
            xx, yy = np.meshgrid(np.arange(side) + 0.5, np.arange(side) + 0.5)
            central = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
            central[:, :2] += (L - side) / 2
            p = splice(outer, central)
            if len(p) > len(best):
                best = p
        viable = [p for p in ps if aperture - 0.3 <= p.side_length <= aperture + 1.2]
        if len(viable) > 10:
            viable = viable[:: math.ceil(len(viable) / 10)]
        for core in viable:
            C = poses(core)
            C[:, :2] += (L - core.side_length) / 2
            for off in (0.0, 0.33):
                p = C.copy()
                p[:, :2] += off
                joined = splice(outer, p)
                if len(joined) > len(best):
                    best = joined
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--screen", action="store_true")
    args = ap.parse_args()
    identity(args.baseline)
    rect._load(args.baseline)
    ps, b = v7._read_submission(args.baseline, keep=range(1, 1001))
    donors = [p for p in ps.values() if np.max(abs(np.sin(2 * p.angles))) > 0.002]
    fs = (
        (0.9998,)
        if args.screen
        else (0.56, 0.68, 0.76, 0.8285, 0.88, 0.93, 0.965, 0.989)
    )
    sizes = range(10, 32) if args.screen else range(8, 32)
    out = {}
    logs = []
    for f in fs:
        lib = rectangles()
        for k in sizes:
            L = k + f - 2.9e-6
            p = winner(k, L, lib, donors, args.screen)
            if args.screen:
                raw, W = encode(p)
                r = certified((len(p), raw, W))
                if r["L"] > k + 0.9998:
                    raise ValueError(k)
                logs.append(
                    [
                        "shingled_windmill",
                        k,
                        len(p),
                        r["L"],
                        (len(p) - k * k) / (2 * k + 1),
                    ]
                )
            for n in range(min(1000, len(p)), max(k * k, len(p) - 4), -1):
                q, span = safe(p[:n])
                if max(span) < min(b[n], out.get(n, (np.inf,))[0]) - 1e-9:
                    out[n] = max(span), q
        lib.cache_clear()
        print("Overlapping windmill", f, len(out), "wins", flush=True)
    tag = "shingled-screen" if args.screen else "shingled"
    dump(WORK / (tag + ".npz"), {tag: out})
    if args.screen:
        (WORK / "shingled-phase.json").write_text(json.dumps(logs), encoding="utf8")


if __name__ == "__main__":
    main()
