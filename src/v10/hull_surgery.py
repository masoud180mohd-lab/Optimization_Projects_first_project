"""Remove supporting squares and find the best rigid orientation of the survivors.

The four support points are fixed between consecutive hull-edge directions
modulo pi/2. Each box dimension there is a positive sinusoid, hence concave.
The optimum of their maximum is at an endpoint or a width/height crossing.
Only the deletion beam is heuristic.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from src import shrink_relax_v7 as v7

from .common import BASE, WORK, dump, identity, poses, safe


def corners(q):
    half = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
    c, s = np.cos(q[:, 2, None]), np.sin(q[:, 2, None])
    return q[:, None, :2] + np.stack(
        (c * half[:, 0] - s * half[:, 1], s * half[:, 0] + c * half[:, 1]), axis=2
    )


def supports(vertices):
    edges = np.roll(vertices, -1, axis=0) - vertices
    period = math.pi / 2
    cuts = np.unique(np.r_[0.0, np.arctan2(edges[:, 1], edges[:, 0]) % period, period])
    middle = (cuts[1:] + cuts[:-1]) * 0.5
    xdir = np.stack([np.cos(middle), np.sin(middle)])
    ydir = np.stack([-xdir[1], xdir[0]])
    x = vertices @ xdir
    y = vertices @ ydir
    dx = vertices[x.argmax(0)] - vertices[x.argmin(0)]
    dy = vertices[y.argmax(0)] - vertices[y.argmin(0)]
    cross = np.arctan2(dy[:, 1] - dx[:, 0], dx[:, 1] + dy[:, 0]) % math.pi
    trial = np.r_[cuts, cross[(cross > cuts[:-1]) & (cross < cuts[1:])]]
    c, s = np.cos(trial), np.sin(trial)
    x = vertices @ np.stack([c, s])
    y = vertices @ np.stack([-s, c])
    spans = np.maximum(np.ptp(x, axis=0), np.ptp(y, axis=0))
    pos = np.argmin(spans)
    extreme = np.array(
        [x[:, pos].argmin(), x[:, pos].argmax(), y[:, pos].argmin(), y[:, pos].argmax()]
    )
    return float(spans[pos]), float(trial[pos]), extreme


def rotate_frame(q, angle):
    c, s = math.cos(angle), math.sin(angle)
    p = q.copy()
    p[:, :2] = q[:, :2] @ np.array([[c, -s], [s, c]])
    p[:, 2] -= angle
    return p


def worker(job):
    packing, bounds = job
    q = poses(packing)
    vertices = corners(q)
    size = len(q)
    beam = [()]
    out = {}
    for depth in range(8 if size <= 185 else 5):
        next_beam = {}
        for removed in beam:
            keep = np.ones(size, dtype=bool)
            keep[list(removed)] = False
            ids = np.flatnonzero(keep)
            pts = vertices[keep].reshape(-1, 2)
            h = ConvexHull(pts).vertices
            hull = pts[h]
            L, t, ext = supports(hull)
            n = len(ids)
            if L < min(bounds[n], out.get(n, (math.inf,))[0]) - 1e-8:
                p, sz = safe(rotate_frame(q[keep], t))
                if max(sz) < min(bounds[n], out.get(n, (math.inf,))[0]) - 1e-9:
                    out[n] = max(sz), p
            incoming = hull - np.roll(hull, 1, axis=0)
            tan = incoming / np.linalg.norm(incoming, axis=1)[:, None]
            curvature = 1.0 - (tan * np.roll(tan, -1, axis=0)).sum(1)
            # First remove units attaining the active walls, then sharply
            # protruding hull vertices. Recompute hulls after each deletion.
            order = np.r_[ext, np.argsort(-curvature, kind="stable")]
            distinct = {}
            for j in order:
                i = int(ids[h[j] // 4])
                if i in distinct:
                    continue
                distinct[i] = None
                new = tuple(sorted((*removed, i)))
                tip = hull[j]
                segment = hull[(j + 1) % len(hull)] - hull[j - 1]
                vec = tip - hull[j - 1]
                altitude = abs(segment[0] * vec[1] - segment[1] * vec[0]) / max(
                    1e-15, np.linalg.norm(segment)
                )
                rank = L - 0.008 * min(altitude, 1.0)
                next_beam[new] = min(next_beam.get(new, math.inf), rank)
                if len(distinct) == 10:
                    break
        beam = sorted(next_beam, key=lambda key: (next_beam[key], key))[
            : 12 if size <= 185 else 5
        ]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    identity(args.baseline)
    ps, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    jobs = [
        (p, bounds)
        for n, p in ps.items()
        if n >= 11 and np.any(abs(np.sin(p.angles * 2)) > 0.002)
    ]
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(worker, jobs, chunksize=4):
            for n, entry in result.items():
                if entry[0] < out.get(n, (math.inf,))[0]:
                    out[n] = entry
    dump(WORK / "hull.npz", {"hull": out})
    print("Hull deletion", len(out), "wins", flush=True)


if __name__ == "__main__":
    main()
