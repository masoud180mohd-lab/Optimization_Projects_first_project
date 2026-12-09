"""A cyclic overlay with an open center and no imposed internal separating walls.

Each corner receives candidate rafts cut from the project's own layouts or cut
from an oblique lattice. Overlapping rafts compete by bipartite matching. Retain
a beam with different corner populations so a tie can change the next corner.
A full-square oblique lane pass fills the final irregular courtyard.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.v8.mosaic_v8 import splice
from src.v9.bricks import normalize

from .common import BASE, WORK, certified, dump, encode, identity, poses, safe
from .pinwheel import lanes


@njit(cache=True)
def signature(q, L):
    count = np.zeros(8, np.int32)
    for x, y, t in q:
        ix = int(x > L / 2) + 2 * int(y > L / 2)
        count[ix] += 1
        if abs(math.sin(2 * t)) > 0.03:
            count[ix + 4] += 1
    return count


def prepare(q, L, angle, anchor, variant):
    cs, sn = math.cos(angle), math.sin(angle)
    p = q.copy()
    p[:, :2] = q[:, :2] @ np.array([[cs, sn], [-sn, cs]])
    p[:, 2] += angle
    p, span = normalize(p)
    h = 0.5 * (abs(np.cos(p[:, 2])) + abs(np.sin(p[:, 2])))
    corner = np.array([anchor & 1, anchor >> 1], dtype=bool)
    if variant % 4 == 0:
        offset = corner * (L - span)
    elif variant % 4 == 1:
        offset = (L - span) * 0.5
    else:
        ids = np.flatnonzero(abs(np.sin(2 * p[:, 2])) > 0.05)
        if len(ids):
            # Bring a free end of a tilted cluster to one wall of the new frame.
            t = ids[(variant * 431 + anchor * 31) % len(ids)]
            v = p[t, :2] - h[t]
            offset = np.where(
                corner,
                L - span,
                -np.clip(
                    v - L * (0.3 + 0.13 * (variant % 3)), 0, np.maximum(0, span - L) + 1
                ),
            )
        else:
            offset = corner * (L - span)
    p[:, :2] += offset
    use = np.all(
        (p[:, :2] - h[:, None] >= -1e-10) & (p[:, :2] + h[:, None] <= L + 1e-10), axis=1
    )
    p = p[use]
    if variant & 1:
        p[:, [0, 1]] = p[:, [1, 0]]
        p[:, 2] *= -1
    for j in range(2):
        if corner[j]:
            p[:, j] = L - p[:, j]
            p[:, 2] *= -1
    return p


def shortlist(weighted, top=6):
    weighted.sort(key=lambda v: (-len(v[1]), -v[0]))
    result = []
    seen = set()
    for val, p, sig in weighted:
        key = (len(p), *sig)
        if key not in seen:
            seen.add(key)
            result.append((val, p, sig))
            if len(result) == top:
                break
    return result


def worker(job):
    k, f, donors = job
    L = k + f - 3e-6
    nearest = sorted(donors, key=lambda p: abs(p.side_length - L))
    seeds = [poses(p) for p in nearest if p.side_length <= L][:4]
    if not seeds:
        i, j = np.meshgrid(np.arange(k) + 0.5, np.arange(k) + 0.5)
        seeds = [np.column_stack((i.ravel(), j.ravel(), np.zeros(i.size)))]
    pool = []
    for i, p in enumerate(donors):
        q = poses(p)
        rot = p.angles[abs(np.sin(2 * p.angles)) > 0.07]
        bearing = float(np.median(rot)) if len(rot) else 0.12
        variants = range(12) if i < 20 else range(7)
        for z in variants:
            angle = (0.0, 0.0, -bearing, 0.045, -0.045, bearing * 0.55)[
                (z // 2 + i % 2) % 6
            ]
            patch = prepare(q, L, angle, (i + z) % 4, z)
            if len(patch) > 0:
                sig = signature(patch, L)
                pool.append((len(patch), patch, sig))
    # Include shallow rafts with no v9 donor and no seams.
    for theta in (0.054, 0.112, 0.20, 0.34, 0.51):
        patch = lanes(L, theta, np.empty((0, 3)), 3, 0.5)
        pool.append((len(patch), patch, signature(patch, L)))
    beam = [(0, p, signature(p, L)) for p in seeds]
    # Restrict expensive matching to the best occupancy profiles per corner,
    # including donors with a different central tilt. Keeping full motifs lets
    # the matched interface run wherever their actual contacts permit it.
    for sweep in range(2):
        for step in range(4):
            corner = (step + sweep) % 4
            candidates = []
            for tier in (0.0, 0.18, 0.7):
                choices = sorted(
                    pool,
                    key=lambda x: (
                        -(x[2][corner] + tier * x[0] + 0.015 * x[2][4 + corner])
                    ),
                )
                sigs = set()
                for _, p, sig in choices:
                    key = tuple(sig)
                    if key in sigs:
                        continue
                    sigs.add(key)
                    candidates.append(p)
                    if len(sigs) >= 7:
                        break
            expanded = beam.copy()
            for _, base, _ in beam:
                for patch in candidates:
                    merged = splice(base, patch)
                    if len(merged) < len(beam[0][1]) - 1:
                        continue
                    sig = signature(merged, L)
                    val = sig[(corner + 1) % 4] + 0.02 * sig[4:].sum()
                    expanded.append((val, merged, sig))
            beam = shortlist(expanded, 5)
    q = beam[0][1]
    for theta in (0.09, 0.22, 0.43):
        extra = lanes(L, theta, q, 4, 0.0)
        if len(extra) > len(q):
            q = extra
    return k, f, q


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--screen", action="store_true")
    args = ap.parse_args()
    identity(args.baseline)
    ps, b = v7._read_submission(args.baseline, keep=range(1, 1001))
    viable = [p for p in ps.values() if np.max(abs(np.sin(2 * p.angles))) > 0.002]
    jobs = []
    for k in range(10 if args.screen else 3, 32):
        extra = [
            b[n] - k - 0.006
            for n in range(k * k + 1, min(1000, (k + 1) ** 2 - 1) + 1)
            if b[n] < k + 0.999 and b[n] > k + 0.53
        ]
        fs = (
            [0.9998]
            if args.screen
            else sorted(
                {
                    0.56,
                    0.65,
                    0.7072,
                    0.765,
                    0.8285,
                    0.88,
                    0.915,
                    0.95,
                    0.98,
                    *[round(v, 4) for v in extra[:: max(1, len(extra) // 3)]],
                }
            )
        )
        for f in fs:
            L = k + f - 3e-6
            lower = sorted(
                (p for p in viable if p.side_length <= L), key=lambda p: -p.n
            )
            upper = sorted(
                (p for p in viable if p.side_length > L), key=lambda p: p.side_length
            )
            selection = (
                lower[:8]
                + upper[:16]
                + upper[16:60:4]
                + upper[60:160:12]
                + lower[8:75:8]
            )
            jobs.append((k, f, selection))
    out = {}
    logs = []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, f, q in pool.map(worker, jobs):
            n = len(q)
            if args.screen:
                raw, W = encode(q)
                r = certified((n, raw, W))
                if r["L"] > k + 0.9998:
                    raise ValueError(k)
                logs.append(["courtyard", k, n, r["L"], (n - k * k) / (2 * k + 1)])
            h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
            for choice in (
                q,
                np.array([k + f, k + f, 0.0]) - q * np.array([1.0, 1.0, -1.0]),
            ):
                order = np.argsort(
                    np.max(choice[:, :2] + h[:, None], axis=1), kind="stable"
                )
                for size in range(min(1000, n), max(k * k, n - 8), -1):
                    p, box = safe(choice[order[:size]])
                    if max(box) < min(b[size], out.get(size, (np.inf,))[0]) - 1e-9:
                        out[size] = max(box), p
    stage = "courtyard-screen" if args.screen else "courtyard"
    dump(WORK / (stage + ".npz"), {stage: out})
    if args.screen:
        (WORK / "courtyard-phase.json").write_text(json.dumps(logs), encoding="utf8")
    print(stage, len(out), "wins", flush=True)


if __name__ == "__main__":
    main()
