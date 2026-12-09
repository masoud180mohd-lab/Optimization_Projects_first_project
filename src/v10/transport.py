"""Shrink four wall-anchored domains and sweep exact SAT collision events.

At t = initial_side - side each center moves by -t*v. A pair can overlap only
on one open interval of t. At each selected event we retain an independent
set of the actual conflict graph. The resulting placements have no internal
rectangular walls. The independent-set search is heuristic.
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

from .common import BASE, WORK, certified, dump, encode, identity, poses, safe


def velocities(q, D, T, mode):
    xy = q[:, :2]
    rad = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
    rot = abs(np.sin(2 * q[:, 2])) > 1e-5
    a = xy - 0.5
    b = D - xy - 0.5
    local = abs(a - np.rint(a))
    opposite = abs(b - np.rint(b))
    side = (opposite < local - 1e-7).astype(float)
    centered = xy - D / 2
    axis = np.where(abs(local - opposite) < 1e-7, xy > D / 2, side)
    if mode == 0:
        v = np.where(rot[:, None], xy / D, axis)
    elif mode == 1:
        v = np.where(rot[:, None], 0.5, axis)
    elif mode == 2:
        v = (xy > D / 2).astype(float)
    elif mode == 3:
        # Four rotating domains meet on diagonals; the transverse motion follows
        # the wall grid or, away from grid registration, the adjacent tilted raft.
        d = np.argmax(abs(centered), axis=1)
        v = axis.copy()
        ii = np.arange(len(q))
        v[ii, d] = centered[ii, d] > 0
        v[ii, 1 - d] = np.where(rot, 0.5, v[ii, 1 - d])
    else:
        # Sawtooth interface moves the seam around rather than through a raft.
        shift = 0.17 * D * np.sin(2 * np.pi * xy[:, ::-1] / D + 0.7 * mode)
        v = np.where(
            rot[:, None], np.clip(0.5 + 1.7 * centered / D, 0, 1), xy + shift > D / 2
        )
    return np.clip(
        v,
        np.maximum(0.0, 1.0 - (D - xy - rad[:, None]) / T),
        np.minimum(1.0, (xy - rad[:, None]) / T),
    )


@njit(cache=True)
def intervals(q, v, T):
    n = len(q)
    C = np.cos(q[:, 2])
    S = np.sin(q[:, 2])
    edges = np.empty((max(16, 12 * n), 2), np.int32)
    frame = np.empty((len(edges), 2))
    ne = 0
    cutoff = (math.sqrt(2) * (1 + T) + 1e-6) ** 2
    for i in range(n):
        for j in range(i):
            x, y = q[i, 0] - q[j, 0], q[i, 1] - q[j, 1]
            if x * x + y * y > cutoff:
                continue
            dx, dy = v[i, 0] - v[j, 0], v[i, 1] - v[j, 1]
            if abs(dx) + abs(dy) < 1e-12:
                continue
            h = (
                0.5
                * (1 + abs(C[i] * C[j] + S[i] * S[j]) + abs(C[i] * S[j] - S[i] * C[j]))
                - 1e-10
            )
            l, r = 0.0, T + 1.0
            for nx, ny in ((C[i], S[i]), (-S[i], C[i]), (C[j], S[j]), (-S[j], C[j])):
                p = nx * x + ny * y
                d = nx * dx + ny * dy
                if abs(d) < 1e-12:
                    if abs(p) >= h:
                        r = -1.0
                        break
                else:
                    a, b = (p - h) / d, (p + h) / d
                    l = max(l, min(a, b))
                    r = min(r, max(a, b))
            if r <= l or l > T:
                continue
            if ne == len(edges):
                en = np.empty((2 * ne, 2), np.int32)
                en[:ne] = edges
                edges = en
                fn = np.empty((2 * ne, 2))
                fn[:ne] = frame
                frame = fn
            edges[ne, 0] = j
            edges[ne, 1] = i
            frame[ne, 0] = l
            frame[ne, 1] = r
            ne += 1
    return edges[:ne], frame[:ne]


@njit(cache=True)
def keep_set(n, edges, times, t):
    adj = np.zeros(n, np.int32)
    ne = 0
    for m in range(len(edges)):
        if times[m, 0] < t < times[m, 1]:
            i, j = edges[m]
            adj[i] += 1
            adj[j] += 1
            ne += 1
    if not ne:
        return np.ones(n, np.bool_)
    ptr = np.empty(n + 1, np.int32)
    ptr[0] = 0
    ptr[1:] = np.cumsum(adj)
    nbr = np.empty(2 * ne, np.int32)
    cursor = ptr[:-1].copy()
    for m in range(len(edges)):
        if times[m, 0] < t < times[m, 1]:
            i, j = edges[m]
            nbr[cursor[i]] = j
            cursor[i] += 1
            nbr[cursor[j]] = i
            cursor[j] += 1
    winner = np.zeros(n, np.bool_)
    for mode in range(3):
        d = adj.copy()
        keep = np.ones(n, np.bool_)
        while True:
            chosen = -1
            score = -1e6
            for i in range(n):
                if d[i] <= 0:
                    continue
                rank = (d[i] if mode == 0 else -d[i]) + 0.003 * (
                    (i * (13 + 7 * mode) + 3) % 97
                )
                if rank > score:
                    chosen, score = i, rank
            if chosen < 0:
                break
            if mode == 0:
                keep[chosen] = False
                d[chosen] = -1
                for a in nbr[ptr[chosen] : ptr[chosen + 1]]:
                    if d[a] > 0:
                        d[a] -= 1
            else:
                d[chosen] = 0
                for a in nbr[ptr[chosen] : ptr[chosen + 1]]:
                    if not keep[a]:
                        continue
                    keep[a] = False
                    d[a] = -1
                    for b in nbr[ptr[a] : ptr[a + 1]]:
                        if d[b] > 0:
                            d[b] -= 1
        if keep.sum() > winner.sum():
            winner = keep
    return winner


def worker(job):
    p, bounds, screen = job
    D = p.side_length
    q = poses(p)
    k = min(31, math.floor(D + 0.0001))
    while k >= 10 and k + 0.9998 > D:
        k -= 1
    if screen and k < 10:
        return {}, {}
    T = min(1.34, max(0.1, D - 2.0))
    if screen:
        T = D - (k + 0.9998 - 2.6e-6)
    if T <= 0:
        return {}, {}
    candidates = {}
    counts = {}
    for mode in range(7):
        v = velocities(q, D, T, mode)
        edges, span = intervals(q, v, T)
        if screen:
            ts = [T]
        else:
            samples = np.unique(np.round(span[:, 0], 8))
            samples = samples[(samples > 2e-7) & (samples <= T)]
            if len(samples) > 43:
                samples = samples[
                    np.round(np.linspace(0, len(samples) - 1, 43)).astype(int)
                ]
            ts = np.unique(np.r_[T, np.arange(0.045, T, 0.085), samples - 3e-8])
        for t in ts:
            keep = keep_set(len(q), edges, span, t)
            n = int(keep.sum())
            if screen:
                if n <= counts.get(k, (0, None))[0]:
                    continue
            elif (
                n < 10
                or D - t >= min(bounds[n], candidates.get(n, (np.inf, None))[0]) - 1e-8
            ):
                continue
            trial = q[keep].copy()
            trial[:, :2] -= t * v[keep]
            trial, box = safe(trial)
            side = max(box)
            if screen and side <= k + 0.9998:
                counts[k] = n, trial
            if (
                n >= 10
                and side < min(bounds[n], candidates.get(n, (np.inf, None))[0]) - 1e-9
            ):
                candidates[n] = side, trial
    return candidates, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--screen", action="store_true")
    args = ap.parse_args()
    identity(args.baseline)
    ps, bs = v7._read_submission(args.baseline, keep=range(1, 1001))
    b = np.zeros(1001)
    for n, D in bs.items():
        b[n] = D
    donors = [
        p
        for n, p in ps.items()
        if n >= 10
        and (np.max(abs(np.sin(2 * p.angles))) > 1e-5 or math.isqrt(n) ** 2 == n)
    ]
    best = {}
    counts = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for cand, cs in pool.map(
            worker, [(p, b, args.screen) for p in donors], chunksize=2
        ):
            for n, (L, q) in cand.items():
                if n not in best or L < best[n][0]:
                    best[n] = L, q
            for k, (count, q) in cs.items():
                if k not in counts or count > counts[k][0]:
                    counts[k] = count, q
    tag = "eventscreen" if args.screen else "events"
    if args.screen:
        logs = []
        for k, (n, q) in sorted(counts.items()):
            raw, W = encode(q)
            r = certified((n, raw, W))
            if r["L"] > k + 0.9998:
                raise ValueError(k)
            logs.append([tag, k, n, r["L"], (n - k * k) / (2 * k + 1)])
        (WORK / "events-phase.json").write_text(json.dumps(logs), encoding="utf8")
    dump(WORK / (tag + ".npz"), {tag: best})
    print("Anchored SAT events", tag, len(best), "wins", flush=True)


if __name__ == "__main__":
    main()
