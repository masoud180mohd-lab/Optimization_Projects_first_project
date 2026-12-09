"""Choose the four wall pockets against the actual facets of a tilted core.

For each transverse grid line, intersect each obstacle's SAT exclusion polygon
with that line. Both ends admit upright runs. Optimize column locations by
weighted interval scheduling; repeat on orthogonal lines. A bipartite matching
resolves conflicting horizontal and vertical choices in all four corners.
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

from .common import BASE, WORK, certified, dump, encode, identity, safe
from .pinwheel import lanes
from .rolling import limits


@njit(cache=True)
def strips(q, L, res, swap, mode, offset):
    size = math.floor((L - 1) * res - abs(offset)) + 1
    lo = np.full(size, L + 1.0)
    hi = np.full(size, -1.0)
    x0 = 0.5 + (L - 1 - (size - 1) / res) * 0.5 + offset / (2 * res)
    for x, y, t in q:
        if swap:
            x, y = y, x
            t = math.pi / 2 - t
        c, s = math.cos(t), math.sin(t)
        h = 0.5 * (1 + abs(c) + abs(s))
        for i in range(
            max(0, math.ceil((x - h - x0) * res)),
            min(size, 1 + math.floor((x + h - x0) * res)),
        ):
            d = x0 + i / res - x
            if abs(d) >= h - 1e-10:
                continue
            bot, top = -h, h
            for a, b in ((s, c * d), (c, -s * d)):
                if abs(a) < 1e-11:
                    if abs(b) >= h - 1e-10:
                        top = -1e6
                        break
                else:
                    l, r = limits(a, b, -h, h)
                    bot = max(bot, l)
                    top = min(top, r)
            if top <= bot + 1e-10:
                continue
            lo[i] = min(lo[i], y + bot)
            hi[i] = max(hi[i], y + top)
    low = np.zeros(size, np.int32)
    up = np.zeros(size, np.int32)
    dp = np.zeros(size + 1, np.int32)
    take = np.zeros(size + 1, np.bool_)
    for i in range(size):
        if hi[i] < 0:
            if mode == 0 or (mode == 1 and i < size // 2):
                low[i] = math.floor(L)
            else:
                up[i] = math.floor(L)
        else:
            low[i] = max(0, 1 + math.floor(lo[i] - 0.5 + 1e-10))
            up[i] = max(0, 1 + math.floor(L - 0.5 - hi[i] + 1e-10))
        k = low[i] + up[i] + dp[max(0, i + 1 - res)]
        take[i + 1] = k > dp[i]
        dp[i + 1] = max(dp[i], k)
    out = np.empty((dp[-1], 3))
    n = 0
    i = size
    while i > 0:
        if not take[i]:
            i -= 1
            continue
        j = i - 1
        x = x0 + j / res
        for side in range(2):
            for k in range(low[j] if side == 0 else up[j]):
                y = 0.5 + k if side == 0 else L - 0.5 - k
                out[n, 0] = y if swap else x
                out[n, 1] = x if swap else y
                out[n, 2] = 0.0
                n += 1
        i -= res
    return out


@njit(cache=True)
def jacket(q, L, res, mode):
    A = strips(q, L, res, False, mode, (mode - 1) * 0.7)
    B = strips(q, L, res, True, 2 - mode, (1 - mode) * 0.7)
    return np.vstack((q, splice(A, B)))


@njit(cache=True)
def core(L, t, p, r, dx, dy, kind):
    c, s = math.cos(t), math.sin(t)
    h = 0.5 * (c + s)
    q = np.empty((p * r, 3))
    n = 0
    for j in range(r):
        v = j - 0.5 * (r - 1)
        lo = -0.5 * (p - 1)
        hi = 0.5 * (p - 1)
        if kind:
            for a, b in ((c, L / 2 + dx - s * v), (s, L / 2 + dy + c * v)):
                l, u = limits(a, b, h, L - h)
                lo = max(lo, l)
                hi = min(hi, u)
        m = 1 + math.floor(hi - lo + 1e-10)
        for i in range(max(0, m)):
            u = lo + i + (hi - lo - (m - 1)) * (j % 2)
            x = L / 2 + dx + c * u - s * v
            y = L / 2 + dy + s * u + c * v
            if h - 1e-10 <= x <= L - h + 1e-10 and h - 1e-10 <= y <= L - h + 1e-10:
                q[n, 0] = x
                q[n, 1] = y
                q[n, 2] = t
                n += 1
    return q[:n]


@njit(cache=True)
def sweep(L, dense):
    k = math.floor(L)
    best = np.empty((0, 3))
    leaders = np.empty((5, 6))
    scores = np.full(5, -1)
    for j in range(16 if dense else 11):
        t = (j + 1) * math.pi / (4 * (16 if dense else 11))
        if j % 4 == 0:
            m = max(2, k // (1 + j // 4))
            t = 2 * math.atan(1.0 / m)
        for p in range(2, k + 3, 1 if k < 16 else 2):
            for r in (2, 4, max(2, p // 2), p, max(2, k - p), k):
                for drift in (0.0, 0.36, -0.40):
                    dx = drift
                    dy = drift if p % 3 else -drift
                    q = core(L, t, p, r, dx, dy, 1)
                    if len(q) < 2:
                        continue
                    packed = jacket(q, L, 3, 1)
                    idx = np.argmin(scores)
                    if len(packed) > scores[idx]:
                        scores[idx] = len(packed)
                        leaders[idx] = np.array([t, p, r, dx, dy, 1.0])
                    if len(packed) > len(best):
                        best = packed
    for idx in range(5):
        if scores[idx] < 0:
            continue
        t, p, r, x, y, _ = leaders[idx]
        for delta in (-0.018, 0.0, 0.018):
            a = max(0.005, t + delta)
            for dz in (-0.18, 0.0, 0.18):
                C = core(L, a, int(p), int(r), x + dz, y - dz, 1)
                for mode in range(3):
                    q = jacket(C, L, 7, mode)
                    shell = q[len(C) :]
                    for phase in (0.0, 0.5):
                        nextq = lanes(L, a, shell, 4, phase)
                        if len(nextq) > len(q):
                            q = nextq
                    if len(q) > len(best):
                        best = q
    return best


def worker(job):
    k, f, screen = job
    return k, f, sweep(k + f - 2.6e-6, screen)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    identity(args.baseline)
    _, bounds = v7._read_submission(args.baseline, keep=[])
    fs = (
        (0.9998,)
        if args.screen
        else (0.53, 0.63, 0.7072, 0.775, 0.8285, 0.89, 0.94, 0.975, 0.992)
    )
    sizes = range(10, 32) if args.screen else range(3, 32)
    out = {}
    logs = []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, f, q in pool.map(
            worker, [(k, f, args.screen) for f in fs for k in sizes]
        ):
            if args.screen:
                raw, W = encode(q)
                c = certified((len(q), raw, W))
                if c["L"] > k + 0.9998:
                    raise ValueError(k)
                logs.append(
                    ["four_pockets", k, len(q), c["L"], (len(q) - k * k) / (2 * k + 1)]
                )
            rad = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
            ix = np.argsort(np.max(q[:, :2] + rad[:, None], axis=1))
            for n in range(min(len(q), 1000), max(k * k, len(q) - 2 * k - 1), -1):
                p, box = safe(q[ix[:n]])
                if max(box) < min(bounds[n], out.get(n, (np.inf,))[0]) - 1e-9:
                    out[n] = max(box), p
            if k == 31:
                print("Four-pocket exchange", f, len(out), "wins", flush=True)
    tag = "pocket-screen" if args.screen else "pockets"
    dump(WORK / (tag + ".npz"), {tag: out})
    if args.screen:
        (WORK / "pockets-phase.json").write_text(json.dumps(logs), encoding="utf8")


if __name__ == "__main__":
    main()
