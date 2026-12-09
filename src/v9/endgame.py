"""Reoptimize finite end caps with nonlinear SAT contacts and independent tip counts."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .bricks import normalize, safe, save
from .catalog import records
from .nonlinear import solve


def _worker(job):
    a, f, donors = job
    m = a + 1
    W = a + f - 2e-6
    out = {}
    for extra in (0.000001, 0.018):
        t = math.atan2(1, m) + math.acos(W / math.hypot(m, 1)) + extra
        c, s = math.cos(t), math.sin(t)
        x0 = (W - (m - 1) * c) / 2
        h = 0.5 * (c + s)
        walls = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [-s, c]])
        constants = np.array([0.0, W, 0.0, -s * x0 - 0.5])
        rates = np.array([0.0, 0.0, 0.0, c])
        keep = {}
        caps = {0: (h + 3e-8, np.empty((0, 3)))}
        for donor in donors:
            q, span = normalize(donor)
            if span[0] > W + 0.05:
                continue
            for rx in (False, True):
                for ry in (False, True):
                    p = q.copy()
                    if rx:
                        p[:, 0] = span[0] - p[:, 0]
                        p[:, 2] *= -1
                    if ry:
                        p[:, 1] = span[1] - p[:, 1]
                        p[:, 2] *= -1
                    p[:, 0] += W - span[0]
                    sup = 0.5 * (abs(np.cos(p[:, 2] - t)) + abs(np.sin(p[:, 2] - t)))
                    heights = p[:, 1] + (s * (x0 - p[:, 0]) + sup + 0.5) / c
                    order = np.argsort(heights)
                    for n in range(1, min(len(p), 2 * m + 1) + 1):
                        height = max(h, heights[order[n - 1]])
                        beam = keep.setdefault(n, [])
                        if len(beam) == 2 and height >= beam[-1][0] - 1e-8:
                            continue
                        if any(abs(height - z) < 1e-6 for z, _ in beam):
                            continue
                        beam.append((height, p[order[:n]].copy()))
                        beam.sort(key=lambda v: v[0])
                        del beam[2:]
        for n, beam in keep.items():
            for level, pose in beam:
                p, _ = solve(
                    pose, level, walls, constants, rates, rounds=2, seed=n + 71
                )
                for trial in (pose, p):
                    q, span = safe(trial)
                    if span[0] > W + 1e-9:
                        continue
                    q[:, 0] += W - span[0]
                    sup = 0.5 * (abs(np.cos(q[:, 2] - t)) + abs(np.sin(q[:, 2] - t)))
                    Y = max(
                        h + 3e-8,
                        np.max(q[:, 1] + (s * (x0 - q[:, 0]) + sup + 0.5 + 3e-8) / c),
                    )
                    if n not in caps or Y < caps[n][0]:
                        caps[n] = (Y, q)
        for b in range(a + 1, 32):
            best = (0, 0.0)
            recipe = None
            for i, (bottom, low) in caps.items():
                for j, (top, high) in caps.items():
                    rows = 1 + math.floor(
                        (b + f - 2e-6 - (m - 1) * s - bottom - top) * c
                    )
                    if rows < 1:
                        continue
                    H = bottom + top + (m - 1) * s + (rows - 1) / c
                    key = (i + j + m * rows, -H)
                    if key > best:
                        best, recipe = key, (bottom, low, high, rows, H)
            if recipe is None or best[0] <= a * b:
                continue
            bottom, low, high, rows, H = recipe
            ix, iy = np.meshgrid(np.arange(m), np.arange(rows))
            x = ix.ravel()
            y = iy.ravel()
            mid = np.column_stack(
                (x0 + x * c, bottom + x * s + y / c, np.full(len(x), t))
            )
            upper = high.copy()
            upper[:, :2] = [W, H] - upper[:, :2]
            q, span = safe(np.vstack((low, mid, upper)))
            if max(span - [a, b]) <= f + 1e-9:
                out[f"ends_{a}_{b}_{round((f + extra) * 1000000)}"] = q
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    lib = {}
    for name, q in records(args.library):
        _, a, c, _ = name.split("_")
        a, c = int(a), int(c)
        if c < 8:
            continue
        lib.setdefault(a, []).append(q)
    jobs = []
    for a in (4, 5, 6, 7, 8, 9, 10):
        qs = lib.get(a, [])
        for f in (0.9998, 0.97, 0.91, 0.82):
            selected = qs[:: max(1, len(qs) // 220)]
            jobs.append((a, f, selected))
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(_worker, jobs):
            out.update(group)
    save(args.out, out)
    print("Nonlinear end caps", len(out), flush=True)


if __name__ == "__main__":
    main()
