"""Purpose-built rectangular bricks, including independently sliding oblique lanes.

A lane on normal coordinate v can hold m units iff its first center lies in
a rectangle of width W - 2h - (m-1)cos(t) and height H - 2h - (m-1)sin(t).
Its projection onto the lane normal is a closed interval. Sum the number
of lattice lines in those intervals to optimize the transverse phase.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from src import shrink_relax_v7 as v7
from src.v8.constructive_v8 import _envelopes

FRACTIONS = (
    0.15,
    0.30,
    0.45,
    0.55,
    0.62,
    0.70,
    0.76,
    0.82,
    0.87,
    0.91,
    0.94,
    0.97,
    0.985,
    0.9998,
)
GAP = 2.04e-8


def normalize(p):
    q = np.array(p, dtype=float, copy=True)
    q[:, 2] %= math.pi / 2
    h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
    q[:, :2] -= np.min(q[:, :2] - h[:, None], axis=0)
    span = np.max(q[:, :2] + h[:, None], axis=0)
    return q, span


def safe(p):
    q = np.array(p, copy=True)
    q[:, :2] *= v7._scale(q, GAP)
    return normalize(q)


def save(path, poses):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **poses)


@njit(cache=True)
def _phase(W, H, t):
    c, s = math.cos(t), math.sin(t)
    h = (c + s) / 2
    mmax = 1 + math.floor(min((W - 2 * h) / c, (H - 2 * h) / s) + 1e-10)
    if mmax < 1:
        return 0, 0.0
    lo = -s * (W - h) + c * h
    hi = -s * h + c * (H - h)
    best, offset = 0, 0.0
    step = s * c
    for j in range(mmax):
        offset0 = lo + j * step
        total = 0
        for m in range(mmax):
            total += max(
                0,
                math.floor(hi - m * step - offset0 + 1e-10)
                - math.ceil(lo + m * step - offset0 - 1e-10)
                + 1,
            )
        if total > best:
            best, offset = total, offset0
    return best, offset


@njit(cache=True)
def _lanes(W, H, t, offset, align, cut1, cut2):
    c, s = math.cos(t), math.sin(t)
    h = (c + s) / 2
    lo = -s * (W - h) + c * h
    hi = -s * h + c * (H - h)
    jmin = math.ceil(lo - offset - 1e-10) + cut1
    jmax = math.floor(hi - offset + 1e-10) - cut2
    q = np.empty((math.ceil(W * H) + 4, 3))
    n = 0
    for j in range(jmin, jmax + 1):
        v = j + offset
        lower = max((h + s * v) / c, (h - c * v) / s)
        upper = min((W - h + s * v) / c, (H - h - c * v) / s)
        count = math.floor(upper - lower + 1e-10) + 1
        if count < 1:
            continue
        start = lower + align * (upper - lower - count + 1)
        for k in range(count):
            u = start + k
            q[n, 0], q[n, 1], q[n, 2] = c * u - s * v, s * u + c * v, t
            n += 1
    return q[:n]


@njit(cache=True)
def _caps(q, W, H, t, emit):
    # Slice the rotated core at each candidate upright column. Its envelope
    # leaves a lower and an upper independently aligned run of upright units.
    res = 8
    swapped = np.zeros((len(q), 4))
    swapped[:, 0] = q[:, 1]
    swapped[:, 1] = q[:, 0]
    low, high, origin = _envelopes(swapped, W, math.pi / 2 - t, res)
    count = low.shape[1]
    dp = np.zeros(count + 1, np.int64)
    use = np.zeros(count + 1, np.bool_)
    runs = np.zeros((count, 2), np.int64)
    for j in range(count):
        if low[0, j] == np.inf:
            runs[j, 0] = math.floor(H + 1e-10)
        else:
            runs[j, 0] = max(0, 1 + math.floor(min(H - 0.5, low[0, j]) - 0.5 + 1e-10))
            runs[j, 1] = max(0, 1 + math.floor(H - 0.5 - max(0.5, high[0, j]) + 1e-10))
        val = dp[max(0, j + 1 - res)] + runs[j, 0] + runs[j, 1]
        use[j + 1] = val > dp[j]
        dp[j + 1] = max(val, dp[j])
    total = len(q) + dp[-1]
    out = np.empty((total if emit else 0, 3))
    if emit:
        out[: len(q)] = q
        k = len(q)
        i = count
        while i > 0:
            if not use[i]:
                i -= 1
                continue
            j = i - 1
            for side in range(2):
                for b in range(runs[j, side]):
                    out[k, 0], out[k, 1], out[k, 2] = (
                        origin + j / res,
                        0.5 + b if side == 0 else H - 0.5 - b,
                        0.0,
                    )
                    k += 1
            i -= res
    return total, out


@njit(cache=True)
def _search(W, H, angles):
    best = 0
    plan = np.zeros(6)
    for idx in range(len(angles)):
        t = angles[idx]
        val, phase = _phase(W, H, t)
        if val > best:
            best = val
            plan[:] = np.array([t, phase, 0.5, 0.0, 0.0, 0.0])
        if idx % 5:
            continue
        depth = max(2, min(10, int((W + H) / 4)))
        for end in (0, 1, depth // 2, depth):
            for start in (0, depth // 2):
                for align in (0.0, 1.0):
                    q = _lanes(W, H, t, phase, align, start, end)
                    if len(q) < 2:
                        continue
                    score, _ = _caps(q, W, H, t, False)
                    if score > best:
                        best = score
                        plan[:] = np.array(
                            [t, phase, align, float(start), float(end), 1.0]
                        )
    t, phase, align, i, j, caps = plan
    q = _lanes(W, H, t, phase, align, int(i), int(j))
    if caps:
        _, q = _caps(q, W, H, t, True)
    return q


def synthesize(a, c, f):
    # Include orientations at which an extra full lane first fits.
    W, H = a + f - 2e-6, c + f - 2e-6
    angles = list(np.linspace(0.008, math.pi / 2 - 0.008, 85))
    for length in (W, H):
        for m in range(2, math.ceil(length) + 4):
            if length >= math.hypot(m, 1):
                continue
            t = math.atan2(1, m) + math.acos(length / math.hypot(m, 1)) + 1e-8
            if 0.002 < t < math.pi / 2 - 0.002:
                angles.extend((t, math.pi / 2 - t))
    q = _search(W, H, np.array(angles))
    return safe(q)[0]


def _job(args):
    a, c = args
    records = {}
    for i, f in enumerate(FRACTIONS):
        q = synthesize(a, c, f)
        if len(q) > a * c:
            records[f"lane_{a}_{c}_{i}"] = q
        # Mirrored wings meet on a horizontal seam, each occupying half the height.
        if i in (5, 8, 11, 13) and c >= 2 * a:
            wing = synthesize(a, (c - f) / 2, f)
            other = wing.copy()
            other[:, 1] = c + f - other[:, 1]
            other[:, 2] *= -1
            chevron, span = safe(np.vstack((wing, other)))
            if len(chevron) > a * c and max(span - [a, c]) <= f + 1e-8:
                records[f"chevron_{a}_{c}_{i}"] = chevron
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    jobs = [(a, c) for a in range(1, 17) for c in range(a + 1, 32)]
    records = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for part in pool.map(_job, jobs, chunksize=2):
            records.update(part)
    save(args.out, records)
    print("Purpose-built lane and half-chevron witnesses", len(records), flush=True)


if __name__ == "__main__":
    main()
