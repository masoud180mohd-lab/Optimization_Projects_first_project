"""Three internal oblique bands joined by diagonal interfaces.

A central 45-degree slab has m independently sliding rows. Its faces meet
two reflected stacks at a different angle. Four upright staircase pockets
close the exterior; their fronts can bend across the symmetry diagonal.
Weighted interval scheduling selects complete lanes, their tangential slide,
and the starting end cap. No coordinates are supplied to this construction.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7


@njit(cache=True)
def _level(i, j, bend):
    return 1 + math.floor(i + j + bend * abs(i - j) + 1e-10)


@njit(cache=True)
def _limits(L, t, bend, vs):
    k = int(L)
    c, s = math.cos(t), math.sin(t)
    wall = (c + s) / 2
    support = 0.5 + wall
    low = np.full((k + 1, len(vs)), -np.inf)
    counts = np.zeros(k + 1, np.int64)
    step = vs[1] - vs[0] if len(vs) > 1 else 1.0
    for z, v in enumerate(vs):
        low[0, z] = max((wall + s * v) / c, (wall - c * v) / s)
    for i in range(k):
        for j in range(k):
            h = _level(i, j, bend)
            if h > k:
                continue
            counts[h] += 1
            u0 = (i + 0.5) * c + (j + 0.5) * s
            v0 = -(i + 0.5) * s + (j + 0.5) * c
            l = max(0, math.floor((v0 - support - vs[0]) / step))
            r = min(len(vs), math.ceil((v0 + support - vs[0]) / step) + 1)
            for z in range(l, r):
                dv = vs[z] - v0
                if abs(dv) < support - 1e-12:
                    du = min(support, (support + s * dv) / c, (support - c * dv) / s)
                    low[h, z] = max(low[h, z], u0 + du)
    for h in range(1, k + 1):
        counts[h] += counts[h - 1]
        low[h] = np.maximum(low[h], low[h - 1])
    return low, counts


@njit(cache=True)
def solve(L, t, bend, res):
    k = int(L)
    c, s = math.cos(t), math.sin(t)
    wall = (c + s) / 2
    vmin = -s * L + wall * (s + c)
    vmax = c * L - wall * (s + c)
    size = 1 + math.floor((vmax - vmin) * res)
    origin = (vmin + vmax - (size - 1) / res) / 2
    vs = origin + np.arange(size) / res
    lower, counts = _limits(L, t, bend, vs)
    # Half-integer bridge row centers cover both odd and even slab widths.
    bridges = np.arange(-4.0, 4.01, 0.5)
    bridge_lo, _ = _limits(L, math.pi / 4, bend, bridges)
    cap_at = np.zeros(k * k, np.int64)
    sw = np.zeros(k * k, np.int64)
    ne = np.zeros(k * k, np.int64)
    cap_diag = np.zeros(k * k)
    max_ne = np.full(k + 1, k + 1)
    for i in range(k):
        for j in range(k):
            h = _level(i, j, bend)
            if h <= k:
                max_ne[h] = min(max_ne[h], _level(k - 1 - i, k - 1 - j, bend))
            idx = i * k + j
            cap_at[idx] = max(
                0,
                math.ceil(
                    ((-s * L + (i + 1) * s + (j + 1) * c + 0.5) - origin) * res - 1e-11
                ),
            )
            sw[idx] = _level(k - 1 - i, j, bend)
            ne[idx] = _level(i, k - 1 - j, bend)
            cap_diag[idx] = L - i - j - 2
    for a in range(1, k + 1):
        max_ne[a] = min(max_ne[a], max_ne[a - 1])
    best = 0
    recipe = np.zeros(3, np.int64)
    selected = np.empty(size, np.int64)
    length = 0
    for m in (0, 1, 2, 3, 4, 6, 8):
        cross = m / math.sqrt(2.0)
        clip = (c + (c + s) * vs + cross) / max(1e-12, c - s)
        for a in range(k + 1):
            # Both staircase orders matter when the wing leans toward one wall.
            for d in range(max_ne[a]):
                if abs(a - d) > 5 and min(a, d) > 1:
                    continue
                mid = 0
                for j in range(m):
                    idx = 8 + 2 * j - (m - 1)
                    mid += max(
                        0,
                        1
                        + math.floor(
                            L * math.sqrt(2)
                            - bridge_lo[a, idx]
                            - bridge_lo[d, 16 - idx]
                            + 1e-11
                        ),
                    )
                base = counts[a] + counts[d] + mid
                cap = np.zeros(size, np.int64)
                for idx in range(k * k):
                    z = cap_at[idx]
                    if (
                        z < size
                        and sw[idx] > a
                        and ne[idx] > d
                        and cap_diag[idx] >= cross - 1e-11
                    ):
                        cap[z] += 1
                dp = np.zeros(size, np.int64)
                prev = np.full(size, -2, np.int64)
                accum = 0
                for z in range(size):
                    accum += cap[z]
                    low = max(lower[a, z], clip[z])
                    high = L * (c + s) - lower[d, size - 1 - z]
                    cnt = 1 + math.floor(high - low + 1e-11)
                    before = accum
                    pred = -1
                    if z >= res and dp[z - res] > before:
                        before = dp[z - res]
                        pred = z - res
                    skip = dp[z - 1] if z else 0
                    if cnt <= 0 or before + cnt <= skip:
                        dp[z] = skip
                        continue
                    dp[z] = before + cnt
                    prev[z] = pred
                    if base + 2 * dp[z] > best:
                        best = base + 2 * dp[z]
                        recipe[0], recipe[1], recipe[2] = a, d, m
                        length = 0
                        trace = z
                        while trace >= 0:
                            if prev[trace] == -2:
                                trace -= 1
                            else:
                                selected[length] = trace
                                length += 1
                                trace = prev[trace]
    return (
        best,
        recipe,
        selected[:length].copy(),
        lower,
        bridge_lo,
        vs,
        cap_at,
        sw,
        ne,
        cap_diag,
    )


def _materialize(L, t, bend, res, result):
    total, (a, d, m), selected, lower, bridge_lo, vs, cap_at, sw, ne, cap_diag = result
    k = int(L)
    c, s = math.cos(t), math.sin(t)
    pose = []
    for i in range(k):
        for j in range(k):
            h = _level(i, j, bend)
            x, y = i + 0.5, j + 0.5
            if h <= a:
                pose.append((x, y, 0.0))
            if h <= d:
                pose.append((L - x, L - y, 0.0))
            idx = i * k + j
            if (
                cap_at[idx] <= selected[-1]
                and sw[idx] > a
                and ne[idx] > d
                and cap_diag[idx] >= m / math.sqrt(2) - 1e-11
            ):
                pose.extend(((L - x, y, 0.0), (y, L - x, 0.0)))
    for j in range(m):
        idx = 8 + 2 * j - (m - 1)
        v = j - (m - 1) * 0.5
        lo = bridge_lo[a, idx]
        hi = L * math.sqrt(2) - bridge_lo[d, 16 - idx]
        cnt = max(0, 1 + math.floor(hi - lo + 1e-11))
        for i in range(cnt):
            u = (lo + hi - cnt + 1) * 0.5 + i
            pose.append(((u - v) / math.sqrt(2), (u + v) / math.sqrt(2), math.pi / 4))
    for z in selected:
        v = vs[z]
        lo = max(lower[a, z], (c + (c + s) * v + m / math.sqrt(2)) / (c - s))
        hi = L * (c + s) - lower[d, len(vs) - 1 - z]
        cnt = 1 + math.floor(hi - lo + 1e-11)
        for i in range(cnt):
            u = (lo + hi - cnt + 1) * 0.5 + i
            x, y = c * u - s * v, s * u + c * v
            pose.extend(((x, y, t), (y, x, math.pi / 2 - t)))
    if len(pose) != total:
        raise ValueError("Chevron reconstruction count mismatch")
    return np.array(pose)


def _group(job):
    k, bounds = job
    wins = {}
    # Score the complete capacity envelope, not just the originally upright sizes.
    for frac in (0.997, 0.94, 0.86, 0.78, 0.70, 0.62, 0.55, 0.49):
        L = k + frac
        records = []
        for deg in (10.0, 18.0, 26.5651, 32.0, 37.0, 40.0, 43.0):
            for bend in (-0.27, 0.0, 0.24):
                t = math.radians(deg)
                res = 8
                record = solve(L, t, bend, res)
                records.append((record[0], t, bend))
        for cnt, t, bend in sorted(records, reverse=True)[:2]:
            for n in range(k * k + 1, min(cnt, 1000, (k + 1) ** 2 - 1) + 1):
                if (
                    n not in bounds
                    or L
                    >= min(bounds[n], wins[n].side_length if n in wins else np.inf)
                    - 1e-7
                ):
                    continue
                lo, hi = max(L - 0.13, math.sqrt(n)), L
                best = solve(L, t, bend, res)
                for _ in range(14):
                    trial = (lo + hi) * 0.5
                    rec = solve(trial, t, bend, res)
                    if rec[0] >= n:
                        hi, best = trial, rec
                    else:
                        lo = trial
                p = v7._certify(v7._packing(_materialize(hi, t, bend, res, best)[:n]))
                if (
                    p is not None
                    and p.side_length
                    < min(bounds[n], wins[n].side_length if n in wins else np.inf)
                    - 1e-8
                ):
                    p.source = "three-band hinged chevron"
                    wins[n] = p
    return k, wins


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--k", nargs="+", type=int)
    args = parser.parse_args()
    _, bounds = v7._read_submission(args.baseline)
    jobs = [
        (k, {n: L for n, L in bounds.items() if n >= 20 and math.isqrt(n) == k})
        for k in (args.k or range(4, 32))
    ]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, group in pool.map(_group, jobs):
            wins.update(group)
            print(k, len(group), flush=True)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )


if __name__ == "__main__":
    main()
