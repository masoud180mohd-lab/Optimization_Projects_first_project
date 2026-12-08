"""Concatenate differently tilted rectangular rafts along an internal diagonal.

Each raft contains one or more parallel contacting units. Consecutive rafts
use exact rectangle SAT. Centers progress monotonically along the diagonal
normal by at least D and every raft's half-projection is at most D; therefore
nonconsecutive rafts cannot intersect. A bounded-width DP joins the rafts
between four upright corner staircases, with an optional central keystone.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7

ROOT = math.sqrt(2.0)
D = 0.91
BEAM = 6


@njit(cache=True)
def _profile(L, res, ts, ws):
    H = math.ceil(L / ROOT * res)
    k = int(L)
    lower = np.full((len(ts), k + 1, 2 * H + 1), -np.inf)
    props = np.empty((len(ts), 8))
    for h in range(len(ts)):
        c, s = math.cos(ts[h]), math.sin(ts[h])
        w = ws[h]
        cu, sv = (c + s) / ROOT, (s - c) / ROOT
        hu = (w * cu + abs(sv)) / 2
        hv = (w * abs(sv) + cu) / 2
        rx, ry = (w * c + s) / 2, (w * s + c) / 2
        props[h] = np.array([cu, sv, hu, hv, rx, ry, c, s])
        for z in range(2 * H + 1):
            v = (z - H) / res
            lower[h, 0, z] = max(ROOT * rx + v, ROOT * ry - v)
        for i in range(k):
            for j in range(k - i):
                level = i + j + 1
                v0 = (j - i) / ROOT
                u0 = (i + j + 1) / ROOT
                span = hv + 1 / ROOT
                l = max(0, math.ceil(H + (v0 - span) * res))
                r = min(2 * H, math.floor(H + (v0 + span) * res))
                for z in range(l, r + 1):
                    dv = (z - H) / res - v0
                    if abs(dv) >= span - 1e-11:
                        continue
                    least = max(
                        -ROOT * (rx + 0.5) + dv,
                        -ROOT * (ry + 0.5) - dv,
                        (-w / 2 - (c + s) / 2 - sv * dv) / cu,
                    )
                    most = min(
                        ROOT * (rx + 0.5) + dv,
                        ROOT * (ry + 0.5) - dv,
                        (w / 2 + (c + s) / 2 - sv * dv) / cu,
                    )
                    supp = (1 + c + s) / 2
                    if abs(sv) > 1e-10:
                        x1 = (cu * dv - supp) / sv
                        x2 = (cu * dv + supp) / sv
                        least = max(least, min(x1, x2))
                        most = min(most, max(x1, x2))
                    elif abs(cu * dv) >= supp - 1e-11:
                        continue
                    if least < most - 1e-11:
                        lower[h, level, z] = max(lower[h, level, z], u0 + most)
        for a in range(1, k + 1):
            lower[h, a, :] = np.maximum(lower[h, a, :], lower[h, a - 1, :])
    return lower, props, H


@njit(cache=True)
def _compat(du, dv, g, h, props, ws):
    cu, sv = props[g, 0], props[g, 1]
    cx, sx = props[h, 0], props[h, 1]
    cd = abs(cu * cx + sv * sx)
    sd = abs(cu * sx - sv * cx)
    return (
        2 * abs(cu * du + sv * dv) >= ws[g] + ws[h] * cd + sd - 1e-11
        or 2 * abs(-sv * du + cu * dv) >= 1 + ws[h] * sd + cd - 1e-11
        or 2 * abs(cx * du + sx * dv) >= ws[h] + ws[g] * cd + sd - 1e-11
        or 2 * abs(-sx * du + cx * dv) >= 1 + ws[g] * sd + cd - 1e-11
    )


@njit(cache=True)
def _one(L, res, ts, ws, lower, props, H, a, d, w):
    k = int(L)
    cap = np.zeros(2 * H + 3, np.int64)
    for i in range(k):
        for j in range(k):
            # SE upright square. Its projection must end before first raft.
            if k - i + j <= a or i + k - j <= d:
                continue
            proj = (i + j + 2 - L) / ROOT
            idx = max(0, math.ceil(H + proj * res - 1e-11))
            if idx < len(cap):
                cap[idx] += 1
    for z in range(1, len(cap)):
        cap[z] += cap[z - 1]
    base = a * (a + 1) // 2 + d * (d + 1) // 2
    center = 0
    center_u = 0.0
    for h in range(len(ts)):
        if abs(ts[h] - math.pi / 4) < 1e-8:
            low, hi = lower[h, a, H], ROOT * L - lower[h, d, H]
            if low <= hi + 1e-11 and ws[h] > center:
                center = ws[h]
                center_u = (low + hi) / 2
    scores = np.full((H + 1, BEAM), -10000, np.int64)
    hs = np.zeros((H + 1, BEAM), np.int64)
    us = np.zeros((H + 1, BEAM))
    parent_z = np.full((H + 1, BEAM), -1, np.int64)
    parent_b = np.full((H + 1, BEAM), -1, np.int64)
    leader_z, leader_b, leader_score = -1, -1, -10000
    near = math.ceil(2 * D * res) + 1
    minimum = math.ceil(D * res - 1e-10)
    best = base
    end_z, end_b, keystone = -1, -1, 0
    scratch = np.empty((len(ts) * 3, 5))
    for z in range(H + 1):
        v = (z - H) / res
        distant = z - near
        if distant >= 0 and scores[distant, 0] > leader_score:
            leader_z, leader_b, leader_score = distant, 0, scores[distant, 0]
        used = 0
        for h in range(len(ts)):
            hv = props[h, 3]
            if ws[h] > w + 1 or hv > D or v + hv > 1e-11:
                continue
            lo, hi = lower[h, a, z], ROOT * L - lower[h, d, 2 * H - z]
            if hi < lo - 1e-11:
                continue
            capidx = math.floor(z - hv * res + 1e-11)
            seed = cap[capidx] if capidx >= 0 else 0
            for part in range(3 if hi > lo + 0.04 else 1):
                u = (lo + hi) / 2 if part == 0 else lo if part == 1 else hi
                score = seed
                pz, pb = -1, -1
                if leader_score > score:
                    score, pz, pb = leader_score, leader_z, leader_b
                for z0 in range(max(0, distant + 1), z - minimum + 1):
                    for b0 in range(BEAM):
                        if scores[z0, b0] <= score:
                            break
                        h0 = hs[z0, b0]
                        if _compat(u - us[z0, b0], (z - z0) / res, h0, h, props, ws):
                            score, pz, pb = scores[z0, b0], z0, b0
                            break
                score += ws[h]
                scratch[used] = np.array(
                    [float(score), float(h), u, float(pz), float(pb)]
                )
                used += 1
        # Keep diverse orientations on ties. Scores per bucket are sorted.
        for b0 in range(min(BEAM, used)):
            pos = np.argmax(scratch[:used, 0])
            score, hf, u, pzf, pbf = scratch[pos]
            if score < 0:
                break
            h = int(hf)
            scores[z, b0] = int(score)
            hs[z, b0], us[z, b0] = h, u
            parent_z[z, b0], parent_b[z, b0] = int(pzf), int(pbf)
            scratch[pos, 0] = -1.0
            for h1 in range(used):
                if int(scratch[h1, 1]) == h and abs(scratch[h1, 2] - u) < 0.075:
                    scratch[h1, 0] = -1.0
            bridge = center if v + props[h, 3] <= -0.5 + 1e-11 else 0
            total = base + 2 * int(score) + bridge
            if total > best:
                best, end_z, end_b, keystone = total, z, b0, bridge
    trace = np.empty((H + 1, 3))
    length = 0
    while end_z >= 0:
        trace[length] = np.array(
            [float(hs[end_z, end_b]), us[end_z, end_b], (end_z - H) / res]
        )
        length += 1
        end_z, end_b = parent_z[end_z, end_b], parent_b[end_z, end_b]
    return best, trace[:length], keystone, center_u


def solve(L, res=16):
    k = int(L)
    angles = []
    widths = []
    for w in range(1, min(10, k) + 1):
        for deg in (
            15.0,
            22.5,
            29.0,
            34.0,
            38.0,
            41.0,
            43.0,
            45.0,
            47.0,
            49.0,
            52.0,
            56.0,
            61.0,
            67.5,
            75.0,
        ):
            t = math.radians(deg)
            if (
                w * abs(math.sin(t - math.pi / 4)) + math.cos(t - math.pi / 4)
            ) / 2 <= D + 1e-12:
                angles.append(t)
                widths.append(w)
    ts, ws = np.array(angles), np.array(widths)
    lower, props, H = _profile(L, res, ts, ws)
    best = 0
    recipe = None
    for w in range(1, min(9, k) + 1):
        # For these staircases a and d determine exactly the same corridor
        # regardless of w. Use each pair once, with its largest useful width.
        for span in (0, 1, 2):
            offset = round(w * ROOT) - span
            if offset < 0:
                continue
            for skew in (0, 1, 3, 5, 8):
                a = k - (offset + skew) // 2
                d = 2 * k - offset - a
                if min(a, d) < 0 or max(a, d) > k:
                    continue
                count, trace, m, u = _one(L, res, ts, ws, lower, props, H, a, d, w)
                if len(trace) and count > best:
                    best = count
                    recipe = (a, d, ts, ws, props, trace, m, u)
    return best, recipe


def materialize(L, recipe):
    a, d, ts, ws, props, trace, m, u0 = recipe
    k = int(L)
    h, _, v = trace[-1]
    edge = v - props[int(h), 3]
    poses = []
    for i in range(k):
        for j in range(k):
            if i + j < a:
                poses.append((i + 0.5, j + 0.5, 0))
            if i + j < d:
                poses.append((L - i - 0.5, L - j - 0.5, 0))
            if (
                k - i + j > a
                and i + k - j > d
                and (i + j + 2 - L) / ROOT <= edge + 1e-11
            ):
                poses.extend(((L - i - 0.5, j + 0.5, 0), (j + 0.5, L - i - 0.5, 0)))
    for j in range(m):
        poses.append(
            ((u0 + j - (m - 1) / 2) / ROOT, (u0 + j - (m - 1) / 2) / ROOT, math.pi / 4)
        )
    for raw, u, v in trace:
        h = int(raw)
        x, y = (u - v) / ROOT, (u + v) / ROOT
        c, s = props[h, 6], props[h, 7]
        for j in range(ws[h]):
            pos = j - (ws[h] - 1) / 2
            xx, yy = x + c * pos, y + s * pos
            poses.extend(((xx, yy, ts[h]), (yy, xx, math.pi / 2 - ts[h])))
    return np.array(poses)


def _group(job):
    k, bounds = job
    wins = {}
    capacities = []
    for frac in (0.998, 0.955, 0.895, 0.825, 0.745, 0.665, 0.585, 0.525):
        L = k + frac
        count, recipe = solve(L, 16)
        capacities.append((frac, count))
        if recipe is None:
            continue
        a, d, ts, ws, _, trace, _, _ = recipe
        width = max(int(ws[int(h)]) for h, _, _ in trace) + 1
        targets = [
            n
            for n in bounds
            if n <= count
            and L < min(bounds[n], wins[n].side_length if n in wins else np.inf) - 1e-7
        ]
        # Tighten the found configuration only; retain the feasible witness
        # across nonmonotone mesh changes.
        for n in targets:
            lo, hi = max(math.sqrt(n), L - 0.14), L
            rec = recipe
            for _ in range(12):
                mid = (lo + hi) / 2
                lower, props, H = _profile(mid, 24, ts, ws)
                cap, tr, m, u = _one(mid, 24, ts, ws, lower, props, H, a, d, width)
                if cap >= n and len(tr):
                    hi, rec = mid, (a, d, ts, ws, props, tr, m, u)
                else:
                    lo = mid
            chk = v7._certify(v7._packing(materialize(hi, rec)[:n]))
            if chk is not None and chk.side_length < bounds[n] - 1e-8:
                chk.source = "variable-angle raft DP"
                wins[n] = chk
    return k, wins, capacities


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    _, bounds = v7._read_submission(args.baseline)
    jobs = [
        (k, {n: L for n, L in bounds.items() if math.isqrt(n) == k and n >= 20})
        for k in range(4, 32)
    ]
    wins = {}
    logs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, group, caps in pool.map(_group, jobs):
            wins.update(group)
            logs.extend(f"{k} {f} {c}" for f, c in caps)
            print(
                k,
                len(group),
                sum(
                    (bounds[n] - p.side_length) / math.sqrt(n) for n, p in group.items()
                ),
                flush=True,
            )
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )
    args.out.with_suffix(".capacity").write_text("\n".join(logs) + "\n")


if __name__ == "__main__":
    main()
