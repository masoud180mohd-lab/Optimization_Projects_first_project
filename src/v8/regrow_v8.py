"""Regrow tilted layers in irregular pockets of the team's original layouts.

Hold selected corner squares fixed at a smaller side. For each trial direction,
intersect all obstacle exclusion octagons with each lane. Greedily fill the
free intervals *in order*; across lanes use a longest path with unit spacing.
The half-plane variant grows two reflected orientations in sequence. All
generated centers come from geometric interval endpoints.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7


@njit(cache=True)
def _axis_limits(low, high, a, b, dy, h):
    if abs(a) < 1e-12:
        if abs(b * dy) >= h - 1e-11:
            return 1.0, 0.0
        return low, high
    p, q = (-h - b * dy) / a, (h - b * dy) / a
    return max(low, min(p, q)), min(high, max(p, q))


@njit(cache=True)
def fill(L, t, obstacles, res, cut):
    """cut=1 selects x>=y, cut=-1 selects y>=x; a zero cut uses the whole box."""
    c, s = math.cos(t), math.sin(t)
    h = (abs(c) + abs(s)) / 2
    corners = np.array([[h, h], [L - h, h], [h, L - h], [L - h, L - h]])
    vys = -s * corners[:, 0] + c * corners[:, 1]
    size = 1 + math.floor((np.max(vys) - np.min(vys)) * res + 1e-11)
    origin = (np.max(vys) + np.min(vys) - (size - 1) / res) / 2
    # Each obstacle blocks at most 1+ceil(sqrt(2)+1)*res lanes.
    degree = np.zeros(size, np.int64)
    us = obstacles[:, 0] * c + obstacles[:, 1] * s
    vs = -obstacles[:, 0] * s + obstacles[:, 1] * c
    rc, rs = np.cos(obstacles[:, 2] - t), np.sin(obstacles[:, 2] - t)
    support = (1 + np.abs(rc) + np.abs(rs)) / 2
    left = np.maximum(0, np.ceil((vs - support - origin) * res).astype(np.int64))
    right = np.minimum(
        size - 1, np.floor((vs + support - origin) * res).astype(np.int64)
    )
    for i in range(len(vs)):
        for j in range(left[i], right[i] + 1):
            degree[j] += 1
    starts = np.zeros(size + 1, np.int64)
    starts[1:] = np.cumsum(degree)
    cursor = starts[:-1].copy()
    lo = np.empty(starts[-1])
    hi = np.empty(starts[-1])
    for i in range(len(vs)):
        for j in range(left[i], right[i] + 1):
            dy = origin + j / res - vs[i]
            if abs(dy) >= support[i] - 1e-11:
                continue
            a, b = _axis_limits(-support[i], support[i], rc[i], rs[i], dy, support[i])
            a, b = _axis_limits(a, b, -rs[i], rc[i], dy, support[i])
            if a >= b - 1e-11:
                continue
            k = cursor[j]
            cursor[j] += 1
            lo[k], hi[k] = us[i] + a, us[i] + b
    poses = np.zeros((size, math.ceil(1.5 * L) + 2))
    counts = np.zeros(size, np.int64)
    scores = np.zeros(size + 1, np.int64)
    take = np.zeros(size + 1, np.bool_)
    for j in range(size):
        v = origin + j / res
        a, b = -2 * L, 2 * L
        # Bounding constraints on point (u,v), with the actual rotated radius.
        for normal, tangent in ((c, -s), (s, c)):
            if abs(normal) < 1e-12:
                if tangent * v < h - 1e-11 or tangent * v > L - h + 1e-11:
                    b = a - 1
            else:
                p, q = (h - tangent * v) / normal, (L - h - tangent * v) / normal
                a, b = max(a, min(p, q)), min(b, max(p, q))
        if cut:
            aa = cut * (c - s)
            rhs = 0.5 * (abs(c - s) + abs(c + s)) + cut * (s + c) * v
            if abs(aa) < 1e-12:
                if rhs > 1e-11:
                    b = a - 1
            elif aa > 0:
                a = max(a, rhs / aa)
            else:
                b = min(b, rhs / aa)
        loc = a
        order = np.argsort(lo[starts[j] : cursor[j]])
        for idx in order:
            i = starts[j] + idx
            if hi[i] < loc + 1e-11:
                continue
            stop = min(b, lo[i])
            while loc <= stop + 1e-11:
                poses[j, counts[j]] = loc
                counts[j] += 1
                loc += 1
            loc = max(loc, hi[i])
            if loc > b + 1e-11:
                break
        while loc <= b + 1e-11:
            poses[j, counts[j]] = loc
            counts[j] += 1
            loc += 1
        hit = counts[j] + scores[max(0, j + 1 - res)]
        take[j + 1] = hit > scores[j]
        scores[j + 1] = max(scores[j], hit)
    result = np.empty((scores[-1], 3))
    j, used = size, 0
    while j > 0:
        if take[j]:
            z = j - 1
            v = origin + z / res
            for i in range(counts[z]):
                u = poses[z, i]
                result[used, 0], result[used, 1], result[used, 2] = (
                    c * u - s * v,
                    s * u + c * v,
                    t,
                )
                used += 1
            j -= res
        else:
            j -= 1
    return result


@njit(cache=True)
def _prune(p, L):
    """Keep contained, mutually compatible squares, in supplied priority order."""
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    ids = np.empty(len(p), np.int64)
    used = 0
    for i, (x, y, t) in enumerate(p):
        h = (abs(c[i]) + abs(s[i])) * 0.5
        if min(x, y, L - x, L - y) < h - 1e-10:
            continue
        valid = True
        for j in ids[:used]:
            dx, dy = x - p[j, 0], y - p[j, 1]
            if dx * dx + dy * dy > 2.00001:
                continue
            support = 0.5 * (
                1 + abs(c[i] * c[j] + s[i] * s[j]) + abs(s[i] * c[j] - c[i] * s[j])
            )
            if (
                max(
                    abs(dx * c[i] + dy * s[i]),
                    abs(dy * c[i] - dx * s[i]),
                    abs(dx * c[j] + dy * s[j]),
                    abs(dy * c[j] - dx * s[j]),
                )
                < support - 1e-10
            ):
                valid = False
                break
        if valid:
            ids[used] = i
            used += 1
    return p[ids[:used]]


def _anchors(donor, L):
    p = donor.copy()
    d = 0.5 * (abs(np.cos(p[:, 2])) + abs(np.sin(p[:, 2])))
    old = np.max(p[:, :2] + d[:, None])
    # Translate each upright coordinate with its closest wall grid. All
    # upright squares on the same wall retain their unit separation.
    loc = p[:, :2] - 0.5
    left = abs(loc - np.rint(loc))
    right = abs((old - 1 - loc) - np.rint(old - 1 - loc))
    p[:, :2] += (L - old) * (right < left)
    return p


def _grow(L, p, old_angle, res, wide):
    angles = [old_angle, math.pi / 4]
    for offset in (-7, 7, -3, 3, -13, 13) if wide else (-4, 4):
        angles.append((old_angle + math.radians(offset)) % (math.pi / 2))
    best = p
    for t in angles:
        q = fill(L, t, p, res, 0)
        if len(q) + len(p) > len(best):
            best = np.vstack((p, q))
    if wide:
        for t in angles[::2]:
            part = fill(L, t, p, res, 1)
            base = np.vstack((p, part))
            other = fill(L, math.pi / 2 - t, base, res, -1)
            if len(base) + len(other) > len(best):
                best = np.vstack((base, other))
    return best


def _group(job):
    k, data, bounds = job
    wins = {}
    for n, (pose, angle) in data.items():
        b = bounds[n]
        for delta in (0.0004, 0.012, 0.05):
            L = b - delta
            if int(L) != k:
                continue
            anchored = _anchors(pose, L)
            upr = np.abs(np.sin(2 * anchored[:, 2])) < 0.009
            # Remove coherent angles together; keep a nucleus of the other
            # orientation to generate two-orientation internal pockets.
            choices = [(upr, angle)]
            if (~upr).sum() > 2:
                choices.append((~upr, 0.0))
            if upr.sum() == len(upr):
                continue
            for mask, t in choices:
                fixed = _prune(anchored[mask], L)
                res = 16
                result = _grow(L, fixed, t, res, False)
                for m in range(k * k + 1, min(len(result), 1000) + 1):
                    if (
                        m not in bounds
                        or L
                        >= min(bounds[m], wins[m].side_length if m in wins else np.inf)
                        - 1e-7
                    ):
                        continue
                    chk = v7._certify(v7._packing(result[:m]))
                    if chk is not None and chk.side_length < bounds[m] - 1e-8:
                        chk.source = "independent layer regrowth"
                        wins[m] = chk
        if n - k * k >= 0.35 * (2 * k + 1):
            L = k + 0.998
            fixed = _prune(_anchors(pose, L)[np.abs(np.sin(2 * pose[:, 2])) < 0.009], L)
            result = _grow(L, fixed, angle, 24, True)
            for m in range(k * k + 1, min(len(result), 1000) + 1):
                if (
                    m not in bounds
                    or L
                    >= min(bounds[m], wins[m].side_length if m in wins else np.inf)
                    - 1e-7
                ):
                    continue
                chk = v7._certify(v7._packing(result[:m]))
                if chk is not None and chk.side_length < bounds[m] - 1e-8:
                    chk.source = "two-orientation pocket regrowth"
                    wins[m] = chk
    return k, wins


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    ps, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    jobs = []
    for k in range(3, 32):
        data = {}
        for n, p in ps.items():
            if math.isqrt(n) != k:
                continue
            ts = p.angles[np.abs(np.sin(2 * p.angles)) > 0.01]
            if len(ts):
                bins, counts = np.unique(np.round(ts, 3), return_counts=True)
                mode = bins[counts.argmax()]
                data[n] = (
                    np.column_stack((p.xs, p.ys, p.angles)),
                    ts[abs(ts - mode).argmin()],
                )
        jobs.append((k, data, {n: L for n, L in bounds.items() if math.isqrt(n) == k}))
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, group in pool.map(_group, jobs):
            wins.update(group)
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


if __name__ == "__main__":
    main()
