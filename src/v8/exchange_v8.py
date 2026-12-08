"""Multi-angle local set packing inside a candidate constructive layout.

Pool upright and tilted sites from several independently transformed original
motifs, and extrapolate lattice neighbors of tilted sites. Remove a small
connected patch of incumbent units. A bounded clique search seeks one more
mutually compatible site in the hole while all outside units stay fixed.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from src import shrink_relax_v7 as v7

try:
    from .mosaic_v8 import _crop
except ImportError:
    from mosaic_v8 import _crop


@njit(cache=True)
def _touch(a, b):
    dx, dy = a[0] - b[0], a[1] - b[1]
    if dx * dx + dy * dy > 2.0000001:
        return False
    c, s = math.cos(a[2]), math.sin(a[2])
    u, v = math.cos(b[2]), math.sin(b[2])
    h = 0.5 * (1 + abs(c * u + s * v) + abs(c * v - s * u))
    return (
        max(
            abs(dx * c + dy * s),
            abs(dy * c - dx * s),
            abs(dx * u + dy * v),
            abs(dy * u - dx * v),
        )
        < h - 1e-9
    )


@njit(cache=True)
def _blockers(sites, base, indices, dists):
    out = np.full((len(sites), 6), -1, np.int32)
    for i in range(len(sites)):
        count = 0
        for j in range(indices.shape[1]):
            if dists[i, j] > 1.414214:
                break
            t = indices[i, j]
            if _touch(sites[i], base[t]):
                if count == 6:
                    out[i, :] = -2
                    break
                out[i, count] = t
                count += 1
    return out


@njit(cache=True)
def _conflicts(p):
    out = np.zeros((len(p), len(p)), np.bool_)
    for i in range(len(p)):
        for j in range(i):
            out[i, j] = out[j, i] = _touch(p[i], p[j])
    return out


def _pick(q, needed):
    # Vertices of the compatibility graph are possible unit placements.
    adj = ~_conflicts(q)
    np.fill_diagonal(adj, False)
    bits = [
        int.from_bytes(row.tobytes(), "little")
        for row in np.packbits(adj, axis=1, bitorder="little")
    ]
    used = 0

    def find(mask, need):
        nonlocal used
        used += 1
        if used > 700 or mask.bit_count() < need:
            return None
        if need == 1:
            return [(mask & -mask).bit_length() - 1]
        # A greedy coloring bounds the size of any clique in the remaining set.
        remaining = mask
        for _ in range(need - 1):
            color = remaining
            while color:
                b = color & -color
                i = b.bit_length() - 1
                remaining ^= b
                color = (color ^ b) & ~bits[i]
            if not remaining:
                return None
        while mask.bit_count() >= need:
            b = mask & -mask
            i = b.bit_length() - 1
            mask ^= b
            tail = find(mask & bits[i], need - 1)
            if tail is not None:
                return [i, *tail]
            if used > 700:
                break
        return None

    return find((1 << len(q)) - 1, needed)


def _augment(base, sites, rng):
    tree = cKDTree(base[:, :2])
    ds, ix = tree.query(sites[:, :2], k=min(16, len(base)))
    blocked = _blockers(sites, base, ix, ds)
    free = np.flatnonzero(blocked[:, 0] == -1)
    if len(free):
        return np.vstack((base, sites[free[0]]))
    eligible = blocked[:, 0] >= 0
    sites, blocked = sites[eligible], blocked[eligible]
    if not len(sites):
        return base
    lookup = cKDTree(sites[:, :2])
    active = np.flatnonzero(abs(np.sin(2 * base[:, 2])) > 0.02)
    anchors = (
        rng.permutation(active)[:45].tolist()
        + rng.choice(len(base), size=min(len(base), 35), replace=False).tolist()
    )
    for index in anchors:
        for size in (3, 5, 8):
            hole = np.asarray(tree.query(base[index, :2], k=size)[1])
            cand = lookup.query_ball_point(base[index, :2], 3.25)
            if len(cand) <= size:
                continue
            ok = np.all(np.isin(blocked[cand], np.r_[hole, -1]), axis=1)
            cand = np.asarray(cand)[ok]
            if len(cand) <= size:
                continue
            if len(cand) > 56:
                cand = rng.choice(cand, 56, replace=False)
            cand = rng.permutation(cand)
            opts = np.vstack((sites[cand], base[hole]))
            selection = _pick(opts, size + 1)
            if selection is not None:
                keep = np.ones(len(base), bool)
                keep[hole] = False
                return np.vstack((base[keep], opts[selection]))
    return base


def _group(job):
    k, data, bounds = job
    rng = np.random.default_rng(12781 + k)
    wins = {}
    for frac in (0.998, 0.958, 0.907, 0.85, 0.76, 0.65):
        L = k + frac
        donors = sorted(data, key=lambda n: abs(data[n][1] - L))[:16]
        fitted = sorted([n for n in data if data[n][1] <= L], reverse=True)[:4]
        candidates = []
        starts = []
        for n in dict.fromkeys(fitted + donors + [k * k]):
            pose = data[n][0]
            for code in range(8):
                q = _crop(pose, L, code % 2, (code // 2) % 2, code)
                if len(q):
                    starts.append(q)
                    candidates.append(q)
                    p = q[abs(np.sin(2 * q[:, 2])) > 0.02]
                    for ang in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
                        new = p.copy()
                        new[:, 0] += np.cos(p[:, 2] + ang)
                        new[:, 1] += np.sin(p[:, 2] + ang)
                        candidates.append(new)
        raw = np.vstack(candidates)
        half = 0.5 * (abs(np.cos(raw[:, 2])) + abs(np.sin(raw[:, 2])))
        inside = np.all(
            (raw[:, :2] >= half[:, None] - 1e-9)
            & (raw[:, :2] <= L - half[:, None] + 1e-9),
            axis=1,
        )
        raw = raw[inside]
        _, idx = np.unique(np.round(raw, 3), axis=0, return_index=True)
        sites = raw[idx]
        starts.sort(key=len, reverse=True)
        for base in (starts[0], starts[min(6, len(starts) - 1)]):
            for _ in range(5):
                trial = _augment(base, sites, rng)
                if len(trial) == len(base):
                    break
                base = trial
            for n in range(k * k + 1, min(len(base), (k + 1) ** 2 - 1, 1000) + 1):
                bound = wins[n].side_length if n in wins else bounds[n]
                if L < bound - 1e-7:
                    p = v7._certify(v7._packing(base[:n]))
                    if p is not None and p.side_length < bound - 1e-8:
                        p.source = "multi-angle site exchange"
                        wins[n] = p
    return k, wins


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    ps, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    jobs = []
    for k in range(4, 32):
        data = {
            n: (np.column_stack((p.xs, p.ys, p.angles)), p.side_length)
            for n, p in ps.items()
            if k * k <= n < (k + 2) ** 2
            and (n == k * k or np.max(abs(np.sin(2 * p.angles))) > 0.01)
        }
        jobs.append((k, data, bounds))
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
