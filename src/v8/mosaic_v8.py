"""Splice two complete original lattices or packings by exact bipartite matching.

Inputs are internally disjoint. A graph edge denotes a cross-set SAT overlap.
An alternating-path minimum vertex cover gives a maximum compatible union.
Translations, mirrors and crops expose different diagonal interfaces and allow
the selected tilted islands to have unrelated orientations.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7


@njit(cache=True)
def splice(a, b):
    n, m = len(a), len(b)
    width = max(3, math.ceil(math.sqrt(max(1, m))))
    bucket = np.full(width * width, -1, np.int64)
    link = np.empty(m, np.int64)
    ca, sa = np.cos(a[:, 2]), np.sin(a[:, 2])
    cb, sb = np.cos(b[:, 2]), np.sin(b[:, 2])
    for j in range(m):
        ix, iy = math.floor(b[j, 0] / 1.45), math.floor(b[j, 1] / 1.45)
        key = (ix % width) * width + iy % width
        link[j] = bucket[key]
        bucket[key] = j
    # Each conflicting unit lies inside a radius sqrt(2) disk. The units
    # contain disjoint radius-.5 disks, giving fewer than 16 neighbors.
    adj = np.empty((n, 20), np.int64)
    degree = np.zeros(n, np.int64)
    for i in range(n):
        ix, iy = math.floor(a[i, 0] / 1.45), math.floor(a[i, 1] / 1.45)
        for u in range(ix - 1, ix + 2):
            for v in range(iy - 1, iy + 2):
                j = bucket[(u % width) * width + v % width]
                while j >= 0:
                    dx, dy = a[i, 0] - b[j, 0], a[i, 1] - b[j, 1]
                    if dx * dx + dy * dy < 2.00000001:
                        h = 0.5 * (
                            1
                            + abs(ca[i] * cb[j] + sa[i] * sb[j])
                            + abs(ca[i] * sb[j] - sa[i] * cb[j])
                        )
                        d = max(
                            abs(dx * ca[i] + dy * sa[i]),
                            abs(dy * ca[i] - dx * sa[i]),
                            abs(dx * cb[j] + dy * sb[j]),
                            abs(dy * cb[j] - dx * sb[j]),
                        )
                        if d < h - 1e-10:
                            if degree[i] >= 20:
                                raise ValueError(
                                    "Input candidate set overlaps internally"
                                )
                            adj[i, degree[i]] = j
                            degree[i] += 1
                    j = link[j]
    right = np.full(m, -1, np.int64)
    left = np.full(n, -1, np.int64)
    queue = np.empty(n, np.int64)
    seen_l = np.full(n, -1, np.int64)
    seen_r = np.full(m, -1, np.int64)
    parent = np.empty(m, np.int64)
    for i in range(n):
        for h in range(degree[i]):
            j = adj[i, h]
            if right[j] < 0:
                left[i], right[j] = j, i
                break
    for root in range(n):
        if left[root] >= 0:
            continue
        head, tail = 0, 1
        queue[0] = root
        seen_l[root] = root
        free = -1
        while head < tail and free < 0:
            i = queue[head]
            head += 1
            for h in range(degree[i]):
                j = adj[i, h]
                if seen_r[j] == root:
                    continue
                seen_r[j] = root
                parent[j] = i
                nxt = right[j]
                if nxt < 0:
                    free = j
                    break
                if seen_l[nxt] != root:
                    queue[tail] = nxt
                    tail += 1
                    seen_l[nxt] = root
        while free >= 0:
            i = parent[free]
            previous = left[i]
            right[free], left[i] = i, free
            free = previous
    take_a = left < 0
    found = np.flatnonzero(take_a)
    tail = len(found)
    queue[:tail] = found
    take_b = np.ones(m, np.bool_)
    head = 0
    while head < tail:
        i = queue[head]
        head += 1
        for h in range(degree[i]):
            j = adj[i, h]
            if not take_b[j]:
                continue
            take_b[j] = False
            nxt = right[j]
            if nxt >= 0 and not take_a[nxt]:
                take_a[nxt] = True
                queue[tail] = nxt
                tail += 1
    return np.vstack((a[take_a], b[take_b]))


def _transform(pose, L, code):
    p = pose.copy()
    if code & 1:
        p[:, [0, 1]] = p[:, [1, 0]]
        p[:, 2] = math.pi / 2 - p[:, 2]
    if code & 2:
        p[:, 0] = L - p[:, 0]
        p[:, 2] = -p[:, 2]
    if code & 4:
        p[:, 1] = L - p[:, 1]
        p[:, 2] = -p[:, 2]
    p[:, 2] %= math.pi / 2
    return p


def _crop(p, L, fx, fy, code):
    radius = 0.5 * (abs(np.cos(p[:, 2])) + abs(np.sin(p[:, 2])))
    low = np.min(p[:, :2] - radius[:, None], axis=0)
    span = np.max(p[:, :2] + radius[:, None], axis=0) - low
    shifted = p.copy()
    shifted[:, :2] += (L - span) * np.array([fx, fy]) - low
    inside = np.all(
        (shifted[:, :2] >= radius[:, None] - 1e-10)
        & (shifted[:, :2] <= L - radius[:, None] + 1e-10),
        axis=1,
    )
    return _transform(shifted[inside], L, code)


def _splice_at(k, L, data, base, rng, depth):
    candidates = []
    ordered = sorted(data, key=lambda n: -n if data[n][1] <= L + 1e-10 else 1000 + n)
    fitted = [n for n in ordered if data[n][1] <= L + 1e-10][:4]
    active = [n for n in sorted(data) if data[n][1] > L + 1e-10 and data[n][2]]
    active = active[:7] + active[-2:]
    if base is not None:
        candidates.append(base)
    for j, n in enumerate(fitted):
        p = _crop(data[n][0], L, 0.5, 0.5, 0)
        candidates.append(p)
        for code in (2, 3, 6):
            candidates.append(_crop(data[n][0], L, float(j % 2), float(code % 2), code))
    for n in dict.fromkeys(active):
        for code in (0, 1, 3, 6):
            fx = float(code % 2)
            fy = float((code // 2) % 2)
            candidates.append(_crop(data[n][0], L, fx, fy, code))
    # Exact interior windows from the next grid scale can carry a denser
    # one-sided arrangement than a donor of the target scale.
    candidates.sort(key=len, reverse=True)
    leader = candidates[0]
    seed = leader
    for round_no in range(depth):
        for other in candidates:
            if len(other) == 0:
                continue
            trial = splice(leader, other)
            if len(trial) > len(leader):
                leader = trial
        # Remove a wedge of the incumbent, fill it using a donor, then restore
        # compatible lost units. This navigates equal-cardinality matchings.
        frontier = [leader]
        for j in range(8):
            a = rng.uniform(0, 2 * math.pi)
            proj = (leader[:, :2] - L / 2) @ np.array([math.cos(a), math.sin(a)])
            keep = proj < rng.uniform(-0.22, 0.22) * L
            other = candidates[rng.integers(min(18, len(candidates)))]
            alternate = splice(splice(other, leader[keep]), leader)
            if len(alternate) >= len(leader):
                frontier.append(alternate)
        for alt in frontier[1:]:
            for other in candidates[::3]:
                trial = splice(alt, other)
                if len(trial) > len(alt):
                    alt = trial
            if len(alt) > len(leader):
                leader = alt
        if len(leader) == len(seed):
            break
        seed = leader
    return leader


def _group(job):
    k, data, bounds = job
    rng = np.random.default_rng(10517 + k)
    trials = {
        k + f for f in (0.48, 0.58, 0.65, 0.72, 0.8, 0.86, 0.91, 0.95, 0.98, 0.998)
    }
    trials.update(round(L + 2e-8, 7) + 1e-7 for L in bounds.values() if L < k + 0.9999)
    # Include a strictly smaller side for each incumbent frontier.
    trials.update(
        round(L - 0.005, 6) for L in bounds.values() if k + 0.05 < L < k + 0.9999
    )
    wins = {}
    prev = None
    for L in sorted(trials):
        pose = _splice_at(k, L, data, prev, rng, 2)
        prev = pose
        for n in range(k * k + 1, min(len(pose), (k + 1) ** 2 - 1, 1000) + 1):
            if (
                n not in bounds
                or L
                >= min(bounds[n], wins[n].side_length if n in wins else np.inf) - 1e-7
            ):
                continue
            p = v7._certify(v7._packing(pose[:n]))
            if p is not None and p.side_length < bounds[n] - 1e-8:
                p.source = "two-orientation mosaic"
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
    ps, bounds = v7._read_submission(args.baseline, keep=range(1, 1001))
    data = {
        n: (
            np.column_stack((p.xs, p.ys, p.angles)),
            p.side_length,
            bool(np.any(abs(np.sin(2 * p.angles)) > 0.01)),
        )
        for n, p in ps.items()
    }
    jobs = []
    for k in args.k or range(3, 32):
        own = {n: L for n, L in bounds.items() if math.isqrt(n) == k}
        donors = {
            n: entry
            for n, entry in data.items()
            if k * k <= n < min(1001, (k + 2) ** 2) and (n == k * k or entry[2])
        }
        jobs.append((k, donors, own))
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
