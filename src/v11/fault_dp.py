"""Variable-angle lane DP between opposing upright staircases.

A state is a short oblique lattice row between exact staircase exclusion
profiles. Consecutive rows may have different slopes and independent offsets.
Backpointers and true square SAT test compatibility with *every* previous row
whose projected hull can touch the new row. This is a pruned DP: only one
predecessor chain per state survives. Corner caps are restored by matching.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from src.constructive_v4 import _profiles
from src.v8.mosaic_v8 import splice

from .common import eligible, phase, retain, side
from .quench import compact

RATIOS = ((1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 5), (3, 4), (3, 5), (1, 1))


@njit(cache=True)
def compatible(a, b):
    for x, y, t in a:
        ct, st = math.cos(t), math.sin(t)
        for X, Y, T in b:
            dx = X - x
            dy = Y - y
            if dx * dx + dy * dy > 2.0000001:
                continue
            c, s = math.cos(T), math.sin(T)
            h = 0.5 * (1.0 + abs(c * ct + s * st) + abs(c * st - s * ct))
            if (
                max(
                    abs(dx * c + dy * s),
                    abs(dy * c - dx * s),
                    abs(dx * ct + dy * st),
                    abs(dy * ct - dx * st),
                )
                < h - 1e-10
            ):
                return False
    return True


@njit(cache=True)
def trace(nodes, lens, lows, highs, rank, order, limit):
    count = len(order)
    value = np.zeros(count, np.int64)
    parent = np.full(count, -1, np.int64)
    prefix = np.zeros(count, np.int64)
    for j in range(count):
        v = order[j]
        bv = 0
        prev = -1
        checks = 0
        for i in range(j - 1, -1, -1):
            if value[prefix[i]] <= bv:
                break
            if value[i] <= bv:
                continue
            # All ancestors are bounded by their longitudinal center plus
            # the maximum actual hull half-width in this library.
            pos = i
            ok = True
            while pos >= 0:
                u = order[pos]
                if rank[u] + limit < lows[v] - 1e-9:
                    break
                if highs[u] > lows[v] + 1e-10 and not compatible(
                    nodes[v, : lens[v]], nodes[u, : lens[u]]
                ):
                    ok = False
                    break
                pos = parent[pos]
            if ok:
                bv = value[i]
                prev = i
            checks += 1
            if checks >= 90:
                break
        parent[j] = prev
        value[j] = bv + lens[v]
        prefix[j] = j if j == 0 or value[j] > value[prefix[j - 1]] else prefix[j - 1]
    result = np.empty((value[prefix[-1]], 3))
    idx = 0
    j = prefix[-1]
    while j >= 0:
        v = order[j]
        m = lens[v]
        result[idx : idx + m] = nodes[v, :m]
        idx += m
        j = parent[j]
    return result


def rails(L, a, d):
    k = int(L)
    x, y = np.meshgrid(np.arange(k) + 0.5, np.arange(k) + 0.5)
    p = np.column_stack((x.ravel(), y.ravel(), np.zeros(k * k)))
    left = p[p[:, 0] + p[:, 1] <= a + 1e-9]
    right = p[p[:, 0] + p[:, 1] <= d + 1e-9].copy()
    right[:, :2] = L - right[:, :2]
    return np.vstack((left, right))


@njit(cache=True)
def candidates(L, angle, res, p0, p1, a, d, origin):
    c, s = math.cos(angle), math.sin(angle)
    rows = []
    for j in range(len(p0[a])):
        v = origin + j / res
        lo = p0[a, j]
        hi = L * (c + s) - p1[d, len(p1[d]) - 1 - j]
        m = math.floor(hi - lo + 1e-10) + 1
        if m <= 0 or m > 14:
            continue
        for offset in (0.0, 0.5, 1.0):
            u = lo + offset * (hi - lo - m + 1)
            row = np.empty((m, 3))
            for i in range(m):
                row[i, 0] = (u + i) * c - v * s
                row[i, 1] = (u + i) * s + v * c
                row[i, 2] = angle
            rows.append(row)
            if hi - lo - m + 1 < 1e-6:
                break
    return rows


def assemble(L, a, d, library, res, kind):
    rows = []
    for t, p, origin in library:
        r = candidates(L, t, res, p, p, a, d, origin)
        for seg in r:
            # Rotate or reflect entire short rafts in disjoint portions of the
            # channel. The rail geometry is symmetric in x,y.
            center = np.mean(seg[:, :2], axis=0)
            half = center[0] > center[1]
            if kind == 2 and half:
                seg = seg.copy()
                seg[:, [0, 1]] = seg[:, [1, 0]]
                seg[:, 2] *= -1
            if kind == 1:
                if half:
                    continue
                mirror = seg.copy()
                mirror[:, [0, 1]] = seg[:, [1, 0]]
                mirror[:, 2] *= -1
                rows.append(mirror)
            rows.append(seg)
    shell = rails(L, a, d)
    if not rows:
        return shell
    lengths = np.array(list(map(len, rows)))
    nodes = np.zeros((len(rows), max(lengths), 3))
    lows = np.zeros(len(rows))
    highs = np.zeros(len(rows))
    for i, row in enumerate(rows):
        nodes[i, : len(row)] = row
        axis = (row[:, 0] - row[:, 1]) / math.sqrt(2)
        h = 0.5 * (
            abs(math.cos(row[0, 2] + math.pi / 4))
            + abs(math.sin(row[0, 2] + math.pi / 4))
        )
        lows[i] = min(axis) - h
        highs[i] = max(axis) + h
    rank = (highs + lows) * 0.5
    strands = trace(
        nodes,
        lengths,
        lows,
        highs,
        rank,
        np.argsort(rank, kind="stable"),
        max(highs - rank),
    )
    inside = np.vstack((shell, strands))
    k = int(L)
    x, y = np.meshgrid(np.arange(k) + 0.5, np.arange(k) + 0.5)
    base = np.column_stack((x.ravel(), y.ravel(), np.zeros(k * k)))
    caps = []
    for flip in (0, 1):
        c = base.copy()
        c[:, flip] = L - c[:, flip]
        # Restrict to the two free corner wedges so the caps cannot conflict.
        take = (abs(c[:, 0] - c[:, 1]) > 0.36 * L) & ((c[:, flip] - c[:, 1 - flip]) > 0)
        caps.append(c[take])
    return splice(inside, np.vstack(caps))


def junctions(L, library):
    """Assemble overlapping L/T and four-arm junctions. Each pool is internally feasible."""
    if len(library) < 2:
        return []
    out = []
    for i in range(min(3, len(library))):
        left = library[i]
        right = library[(i + 1) % len(library)].copy()
        right[:, [0, 1]] = np.column_stack((L - right[:, 1], right[:, 0]))
        for fraction in (0.33, 0.50, 0.67):
            cut = L * fraction
            a = left[
                (left[:, 0] < cut + 0.72) | (left[:, 1] < L * (1 - fraction) + 0.72)
            ]
            b = right[
                (right[:, 0] > cut - 0.72) & (right[:, 1] > L * (1 - fraction) - 0.72)
            ]
            out.append(splice(a, b))
        # Four cyclic quarters with alternating seam offsets.
        x = L * 0.48
        patches = []
        for j in range(4):
            p = library[(i + j) % len(library)]
            p = p[(p[:, 0] < x + 0.9) & (p[:, 1] < L - x + 0.9)].copy()
            for _ in range(j):
                p[:, [0, 1]] = np.column_stack((L - p[:, 1], p[:, 0]))
            patches.append(p)
        out.append(
            splice(splice(patches[0], patches[2]), splice(patches[1], patches[3]))
        )
    return out


def worker(job):
    _, k, bounds = job
    ns = [
        n
        for n in range(max(30, k * k + 1), min(1001, (k + 1) ** 2))
        if eligible(n) and phase(n) > 0.03
    ]
    out = {}
    seeds = {}
    open_tip = {}
    if not ns:
        return {}
    for i, f in enumerate(
        (0.681, 0.694, 0.781, 0.798, 0.844, 0.892, 0.919, 0.941, 0.964, 0.985, 0.997)
    ):
        L = k + f
        target = [n for n in ns if bounds[n] > L - 0.035]
        if not target:
            continue
        res = 5 if k > 13 else 8
        # Every rational slope is present over the sweep; each assembly
        # combines a shallow, a steep, and a continuously perturbed angle.
        ratios = [RATIOS[(i + 2 * j) % len(RATIOS)] for j in range(3)]
        angles = [math.atan(a / b) for a, b in ratios] + [
            math.pi / 4,
            math.atan(0.45) + 0.012 * math.sin(k + i),
        ]
        lib = []
        for t in sorted(set(angles)):
            p, _, o = _profiles(L, t, 1.0, res)
            lib.append((t, p, o))
        library = []
        partial = []
        for wide in (1, 2, 3, 4, 6):
            a = k - wide // 2
            d = k - (wide + 1) // 2
            if min(a, d) < 1:
                continue
            library.append(assemble(L, a, d, lib, res, wide % 2))
            if wide % 2:
                p = assemble(L, a, d, lib, res, 2)
                library.append(p)
                partial.append(p)
            else:
                partial.append(library[-1])
        # Keep one asymmetric end-cap seed even if a different junction has
        # a shorter initial side. They may quench into different contact networks.
        for p in partial:
            for n in target:
                if n <= len(p) <= n + 3:
                    h = 0.5 * (abs(np.cos(p[:, 2])) + abs(np.sin(p[:, 2])))
                    idx = np.argsort(
                        np.max(p[:, :2] + h[:, None], axis=1), kind="stable"
                    )
                    sub = p[idx[:n]]
                    L0 = side(sub)
                    if L0 < open_tip.get(n, (math.inf, None))[0]:
                        open_tip[n] = L0, sub
        library += junctions(L, sorted(library, key=len, reverse=True))
        for q in library:
            for n in target:
                if len(q) < n or len(q) > n + 3:
                    continue
                h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
                order = np.argsort(np.max(q[:, :2] + h[:, None], axis=1), kind="stable")
                sub = q[order[:n]]
                retain(out, sub, bounds)
                ss = side(sub)
                if n not in seeds or ss < seeds[n][0]:
                    seeds[n] = ss, sub
    for n, (_, q) in [*seeds.items(), *open_tip.items()]:
        if side(q) < bounds[n] + 0.028:
            retain(out, compact(q, bounds[n], steps=85, lp=True), bounds)
    return {n: q for n, (_, q) in out.items()}
