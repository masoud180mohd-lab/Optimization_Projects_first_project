"""Diagonal chains and independently split, overlapping rectangular panels.

For guillotine cuts, the left and right fractional widths add to the parent's
fraction. Top and bottom can split at different columns. Overlapping variants
anchor tiles to opposite walls and resolve all cross-tile conflicts by matching.
A small translation LP then compacts the selected rigid pieces.
"""

from __future__ import annotations

import argparse
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from src import shrink_relax_v7 as v7
from src.v8 import diagonal_chain_v8 as chain
from src.v8 import rect_join_v8 as rect
from src.v8.mosaic_v8 import splice
from src.v8.raft_relax_v8 import _descent, _model, _realize

from .bricks import FRACTIONS, normalize, save
from .catalog import load


def compact(q):
    xy = q[:, :2]
    ang = q[:, 2]
    gid = q[:, 3].astype(int)
    G = int(gid.max()) + 1
    c, s = np.cos(ang), np.sin(ang)
    rad = 0.5 * (abs(c) + abs(s))
    rows = []
    rhs = []
    for g in np.unique(gid):
        ids = gid == g
        for d in range(2):
            row = np.zeros(2 * G + 1)
            row[2 * g + d] = -1.0
            rows.append(row.copy())
            rhs.append(np.min(xy[ids, d] - rad[ids]))
            row[2 * g + d] = 1.0
            row[-1] = -1.0
            rows.append(row)
            rhs.append(-np.max(xy[ids, d] + rad[ids]))
    i, j = cKDTree(xy).query_pairs(1.88, output_type="ndarray").T
    mask = gid[i] != gid[j]
    i, j = i[mask], j[mask]
    # All inequalities sharing normal and group pair are dominated by the tightest one.
    if len(i):
        uu = np.column_stack((c, s))
        vv = np.column_stack((-s, c))
        axes = np.stack((uu[i], vv[i], uu[j], vv[j]), axis=1)
        proj = np.einsum("nki,ni->nk", axes, xy[j] - xy[i])
        ix = np.arange(len(i))
        a = abs(proj).argmax(1)
        normals = axes[ix, a] * np.sign(proj[ix, a])[:, None]
        slack = abs(proj[ix, a]) - 0.5 * (
            1 + abs(np.cos(ang[i] - ang[j])) + abs(np.sin(ang[i] - ang[j]))
        )
        active = np.where(slack < 0.43)[0]
        for p in active:
            row = np.zeros(2 * G + 1)
            u, v = gid[i[p]], gid[j[p]]
            row[2 * u : 2 * u + 2] = normals[p]
            row[2 * v : 2 * v + 2] = -normals[p]
            rows.append(row)
            rhs.append(slack[p] + 2e-11)
    obj = np.zeros(2 * G + 1)
    obj[-1] = 1.0
    res = linprog(
        obj,
        A_ub=np.asarray(rows),
        b_ub=rhs,
        bounds=[(-0.14, 0.14)] * (2 * G) + [(0, None)],
        method="highs",
    )
    p = q[:, :3].copy()
    if res.success:
        p[:, :2] += res.x[:-1].reshape(G, 2)[gid]
    return p


@njit(cache=True)
def _budget_dp(cap):
    """Assign two half-fraction credits per axis across a diagonal chain."""
    dp = np.full((32, 32, 3, 3), -30000, np.int32)
    parent = np.zeros((32, 32, 3, 3, 4), np.int16)
    dp[0, 0, 0, 0] = 0
    for A in range(1, 32):
        for C in range(1, 32):
            for a in range(1, A + 1):
                for c in range(1, C + 1):
                    for u in range(3):
                        for v in range(3):
                            # One count dominates any path-length tie-break.
                            gain = 64 * (max(a * c, cap[u, v, a, c]) - a * c) - 1
                            for U in range(u, 3):
                                for V in range(v, 3):
                                    prev = dp[A - a, C - c, U - u, V - v]
                                    if prev <= -30000:
                                        continue
                                    value = prev + gain
                                    if value > dp[A, C, U, V]:
                                        dp[A, C, U, V] = value
                                        parent[A, C, U, V, 0] = a
                                        parent[A, C, U, V, 1] = c
                                        parent[A, C, U, V, 2] = u
                                        parent[A, C, U, V, 3] = v
    return parent


def mixed(f, bounds, catalog):
    fs = (0.0, f / 2, f)
    tables = {}
    for x in range(3):
        for y in range(3):
            ix, n, _ = catalog(fs[x], fs[y])
            tables[x, y] = (ix[:, :, 0], n[:, :, 0])

    @lru_cache(maxsize=6000)
    def brick(a, c, x, y):
        idx = tables[x, y][0][a, c]
        if idx < 0:
            return rect._panel(a, c)
        sl = slice(rect.starts[idx], rect.starts[idx + 1])
        use = np.all(rect.high[sl] <= [a + fs[x] + 1e-9, c + fs[y] + 1e-9], axis=1)
        return normalize(rect.poses[sl][use])[0]

    def count(a, c, x, y):
        return max(a * c, tables[x, y][1][a, c])

    @cache
    def row_options(k, c, y):
        options = [(count(k, c, 2, y), (k, 2, 0))]
        for a in range(1, k):
            for x, z in ((0, 2), (1, 1), (2, 0), (2, 1), (1, 2), (2, 2)):
                N = count(a, c, x, y) + count(k - a, c, z, y)
                options.append((N, (a, x, z)))
        disjoint = [p for p in options if p[1][1] + p[1][2] == 2]
        overlap = [p for p in options if p[1][1] + p[1][2] > 2]
        return sorted(disjoint, reverse=True)[:2] + sorted(overlap, reverse=True)[:2]

    def layer(k, c, y, recipe, upper, L):
        a, x, z = recipe
        q = brick(a, c, x, y).copy()
        if upper:
            q[:, 1] = L - q[:, 1]
            q[:, 2] *= -1
        A = np.column_stack((q, np.full(len(q), 2 * int(upper))))
        if k == a:
            return A
        q = brick(k - a, c, z, y).copy()
        q[:, 0] = L - q[:, 0]
        q[:, 2] *= -1
        if upper:
            q[:, 1] = L - q[:, 1]
            q[:, 2] *= -1
        B = np.column_stack((q, np.full(len(q), 1 + 2 * int(upper))))
        return splice(A, B) if x + z > 2 else np.vstack((A, B))

    wins = {}
    budget_wins = {}
    border_wins = {}
    # A rectangular witness may span the entire square after adding integer
    # top and right panels. Its two bounding dimensions determine the cut.
    indices, _ = tables[2, 2]
    best_border = {}
    for a in range(1, 32):
        for c in range(a, 32):
            if indices[a, c] < 0:
                continue
            q = brick(a, c, 2, 2)
            _, span = normalize(q)
            fraction = max(0.0, max(span - [a, c]))
            for k in range(c, 32):
                n = min(1000, k * k + len(q) - a * c)
                side = k + fraction
                if (
                    n >= 10
                    and side < min(bounds[n], best_border.get(n, (np.inf,))[0]) - 1e-8
                ):
                    best_border[n] = (side, k, a, c)
    for n, (side, k, a, c) in best_border.items():
        q = brick(a, c, 2, 2)
        right = rect._panel(k - a, k)
        right[:, 0] = side - right[:, 0]
        top = rect._panel(a, k - c)
        top[:, 1] = side - top[:, 1]
        p = v7._certify(v7._packing(np.vstack((q, right, top))[:n]))
        if p is not None and p.side_length < bounds[n] - 1e-8:
            border_wins[n] = p
    cap = np.asarray([[tables[u, v][1] for v in range(3)] for u in range(3)])
    paths = _budget_dp(cap)
    for k in range(7, 32):
        L = k + f
        A = C = k
        U = V = 2
        pieces = []
        while A:
            a, c, u, v = paths[A, C, U, V]
            if a <= 0 or c <= 0:
                raise ValueError("Incomplete fractional chain")
            pieces.append((a, c, u, v))
            A -= a
            C -= c
            U -= u
            V -= v
        if len(pieces) > 1:
            cells = []
            xoff = 0.0
            for i, (a, _, u, _) in enumerate(pieces):
                yoff = 0.0
                for j, (_, c, _, v) in enumerate(pieces):
                    q = brick(a, c, u, v).copy()
                    q[:, :2] += [xoff, yoff]
                    cells.append(np.column_stack((q, np.full(len(q), len(cells)))))
                    yoff += c + fs[v]
                xoff += a + fs[u]
            layout = np.vstack(cells)
            n = min(len(layout), 1000)
            if n >= 50 and bounds[n] > L - 0.08:
                p = v7._packing(compact(layout[:n]))
                if p.side_length < bounds[n] - 1e-8:
                    checked = v7._certify(p)
                    if checked is not None:
                        budget_wins[n] = checked
        # A looser trial can still win after translation of the component boxes.
        first = next(
            (
                n
                for n in range(max(50, k * k + 1), min(1000, (k + 1) ** 2 - 1) + 1)
                if bounds[n] > L - 0.025
            ),
            1001,
        )
        if first == 1001:
            continue
        for total, recipe in row_options(k, k, 2):
            if total < first:
                continue
            q = layer(k, k, 2, recipe, False, L)
            n = min(len(q), 1000)
            if n < first:
                continue
            p = v7._certify(v7._packing(compact(q[:n])))
            if (
                p is not None
                and p.side_length
                < min(bounds[n], wins[n].side_length if n in wins else np.inf) - 1e-8
            ):
                wins[n] = p
        contenders = []
        for c in range(1, k):
            for y, t in ((0, 2), (1, 1), (2, 0), (2, 1), (1, 2), (2, 2)):
                for N, left in row_options(k, c, y):
                    for M, right in row_options(k, k - c, t):
                        if N + M < first:
                            continue
                        contenders.append((N + M, c, y, t, left, right))
        seen = set()
        for _, c, y, t, left, right in sorted(contenders, reverse=True)[:100]:
            A = layer(k, c, y, left, False, L)
            B = layer(k, k - c, t, right, True, L)
            q = splice(A, B) if y + t > 2 else np.vstack((A, B))
            n = min(len(q), 1000)
            if n < first:
                continue
            tag = (n, c, left[0], right[0], y, t)
            if tag in seen:
                continue
            seen.add(tag)
            p = v7._packing(compact(q[:n]))
            if (
                p.side_length
                < min(bounds[n], wins[n].side_length if n in wins else np.inf) - 1e-8
            ):
                qsafe = v7._certify(p)
                if qsafe is not None:
                    wins[n] = qsafe
    return wins, budget_wins, border_wins


def hinge(p):
    best = p
    pose = np.column_stack((p.xs, p.ys, p.angles))
    L = p.side_length
    for axis in (0, 1):
        model = _model(pose, L, axis, 8, True)
        if model is None:
            continue
        z, gid, off, anchors, sel = model
        for pr, eps, steps in ((0.018, 0.0002, 150), (0.0004, 0.000009, 220)):
            z = _descent(z, L, gid[sel], off[sel], anchors[sel], pr, eps, 1.0, steps)
        q = v7._packing(_realize(z, L, gid, off, anchors))
        if q.side_length < best.side_length - 1e-8:
            best = q
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--library", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=sorted(
            set(FRACTIONS)
            | {
                0.5356,
                0.5626,
                0.5859,
                0.675,
                0.7072,
                0.7679,
                0.805,
                0.8285,
                0.8661,
                0.895,
                0.93,
                0.956,
                0.98,
                0.992,
            }
        ),
    )
    args = ap.parse_args()
    load(args.baseline, args.library)

    @lru_cache(maxsize=256)
    def catalog(fx, fy):
        return rect._catalog(rect.high[:, 0], rect.high[:, 1], rect.starts, fx, fy)

    winners = {}
    stages = {}
    for i, f in enumerate(args.fractions):
        panel, budget, border = mixed(f, rect.bounds, catalog)
        same = catalog(f, f)
        for name, group in (
            ("diagonal", rect._search(f, same)),
            ("chain", chain._search(f, same)),
            ("mixed", panel),
            ("budget_chain", budget),
            ("border", border),
        ):
            for n, p in group.items():
                if n < 10:
                    continue
                old = stages.get((name, n))
                if old is None or p.side_length < old.side_length:
                    stages[name, n] = p
                if n not in winners or p.side_length < winners[n].side_length:
                    winners[n] = p
        print(f, "assembled", len(winners), flush=True)
    for n, p in winners.items():
        q = hinge(p)
        if q.side_length < p.side_length - 1e-8:
            stages["hinge", n] = q
    save(
        args.out,
        {
            f"{'' if args.library else 'crop_'}{name}_{n}": np.column_stack(
                (p.xs, p.ys, p.angles)
            )
            for (name, n), p in stages.items()
        },
    )


if __name__ == "__main__":
    main()
