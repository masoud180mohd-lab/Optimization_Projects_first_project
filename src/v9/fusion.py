"""Recursively join rectangular bricks along an interior overlap of fractional width.

All units outside the shared slab survive. An exact bipartite independent set
chooses the survivors inside it. Optimizing rectangles before their reuse in
larger rectangles permits seams in both directions in a single motif.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.v8 import rect_join_v8 as rect
from src.v8.mosaic_v8 import splice

from .bricks import normalize, safe, save
from .catalog import load


def variants(q, W, H, axis, high):
    p, span = normalize(q)
    sizes = np.array([W, H])
    outside = 1 - axis
    for mode in range(4):
        v = p.copy()
        for j in range(2):
            if mode & (1 << j):
                v[:, j] = span[j] - v[:, j]
                v[:, 2] *= -1
        v[:, axis] += (sizes[axis] - span[axis]) * high
        v[:, outside] += (sizes[outside] - span[outside]) * ((mode >> outside) & 1)
        yield v


def _cut(A, B, axis):
    radA = 0.5 * (abs(np.cos(A[:, 2])) + abs(np.sin(A[:, 2])))
    radB = 0.5 * (abs(np.cos(B[:, 2])) + abs(np.sin(B[:, 2])))
    lo = np.min(B[:, axis] - radB)
    hi = np.max(A[:, axis] + radA)
    ca = A[:, axis] + radA > lo + 1e-10
    cb = B[:, axis] - radB < hi - 1e-10
    if not np.any(ca) or not np.any(cb):
        return np.vstack((A, B))
    seam = splice(A[ca], B[cb])
    return np.vstack((A[~ca], B[~cb], seam))


def _search(f):
    ix, _, _ = rect._catalog(rect.high[:, 0], rect.high[:, 1], rect.starts, f)
    table = {}
    out = {}
    for total in range(2, 63):
        for a in range(max(1, total - 31), min(31, total - 1) + 1):
            c = total - a
            if a > c:
                q = table[c, a].copy() if (c, a) in table else None
                if q is not None:
                    q[:, [0, 1]] = q[:, [1, 0]]
                    q[:, 2] *= -1
                    table[a, c] = q
                    continue
            idx = ix[a, c, 0]
            if idx < 0:
                q = rect._panel(a, c)
            else:
                sl = slice(rect.starts[idx], rect.starts[idx + 1])
                mask = np.all(rect.high[sl] <= [a + f + 1e-9, c + f + 1e-9], axis=1)
                q = rect.poses[sl][mask].copy()
            q, _ = normalize(q)
            start = len(q)
            pairs = []
            for axis, S in ((0, a), (1, c)):
                for cut in range(1, S // 2 + 1):
                    left = (cut, c) if axis == 0 else (a, cut)
                    right = (S - cut, c) if axis == 0 else (a, S - cut)
                    if left not in table or right not in table:
                        continue
                    upper = len(table[left]) + len(table[right])
                    if upper > len(q):
                        pairs.append((upper, axis, left, right))
            for upper, axis, left, right in sorted(pairs, reverse=True)[:10]:
                if upper <= len(q):
                    continue
                for A in variants(table[left], a + f, c + f, axis, 0):
                    for B in variants(table[right], a + f, c + f, axis, 1):
                        trial = _cut(A, B, axis)
                        if len(trial) > len(q):
                            eligible, span = safe(trial)
                            if max(span - [a, c]) <= f + 1e-6:
                                q = eligible
            table[a, c] = q
            if len(q) > start:
                out[f"fusion_{a}_{c}_{round(f * 10000)}"] = q
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--library", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    load(args.baseline, args.library)
    out = {}
    for f in (0.9998, 0.985, 0.97, 0.94, 0.91, 0.87, 0.82, 0.76, 0.70, 0.62):
        group = _search(f)
        out.update(group)
        print(f, "recursively improved bricks", len(group), flush=True)
    save(args.out, out)


if __name__ == "__main__":
    main()
