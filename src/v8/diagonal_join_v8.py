"""Recursive diagonal composition of two independently tilted packing motifs.

An a-scale donor and a b-scale donor occupy opposite corners of a square of
side a+b+f. Two a by b upright rectangles occupy the other corners. Only
the two donor tips can interfere. Along their relative diagonal translation
each unit-pair SAT exclusion is one open interval, so scan its endpoints
to find the first feasible f. Reuse improvements at larger scales.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7

try:
    from .mosaic_v8 import _transform
except ImportError:
    from mosaic_v8 import _transform


@njit(cache=True)
def _required(a, b, overlap):
    """Largest overlap of donor bounding boxes along both axes, up to overlap."""
    enter = np.empty(len(a) * len(b))
    leave = np.empty(len(enter))
    used = 0
    for x, y, t in a:
        c, s = math.cos(t), math.sin(t)
        for u, v, w in b:
            cw, sw = math.cos(w), math.sin(w)
            # Both tips are represented in coordinates reflected through the
            # joining corner (a half-turn leaves square axes equivalent).
            h = 0.5 * (1 + abs(c * cw + s * sw) + abs(c * sw - s * cw))
            lo, hi = -np.inf, np.inf
            for ax, ay in ((c, s), (-s, c), (cw, sw), (-sw, cw)):
                coef = ax + ay
                proj = (x + u) * ax + (y + v) * ay
                if abs(coef) < 1e-12:
                    if abs(proj) >= h - 1e-11:
                        lo, hi = 1.0, 0.0
                        break
                else:
                    x1, x2 = (proj - h) / coef, (proj + h) / coef
                    lo, hi = max(lo, min(x1, x2)), min(hi, max(x1, x2))
            if lo < hi - 1e-11:
                enter[used], leave[used] = lo, hi
                used += 1
    top = overlap
    for _ in range(used + 1):
        old = top
        for j in range(used):
            if enter[j] + 1e-11 < top < leave[j] - 1e-11:
                top = enter[j]
        if top >= old - 1e-12:
            break
    return max(0.0, top)


def _parts(p):
    side = p.side_length
    pose = np.column_stack((p.xs, p.ys, p.angles))
    tips = []
    keys = set()
    for code in range(8):
        q = _transform(pose, side, code)
        h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
        cap = q[np.all(q[:, :2] - h[:, None] <= 1.0000001, axis=1)]
        key = tuple(sorted(map(tuple, np.round(cap, 8))))
        if key not in keys:
            keys.add(key)
            tips.append((code, cap))
    return tips


def _build(A, B, a, b, L, ca, cb):
    u = _transform(np.column_stack((A.xs, A.ys, A.angles)), A.side_length, ca)
    u[:, :2] = A.side_length - u[:, :2]
    v = _transform(np.column_stack((B.xs, B.ys, B.angles)), B.side_length, cb)
    v[:, :2] += L - B.side_length
    x, y = np.meshgrid(np.arange(b) + 0.5, np.arange(a) + 0.5)
    panel = np.column_stack((L - x.ravel(), y.ravel(), np.zeros(x.size)))
    return np.vstack((u, v, panel, panel[:, [1, 0, 2]]))


def generate(ps):
    """Return certified improvements keyed by n, given a full dict of Packings.

    Coordinates use the project's bottom-left bounding-box normalization.
    The input mapping and its packings are left untouched.
    """
    best = ps.copy()
    tips = {}
    wins = {}
    for k in range(3, 32):
        for a in range(1, k // 2 + 1):
            b = k - a
            for i in range(a * a + 1, (a + 1) ** 2):
                A = best[i]
                fa = A.side_length - a
                if fa >= 1 - 1e-8:
                    continue
                for j in range(b * b + 1, min(1001, (b + 1) ** 2)):
                    B = best[j]
                    n = i + j + 2 * a * b
                    if n > 1000:
                        break
                    fb = B.side_length - b
                    lb = k + max(fa, fb)
                    if fb >= 1 - 1e-8 or lb >= best[n].side_length - 2e-7:
                        continue
                    if i not in tips:
                        tips[i] = _parts(A)
                    if j not in tips:
                        tips[j] = _parts(B)
                    side = np.inf
                    config = None
                    for ca, pa in tips[i]:
                        for cb, pb in tips[j]:
                            overlap = _required(pa, pb, min(fa, fb))
                            L = k + fa + fb - overlap + 3e-10
                            if L < side:
                                side, config = L, (ca, cb)
                    if side < best[n].side_length - 1e-7:
                        q = v7._certify(v7._packing(_build(A, B, a, b, side, *config)))
                        if q is not None and q.side_length < best[n].side_length - 1e-8:
                            q.source = "recursive diagonal join"
                            best[n] = wins[n] = q
                            tips.pop(n, None)
    return wins


def main():
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ps, _ = v7._read_submission(args.baseline, keep=range(1, 1001))
    wins = generate(ps)
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )
    print("diagonal joins", len(wins), flush=True)


if __name__ == "__main__":
    main()
