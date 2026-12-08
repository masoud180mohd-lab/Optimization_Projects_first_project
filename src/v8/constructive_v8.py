"""Oblique multilayer cores with row-optimized upright pockets.

The two-wing case cuts a chevron at a vertical seam. Each wing has its own
rotated coordinate system, clipped row lengths and tangential sliding phase.
For a trial upright row, intersect the exact square/square SAT exclusion
octagons with its center line. Cover each wing's excluded intervals by their
envelope and pack all remaining intervals greedily. Weighted interval DP
chooses row heights on a mesh, allowing different row phases at different
heights. The envelope is conservative for a disconnected slice.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from src import shrink_relax_v7 as v7


@njit(cache=True)
def _room(L, kind, t, p, q, offset, align):
    """Build a solid rectangle, slid/clipped layers, or two mirrored layer stacks."""
    c, s = math.cos(t), math.sin(t)
    h = (c + s) * 0.5
    wings = 2 if kind == 2 else 1
    width = L / wings
    pts = np.empty((2 * (math.ceil(1.5 * L) + 4) ** 2, 4))
    used = 0
    for wing in range(wings):
        center_u = (width * c + L * s) * 0.5
        center_v = (L * c - width * s) * 0.5 + offset
        for j in range(q):
            v = center_v + j - (q - 1) * 0.5
            lo = max((h + s * v) / c, (h - c * v) / s)
            hi = min((width - h + s * v) / c, (L - h - c * v) / s)
            if kind == 0:
                start = center_u - (p - 1) * 0.5 + align - 0.5
                count = p
                if start < lo - 1e-11 or start + count - 1 > hi + 1e-11:
                    return pts[:0]
            else:
                count = min(p, 1 + math.floor(hi - lo + 1e-12))
                if count <= 0:
                    continue
                start = lo + align * (hi - lo - count + 1)
            for a in range(count):
                u = start + a
                x, y = c * u - s * v, s * u + c * v
                if wing:
                    x = L - x
                pts[used, 0], pts[used, 1] = x, y
                pts[used, 2], pts[used, 3] = (-t if wing else t), wing
                used += 1
    return pts[:used]


@njit(cache=True)
def _envelopes(pts, L, t, res):
    """Two SAT exclusion intervals at each trial height, from the actual units."""
    c, s = math.cos(t), math.sin(t)
    h = (1 + c + s) * 0.5
    size = math.floor((L - 1) * res + 1e-11) + 1
    origin = (L - (size - 1) / res) * 0.5
    low = np.full((2, size), np.inf)
    high = np.full((2, size), -np.inf)
    for row in pts:
        x, y = row[0], row[1]
        wing = int(row[3])
        first = max(0, math.ceil((y - h - origin) * res))
        last = min(size - 1, math.floor((y + h - origin) * res))
        for j in range(first, last + 1):
            dy = origin + j / res - y
            if abs(dy) >= h - 1e-12:
                continue
            a = max(-h, (-h - dy * s) / c, (dy * c - h) / s)
            b = min(h, (h - dy * s) / c, (dy * c + h) / s)
            if a >= b - 1e-12:
                continue
            if wing:
                a, b = -b, -a
            low[wing, j] = min(low[wing, j], x + a)
            high[wing, j] = max(high[wing, j], x + b)
    return low, high, origin


@njit(cache=True)
def _row(L, a, b, d, e, output, j, y, write):
    if d < a:
        a, b, d, e = d, e, a, b
    first = 0.5
    count = 0
    for lo, hi in ((a, b), (d, e), (L + 1.0, L + 1.0)):
        last = min(lo, L - 0.5)
        m = max(0, 1 + math.floor(last - first + 1e-11))
        for i in range(m if write else 0):
            output[j + count + i, 0] = first + i
            output[j + count + i, 1] = y
            output[j + count + i, 2] = 0.0
        count += m
        if m:
            first += m
        first = max(first, hi)
        if last >= L - 0.5:
            break
    return count


@njit(cache=True)
def layout(L, kind, t, p, q, offset, align, res, write):
    pts = _room(L, kind, t, p, q, offset, align)
    empty = np.empty((0, 3))
    if len(pts) < 4:
        return 0, empty
    lo, hi, origin = _envelopes(pts, L, t, res)
    size = lo.shape[1]
    score = np.zeros(size + 1, np.int64)
    take = np.zeros(size + 1, np.bool_)
    for i in range(1, size + 1):
        j = i - 1
        cnt = _row(L, lo[0, j], hi[0, j], lo[1, j], hi[1, j], empty, 0, 0.0, False)
        trial = score[max(0, i - res)] + cnt
        take[i] = trial > score[i - 1]
        score[i] = max(trial, score[i - 1])
    total = len(pts) + score[-1]
    if not write:
        return total, empty
    out = np.empty((total, 3))
    out[: len(pts)] = pts[:, :3]
    used = len(pts)
    i = size
    while i > 0:
        if take[i]:
            j = i - 1
            used += _row(
                L,
                lo[0, j],
                hi[0, j],
                lo[1, j],
                hi[1, j],
                out,
                used,
                origin + j / res,
                True,
            )
            i -= res
        else:
            i -= 1
    return total, out


@njit(cache=True)
def _sweep(k, L, kind, res):
    best = 0
    recipe = np.zeros(5)
    for deg in (3.0, 6.0, 9.0, 13.0, 18.0, 22.5, 26.565051177, 32.0, 37.0, 42.0, 45.0):
        t = math.radians(deg)
        for q in range(2, k + 2):
            for p in (3, 5, math.ceil(0.55 * k), k - 1, k + 1, math.ceil(1.45 * k)):
                if p < 2:
                    continue
                for offset in (0.0, 0.33, -0.5):
                    for align in (0.0, 0.5, 1.0):
                        cnt, _ = layout(L, kind, t, p, q, offset, align, res, False)
                        if cnt > best:
                            best = cnt
                            recipe[:] = (t, float(p), float(q), offset, align)
    return best, recipe


def _group(job):
    k, bounds, kind = job
    wins = {}
    res = 8
    for frac in (0.997, 0.93, 0.83, 0.74, 0.65, 0.56, 0.48):
        L = k + frac
        count, conf = _sweep(k, L, kind, res)
        t, p, q, offset, align = conf
        for n in range(k * k + 1, min(count, (k + 1) ** 2 - 1, 1000) + 1):
            if (
                n not in bounds
                or L
                >= min(bounds[n], wins[n].side_length if n in wins else np.inf) - 1e-7
            ):
                continue
            lo, hi = max(math.sqrt(n), L - 0.14), L
            for _ in range(12):
                mid = (lo + hi) / 2
                c, _ = layout(mid, kind, t, int(p), int(q), offset, align, res, False)
                if c >= n:
                    hi = mid
                else:
                    lo = mid
            _, pose = layout(hi, kind, t, int(p), int(q), offset, align, res, True)
            candidate = v7._certify(v7._packing(pose[:n]))
            if (
                candidate is not None
                and candidate.side_length
                < min(bounds[n], wins[n].side_length if n in wins else np.inf) - 1e-8
            ):
                candidate.source = (
                    "solid tilted core",
                    "sliding multilayer",
                    "chevron",
                )[kind]
                wins[n] = candidate
    return k, kind, wins


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--k", nargs="+", type=int)
    args = parser.parse_args()
    _, bounds = v7._read_submission(args.baseline)
    jobs = [
        (k, {n: b for n, b in bounds.items() if n >= 20 and math.isqrt(n) == k}, kind)
        for k in (args.k or range(4, 32))
        for kind in range(3)
    ]
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, kind, group in pool.map(_group, jobs):
            print(k, kind, len(group), flush=True)
            for n, p in group.items():
                if n not in wins or p.side_length < wins[n].side_length:
                    wins[n] = p
    v7._write_winners(args.out, wins)
    args.out.with_suffix(".sources").write_text(
        "".join(f"{n}\t{p.source}\n" for n, p in sorted(wins.items()))
    )


if __name__ == "__main__":
    main()
