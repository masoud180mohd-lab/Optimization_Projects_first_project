"""Search the next unit at the high-surplus frontier of long, thin bricks.

A translated rectangular window supplies fixed-count starts from larger
synthesized bricks. Splice reflected halves, then follow the aspect ratio back
to the target with a square-particle continuation and rectangular contact LP.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.v8.mosaic_v8 import splice
from src.v8.shrink_relax_v8 import _relax

from .bricks import normalize, safe, save
from .catalog import records
from .relax import add_sites, polish


def _tight(q, a, c):
    q, span = normalize(q)
    return max(span - [a, c]), q


def _worker(job):
    a, c, donors = job
    rng = np.random.default_rng(88331 + 31 * a + c)
    best = {}
    library = []
    for q in donors:
        rad = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
        span = np.max(q[:, :2] + rad[:, None], axis=0)
        for code in range(4):
            p = q.copy()
            for d in range(2):
                if code & (1 << d):
                    p[:, d] = span[d] - p[:, d]
                    p[:, 2] *= -1
            order = np.argsort(
                np.maximum(p[:, 0] + rad - a, p[:, 1] + rad - c), kind="stable"
            )
            p = p[order]
            need = np.maximum(p[:, 0] + rad[order] - a, p[:, 1] + rad[order] - c)
            count = np.searchsorted(need, 0.99979999, side="right")
            if count:
                library.append(p[:count])
            for n in range(max(a * c + 1, count - 3), min(len(p), count + 4) + 1):
                if need[n - 1] > 1.35:
                    continue
                beam = best.setdefault(n, [])
                f, q0 = _tight(p[:n], a, c)
                if all(abs(f - old) > 1e-6 for old, _ in beam):
                    beam.append((f, q0))
                    beam.sort(key=lambda x: x[0])
                    del beam[4:]
    if not library:
        return {}
    library.sort(key=len, reverse=True)
    leader = library[0]
    start = len(leader)
    for other in library[:30] + library[30 :: max(1, len(library) // 25)]:
        P, span = normalize(other)
        P[:, :2] = [a + 0.99979, c + 0.99979] - P[:, :2]
        trial = splice(leader, P)
        if len(trial) > len(leader):
            leader = trial
    start = max(start, len(leader))
    result = {}
    for n in (start - 2, start - 1, start, start + 1, start + 2):
        if n <= a * c:
            continue
        candidates = list(best.get(n, []))
        if n <= len(leader):
            candidates.append(_tight(leader[:n], a, c))
        else:
            candidates.append(
                _tight(
                    add_sites(leader, n, np.array([a + 0.9998, c + 0.9998]), rng), a, c
                )
            )
        candidates.sort(key=lambda x: x[0])
        if not candidates:
            continue
        top = None
        bound = math.inf
        for trial, (f, q) in enumerate(candidates[:3]):
            q, span = normalize(q)
            q[:, :2] -= span / 2
            z = np.r_[q.ravel(), f]
            for ratio, p, e, steps in (
                (1.0, 0.045, 0.0009, 190),
                (0.45, 0.014, 0.0002, 180),
                (0.0, 0.001, 0.00002, 220),
                (0.0, 0.00008, 0.000002, 230),
            ):
                skew = (span[0] - a - span[1] + c) * ratio / 2
                z = _relax(z, n, p, e, steps, 1.0, None, (a + skew, c - skew))
            q, span = safe(z[:-1].reshape(-1, 3))
            measured = max(span - [a, c])
            if measured < bound:
                top, bound = q, measured
        for value, pose in candidates[:1]:
            p, span = safe(pose)
            value = max(span - [a, c])
            if value < bound:
                top, bound = p, value
        if top is not None and bound < 1.04:
            top, bound = polish(top, a, c, rng, 15)
            if bound <= 0.9998:
                result[f"frontier_{a}_{c}_{n}"] = top
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    lib = {}
    for name, q in records(args.library):
        _, a, c, _ = name.split("_")
        shape = (int(a), int(c))
        lib.setdefault(shape, []).append(q)
    jobs = []
    for a in range(3, 12):
        for c in range(max(11, a + 1), min(31 - a, 27) + 1):
            donors = []
            for (aa, cc), entry in lib.items():
                if a <= aa <= a + 1 and c - 1 <= cc <= c + 3:
                    donors.extend(sorted(entry, key=len, reverse=True)[:4])
            if donors:
                jobs.append((a, c, donors))
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for entry in pool.map(_worker, jobs):
            out.update(entry)
    save(args.out, out)
    print("Optimized frontier bricks", len(out), flush=True)


if __name__ == "__main__":
    main()
