"""Polish competing tip-contact topologies before the per-size merge."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src import shrink_relax_v7 as v7

from .bricks import save
from .catalog import records
from .pipeline import _polish


def worker(job):
    n, choices = job
    choices.sort(key=lambda p: p.side_length)
    best = choices[0]
    last = np.inf
    for p in choices:
        # Alternate corner embeddings can reach different minima. Skip ties and
        # distant proposals when a more compact starting point is available.
        if p.side_length - choices[0].side_length > 0.04:
            break
        if abs(p.side_length - last) < 1e-6:
            continue
        last = p.side_length
        new = _polish(p)
        if new.side_length < best.side_length - 1e-9:
            best = new
    if best.side_length < choices[0].side_length - 1e-9:
        return {f"corner_contact_{n}": np.column_stack((best.xs, best.ys, best.angles))}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patches", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    options = {}
    for name, q in records(args.patches):
        n = int(name.rsplit("_", 1)[1])
        options.setdefault(n, []).append(v7._packing(q))
    result = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for batch in pool.map(worker, sorted(options.items())):
            result.update(batch)
    save(args.out, result)
    print("Polished corner proposals", len(result), flush=True)


if __name__ == "__main__":
    main()
