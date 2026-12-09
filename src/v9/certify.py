"""Validate decimal submissions, retaining the exact baseline bytes for unchanged n."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import mpmath as mp
import numpy as np

from src.v8.benchmark_v8 import PAD, margins
from src.validator import validate_puzzle

from .bricks import safe

BASE_HASH = "a7ead424b4bc8a8fd4282228c649a8a068618c867bbdd282aaed7126f897314f"


def groups(path):
    with path.open("rb") as stream:
        header = stream.readline()
        if header.strip() != b"id,n,square_id,x,y,angle":
            raise ValueError("Unexpected CSV header")
        seen = 0
        for n, rows in groupby(stream, lambda line: int(line.split(b",", 2)[1])):
            seen += 1
            if n != seen:
                raise ValueError("Puzzle order or coverage changed")
            yield n, b"".join(rows)
        if seen != 1000:
            raise ValueError("Missing puzzles")


def check(job):
    n, data, wall = job
    rows = list(csv.reader(io.StringIO(data.decode("ascii"))))
    if len(rows) != n or any(
        len(r) != 6
        or int(r[0]) != n * (n - 1) // 2 + i
        or int(r[1]) != n
        or int(r[2]) != i
        for i, r in enumerate(rows)
    ):
        raise ValueError(f"Invalid rows n={n}")
    raw = tuple([r[col] for r in rows] for col in (3, 4, 5))
    arrays = tuple(np.array(x, dtype=float) for x in raw)
    result = validate_puzzle(n, *arrays, raw_strings=raw)
    if not result.valid or result.side_length is None:
        raise ValueError((n, result.error))
    wm = pg = None
    if wall is not None:
        if result.ambiguous_pairs_checked:
            raise ValueError(f"Ambiguous new layout n={n}")
        mp.mp.dps = 70
        mp.iv.dps = 55
        wm, pg = margins(raw, wall)
    return {
        "L": result.side_length,
        "score": result.score,
        "ambiguous": result.ambiguous_pairs_checked,
        "hash": hashlib.sha256(data).hexdigest(),
        "wall": wm,
        "pair": pg,
    }


def encode(p):
    q, span = safe(np.column_stack((p.xs, p.ys, p.angles)))
    q[:, :2] += PAD
    W = format(math.ceil((max(span) + 2 * PAD) * 1e12) / 1e12, ".16f")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    for j, row in enumerate(q):
        writer.writerow(
            (p.n * (p.n - 1) // 2 + j, p.n, j, *(format(v, ".16f") for v in row))
        )
    data = stream.getvalue().encode("ascii")
    return data, W


def baseline(path, workers):
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Wrong v8 baseline")
    with ProcessPoolExecutor(workers) as pool:
        return dict(
            enumerate(
                pool.map(
                    check, ((n, data, None) for n, data in groups(path)), chunksize=4
                ),
                1,
            )
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    results = baseline(args.baseline, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results), encoding="utf8")
    print(
        "Validated baseline:",
        len(results),
        math.fsum(r["score"] for r in results.values()),
        flush=True,
    )


if __name__ == "__main__":
    main()
