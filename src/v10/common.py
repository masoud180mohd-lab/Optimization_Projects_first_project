"""Shared decimal guard, baseline identity and candidate serialization."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np

from src import shrink_relax_v7 as v7
from src.v9.bricks import normalize, save
from src.v9.certify import check

BASE = Path("submissions/submission_v9.csv")
SHA = "3f4e0242233f1b9d87c55062e433b1e5fe8a30aa001b06ac9e0536851214b537"
REQUIRED = 2.04e-8
GUARD = 2.12e-8
WALL = 2.16e-8
WORK = Path(".v10-work")


def identity(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected v9 baseline with the pinned SHA-256")


def poses(p):
    return np.column_stack((p.xs, p.ys, p.angles))


def safe(q):
    q = np.array(q, dtype=float, copy=True)
    q[:, :2] *= v7._scale(q, GUARD)
    return normalize(q)


def encode(q):
    q, span = safe(q)
    q[:, :2] += WALL
    W = format(math.ceil((max(span) + 2 * WALL) * 1e12) / 1e12, ".16f")
    n = len(q)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    for i, row in enumerate(q):
        writer.writerow(
            (n * (n - 1) // 2 + i, n, i, *(format(float(v), ".16f") for v in row))
        )
    return stream.getvalue().encode("ascii"), W


def certified(job):
    n, _, W = job
    r = check(job)
    if W is not None and (r["ambiguous"] or min(r["wall"], r["pair"]) < REQUIRED):
        raise ValueError(f"Insufficient changed-puzzle clearance at n={n}")
    return r


def retain(out, n, q, limit):
    p, span = safe(q)
    L = max(span)
    if L < limit and (n not in out or L < out[n][0]):
        out[n] = L, p


def dump(path, families):
    save(
        path,
        {
            f"{name}_{n}": pair[1]
            for name, group in families.items()
            for n, pair in group.items()
        },
    )
