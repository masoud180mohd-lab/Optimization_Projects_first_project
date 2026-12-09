"""Input identity, phase filters and atomic, dependency-keyed search checkpoints."""

from __future__ import annotations

import ast
import hashlib
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src import shrink_relax_v7 as v7
from src.v10.common import poses, safe

BASE = Path("submissions/submission_v10.csv")
SHA = "b8776e8ef3039026d94a97f033a7fcfd732839a80c0b26ca3f00314562f834c8"
WORK = Path(".v11-work")
OUT = Path("submissions/submission_v11_certified.csv")
REPORT = Path("v11_benchmark.txt")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    if digest(BASE) != SHA:
        raise ValueError("Unexpected v10 baseline SHA-256")


def phase(n):
    k = math.isqrt(n)
    return (n - k * k) / (2 * k + 1)


def eligible(n):
    return 1 <= n <= 1000 and 0.02 < phase(n) < 0.60


def read():
    identity()
    p, b = v7._read_submission(BASE, keep=range(1, 1001))
    return {n: poses(q) for n, q in p.items()}, b


def side(q):
    h = 0.5 * (abs(np.cos(q[:, 2])) + abs(np.sin(q[:, 2])))
    return float(
        np.max(
            np.max(q[:, :2] + h[:, None], axis=0)
            - np.min(q[:, :2] - h[:, None], axis=0)
        )
    )


def retain(out, q, bounds):
    n = len(q)
    if not eligible(n) or side(q) >= bounds[n] - 1e-9:
        return
    q, span = safe(q)
    if max(span) < min(bounds[n], out.get(n, (math.inf, None))[0]) - 1e-9:
        out[n] = max(span), q


def atomic(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **{str(n): q for n, q in sorted(records.items())})
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {int(k): z[k] for k in z.files}


def signature(deps, worker):
    h = hashlib.sha256(SHA.encode())
    module = worker.__module__.split(".")[-1]
    extras = {"channel": {"fault_dp"}, "period_sweep": {"diagonal", "profile_join"}}
    for name in sorted({"common", "quench", "run", module} | extras.get(module, set())):
        path = Path(__file__).with_name(name + ".py")
        h.update(ast.dump(ast.parse(path.read_text(encoding="utf8"))).encode())
    for p in deps:
        h.update(digest(p).encode())
    return h.hexdigest()[:14]


def stage(name, worker, jobs, workers, deps=(), replay=False):
    # Jobs begin with unique puzzle size (or largest size in a constructive band).
    jobs = sorted(jobs, key=lambda j: -j[0])
    token = signature(deps, worker)
    dest = WORK / f"{name}-{token}.npz"
    if dest.exists():
        return dest, load(dest)
    if replay:
        raise FileNotFoundError(f"Missing complete checkpoint {dest}")
    directory = WORK / "parts" / f"{name}-{token}"
    directory.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not (directory / f"{j[0]}.npz").exists()]
    print(
        f"{name}: {len(jobs) - len(pending)}/{len(jobs)} cached; starting largest first",
        flush=True,
    )
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(worker, j): j[0] for j in pending}
        remaining = set(futures)
        i = 0
        last = time.monotonic()
        while remaining:
            done, remaining = wait(remaining, timeout=25, return_when=FIRST_COMPLETED)
            for f in done:
                atomic(directory / f"{futures[f]}.npz", f.result())
                i += 1
            if (
                i == 1
                or (done and i % 16 == 0)
                or not remaining
                or time.monotonic() - last >= 25
            ):
                print(f"{name}: {i + len(jobs) - len(pending)}/{len(jobs)}", flush=True)
                last = time.monotonic()
    result = {}
    for job in jobs:
        for n, q in load(directory / f"{job[0]}.npz").items():
            if not eligible(n):
                raise ValueError(f"Out-of-band result {n}")
            if n not in result or side(q) < side(result[n]):
                result[n] = q
    atomic(dest, result)
    print(f"{name}: {len(result)} improving sizes", flush=True)
    return dest, result
