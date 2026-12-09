"""Merge strict improvements, then read and certify the exported decimal groups."""

from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.v8.benchmark_v8 import BANDS
from src.v9.certify import groups
from src.v10.common import certified, encode

from .common import (
    BASE,
    OUT,
    REPORT,
    SHA,
    digest,
    eligible,
    identity,
    phase,
    read,
    side,
)


def audit_pair(job):
    n, old, new, W = job
    if (old != new) != (W is not None):
        raise ValueError(f"Byte preservation failed at {n}")
    r = certified((n, new, W))
    before = certified((n, old, None)) if W is not None else r
    if W is not None and (r["L"] >= before["L"] - 1e-10 or not eligible(n)):
        raise ValueError(f"No strict allowed gain at {n}")
    return n, before, r


def restrict_verification_inputs(baseline, output):
    """Restrict CSV/notebook inputs in the independent verifier and its children."""
    allowed = {Path(baseline).resolve(), Path(output).resolve()}

    def check(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        name = os.fsdecode(args[0])
        if (
            name.lower().endswith((".csv", ".csv.gz", ".csv.zip", ".ipynb"))
            and Path(name).resolve() not in allowed
        ):
            raise PermissionError(f"Unexpected verification input {name}")

    sys.addaudithook(check)


def audit(path, walls, workers, restricted=False):
    inputs = (BASE.resolve(), path.resolve())
    if restricted:
        restrict_verification_inputs(*inputs)
    identity()
    with BASE.open("rb") as a, path.open("rb") as b:
        if a.readline() != b.readline():
            raise ValueError("CSV header changed")
    jobs = []
    for (n, raw), (m, old) in zip(groups(path), groups(BASE), strict=True):
        if n != m:
            raise ValueError("Puzzle order changed")
        jobs.append((n, old, raw, walls.get(n)))
    old = {}
    new = {}
    with ProcessPoolExecutor(
        workers,
        initializer=restrict_verification_inputs if restricted else None,
        initargs=inputs if restricted else (),
    ) as pool:
        fs = [pool.submit(audit_pair, j) for j in reversed(jobs)]
        for i, f in enumerate(as_completed(fs), 1):
            n, a, b = f.result()
            old[n] = a
            new[n] = b
            if i == 1 or i % 100 == 0:
                print(f"Decimal audit {i}/1000", flush=True)
    score0 = math.fsum(v["score"] for v in old.values())
    if abs(score0 - 22.532077938091) > 6e-12:
        raise ValueError("Unexpected v10 score")
    return old, new


HEADER = "n | v10 tight L | v11 tight L | padded W | SAT lower bound | wall lower bound | source"


def export(history, workers):
    incumbent, base = read()
    best = base.copy()
    winner = {}
    who = {}
    increments = []
    for name, rows in history:
        diffs = []
        for n, p in sorted(rows.items()):
            L = side(p)
            if eligible(n) and L < best[n] - 1e-9:
                diffs.append((best[n] - L) / math.sqrt(n))
                best[n] = L
                winner[n] = p
                who[n] = name
        increments.append((name, len(diffs), math.fsum(diffs)))
    walls = {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        candidate = Path(tmp) / "export.csv"
        with BASE.open("rb") as baseline, candidate.open("wb") as dest:
            dest.write(baseline.readline())
            for n, original in groups(BASE):
                data = original
                if n in winner:
                    raw, W = encode(winner[n])
                    if float(W) - 2 * 2.16e-8 + 2e-13 < base[n] - 1e-9:
                        data = raw
                        walls[n] = W
                dest.write(data)
        old, new = audit(candidate, walls, workers, restricted=True)
        total = lambda records: math.fsum(v["score"] for v in records.values())
        score0, score = total(old), total(new)
        gain = score0 - score

        def band(ns):
            ns = list(ns)
            return len(set(ns) & walls.keys()), math.fsum(
                old[n]["score"] - new[n]["score"] for n in ns
            )

        lines = [
            f"v10 local score {score0:.12f}",
            f"v11 certified local score {score:.12f}",
            f"Total reduction {gain:.12f}; {len(walls)} strict winners, {1000 - len(walls)} groups byte-identical.",
            f"Verified all 1000 puzzles and 500500 square rows from CSV. Zero overlaps; ambiguous pairs on replacements {sum(new[n]['ambiguous'] for n in walls)}.",
            f"Minimum SAT lower bound {min((new[n]['pair'] for n in walls), default=math.inf):.15e}; minimum padded-wall lower bound {min((new[n]['wall'] for n in walls), default=math.inf):.15e}.",
            f"Interval-resolved pairs on inherited puzzles {sum(new[n]['ambiguous'] for n in new if n not in walls)}.",
            "The Kaggle metric uses tight L. W is a separately padded container in the CSV coordinate system.",
            f"Score reduction goal 0.08. Shortfall {max(0.0, 0.08 - gain):.12f}.",
            "",
            "Stage | incremental wins | incremental score reduction",
        ]
        lines += [f"{name} | {num} | {v:.12f}" for name, num, v in increments]
        lines.append(
            f"Decimal guard / export adjustment | | {gain - math.fsum(r[2] for r in increments):.12f}"
        )
        lines += ["", "Size band | wins | score reduction"]
        for lo, hi in BANDS:
            count, val = band(range(lo, hi + 1))
            lines.append(f"{lo}..{hi} | {count} | {val:.12f}")
        lines += ["", "Phase band | wins | score reduction"]
        for a, b in (
            (0, 0.02),
            (0.02, 0.15),
            (0.15, 0.3),
            (0.3, 0.45),
            (0.45, 0.6),
            (0.6, 0.62),
            (0.62, 1.01),
        ):
            count, val = band(n for n in new if a <= phase(n) < b)
            lines.append(f"[{a},{b}) | {count} | {val:.12f}")
        lines += [
            "",
            "v10 fractional-side plateau | eligible members | winners | score reduction",
        ]
        for label, frac in (
            ("1/sqrt(2)", 1 / math.sqrt(2)),
            ("(sqrt(7)-1)/2", (math.sqrt(7) - 1) / 2),
        ):
            members = [
                n
                for n in old
                if n >= 30
                and eligible(n)
                and abs(old[n]["L"] - math.isqrt(n) - frac) < 2e-5
            ]
            count, reduction = band(members)
            lines.append(
                f"{label} (tolerance 2e-5) | {len(members)} | {count} | {reduction:.12f}"
            )
        lines += ["", "Named transplant chain | v10 L | v11 L | score reduction"]
        for n in (
            90,
            110,
            132,
            156,
            182,
            210,
            240,
            272,
            600,
            650,
            701,
            702,
            756,
            812,
            870,
            927,
            930,
            992,
        ):
            lines.append(
                f"{n} | {old[n]['L']:.12f} | {new[n]['L']:.12f} | {old[n]['score'] - new[n]['score']:.12f}"
            )
        grid = [
            n
            for n in range(1, 1001)
            if eligible(n) and abs(old[n]["L"] - math.isqrt(n) - 1) < 1e-8
        ]
        broken = [n for n in grid if new[n]["L"] < math.isqrt(n) + 1 - 1e-8]
        target_grids = [
            n
            for n in grid
            if n >= 30
            and 0.47 <= phase(n) < 0.60
            and np.max(np.abs(np.sin(2 * incumbent[n][:, 2]))) < 1e-8
        ]
        target_broken = sorted(set(broken).intersection(target_grids))
        lines += [
            "",
            f"Eligible former integer-side cases broken {len(broken)}/{len(grid)}: {broken}",
            f"Upright v10 grids broken, n>=30 and phase [0.47, 0.60): {len(target_broken)}/{len(target_grids)}: {target_broken}",
            "Largest gains (n | old L | new L | score reduction)",
        ]
        for n in sorted(walls, key=lambda n: new[n]["score"] - old[n]["score"])[:12]:
            lines.append(
                f"{n} | {old[n]['L']:.12f} | {new[n]['L']:.12f} | {old[n]['score'] - new[n]['score']:.12f}"
            )
        lines += [
            "",
            "Reproduce from commit 69981b9 plus src/v11 and tests/test_v11.py:",
            "python -m src.v11.run --workers 2",
            "python -m src.v11.run --workers 2 --replay",
            "python -m src.v11.benchmark --workers 2 --verify",
            "python -m unittest discover -s tests -p test_v11.py",
            "Search resumes individual jobs from .v11-work/parts. Replay uses the completed stage NPZs, independent of LP timing.",
            "The independent --verify command permits only the pinned baseline and final export as CSV inputs. It also blocks notebooks.",
            "The six v11-specific tests use generated fixtures. A separate pre-existing regression in the broader repository suite read data/sample_submission.csv to compare the validator with the official metric. Its process and data were independent of candidate generation, checkpoint selection, and export certification.",
            "Fresh searches can differ at wall-clock LP timeouts. The translation-force LP has a 1.5 s cap. Contact-LP uses 1.2 s above n=350 and 2 s elsewhere.",
            "Parallel tasks are submitted largest first. OpenBLAS, OpenMP and Numba each use one thread per worker.",
            "All candidates originate from algebraic motifs or from the pinned v10 CSV. Phase >=0.62 is excluded from search.",
            f"v10 SHA256 {SHA}",
            f"v11 SHA256 {digest(candidate)}",
            "",
            HEADER,
        ]
        for n in range(1, 1001):
            a, b = old[n], new[n]
            lines.append(
                f"{n} | {a['L']:.14f} | {b['L']:.14f} | {walls.get(n, '-')} | {b['pair']} | {b['wall']} | {who[n] if n in walls else 'v10 raw'}"
            )
        report = Path(tmp) / "benchmark.txt"
        report.write_text("\n".join(lines) + "\n", encoding="utf8")
        os.replace(candidate, OUT)
        os.replace(report, REPORT)
    print("\n".join(lines[:8]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    text = REPORT.read_text(encoding="utf8")
    if f"v11 SHA256 {digest(OUT)}" not in text:
        raise ValueError("CSV digest mismatch")
    rows = [x.split(" | ") for x in text.split(HEADER + "\n")[1].splitlines()]
    if len(rows) != 1000:
        raise ValueError("Incomplete audit table")
    _, r = audit(
        OUT,
        {int(x[0]): x[3] for x in rows if x[3] != "-"},
        args.workers,
        restricted=True,
    )
    score = math.fsum(v["score"] for v in r.values())
    if f"v11 certified local score {score:.12f}" not in text:
        raise ValueError("Score mismatch")
    print("Verified", score, flush=True)


if __name__ == "__main__":
    main()
