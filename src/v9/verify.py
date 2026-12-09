"""Revalidate the delivered CSV and check the report against its exact byte groups."""

from __future__ import annotations

import argparse
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .certify import BASE_HASH, check, groups


def verify(baseline, output, report, workers):
    if hashlib.sha256(baseline.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Wrong v8 baseline")
    summary, separator, table = report.read_text(encoding="utf8").partition(
        "n | baseline L | scored L | W for changed layouts | certified pair gap | certified wall gap | source\n"
    )
    if not separator or len(table.splitlines()) != 1000:
        raise ValueError("Incomplete per-puzzle audit")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    if f"v9 SHA256 {digest}" not in summary:
        raise ValueError("Unexpected export digest")
    with baseline.open("rb") as original, output.open("rb") as delivered:
        if original.readline() != delivered.readline():
            raise ValueError("CSV header changed")
    lines = [line.split(" | ") for line in table.splitlines()]

    def read_jobs():
        for (n, data), (m, reference), row in zip(
            groups(output), groups(baseline), lines, strict=True
        ):
            wall = None if row[3] == "-" else row[3]
            if n != m or int(row[0]) != n or (data == reference) != (wall is None):
                raise ValueError(f"Raw row or wall mismatch at {n}")
            yield n, data, wall

    scores = []
    changed = ambiguous = changed_ambiguous = 0
    with ProcessPoolExecutor(workers) as pool:
        for row, result in zip(
            lines, pool.map(check, read_jobs(), chunksize=3), strict=True
        ):
            if abs(result["L"] - float(row[2])) > 6e-12:
                raise ValueError(f"Reported side is incorrect at {row[0]}")
            ambiguous += result["ambiguous"]
            if row[3] != "-":
                changed += 1
                changed_ambiguous += result["ambiguous"]
                if not result["L"] < float(row[1]) - 1e-9:
                    raise ValueError(f"No strict reduction at {row[0]}")
                if result["pair"] != float(row[4]) or result["wall"] != float(row[5]):
                    raise ValueError(f"Clearance mismatch at {row[0]}")
            scores.append(result["score"])
    score = math.fsum(scores)
    if f"Certified v9 score {score:.12f}" not in summary:
        raise ValueError("Reported score is incorrect")
    print(
        f"Verified final file: {len(scores)} puzzles, score {score:.12f}, {changed} replacements, "
        f"{changed_ambiguous} ambiguous on replacements, {ambiguous} interval checks in total.",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--baseline", type=Path, default=Path("submissions/submission_v8.csv")
    )
    ap.add_argument(
        "--out", type=Path, default=Path("submissions/submission_v9_certified.csv")
    )
    ap.add_argument("--report", type=Path, default=Path("v9_benchmark.txt"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    verify(args.baseline, args.out, args.report, args.workers)


if __name__ == "__main__":
    main()
