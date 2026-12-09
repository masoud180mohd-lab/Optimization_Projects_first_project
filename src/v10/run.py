"""Run the fixed-side screens, the three searches and the all-size decimal audit."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument(
        "--baseline", type=Path, default=Path("submissions/submission_v9.csv")
    )
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("workers must be positive")
    work = Path(".v10-work")
    work.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMBA_CACHE_DIR=str((work / "numba").resolve()),
    )

    def execute(module, *opts):
        command = [
            sys.executable,
            "-m",
            "src.v10." + module,
            "--baseline",
            str(args.baseline),
            "--workers",
            str(args.workers),
            *opts,
        ]
        print(subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, env=env, check=True)

    if not args.replay:
        execute("global_search", "--screen")
        execute("pockets", "--screen")
        execute("shingled", "--screen")
        execute("courtyard", "--screen")
        execute("rolling", "--mode", "screen")
        execute("transport", "--screen")
        execute("global_search")
        execute("pockets")
        execute("shingled")
        execute("courtyard")
        execute("rolling", "--mode", "global")
        execute("transport")
        execute("surgery")
        execute("continuation")
        execute("birth")
        execute("rolling", "--mode", "small")
        execute("freezone")
        execute("pivot")
        execute("hull_surgery")
        execute("contact_switch")
        execute("benchmark", "--audit")
    execute("benchmark")


if __name__ == "__main__":
    main()
