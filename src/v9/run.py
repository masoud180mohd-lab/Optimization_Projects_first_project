"""Regenerate the v9 search and certified export, or replay the shortlisted poses."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

BASELINE_SHA256 = "a7ead424b4bc8a8fd4282228c649a8a068618c867bbdd282aaed7126f897314f"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--baseline", type=Path, default=Path("submissions/submission_v8.csv")
    )
    ap.add_argument(
        "--out", type=Path, default=Path("submissions/submission_v9_certified.csv")
    )
    ap.add_argument("--report", type=Path, default=Path("v9_benchmark.txt"))
    ap.add_argument("--work-dir", type=Path, default=Path(".v9-work"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--replay",
        action="store_true",
        help="Use previously generated screen and shortlisted poses.",
    )
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    if hashlib.sha256(args.baseline.read_bytes()).hexdigest() != BASELINE_SHA256:
        ap.error("Expected the pinned 27b58e1 baseline CSV")
    if args.out.resolve() == args.baseline.resolve():
        ap.error("The output path must differ from the baseline")
    work = args.work_dir
    work.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMBA_CACHE_DIR=str((work / "numba").resolve()),
    )

    def run(module, *options):
        command = [sys.executable, "-m", "src.v9." + module, *map(str, options)]
        print(subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, env=env, check=True)

    def poses(name):
        return work / (name + ".npz")

    baseline = ["--baseline", args.baseline]
    workers = ["--workers", args.workers]
    audit = work / "base.json"
    screen = work / "screen.txt"
    patches = list(
        map(
            poses,
            [
                "defects",
                "aspect",
                "vacancies",
                "crop-assembled",
                "crop-cutjoin",
                "crop-interlock",
                "crop-overhang",
                "assembled",
                "cutjoin",
                "interlock",
                "overhang",
                "corner-contact",
            ],
        )
    )
    if not args.replay or not audit.is_file():
        run("certify", *baseline, "--out", audit, *workers)
    if not args.replay:
        run("bricks", "--out", poses("lanes"), *workers)
        run(
            "catalog",
            *baseline,
            "--library",
            poses("lanes"),
            "--out",
            work / "lane-screen.txt",
        )
        for module in ("caps", "columns", "stagger"):
            run(module, "--out", poses(module), *workers)
        primary = list(map(poses, ["lanes", "caps", "columns", "stagger"]))
        run(
            "relax",
            *baseline,
            "--lanes",
            poses("lanes"),
            "--out",
            poses("relax"),
            *workers,
        )
        run("frontier", "--library", *primary, "--out", poses("frontier"), *workers)
        library = [*primary, poses("relax"), poses("frontier")]
        run("fusion", *baseline, "--library", *library, "--out", poses("fusion"))
        run("endgame", "--library", *library, "--out", poses("ends"), *workers)
        run("barcaps", "--out", poses("barcaps"), *workers)
        run("trim", *baseline, "--out", poses("trim"), *workers)
        library.extend(map(poses, ["fusion", "ends", "barcaps", "trim"]))
        run("catalog", *baseline, "--library", *library, "--out", screen)
        run(
            "defects",
            *baseline,
            "--library",
            poses("lanes"),
            "--out",
            patches[0],
            *workers,
        )
        run("breathing", *baseline, "--out", patches[1], *workers)
        run("vacancies", *baseline, "--out", patches[2], *workers)
        for module, stem in (
            ("assemble", "assembled"),
            ("cutjoin", "cutjoin"),
            ("interlock", "interlock"),
        ):
            run(module, *baseline, "--out", poses("crop-" + stem))
            run(module, *baseline, "--library", *library, "--out", poses(stem))
        run("interlock", "--overhang", *baseline, "--out", poses("crop-overhang"))
        run(
            "interlock",
            "--overhang",
            *baseline,
            "--library",
            *library,
            "--out",
            poses("overhang"),
        )
        run(
            "alternates",
            "--patches",
            poses("cutjoin"),
            poses("interlock"),
            poses("overhang"),
            "--out",
            poses("corner-contact"),
            *workers,
        )
    for path in [screen, *patches]:
        if not path.is_file():
            ap.error(f"Missing checkpoint {path}. The full run regenerates it.")
    run(
        "pipeline",
        *baseline,
        "--base-audit",
        audit,
        "--screen",
        screen,
        "--patches",
        *patches,
        "--out",
        args.out,
        "--report",
        args.report,
        *workers,
    )
    run("verify", *baseline, "--out", args.out, "--report", args.report, *workers)


if __name__ == "__main__":
    main()
