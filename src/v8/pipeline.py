"""End-to-end v8 search orchestration, multi-seed Contact-LP/Tiled-LP polishing, and CSV merger."""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src import shrink_relax_v7 as v7
from src.constructive import DEFAULT_SAFETY_GAP, MAX_N, Packing, apply_closures, grid_packing
from src.contact_lp import refine as refine_contact_lp
from src.solver import (
    load_seed_csv,
    total_packings_score,
    verify_all_improved,
    write_submission_csv,
)
from src.v8.benchmark_v8 import _deletions as extremal_deletions
from src.v8.contact_tiles_v8 import refine as refine_tiles

ACTIVE_V8_STAGES: tuple[tuple[str, str], ...] = (
    ("mosaic", "src.v8.mosaic_v8"),
    ("regrow", "src.v8.regrow_v8"),
    ("join", "src.v8.diagonal_join_v8"),
    ("fold", "src.v8.fold_v8"),
    ("rect", "src.v8.rect_join_v8"),
    ("chain", "src.v8.diagonal_chain_v8"),
    ("window", "src.v8.window_v8"),
    ("relax", "src.v8.shrink_relax_v8"),
    ("vacancy", "src.v8.vacancy_v8"),
    ("rafts", "src.v8.raft_relax_v8"),
)


def _polish_worker(job: tuple[Packing, tuple[int, ...]]) -> Packing | None:
    p, seeds = job
    best = p
    improved = False
    for sd in seeds:
        if best.n <= 180:
            q = refine_contact_lp(best, steps=30, seed=sd, safety_gap=DEFAULT_SAFETY_GAP)
        else:
            q = refine_tiles(best, steps=15, seed=sd)
        if q is not None and q.side_length < best.side_length - 1e-9:
            best = Packing(q.n, q.xs, q.ys, q.angles, q.side_length, f"{p.source}+polish")
            improved = True
    return best if improved else None


def run_v8_stage_searches(
    baseline_v7_csv: str | Path,
    work_dir: str | Path,
    workers: int = 3,
) -> list[Path]:
    """Execute all active v8 search modules against ``baseline_v7_csv`` and return patch CSV paths."""
    base_path = Path(baseline_v7_csv).resolve()
    out_dir = Path(work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")

    patches: list[Path] = []
    for stage_key, mod_name in ACTIVE_V8_STAGES:
        patch_path = out_dir / f"v8_{stage_key}.csv"
        cmd = [
            sys.executable,
            "-m",
            mod_name,
            "--baseline",
            str(base_path),
            "--out",
            str(patch_path),
        ]
        if stage_key != "join":
            cmd.extend(["--workers", str(workers)])
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, env=env)
        print(f"  [v8:{stage_key}] finished in {time.perf_counter() - t0:.1f}s -> {patch_path.name}", flush=True)
        patches.append(patch_path)
    return patches


def build_submission_v8(
    baseline_sample_csv: str | Path = Path("data/sample_submission.csv"),
    v7_csv: str | Path = Path("submissions/submission_v7.csv"),
    v8_candidate_csv: str | Path | None = None,
    output_csv: str | Path = Path("submissions/submission_v8.csv"),
    extra_polish: bool = True,
    run_fresh_search: bool = False,
    workers: int | None = None,
) -> dict[int, Packing]:
    """Build, polish, certify, and export ``submission_v8.csv``."""
    t_start = time.perf_counter()
    num_workers = workers if workers is not None else min(os.cpu_count() or 1, 6)

    # Start from exact grid baseline so untouched integer grids incur zero dilation overhead
    packings: dict[int, Packing] = {n: grid_packing(n) for n in range(1, MAX_N + 1)}
    loaded_v7 = load_seed_csv(packings, v7_csv)
    v7_sides = {n: packings[n].side_length for n in range(1, MAX_N + 1)}
    score_v7 = total_packings_score(packings)
    print(f"Loaded v7 floor ({loaded_v7} non-grid puzzles): score = {score_v7:.10f}", flush=True)

    changed_ns: set[int] = set()

    if run_fresh_search:
        with TemporaryDirectory() as tmp_dir:
            patches = run_v8_stage_searches(v7_csv, tmp_dir, workers=num_workers)
            for patch_file in patches:
                winners = v7._verify_winners(patch_file)
                for n, cand in winners.items():
                    if cand.side_length < packings[n].side_length - 1e-11:
                        packings[n] = cand
                        changed_ns.add(n)

    if v8_candidate_csv is not None and Path(v8_candidate_csv).is_file():
        before_merge = {n: packings[n].side_length for n in range(1, MAX_N + 1)}
        load_seed_csv(packings, v8_candidate_csv)
        for n in range(1, MAX_N + 1):
            if packings[n].side_length < before_merge[n] - 1e-11:
                packings[n].source = "v8_certified"
                changed_ns.add(n)
        print(
            f"Merged v8 candidate CSV ({len(changed_ns)} improved vs v7): "
            f"score = {total_packings_score(packings):.10f}",
            flush=True,
        )

    # Closure & extremal deletion pass before extra polishing
    pre_clos = {n: packings[n].side_length for n in range(1, MAX_N + 1)}
    packings = extremal_deletions(packings)
    packings = apply_closures(packings, safety_gap=DEFAULT_SAFETY_GAP, max_passes=2)
    for n in range(1, MAX_N + 1):
        if packings[n].side_length < pre_clos[n] - 1e-11:
            changed_ns.add(n)

    if extra_polish and changed_ns:
        t_pol = time.perf_counter()
        jobs = [(packings[n], (9101, 9203)) for n in sorted(changed_ns)]
        polished_wins = 0
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for res in pool.map(_polish_worker, jobs):
                if res is not None and res.side_length < packings[res.n].side_length - 1e-10:
                    packings[res.n] = res
                    polished_wins += 1
        packings = extremal_deletions(packings)
        packings = apply_closures(packings, safety_gap=DEFAULT_SAFETY_GAP, max_passes=2)
        print(
            f"Extra Contact-LP/Tiled-LP + closures ({polished_wins}/{len(jobs)} tightened, "
            f"dt={time.perf_counter() - t_pol:.1f}s): score = {total_packings_score(packings):.10f}",
            flush=True,
        )

    # Exact certification across all non-baseline puzzles (0 overlaps, 0 ambiguous pairs)
    packings, reverted = verify_all_improved(packings, workers=num_workers)
    out_path = write_submission_csv(
        packings,
        baseline_csv=baseline_sample_csv,
        output_csv=output_csv,
    )
    final_score = total_packings_score(packings)
    total_wins_vs_v7 = sum(
        1 for n in range(1, MAX_N + 1) if packings[n].side_length < v7_sides[n] - 1e-9
    )
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(
        f"Certified v8 submission written to {out_path} (dt={time.perf_counter() - t_start:.1f}s)\n"
        f"  Score: {final_score:.12f} (saved {score_v7 - final_score:.12f} vs v7 across {total_wins_vs_v7} puzzles, reverted={reverted})\n"
        f"  SHA256: {digest}",
        flush=True,
    )
    return packings


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and certify Squares in Squares submission_v8.csv.")
    parser.add_argument("--baseline", default="data/sample_submission.csv")
    parser.add_argument("--v7-csv", default="submissions/submission_v7.csv")
    parser.add_argument("--v8-candidate", default="", help="Optional pre-generated v8 candidate CSV to merge & polish")
    parser.add_argument("--output", default="submissions/submission_v8.csv")
    parser.add_argument("--fresh-search", action="store_true", help="Run all active v8 stage searches from scratch")
    parser.add_argument("--no-extra-polish", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    multiprocessing.freeze_support()
    build_submission_v8(
        baseline_sample_csv=args.baseline,
        v7_csv=args.v7_csv,
        v8_candidate_csv=args.v8_candidate if args.v8_candidate else None,
        output_csv=args.output,
        extra_polish=not args.no_extra_polish,
        run_fresh_search=args.fresh_search,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
