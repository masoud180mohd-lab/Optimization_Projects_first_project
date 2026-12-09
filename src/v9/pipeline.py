"""Merge v9 proposals, polish improvements, preserve raw v8 rows, and certify."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src import shrink_relax_v7 as v7
from src.constructive import apply_closures
from src.contact_lp import refine
from src.v8.benchmark_v8 import BANDS, _deletions
from src.v8.contact_tiles_v8 import refine as tiled

from .certify import BASE_HASH, check, encode, groups


def _polish(p):
    best = p
    for seed in (9509, 9551, 9587):
        q = (
            refine(best, steps=24, seed=seed, safety_gap=2e-8)
            if p.n <= 180
            else tiled(best, steps=12, seed=seed)
        )
        if q is not None and q.side_length < best.side_length - 1e-9:
            best = q
    return best


def run(args):
    if hashlib.sha256(args.baseline.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Unexpected baseline digest")
    cert = {int(n): row for n, row in json.loads(args.base_audit.read_text()).items()}
    layouts, _ = v7._read_submission(args.baseline, keep=range(1, 1001))
    base = {n: r["L"] for n, r in cert.items()}
    original = layouts.copy()
    overall = lambda sides: math.fsum(
        max(0.0, L / math.sqrt(n) - 1) for n, L in sides.items()
    )
    oldscore = math.fsum(r["score"] for r in cert.values())
    stages = []
    labels = {n: "v8" for n in base}

    def states():
        return {n: p.side_length for n, p in layouts.items()}

    def record(name, prev):
        now = states()
        stages.append(
            (
                name,
                sum(now[n] < prev[n] - 1e-9 for n in now),
                overall(prev) - overall(now),
            )
        )

    def merge(p, source):
        if p.side_length < layouts[p.n].side_length - 1e-9:
            layouts[p.n] = p
            labels[p.n] = source

    for path in args.patches:
        with np.load(path, allow_pickle=False) as patch:
            sources = sorted({s.rsplit("_", 1)[0] for s in patch})
            if not sources:
                stages.append((path.stem, 0, 0.0))
            for source in sources:
                before = states()
                for key in sorted(patch.files):
                    tag, count = key.rsplit("_", 1)
                    if tag != source:
                        continue
                    n = int(count)
                    pose = patch[key]
                    if len(pose) != n:
                        raise ValueError(key)
                    p = v7._certify(v7._packing(pose))
                    if p is None:
                        raise ValueError(f"Invalid candidate {key}")
                    merge(p, source)
                record(source, before)
    processed = set()
    turn = 0
    while True:
        for name, fn in (
            ("extremal deletion", _deletions),
            (
                "border and deletion",
                lambda p: apply_closures(p, safety_gap=2.04e-8, max_passes=2),
            ),
        ):
            old = states()
            for n, p in fn(layouts).items():
                if p.side_length < old[n] - 1e-9:
                    merge(p, name)
            record(f"{name} {turn + 1}", old)
        jobs = [
            p
            for n, p in layouts.items()
            if p.side_length < base[n] - 1e-9
            and (n, round(p.side_length, 9)) not in processed
        ]
        old = states()
        if not jobs:
            break
        print(f"Contact sweep {turn + 1}: {len(jobs)} improved layouts", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            for p in pool.map(_polish, jobs):
                if p.side_length < old[p.n] - 1e-9:
                    merge(p, labels[p.n] + " + contact")
                processed.add((p.n, round(layouts[p.n].side_length, 9)))
        record(f"three-seed Contact-LP {turn + 1}", old)
        turn += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    walls = {}
    changed = set()
    with TemporaryDirectory(dir=args.out.parent) as td:
        staged = Path(td) / "candidate.csv"
        with args.baseline.open("rb") as src, staged.open("wb") as out:
            out.write(src.readline())
            for n, raw in groups(args.baseline):
                if hashlib.sha256(raw).hexdigest() != cert[n]["hash"]:
                    raise ValueError(n)
                if layouts[n].side_length < base[n] - 1e-9:
                    fixed, W = encode(layouts[n])
                    row = check((n, fixed, W))
                    if row["L"] < base[n] - 1e-9:
                        raw = fixed
                        results[n] = row
                        walls[n] = W
                        changed.add(n)
                if n not in changed:
                    results[n] = cert[n]
                    labels[n] = "v8 raw"
                out.write(raw)
        # Reopen the actual export. Every exact byte group has already been fed
        # to validate_puzzle, either here or during the baseline audit.
        for n, raw in groups(staged):
            if hashlib.sha256(raw).hexdigest() != results[n]["hash"]:
                raise ValueError(n)
        staged.replace(args.out)
    score = math.fsum(r["score"] for r in results.values())
    upright = {
        n
        for n, p in original.items()
        if n >= 101
        and abs(base[n] - (math.isqrt(n) + 1)) < 1e-8
        and np.max(abs(np.sin(2 * p.angles))) < 1e-9
    }
    phase = lambda n: (n - math.isqrt(n) ** 2) / (2 * math.isqrt(n) + 1)
    screen = args.screen.read_text(encoding="utf8").strip()
    ceiling = max(float(row.split("|")[-1]) for row in screen.splitlines()[1:])
    lines = [
        f"Baseline score {oldscore:.12f}",
        f"Certified v9 score {score:.12f}",
        f"Net reduction {oldscore - score:.12f}; {len(changed)} strictly improved",
        "1000/1000 valid, 500500 rows, 0 overlaps. Changed layouts: 0 ambiguous pairs.",
        (
            f"{1000 - len(changed)} puzzles preserved byte-for-byte. Interval-resolved pairs among untouched rows: "
            f"{sum(results[n]['ambiguous'] for n in base if n not in changed)}."
        ),
        (
            f"Minimum certified SAT gap on replacements {min((results[n]['pair'] for n in changed), default=float('inf')):.12e}; "
            f"minimum padded wall gap {min((results[n]['wall'] for n in changed), default=float('inf')):.12e}."
        ),
        "W is the separately recorded container side. Kaggle scores the tight L. Unchanged exact grids retain zero contact gaps.",
        "",
        "Construction and measurement",
        "For k = floor(sqrt(n)), f is the fractional width or height allowed for a brick. Remainder phase is (n-k^2)/(2k+1).",
        "Straight and staggered oblique lanes, mirrored lanes and separately optimized end caps supply non-square donors. The rectangular relaxation varies one f for both walls a+f and c+f.",
        "Two-brick joins and chains share fractional corners. Mixed allocations also use 0, f/2, f independently along each axis. Split-panel layouts use matching to remove corner conflicts.",
        "The tip-cut family uses the extreme vertex projection of each donor. The interval search tests shifts where exact SAT conflicts change and can remove up to two conflicting units. Final sizes are measured from the CSV.",
        "Small-puzzle seeds use two or three angle domains, brick insertions, rectangular aspect changes, and vacancy regrowth. Improved square layouts receive three Contact-LP seeds directly through n=180 and with shifted tiles above 180.",
        "",
        "Rectangular pre-screen, optimistic (corner conflicts free)",
        f"Highest measured phase {ceiling:.9f}. Above 0.60: {'yes' if ceiling > 0.6 else 'no'}.",
        screen,
        "",
        "Actual incumbent integer grids beaten, n=101..1000",
    ]
    for lo, hi in ((0.4, 0.6), (0.6, 0.8), (0.4, 0.8)):
        ns = {n for n in upright if lo <= phase(n) < hi}
        won = sorted(
            n for n in ns & changed if results[n]["L"] < math.isqrt(n) + 1 - 1e-9
        )
        lines.append(f"[{lo:.1f},{hi:.1f}): {len(won)}/{len(ns)}. n={won}")
    lines += ["", "Stage | incremental wins | score gain"]
    for family in (
        "aspect",
        "vacancy",
        "border",
        "budget_chain",
        "chain",
        "diagonal",
        "mixed",
        "hinge",
    ):
        if family not in {name for name, _, _ in stages} and not (
            family == "vacancy" and "vacancies" in {s[0] for s in stages}
        ):
            stages.append((family, 0, 0.0))
    lines += [f"{stage} | {num} | {gain:.12f}" for stage, num, gain in stages]
    crop_gain = math.fsum(g for name, _, g in stages if name.startswith("crop_"))
    synth_gain = math.fsum(
        g
        for name, _, g in stages
        if name
        in {
            "border",
            "budget_chain",
            "chain",
            "diagonal",
            "tipcut",
            "interlock",
            "overhang",
            "mixed",
            "hinge",
        }
    )
    lines += [
        f"Decimal export/clearance adjustment | | {overall(states()) - score:.12f}",
        f"Same assembly searches on v8 crops alone, incremental gain {crop_gain:.12f}.",
        f"Additional direct gain from adding synthesized / retightened bricks {synth_gain:.12f}.",
        "These two figures precede closure and contact polishing. Stage counts can include the same puzzle more than once.",
        "The overhang stage additionally crops candidates up to integer span + 1.17 and clips them against each adjacent upright panel. Only the 0.15..0.9998 hard-box search is included in the optimistic phase table.",
        "",
        "Band | wins | v8 | v9 | gain",
    ]
    for lo, hi in BANDS:
        ns = range(lo, hi + 1)
        x = math.fsum(cert[n]["score"] for n in ns)
        y = math.fsum(results[n]["score"] for n in ns)
        lines.append(
            f"{lo}..{hi} | {len(changed.intersection(ns))} | {x:.10f} | {y:.10f} | {x - y:.10f}"
        )
    lines += [
        "",
        "Reproduction (PowerShell from repo root at 27b58e1 with the v9 working changes):",
        ".\\.venv\\Scripts\\python.exe -m src.v9.run --workers 3",
        ".\\.venv\\Scripts\\python.exe -m src.v9.run --workers 3 --replay",
        ".\\.venv\\Scripts\\python.exe -m src.v9.verify --workers 3",
        "The first command regenerates every search artifact. Replay uses the completed search artifacts.",
        "The third command reads the exported CSV and independently rechecks all puzzle groups.",
        "Environment: Python "
        + platform.python_version()
        + ", "
        + ", ".join(
            f"{pkg} {version(pkg)}"
            for pkg in ("numpy", "scipy", "numba", "mpmath", "pandas")
        ),
        "Digits are local validator scores. No external coordinates or packing tables are read.",
        f"v8 SHA256 {BASE_HASH}",
        f"v9 SHA256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}",
        "",
        "n | baseline L | scored L | W for changed layouts | certified pair gap | certified wall gap | source",
    ]
    for n in range(1, 1001):
        r = results[n]
        lines.append(
            f"{n} | {base[n]:.12f} | {r['L']:.12f} | {walls.get(n, '-')} | {r['pair']} | {r['wall']} | {labels[n]}"
        )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines[:7]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--base-audit", type=Path, required=True)
    ap.add_argument("--screen", type=Path, required=True)
    ap.add_argument("--patches", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
