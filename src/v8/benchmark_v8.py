"""Merge v8 witnesses, apply Contact-LP and closures, export and certify the CSV.

The recorded container for each n is [0,W]^2. Kaggle independently measures
the tight translation-invariant bounding side L. Pair and padded-wall margins
are checked on exact decimal coordinates using outward trigonometric bounds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mpmath as mp
import numpy as np
from src import shrink_relax_v7 as v7
from src.constructive import Packing, apply_closures, normalize_packing
from src.contact_lp import refine
from src.validator import validate_puzzle

try:
    from .contact_tiles_v8 import refine as refine_tiles
    from .shrink_relax_v8 import neighbor_pairs
except ImportError:
    from contact_tiles_v8 import refine as refine_tiles
    from shrink_relax_v8 import neighbor_pairs

GAP = 2e-8
PAD = 2.06e-8
DEC = 10**16
TRIG = 10**18
BANDS = (
    (1, 25),
    (26, 60),
    (61, 100),
    (101, 150),
    (151, 250),
    (251, 400),
    (401, 600),
    (601, 800),
    (801, 1000),
)


def _fixed(text):
    whole, dot, frac = text.partition(".")
    if not dot or len(frac) != 16:
        raise ValueError("Expected fixed-point coordinate with 16 decimal places")
    return int(whole + frac)


@lru_cache(maxsize=65536)
def _trig(text):
    arg = mp.iv.mpf(text)
    vals = (mp.iv.cos(arg) * TRIG, mp.iv.sin(arg) * TRIG)
    out = []
    for val in vals:
        # Each represented value differs from its integer coefficient by <=2/Q.
        floor = int(mp.floor(mp.mpf(val.a)))
        if mp.mpf(val.b) > floor + 2:
            raise ArithmeticError("Trig enclosure too wide")
        out.append(floor)
    return tuple(out)


def margins(literals, wall):
    x = list(map(_fixed, literals[0]))
    y = list(map(_fixed, literals[1]))
    cs = list(map(_trig, literals[2]))
    w = _fixed(wall)
    wall_num = min(
        2 * TRIG * min(xi, yi, w - xi, w - yi) - DEC * (abs(c) + abs(s) + 4)
        for xi, yi, (c, s) in zip(x, y, cs, strict=True)
    )
    if wall_num < 2 * DEC * TRIG // 50_000_000:
        raise ArithmeticError("Padded wall margin below 2e-8")
    xy = np.column_stack(
        (np.asarray(literals[0], float), np.asarray(literals[1], float))
    )
    pair_num = None
    # Outside this radius an own-axis projection is at least 1.8/sqrt(2),
    # while pair support is <= (1+sqrt(2))/2. The extra radius covers rounding.
    for i, j in neighbor_pairs(xy, 1.800001):
        dx, dy = x[i] - x[j], y[i] - y[j]
        c, s = cs[i]
        e, f = cs[j]
        proj = max(
            abs(dx * c + dy * s),
            abs(dy * c - dx * s),
            abs(dx * e + dy * f),
            abs(dy * e - dx * f),
        )
        support = TRIG**2 + abs(c * e + s * f) + abs(c * f - s * e) + 16 * TRIG + 16
        low = 2 * TRIG * (proj - 2 * (abs(dx) + abs(dy))) - DEC * support
        if pair_num is None or low < pair_num:
            pair_num = low
    denom = 2 * DEC * TRIG**2
    if pair_num is not None and pair_num < denom // 50_000_000:
        raise ArithmeticError("Pair margin below 2e-8")
    near = pair_num / denom if pair_num is not None else math.inf
    return wall_num / (2 * DEC * TRIG), near


def _deletions(layouts):
    out = layouts.copy()
    for n in range(999, 0, -1):
        donor = out[n + 1]
        h = 0.5 * (abs(np.cos(donor.angles)) + abs(np.sin(donor.angles)))
        # Only a unique extremal member can improve the bounding side. A
        # non-extremal deletion still propagates a tighter donor's side.
        choices = {
            0,
            int(np.argmin(donor.xs - h)),
            int(np.argmax(donor.xs + h)),
            int(np.argmin(donor.ys - h)),
            int(np.argmax(donor.ys + h)),
        }
        for i in sorted(choices):
            keep = np.arange(n + 1) != i
            x, y, t, side = normalize_packing(
                donor.xs[keep], donor.ys[keep], donor.angles[keep]
            )
            if side < out[n].side_length - 1e-9:
                out[n] = Packing(n, x, y, t, side, "extremal deletion")
    return out


def _polish(job):
    p, steps, cache = job
    target = None
    if cache is not None:
        key = hashlib.sha256(
            np.column_stack((p.xs, p.ys, p.angles)).tobytes()
        ).hexdigest()
        target = cache / f"{p.n}_{steps}_{key}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as data:
                if not len(data["pose"]):
                    return None
                x, y, t = data["pose"].T
                return Packing(p.n, x, y, t, float(data["side"]), "cached contact")
    q = (
        refine(p, steps=steps, seed=8531, safety_gap=GAP)
        if p.n <= 150
        else refine_tiles(p, steps=steps, seed=8531)
    )
    if q is not None and q.side_length >= p.side_length - 1e-9:
        q = None
    if target is not None:
        import os

        tmp = target.with_suffix(f".{os.getpid()}.npz")
        pose = (
            np.column_stack((q.xs, q.ys, q.angles))
            if q is not None
            else np.empty((0, 3))
        )
        np.savez_compressed(
            tmp, pose=pose, side=q.side_length if q is not None else 0.0
        )
        tmp.replace(target)
    return q


def _score(sides):
    return math.fsum(max(0.0, L / math.sqrt(n) - 1) for n, L in sides.items())


def export(path, layouts):
    walls = {}
    shifted = 0
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "n", "square_id", "x", "y", "angle"))
        for n, p in sorted(layouts.items()):
            pose = np.column_stack((p.xs, p.ys, p.angles))
            if v7._min_gap(pose) < GAP + 3e-13:
                factor = v7._scale(pose, PAD)
                pose[:, :2] *= factor
                shifted += 1
            x, y, t, side = normalize_packing(*pose.T)
            x += PAD
            y += PAD
            walls[n] = format(math.ceil((side + 2 * PAD) * 1e12) / 1e12, ".16f")
            for j, (px, py, a) in enumerate(zip(x, y, t, strict=True)):
                writer.writerow(
                    (
                        n * (n - 1) // 2 + j,
                        n,
                        j,
                        format(px, ".16f"),
                        format(py, ".16f"),
                        format(a, ".16f"),
                    )
                )
    return walls, shifted


def audit(path, walls):
    import itertools

    mp.mp.dps = 70
    mp.iv.dps = 55
    results = {}
    with path.open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "n", "square_id", "x", "y", "angle"]:
            raise ValueError("Unexpected submission columns")
        for key, group in itertools.groupby(reader, lambda row: int(row["n"])):
            n = key
            rows = list(group)
            if (
                len(rows) != n
                or n != len(results) + 1
                or any(
                    int(r["square_id"]) != j or int(r["id"]) != n * (n - 1) // 2 + j
                    for j, r in enumerate(rows)
                )
            ):
                raise ValueError(f"Invalid identifiers for n={n}")
            raw = tuple([row[col] for row in rows] for col in ("x", "y", "angle"))
            if any(_fixed(a) < 0 or _fixed(a) > int(mp.pi * DEC / 2) for a in raw[2]):
                raise ValueError(f"Angle outside [0,pi/2] for n={n}")
            wm, pg = margins(raw, walls[n])
            chk = validate_puzzle(
                n, *(np.asarray(r, dtype=float) for r in raw), raw_strings=raw
            )
            if not chk.valid or chk.ambiguous_pairs_checked or chk.side_length is None:
                raise ArithmeticError(f"Certification failed at n={n}: {chk}")
            results[n] = chk.side_length, wm, pg
    if len(results) != 1000:
        raise ValueError("Full CSV must contain 1000 puzzles")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--patches", type=Path, nargs="+")
    parser.add_argument(
        "--verify-export",
        action="store_true",
        help="Re-run every validator and clearance check against the recorded containers",
    )
    parser.add_argument(
        "--polish-cache",
        type=Path,
        help="Optional checkpoint directory for an interrupted benchmark",
    )
    parser.add_argument(
        "--prime-contact",
        action="store_true",
        help="Populate polish checkpoints and exit before export",
    )
    parser.add_argument("--out", type=Path, default=Path("submission_v8_certified.csv"))
    parser.add_argument("--report", type=Path, default=Path("v8_benchmark.txt"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.verify_export:
        lines = args.report.read_text(encoding="utf8").splitlines()
        start = (
            next(i for i, x in enumerate(lines) if x.startswith("n | baseline L |")) + 1
        )
        walls = {
            int(row[0]): row[3] for row in (line.split(" | ") for line in lines[start:])
        }
        result = audit(args.out, walls)
        actual = hashlib.sha256(args.out.read_bytes()).hexdigest()
        if f"Certified SHA256 {actual}" not in lines:
            raise ArithmeticError("The certified file digest has changed")
        print(
            f"Validated {len(result)} puzzles. Score {_score({n: r[0] for n, r in result.items()}):.12f}. "
            f"Minimum wall {min(r[1] for r in result.values()):.12e}, minimum pair {min(r[2] for r in result.values()):.12e}."
        )
        return
    if args.baseline is None or args.patches is None:
        parser.error(
            "--baseline and --patches are required when generating a submission"
        )
    if args.prime_contact and args.polish_cache is None:
        parser.error("--prime-contact needs --polish-cache")
    if args.polish_cache is not None:
        import inspect

        fingerprint = hashlib.sha256()
        for obj in (refine_tiles, refine, v7._certify):
            fingerprint.update(Path(inspect.getsourcefile(obj)).read_bytes())
        import scipy

        fingerprint.update((scipy.__version__ + np.__version__ + str(GAP)).encode())
        args.polish_cache = args.polish_cache / fingerprint.hexdigest()[:16]
        args.polish_cache.mkdir(parents=True, exist_ok=True)
    layouts, initial = v7._read_submission(args.baseline, keep=range(1, 1001))
    original = layouts.copy()
    stages = []
    independent = []
    labels = {n: "v7" for n in layouts}

    def record(name, old):
        sides = {n: p.side_length for n, p in layouts.items()}
        stages.append(
            (
                name,
                sum(sides[n] < old[n] - 1e-9 for n in old),
                _score(old) - _score(sides),
            )
        )

    def sides():
        return {n: p.side_length for n, p in layouts.items()}

    for file in args.patches:
        old = sides()
        names = {
            int(n): s
            for n, s in (
                x.split("\t")
                for x in file.with_suffix(".sources").read_text().splitlines()
            )
        }
        patch = v7._verify_winners(file)
        grouped = defaultdict(list)
        for n, p in patch.items():
            grouped[names[n]].append((n, p))
        if not grouped:
            independent.append((file.stem, "all tested configurations", 0, 0.0))
        for family, items in sorted(grouped.items()):
            independent.append(
                (
                    file.stem,
                    family,
                    len(items),
                    math.fsum(
                        (initial[n] - p.side_length) / math.sqrt(n) for n, p in items
                    ),
                )
            )
        for n, p in patch.items():
            if p.side_length < layouts[n].side_length - 1e-9:
                layouts[n] = p
                labels[n] = names[n]
        record(file.stem, old)
        print(file.stem, stages[-1][1:], flush=True)
    for pass_no in range(2):
        old = sides()
        layouts = _deletions(layouts)
        for n, p in layouts.items():
            if p.side_length < old[n] - 1e-9:
                labels[n] = p.source
        record("extremal deletion " + str(pass_no + 1), old)
        old = sides()
        layouts = apply_closures(layouts, safety_gap=PAD, max_passes=2)
        for n, p in layouts.items():
            if p.side_length < old[n] - 1e-9:
                labels[n] = p.source
        record("border and deletion closures " + str(pass_no + 1), old)
        if pass_no == 0:
            old = sides()
            jobs = [
                (p, 24 if n <= 150 else 9, args.polish_cache)
                for n, p in layouts.items()
                if old[n] < initial[n] - 1e-8
            ]
            print(f"Polishing {len(jobs)} improved layouts", flush=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for p in pool.map(_polish, jobs):
                    if p is not None:
                        layouts[p.n] = p
                        labels[p.n] += " + contact"
            record("Contact-LP on winners", old)
            if args.prime_contact:
                return
    print("Writing and auditing 500,500 rows", flush=True)
    with TemporaryDirectory(dir=args.out.parent) as staged:
        candidate = Path(staged) / args.out.name
        walls, shifted = export(candidate, layouts)
        results = audit(candidate, walls)
        candidate.replace(args.out)
    final = {n: v[0] for n, v in results.items()}
    gain = {n: (initial[n] - final[n]) / math.sqrt(n) for n in final}
    winners = {n for n in final if final[n] < initial[n] - 1e-9}
    phase = lambda n: (n - math.isqrt(n) ** 2) / (2 * math.isqrt(n) + 1)
    upright = {
        n
        for n, p in original.items()
        if n >= 101
        and abs(initial[n] - (math.isqrt(n) + 1)) < 1e-7
        and np.max(abs(np.sin(2 * p.angles))) < 1e-7
    }
    stuck = {n for n in upright if 0.4 <= phase(n) < 0.8}
    broken = sorted(n for n in stuck if final[n] < math.isqrt(n) + 1 - 1e-9)
    lines = [
        f"Baseline score {_score(initial):.12f}",
        f"Certified v8 score {_score(final):.12f}",
        f"Net gain {_score(initial) - _score(final):.12f} | {len(winners)} improved puzzles (side difference >1e-9)",
        (
            f"{sum(initial[n] - final[n] > 1e-5 for n in final)} puzzles improved by more than 1e-5 in side. "
            f"{sum(final[n] - initial[n] > 1e-9 for n in final)} sides increased by more than 1e-9 after clearance enforcement."
        ),
        f"Distance to score 22.40: {_score(final) - 22.40:+.12f}; distance to 22.15: {_score(final) - 22.15:+.12f}.",
        "1000 / 1000 valid; 0 overlaps; 0 ambiguous pairs; 500500 rows",
        f"Pair SAT clearance >= {min(v[2] for v in results.values()):.12e}; padded wall clearance >= {min(v[1] for v in results.values()):.12e}",
        "W is the separately recorded container side; Kaggle measures tight L. Tight-box minimum wall gap is 0 by definition.",
        f"Centers dilated on {shifted} layouts for pair safety. Safety cost {_score(final) - _score(sides()):.12f}",
        f"Integer-grid barrier, n=101..1000, phase [0.4,0.8): {len(broken)} / {len(stuck)} broken; n={broken}",
        "",
        "Incremental contributions in merge order",
        "Stage | improved sizes | score reduction",
    ]
    lines.extend(f"{name} | {num} | {g:.12f}" for name, num, g in stages)
    lines += [
        "",
        "Individual searches against v7. These gross gains can overlap.",
        "Search | family of best witness within search | wins | gross gain",
    ]
    lines.extend(
        f"{name} | {family} | {num} | {g:.12f}" for name, family, num, g in independent
    )
    lines += ["", "n band | wins | baseline score | final score | net gain"]
    for lo, hi in BANDS:
        ns = range(lo, hi + 1)
        old = _score({n: initial[n] for n in ns})
        new = _score({n: final[n] for n in ns})
        lines.append(
            f"{lo:3d}..{hi:4d} | {len(winners.intersection(ns)):3d} | {old:.9f} | {new:.9f} | {old - new:.9f}"
        )
    for lo, hi in ((0.4, 0.6), (0.6, 0.8)):
        band = {n for n in stuck if lo <= phase(n) < hi}
        lines.append(
            f"Phase [{lo:.1f},{hi:.1f}): {len(band.intersection(broken))}/{len(band)} integer grids broken"
        )
    for n in (11, 18, 19, 26, 27, 28, 29, 39, 156, 587, 742, 815):
        lines.append(
            f"Target n={n}: L {initial[n]:.10f} -> {final[n]:.10f}, final excess {final[n] - math.sqrt(n):.8f}"
        )
    lines += [
        "",
        "Formerly excess >= 0.45, now below 0.45, n=151..1000: "
        + str(
            [
                n
                for n in range(151, 1001)
                if initial[n] - math.sqrt(n) >= 0.45 and final[n] - math.sqrt(n) < 0.45
            ]
        ),
        "Formerly excess >= 0.45, now at or below 0.40, n=151..1000: "
        + str(
            [
                n
                for n in range(151, 1001)
                if initial[n] - math.sqrt(n) >= 0.45 and final[n] - math.sqrt(n) <= 0.40
            ]
        ),
        "",
        "Winning family after merge | count | final gross gain",
    ]
    families = defaultdict(list)
    for n in sorted(winners):
        families[labels[n]].append(n)
    lines.extend(
        f"{s} | {len(ns)} | {sum(gain[n] for n in ns):.12f}"
        for s, ns in families.items()
    )
    import sys

    import numba
    import scipy

    lines += [
        "",
        "Reproduction (PowerShell, from the source bundle, with the pinned project at $Repo):",
        "$Repo = '" + str(args.baseline.resolve().parent.parent) + "'",
        "git -C $Repo rev-parse HEAD  # expected prefix 6969c31",
        "./run_v8.ps1 -Repo $Repo -Mode search -Workers 3",
        "./run_v8.ps1 -Repo $Repo -Mode replay -Workers 3   # use the archived family outputs",
        "./run_v8.ps1 -Repo $Repo -Mode audit               # re-read existing export and report",
        'For the energy microbenchmark: set $env:PYTHONPATH=$Repo, then run & "$Repo/.venv/Scripts/python.exe" ./shrink_relax_v8.py --profile',
        "On the measured n=350 buckled layout: 61,075 possible pairs, 1,202 in the buffered list. Dense/cached/rebuilt evaluations took 267/69/392 microseconds (best of five warm batches).",
        "Dense versus cached energy difference 8.9e-15 and maximum absolute gradient difference 2.8e-17. Times depend on the machine and load.",
        "The multilayer, central-core and opposite-chevron geometry sweeps span k=4..31. Hashed multi-start covers nonsquares n=10..350, with 12 to 128 restarts at n=10..120.",
        "Capacity diagnostic: allowing all tip conflicts for free, the v7 rectangular crop catalogue at L=k+0.9998 reaches at most phase 36/63=0.571429 across k=10..31. This caps this catalogue and the tested fractions only.",
        'Reproduce the diagnostic: $env:PYTHONPATH=$Repo; & "$Repo/.venv/Scripts/python.exe" ./rect_join_v8.py --baseline "$Repo/submissions/submission_v7.csv" --ceiling',
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, Numba {numba.__version__}, SciPy {scipy.__version__}, mpmath {mp.__version__}",
        "The search uses only the project's v7 coordinates and generated proposals. Scores are local.",
        "Post-merge Contact-LP uses independent degrees of freedom through n=150 and tied translations of upright tiles above n=150.",
        "A stage's gain is incremental in the listed order. The safety adjustment is applied to every puzzle, including source grids.",
        "",
        f"Baseline SHA256 {hashlib.sha256(args.baseline.read_bytes()).hexdigest()}",
        f"Certified SHA256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}",
        "",
        "Per-puzzle certificates. Both margins are conservative lower bounds after decimal round-trip.",
        "n | baseline L | Kaggle L | padded W | wall clearance | near-pair clearance | source",
    ]
    for n, (L, wm, pg) in results.items():
        lines.append(
            f"{n} | {initial[n]:.12f} | {L:.12f} | {walls[n]} | {wm:.12e} | {pg:.12e} | {labels[n]}"
        )
    with TemporaryDirectory(dir=args.report.parent) as staged:
        report = Path(staged) / args.report.name
        report.write_text("\n".join(lines) + "\n", encoding="utf8")
        report.replace(args.report)
    print("\n".join(lines[:30]), flush=True)


if __name__ == "__main__":
    main()
