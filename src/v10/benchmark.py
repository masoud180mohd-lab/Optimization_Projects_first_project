"""Merge only strict decimal improvements and re-open the export for certification."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src import shrink_relax_v7 as v7
from src.constructive import apply_closures
from src.v8.benchmark_v8 import BANDS, _deletions
from src.v9.certify import groups

from .common import (
    BASE,
    GUARD,
    SHA,
    WALL,
    WORK,
    certified,
    encode,
    identity,
    poses,
    safe,
)

OUTPUT = Path("submissions/submission_v10_certified.csv")
REPORT = Path("v10_benchmark.txt")
DEFAULT_STAGES = (
    "screen",
    "global",
    "pocket-screen",
    "pockets",
    "shingled-screen",
    "shingled",
    "rolling-screen",
    "rolling-global",
    "eventscreen",
    "events",
    "courtyard-screen",
    "courtyard",
    "surgery",
    "rolling-small",
    "continuation",
    "birth",
    "freezone",
    "pivot",
    "hull",
    "switch",
)


def polish_winner(p):
    from src.contact_lp import refine

    from .contacts import solve
    from .freezone import polish

    if p.n <= 180:
        q, _ = solve(poses(p), np.random.default_rng(80300 + p.n), deep=True)
        updated = v7._packing(q)
        polished = refine(updated, steps=18, seed=73013 + p.n)
        if polished is not None and polished.side_length < updated.side_length:
            updated = polished
    else:
        updated = polish(p, time_limit=15.0)
    return p.n, v7._packing(safe(poses(updated))[0])


def audit(path, workers):
    identity(path)
    with ProcessPoolExecutor(workers) as pool:
        results = dict(
            enumerate(
                pool.map(
                    certified, ((n, raw, None) for n, raw in groups(path)), chunksize=3
                ),
                1,
            )
        )
    WORK.mkdir(exist_ok=True)
    (WORK / "baseline.json").write_text(json.dumps(results), encoding="utf8")
    print(
        "v9 baseline",
        len(results),
        math.fsum(r["score"] for r in results.values()),
        flush=True,
    )


def verify(baseline, path, wall_sides, workers):
    identity(baseline)

    def jobs():
        with baseline.open("rb") as a, path.open("rb") as b:
            if a.readline() != b.readline():
                raise ValueError("Changed header")
        for (n, raw), (m, old) in zip(groups(path), groups(baseline), strict=True):
            if n != m or ((raw != old) != (n in wall_sides)):
                raise ValueError(f"Row preservation failure at {n}")
            yield n, raw, wall_sides.get(n)

    with ProcessPoolExecutor(workers) as pool:
        return dict(enumerate(pool.map(certified, jobs(), chunksize=3), 1))


def run(args):
    identity(args.baseline)
    if args.out.resolve() == args.baseline.resolve():
        raise ValueError("Choose an export path distinct from the pinned v9 baseline")
    auditfile = WORK / "baseline.json"
    if not auditfile.exists():
        audit(args.baseline, args.workers)
    before = {int(n): r for n, r in json.loads(auditfile.read_text()).items()}
    base, _ = v7._read_submission(args.baseline, keep=range(1, 1001))
    best = base.copy()
    who = {n: "v9 raw" for n in best}
    stages = []

    def merge(name, items):
        gain = 0.0
        count = 0
        for n, p in items:
            if p.side_length < best[n].side_length - 1e-9:
                gain += (best[n].side_length - p.side_length) / math.sqrt(n)
                best[n] = p
                who[n] = name
                count += 1
        stages.append((name, count, gain))
        return count

    for stage in DEFAULT_STAGES:
        with np.load(WORK / (stage + ".npz"), allow_pickle=False) as ds:
            names = sorted({key.rsplit("_", 1)[0] for key in ds.files})
            if not names:
                stages.append((stage, 0, 0.0))
            for name in names:

                def items(name=name, ds=ds):
                    for key in sorted(ds.files):
                        tag, n = key.rsplit("_", 1)
                        if tag != name:
                            continue
                        q = ds[key]
                        if len(q) != int(n):
                            raise ValueError(key)
                        yield int(n), v7._packing(q)

                merge(stage + "/" + name, items())
    for i in range(1, 7):
        n = merge(f"extremal deletion {i}", _deletions(best).items())
        n += merge(
            f"border/deletion {i}",
            apply_closures(best, safety_gap=GUARD, max_passes=3).items(),
        )
        if not n:
            break
    # Sub-microunit guard changes do not warrant another nonlinear search.
    candidates = sorted(
        [p for n, p in best.items() if before[n]["L"] - p.side_length > 1e-5],
        key=lambda p: p.n,
        reverse=True,
    )
    print("Polishing", len(candidates), "improved geometries", flush=True)
    polished_results = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(polish_winner, p) for p in candidates]
        total = len(futures)
        for done, fut in enumerate(as_completed(futures), 1):
            polished_results.append(fut.result())
            if done % 15 == 0 or done == total:
                print(f"Polished {done}/{total}", flush=True)
    polished_results.sort(key=lambda item: item[0])
    changes = merge("contact on improved layouts", polished_results)
    if changes:
        for i in range(1, 7):
            count = merge(f"post-contact deletion {i}", _deletions(best).items())
            count += merge(
                f"post-contact border {i}",
                apply_closures(best, safety_gap=GUARD, max_passes=3).items(),
            )
            if not count:
                break
    walls = {}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp) / "candidate.csv"
        with args.baseline.open("rb") as source, dest.open("wb") as stream:
            stream.write(source.readline())
            for n, raw in groups(args.baseline):
                if hashlib.sha256(raw).hexdigest() != before[n]["hash"]:
                    raise ValueError("Baseline audit mismatch")
                if best[n].side_length < before[n]["L"] - 1e-9:
                    fresh, W = encode(poses(best[n]))
                    # W rounds *up* to a picounit after adding both wall gaps.
                    # The final all-size pass verifies the exact decimal improvement.
                    if float(W) - 2 * WALL + 1e-13 < before[n]["L"] - 1e-9:
                        raw = fresh
                        walls[n] = W
                    else:
                        who[n] = "v9 raw"
                stream.write(raw)
        print(
            "Revalidating the final decimal CSV,",
            len(walls),
            "replacements",
            flush=True,
        )
        after = verify(args.baseline, dest, walls, args.workers)
        if any(after[n]["L"] >= before[n]["L"] - 1e-9 for n in walls):
            raise ValueError(
                "A changed puzzle did not strictly improve after decimal round-trip"
            )
        dest.replace(args.out)
    score0 = math.fsum(r["score"] for r in before.values())
    score = math.fsum(r["score"] for r in after.values())
    changed = set(walls)
    gain = lambda ns: math.fsum(before[n]["score"] - after[n]["score"] for n in ns)
    screen = []
    for name in (
        "phase.json",
        "rolling-phase.json",
        "events-phase.json",
        "pockets-phase.json",
        "shingled-phase.json",
        "courtyard-phase.json",
    ):
        screen.extend(json.loads((WORK / name).read_text()))
    lines = [
        f"Verified v9 score {score0:.12f}",
        f"Certified local v10 score {score:.12f}",
        f"Total gain {score0 - score:.12f} across {len(changed)} strict improvements",
        "All 1000 puzzles and 500500 square rows validated directly from the export. Zero overlaps and zero ambiguous pairs on replacements.",
        f"{1000 - len(changed)} puzzles preserved byte-for-byte. Interval-resolved pairs on unchanged puzzles: {sum(after[n]['ambiguous'] for n in after if n not in changed)}.",
        f"Minimum certified SAT gap {min((after[n]['pair'] for n in changed), default=math.inf):.15e}, minimum padded-wall gap {min((after[n]['wall'] for n in changed), default=math.inf):.15e}.",
        "W is the separately padded container. The score uses the tight side L measured from the decimal coordinates.",
        f"Small n=1..150 gain {gain(range(1, 151)):.12f}, {len(changed.intersection(range(1, 151)))} wins.",
        "",
        "Certified pre-screen at L <= k+0.9998, k=10..31. Phase = (N-k^2)/(2k+1).",
        "Family | k | N | measured L | highest phase",
    ]
    for name in sorted({r[0] for r in screen}):
        result = max((r for r in screen if r[0] == name), key=lambda r: r[-1])
        lines.append(" | ".join(map(str, result)))
    peak = max(screen, key=lambda r: r[-1])
    lines.append(
        f"Overall highest certified phase {peak[-1]:.9f}. Above 0.60: {'yes' if peak[-1] > 0.60 else 'no'}."
    )
    native = max(
        (
            r
            for r in screen
            if r[0]
            in {"windmill", "sliding", "graded", "four_pockets", "shingled_windmill"}
        ),
        key=lambda r: r[-1],
    )

    def incumbent_peak(records):
        return max(
            ((n - k * k) / (2 * k + 1), k, n)
            for k in range(10, 32)
            for n in range(k * k, min(1000, (k + 1) ** 2) + 1)
            if records[n]["L"] <= k + 0.9998
        )

    v9_peak, k0, n0 = incumbent_peak(before)
    v10_peak, k1, n1 = incumbent_peak(after)
    lines += [
        f"Highest phase among the direct constructions {native[-1]:.9f} ({native[0]}).",
        f"v9 control: {v9_peak:.9f} (k={k0}, n={n0}); best in complete v10 export: {v10_peak:.9f} (k={k1}, n={n1}).",
        "The transport, eventscreen and courtyard families reuse v9 layouts as starting geometries. Both windmill variants also test rectangular v9 crops. No external packing data are used.",
        "For the small-puzzle search, clusters of three to eight units are removed and regrown. An augmented Lagrangian rotates the separating faces and square corners, with an analytic Hessian-vector product in the trust-region steps.",
        "For each of the 456 non-grid v9 layouts above n=150, the free-zone LP sweeps two, three and four adjacency rings around tilt and grid-phase seams. These units translate and rotate independently as the deeper upright mesh shifts.",
        "The raft-pivot stage tries finite rotations exactly, optimizes relative translations by LP, and uses LP multipliers to pick pieces for removal.",
        "",
        "Remaining v9 integer grids improved, n=101..1000",
    ]
    for low, high in ((0.4, 0.6), (0.6, 0.8)):
        pool = {
            n
            for n in range(101, 1001)
            if low <= (n - math.isqrt(n) ** 2) / (2 * math.isqrt(n) + 1) < high
            and abs(before[n]["L"] - math.isqrt(n) - 1) < 1e-8
            and np.max(abs(np.sin(2 * base[n].angles))) < 1e-8
        }
        broken = sorted(
            n for n in pool & changed if after[n]["L"] < math.isqrt(n) + 1 - 1e-9
        )
        lines.append(f"[{low},{high}): {len(broken)}/{len(pool)}. n={broken}")
    lines += ["", "Stage | incremental wins | incremental score gain"]
    lines += [f"{name} | {count} | {value:.12f}" for name, count, value in stages]
    lines.append(
        f"Decimal guard adjustment | | {score0 - score - math.fsum(row[2] for row in stages):.12f}"
    )
    ranked = sorted(
        changed, key=lambda n: before[n]["score"] - after[n]["score"], reverse=True
    )
    lines += [
        "",
        f"Puzzles with tight side reduction greater than 0.00001: {sum(before[n]['L'] - after[n]['L'] > 1e-5 for n in changed)}.",
        "Largest contributions (n | side reduction | score reduction)",
    ]
    for n in ranked[:10]:
        lines.append(f"{n} | {before[n]['L'] - after[n]['L']:.12f} | {gain([n]):.12f}")
    lines += ["", "Band | wins | v9 | v10 | gain"]
    for a, b in BANDS:
        ns = range(a, b + 1)
        lines.append(
            f"{a}..{b} | {len(changed.intersection(ns))} | {math.fsum(before[n]['score'] for n in ns):.10f} | {math.fsum(after[n]['score'] for n in ns):.10f} | {gain(ns):.12f}"
        )
    lines += [
        "",
        "Reproduce from the project root at b486877 with the v10 source and pinned v9 CSV:",
        r".\.venv\Scripts\python.exe -m src.v10.run --workers 2",
        r".\.venv\Scripts\python.exe -m src.v10.run --replay --workers 2",
        r".\.venv\Scripts\python.exe -m src.v10.benchmark --verify --workers 2",
        r".\.venv\Scripts\python.exe -m unittest discover -s tests -p test_v10.py",
        "Full search regenerates each patch. Replay merges the saved experimental patches and verifies the resulting CSV.",
        "Environment: Python "
        + platform.python_version()
        + ", "
        + ", ".join(
            f"{p} {version(p)}" for p in ("numpy", "scipy", "numba", "mpmath", "pandas")
        ),
        f"v9 SHA256 {SHA}",
        f"v10 SHA256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}",
        "",
        "Every fixed-side screen witness (family,k,N,L,phase)",
    ]
    lines += [
        ",".join(map(str, row)) for row in sorted(screen, key=lambda r: (r[0], r[1]))
    ]
    lines += ["", "n | v9 L | v10 L | W | SAT gap | padded-wall gap | source"]
    for n in range(1, 1001):
        r = after[n]
        lines.append(
            f"{n} | {before[n]['L']:.13f} | {r['L']:.13f} | {walls.get(n, '-')} | {r['pair']} | {r['wall']} | {who[n]}"
        )
    args.report.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines[:8]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--baseline", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, default=OUTPUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.audit:
        audit(args.baseline, args.workers)
    elif args.verify:
        text = args.report.read_text(encoding="utf8")
        if (
            f"v10 SHA256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}"
            not in text
        ):
            raise ValueError("Export digest mismatch")
        rows = [
            r.split(" | ")
            for r in text.split(
                "n | v9 L | v10 L | W | SAT gap | padded-wall gap | source\n"
            )[1].splitlines()
        ]
        if len(rows) != 1000:
            raise ValueError("Incomplete benchmark")
        r = verify(
            args.baseline,
            args.out,
            {int(row[0]): row[3] for row in rows if row[3] != "-"},
            args.workers,
        )
        score = math.fsum(v["score"] for v in r.values())
        if f"Certified local v10 score {score:.12f}" not in text:
            raise ValueError("Score mismatch")
        print("Reverified all 1000 puzzles:", score, flush=True)
    else:
        run(args)


if __name__ == "__main__":
    main()
