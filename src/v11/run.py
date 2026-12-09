"""Run the four targeted engines or replay their completed checkpoints."""

from __future__ import annotations

import argparse
import os

from .common import WORK, eligible, phase, read, side, stage


def transplant_jobs(best, bounds, sizes):
    import numpy as np

    return [
        (n, best[n], bounds, n <= 180 or 0.44 < phase(n) < 0.58)
        for n in sizes
        if eligible(n) and n >= 10 and np.max(abs(np.sin(2 * best[n][:, 2]))) > 0.01
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("workers must be positive")
    WORK.mkdir(exist_ok=True)
    (WORK / ".gitignore").write_text("*\n")
    os.environ.setdefault("NUMBA_CACHE_DIR", str((WORK / "numba").resolve()))
    from . import (
        channel,
        diagonal,
        fault_dp,
        hopper,
        inlays,
        period_sweep,
        profile_join,
        transplant,
    )
    from .benchmark import export

    best, bounds = read()
    original = dict(bounds)
    paths = []
    history = []

    def runstage(name, module, jobs, independent=False):
        deps = () if independent else tuple(paths)
        path, rows = stage(name, module.worker, jobs, args.workers, deps, args.replay)
        paths.append(path)
        history.append((name, rows))
        advances = set()
        for n, p in rows.items():
            L = side(p)
            if L < bounds[n] - 1e-5:
                advances.add(n)
            if L < bounds[n] - 1e-9:
                best[n], bounds[n] = p, L
        return advances

    # All independent construction jobs see exactly the pinned v10 bounds.
    initial, base = dict(best), dict(bounds)
    bands = [(min(1000, (k + 1) ** 2 - 1), k, base) for k in range(5, 32)]
    donor_jobs = transplant_jobs(initial, base, range(1, 1001))
    frontier = set()
    for name, module, jobs in (
        ("internal-period", transplant, donor_jobs),
        ("diagonal-period", diagonal, donor_jobs),
        ("fractional-period", period_sweep, donor_jobs),
        ("fault-profile-DP", fault_dp, bands),
        ("first-contact-channel", channel, bands),
        ("crossed-inlays", inlays, bands),
        ("soft-profile-join", profile_join, profile_join.jobs(initial, base)),
    ):
        frontier.update(runstage(name, module, jobs, True))

    def spread(frontier, tag):
        for wave in range(1, 32):
            if not frontier:
                return
            new = set()
            for label, module in (
                ("axis", transplant),
                ("diagonal", diagonal),
                ("fractional", period_sweep),
            ):
                jobs = transplant_jobs(best, dict(bounds), frontier)
                new.update(runstage(f"{tag}-{label}-{wave}", module, jobs))
            frontier = new

    spread(frontier, "propagation")
    fresh = runstage("force-hop", hopper, hopper.jobs(best, dict(bounds), original))
    targets = set(history[-1][1])
    fresh.update(targets)
    for wave in range(1, 1001):
        jobs = [
            (n, best[n], dict(bounds), False)
            for n in targets
            if eligible(n - 1) and bounds[n] < bounds[n - 1] + 0.01
        ]
        if not jobs:
            break
        runstage(f"cavity-{wave}", hopper, jobs)
        targets = set(history[-1][1])
        fresh.update(targets)
    spread(fresh, "post-hop")
    export(history, args.workers)
    # This list selects just the completed, source-matched patches for replay.
    (WORK / "replay-files.txt").write_text(
        "\n".join(p.name for p in paths) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
