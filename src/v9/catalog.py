"""Load the complete eligible rectangular catalogue and measure relaxed capacities."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from src.v8 import rect_join_v8 as rect

from .bricks import FRACTIONS, normalize


def records(files):
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            for name in sorted(data.files):
                yield name, data[name]


def load(baseline, files):
    rect._load(baseline)
    first = len(rect.starts) - 1
    new = []
    seen = set()
    for _, q in records(files):
        for swapped in (False, True):
            p = q.copy()
            if swapped:
                p[:, [0, 1]] = p[:, [1, 0]]
                p[:, 2] = -p[:, 2]
            p, span = normalize(p)
            for mirror in range(4):
                tile = p.copy()
                for axis in range(2):
                    if mirror & (1 << axis):
                        tile[:, axis] = span[axis] - tile[:, axis]
                        tile[:, 2] *= -1
                tile[:, 2] %= np.pi / 2
                # The tip facing the neighboring panel changes under reflection.
                coords = tile.round(9)
                order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
                tag = hashlib.blake2b(coords[order].tobytes(), digest_size=16).digest()
                if tag in seen:
                    continue
                seen.add(tag)
                new.append(tile)
    if new:
        lengths = np.cumsum([len(p) for p in new]) + rect.starts[-1]
        rect.starts = np.r_[rect.starts, lengths]
        poses = np.empty((lengths[-1], 3))
        high = np.empty((lengths[-1], 2))
        cursor = len(rect.poses)
        poses[:cursor], high[:cursor] = rect.poses, rect.high
        rect.poses, rect.high = poses, high
        for i, tile in enumerate(new):
            end = cursor + len(tile)
            rad = 0.5 * (abs(np.cos(tile[:, 2])) + abs(np.sin(tile[:, 2])))
            poses[cursor:end] = tile
            high[cursor:end] = tile[:, :2] + rad[:, None]
            new[i] = None
            cursor = end
    return first


def screen(baseline, files):
    first = load(baseline, files)
    stop = rect.starts[first]
    out = []
    for f in FRACTIONS:
        row = [f]
        for hx, st in (
            (rect.high[:stop], rect.starts[: first + 1]),
            (rect.high, rect.starts),
        ):
            _, counts, _ = rect._catalog(hx[:, 0], hx[:, 1], st, f)
            cap = rect.optimistic_chain_surplus(counts)
            k = max(range(10, 32), key=lambda k: cap[k] / (2 * k + 1))
            row.extend((k, int(cap[k]), cap[k] / (2 * k + 1)))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--library", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = screen(args.baseline, args.library)
    lines = [
        "f | crop k | crop surplus | crop phase | union k | union surplus | union phase"
    ]
    lines += [" | ".join(str(x) for x in row) for row in result]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print(lines[-1], flush=True)


if __name__ == "__main__":
    main()
