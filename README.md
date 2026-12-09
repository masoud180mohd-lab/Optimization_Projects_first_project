# Squares in Squares — Optimization Project

Multi-stage combinatorial geometry and continuous optimization solver for the Kaggle **Squares in Squares** competition (packing $n = 1 \dots 1000$ non-overlapping unit squares into the smallest axis-aligned square container).

## Project Structure

- `src/validator.py` — Local validator & scorer matching Kaggle's official metric (Numba broad-phase + float64 SAT + escalating `mpmath.iv` interval arithmetic).
- `src/constructive.py` — Axis-aligned baseline grid, 4-corner 45° Göbel staircases + diagonal band (`search_gobel_45`), shallow-angle tilted bands (`search_tilted_bands`), and closure DP (`apply_closures` with L-border, 4-fold pinwheel, and monotone deletion).
- `src/constructive_v2.py` — Unrestricted 4-corner Göbel search, off-center tilted $p \times q$ blocks + 4-corner shells (`search_offcenter_block_shells`), and 4-corner exact-AABB slack-transfer tilted bands (`search_4corner_slack_bands`).
- `src/constructive_v3.py` — Sliding 45° diamond columns + individual SE/TL corner-cell weighted interval scheduling DP (`search_sliding_diamond_columns`).
- `src/constructive_v4.py` — Arbitrary-angle oblique sliding columns + independent-slope upright corner staircases (`search_oblique_columns`).
- `src/constructive_v5.py` — Tilted rectangular strip packer + Kőnig bipartite-matching corner-sharing L-strips (`search_matched_rectangular_strips`, `pack_rectangle`).
- `src/constructive_v6.py` — Four tilted boundary strips around an upright core with 4-wall cycle DP + global bipartite MIS matching (`search_four_wall_strips`).
- `src/shrink_relax_v7.py` — Multi-angle disk-to-square homotopy shrink-and-relax solver with symmetry/defect/hinge restarts (`search_shrink_relax`).
- `src/v8/` — Version 8 multi-family compositions (`rect_join_v8`, `diagonal_join_v8`, `raft_relax_v8`, `fold_v8`, `mosaic_v8`, `diagonal_chain_v8`, `window_v8`, `vacancy_v8`), spatial-hashed Verlet relaxation (`shrink_relax_v8`), and tiled Contact-LP (`contact_tiles_v8`, `pipeline.py`).
- `src/v9/` — Version 9 purpose-built rectangular bricks (`bricks`, `caps`, `barcaps`, `columns`, `stagger`, `frontier`, `endgame`, `relax`), diagonal/tipcut/interlock/hinge assembly (`assemble`, `cutjoin`, `interlock`, `fusion`, `overhang`), and byte-preserving certification (`pipeline`, `certify`, `verify`).
- `src/v10/` — Version 10 free-zone seam Contact-LP (`freezone`), finite raft-pivot LP + multiplier deletion (`pivot`), SAT collision-event sweep (`transport`), rotating-face augmented Lagrangian with exact Hessian-vector products (`contacts`), cluster surgery/hull/face-switch refiner (`surgery`, `continuation`, `birth`, `hull_surgery`, `contact_switch`), global pinwheel/courtyard/rolling screens (`pinwheel`, `global_search`, `pockets`, `shingled`, `courtyard`, `rolling`), and byte-preserving decimal certification (`run`, `benchmark`, `common`).
- `src/v11/` — Version 11 cross-$k$ diagonal/axis/fractional period transplants (`diagonal`, `transplant`, `period_sweep`), 2D prefix-indexed crossed inlays (`inlays`), fault-profile DP & curved channel search (`fault_dp`, `channel`, `profile_join`), Numba smooth-SAT box quench (`quench`), dual-force arch hopper (`hopper`), and audit-hooked decimal certification (`run`, `benchmark`, `common`).
- `src/optimizer.py` — Numba-accelerated smooth-SAT analytical gradients + `SciPy L-BFGS-B` continuation, largest-void insertion, and subset basin-hopping.
- `src/contact_lp.py` — Sparse contact-constrained Sequential Linear Programming refiner (`refine`, `refine_packings_parallel`).
- `src/solver.py` — End-to-end multi-stage pipeline and CSV submission exporter.
- `tests/` — Unit tests for the validator and solver components.
- `official_metric/` — Official Kaggle evaluation notebook (`metric/squares-in-squares`).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Download competition data (`sample_submission.csv`) into `data/`:

```powershell
.\.venv\Scripts\kaggle.exe competitions download -c squares-in-squares -p data
Expand-Archive -Path data\squares-in-squares.zip -DestinationPath data -Force
```

## Usage

Run unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the v11 solver / verification (or v10 / v9):

```powershell
.\.venv\Scripts\python.exe -m src.v11.run --workers 2
.\.venv\Scripts\python.exe -m src.v11.benchmark --verify --workers 2
```

Validate a submission CSV locally:

```powershell
.\.venv\Scripts\python.exe -m src.validator submissions/submission_v11.csv --top-worst 10 --progress
```

## Results Summary

- **Baseline (`data/sample_submission.csv`):** `28.937670`
- **v1 (`submission_v1.csv`):** `23.207727` (Kaggle public score: `23.2077270951`)
- **v2 (`submission_v2.csv`):** `23.082662` (Kaggle public score: `23.0826616410`)
- **v3 (`submission_v3.csv`):** `22.950716` (1,000/1,000 puzzles locally verified valid, `0` overlaps)
- **v4 (`submission_v4.csv`):** `22.827743` (Kaggle public score: `22.8277432618`)
- **v5 (`submission_v5.csv`):** `22.719488` (Kaggle public score: `22.7194875729`)
- **v6 (`submission_v6.csv`):** `22.703492` (1,000/1,000 puzzles locally verified valid, `0` overlaps)
- **v7 (`submission_v7.csv`):** `22.667732` (Kaggle public score: `22.6677319210`)
- **v8 (`submission_v8.csv`):** `22.592251` (Kaggle public score: `22.5922513667`)
- **v9 (`submission_v9.csv`):** `22.536811` (Kaggle public score: `22.5368113708`)
- **v10 (`submission_v10.csv`):** `22.532078` (Kaggle public score: `22.5320779380`)
- **v11 (`submission_v11.csv`):** `22.516121` (1,000/1,000 puzzles locally verified valid, `0` overlaps; certified score `22.516120862182`)
