"""Version 8 multi-family geometric composition, Verlet shrink-and-relax, and tiled Contact-LP."""

from __future__ import annotations

from .benchmark_v8 import _deletions as extremal_deletions
from .contact_tiles_v8 import refine as refine_tiles
from .mosaic_v8 import splice
from .shrink_relax_v8 import buckled_grid, improve as improve_shrink_relax_v8, neighbor_pairs

V8_STAGE_MODULES: tuple[tuple[str, str], ...] = (
    ("geometry", "src.v8.constructive_v8"),
    ("chevron", "src.v8.chevron_v8"),
    ("fan", "src.v8.fan_v8"),
    ("mosaic", "src.v8.mosaic_v8"),
    ("regrow", "src.v8.regrow_v8"),
    ("join", "src.v8.diagonal_join_v8"),
    ("fold", "src.v8.fold_v8"),
    ("rect", "src.v8.rect_join_v8"),
    ("chain", "src.v8.diagonal_chain_v8"),
    ("window", "src.v8.window_v8"),
    ("exchange", "src.v8.exchange_v8"),
    ("relax", "src.v8.shrink_relax_v8"),
    ("vacancy", "src.v8.vacancy_v8"),
    ("rafts", "src.v8.raft_relax_v8"),
)

__all__ = [
    "V8_STAGE_MODULES",
    "buckled_grid",
    "extremal_deletions",
    "improve_shrink_relax_v8",
    "neighbor_pairs",
    "refine_tiles",
    "splice",
]
