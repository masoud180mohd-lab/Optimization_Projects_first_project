"""Fault-line packing experiments, built exclusively from geometry and the pinned v10 CSV."""

import os

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
