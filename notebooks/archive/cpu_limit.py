"""Compatibility shim: the cap now lives in :mod:`experiments.cpu`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # notebooks/

from experiments.cpu import MAX_CPUS, pool_size  # noqa: F401
