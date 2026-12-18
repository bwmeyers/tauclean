"""Shared machinery for the tauclean simulation experiments.

* :mod:`experiments.sim`       - pulse shapes, :class:`SimConfig`, simulated profiles
* :mod:`experiments.runner`    - CLEAN searches over a trial-tau grid, code-aware cache
* :mod:`experiments.schemes`   - offline evaluation of FOM weighting schemes
* :mod:`experiments.benchmark` - the standing tau-recovery benchmark
* :mod:`experiments.cpu`       - the 4-core cap on worker pools

Import from the notebooks directory (``sys.path`` must contain it).
"""

from .benchmark import Benchmark
from .cpu import MAX_CPUS, pool_size
from .runner import FOM_FIELDS, code_version, run_cached, run_grid, run_search
from .schemes import (
    TOL, evaluate, fom_curves, make_scheme, rebuild_results, success, summarize, tidy,
)
from .sim import (
    PULSE_SHAPES, QUIET, SimConfig, equivalent_width, intrinsic_pulse, make_profile,
    response_funcs,
)

__all__ = [
    "Benchmark", "MAX_CPUS", "pool_size", "FOM_FIELDS", "code_version", "run_cached",
    "run_grid", "run_search", "TOL", "evaluate", "fom_curves", "make_scheme",
    "rebuild_results", "success", "summarize", "tidy", "PULSE_SHAPES", "QUIET",
    "SimConfig", "equivalent_width", "intrinsic_pulse", "make_profile", "response_funcs",
]
