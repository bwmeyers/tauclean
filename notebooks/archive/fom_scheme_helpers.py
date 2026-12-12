"""Compatibility shim: the machinery now lives in :mod:`experiments`.

The archived notebooks use ``import fom_scheme_helpers as fh``; this keeps them
working by re-exporting the old names.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # notebooks/

from experiments.runner import (  # noqa: F401
    FOM_FIELDS as _FOM_FIELDS,
    _trial,
    run_grid,
    run_search,
    tau_from_ratio,
)
from experiments.schemes import (  # noqa: F401
    MIN_OK_TRIALS,
    evaluate,
    fom_curves,
    make_scheme,
    rebuild_results,
)
from experiments.sim import (  # noqa: F401
    PULSE_SHAPES,
    QUIET as _QUIET,
    SchemeConfig,
    SimConfig,
    equivalent_width,
    intrinsic_pulse,
    make_profile,
    response_funcs,
)
