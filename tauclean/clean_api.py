"""Top-level deconvolution API over the canonical Cleaner service."""

from __future__ import annotations

import logging

import numpy as np

from .cleaner import Cleaner, CleanResult
from .kernels import Kernel, get_kernel
from .profile import ProfileData


def clean(
    data: np.ndarray | ProfileData,
    tau: float,
    period: float = 100.0,
    rest_func: np.ndarray | None = None,
    inst_resp_func: np.ndarray | None = None,
    gain: float = 0.05,
    threshold: float = 3.0,
    pbftype: str = "thin",
    kernel: Kernel | None = None,
    periodic_kernel: bool = True,
    iter_limit: int = 1000,
    onpulse_estimator: str = "auto",
    component_window: str | None = None,
    track_components: bool = False,
    logger: logging.Logger | None = None,
    component_scaling: str = "gain",
) -> CleanResult:
    """Run CLEAN deconvolution using the canonical service implementation.

    :param periodic_kernel: when ``kernel`` is not given, wrap the PBF around
        the pulse period (default) rather than using a single-period PBF.
    :param component_window: restrict where clean components may be placed.
        One of 'onpulse'/'on', 'offpulse'/'off', 'all'/'total', or a
        comma-separated list of 'START-END' bin ranges (end-exclusive).
        Defaults to no restriction.
    :param component_scaling: how the amount subtracted per iteration is set.
        ``"gain"`` (default) subtracts ``gain`` times the current residual peak
        (classic Hogbom CLEAN), so the recorded component amplitude equals what
        was subtracted. ``"rms"`` subtracts a unit-peak response scaled to the
        initial off-pulse rms (the original behaviour; fewer iterations, but it
        over-subtracts at large N and tau).
    """
    cleaner = Cleaner(
        period=period,
        rest_func=rest_func,
        inst_resp_func=inst_resp_func,
        gain=gain,
        threshold=threshold,
        kernel=(
            kernel
            if kernel is not None
            else get_kernel(pbftype, periodic=periodic_kernel)
        ),
        iter_limit=iter_limit,
        onpulse_estimator=onpulse_estimator,
        component_window=component_window,
        track_components=track_components,
        logger=logger,
        component_scaling=component_scaling,
    )
    return cleaner.run(data, tau)
