"""Top-level deconvolution API over the canonical Cleaner service."""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from .cleaner import Cleaner, CleanResult
from .kernels import Kernel, get_kernel
from .profile import ProfileData


def clean(
    data: NDArray[np.float64] | ProfileData,
    tau: float,
    period: float = 100.0,
    rest_func: NDArray[np.float64] | None = None,
    inst_resp_func: NDArray[np.float64] | None = None,
    gain: float = 0.01,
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

    This builds a :class:`~tauclean.cleaner.Cleaner` and runs it once at the
    trial scattering time ``tau``.

    :param data: the pulse profile, as an array of intensities or a
        :class:`~tauclean.profile.ProfileData`.
    :param tau: trial scattering time (ms).
    :param period: pulse period (ms); ignored for the period when ``data`` is
        a :class:`~tauclean.profile.ProfileData`.
    :param rest_func: restoring function, sampled on the profile bins and
        centred on bin ``nbins // 2``. Defaults to a Gaussian with sigma of
        twice the bin width.
    :param inst_resp_func: instrumental response function, sampled on the
        profile bins and centred on bin ``nbins // 2``. Defaults to a delta
        function.
    :param gain: CLEAN loop gain, a finite positive number.
    :param threshold: stop cleaning when the on-pulse maximum falls below
        the initial off-pulse mean plus ``threshold`` times the off-pulse
        rms.
    :param pbftype: name of the pulse broadening function, passed to
        :func:`~tauclean.kernels.get_kernel` when ``kernel`` is not given.
    :param kernel: propagation kernel to use instead of ``pbftype``.
    :param iter_limit: maximum number of CLEAN iterations.
    :param onpulse_estimator: on-pulse estimator: ``"auto"``, ``"spline"``
        or a user-defined on-pulse bin specification.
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
    :param track_components: record every subtracted component in
        ``component_history`` on the result.
    :param logger: logger to use instead of the module logger.
    :return: the :class:`~tauclean.cleaner.CleanResult` for this ``tau``.
    :raises ValueError: when ``gain`` or ``component_scaling`` is invalid or
        the CLEAN component is degenerate for this ``tau``.

    .. code-block:: python

        import numpy as np
        from tauclean import clean

        rng = np.random.default_rng(0)
        profile = rng.normal(size=256)
        profile[100:110] += 10.0
        result = clean(profile, tau=2.0, period=100.0)
        print(result.niter)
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
