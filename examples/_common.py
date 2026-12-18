"""Shared set-up for the example scripts in this folder.

Holds the observing set-up, a simulator for a single Gaussian pulse scattered
by a chosen kernel, and a parallel tau search, so that each example script
only has to say what it wants to plot. Import it from a script run in this
folder (``examples/``), e.g. ``from _common import simulate, search``.
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from tauclean.clean_api import clean
from tauclean.cleaner import CleanResult
from tauclean.fom import TauEstimate, TauSearchAnalyzer, min_search_tau
from tauclean.response import (
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
)
from tauclean.response import response_widths as tauclean_response_widths
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
)

#: Profile set-up: 512 bins over a 128 ms period gives dt = 0.25 ms.
NBINS = 512
PERIOD_MS = 128.0
DT_MS = PERIOD_MS / NBINS

#: Intrinsic pulse: one Gaussian, centred a quarter of the way round.
PULSE_CENTRE = NBINS // 4
PULSE_WIDTH = 3.0  # std. dev. in bins

#: Matches the tauclean CLI default iteration limit.
ITER_LIMIT = 100000

#: Observing set-up the instrumental response is derived from (as in the
#: ``simulate`` CLI): a 154.24 MHz, 30.72 MHz, 3072-channel incoherent
#: backend sampling every 100 us, folding a DM of 20 pc cm^-3.
DM = 20.0
FREQ_GHZ = 154.24e-3
BW_GHZ = 30.72e-3
NCHAN = 3072
NATIVE_DT_US = 100.0

#: Trial taus (ms) for the search: one log-spaced grid (about 8% steps) that
#: does not depend on the true tau. It starts at the smallest resolvable tau.
SEARCH_TAUS_MS = np.geomspace(min_search_tau(PERIOD_MS, NBINS), 40.0, 61)


def response_widths() -> dict[str, float]:
    """Return the instrumental response component widths in ms.

    :return: widths keyed ``r_dm_width``, ``r_pb_width``, ``r_av_width`` and
        ``r_pd_width``, derived from the module-level observing set-up.
    """
    return tauclean_response_widths(
        PERIOD_MS,
        NBINS,
        dm=DM,
        freq=FREQ_GHZ,
        bw=BW_GHZ,
        nchan=NCHAN,
        native_dt_us=NATIVE_DT_US,
    )


def simulate(
    tau_ms: float,
    snr: float,
    pbftype: str = "thin",
    seed: int = 12345,
    centres: tuple[int, ...] = (PULSE_CENTRE,),
    widths: tuple[float, ...] = (PULSE_WIDTH,),
    amplitudes: tuple[float, ...] = (1.0,),
    periodic_kernel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate an intrinsic pulse and its noisy, scattered profile.

    :param tau_ms: scattering time, in ms.
    :param snr: nominal signal-to-noise ratio of the observed profile.
    :param pbftype: name of the kernel that scatters the pulse.
    :param seed: seed of the noise generator.
    :param centres: component centres, in bins.
    :param widths: component standard deviations, in bins.
    :param amplitudes: component amplitudes.
    :param periodic_kernel: wrap the scattering tail around the period.
    :return: the intrinsic pulse and the noisy scattered profile.
    """
    intrinsic = create_intrinsic_pulse(
        list(centres), list(widths), list(amplitudes), nbins=NBINS
    )
    _, _, observed = create_scattered_profile(
        intrinsic,
        tau_ms,
        widths=response_widths(),
        pbftype=pbftype,
        period=PERIOD_MS,
        snr=snr,
        periodic_kernel=periodic_kernel,
        rng=np.random.default_rng(seed),
    )
    return intrinsic, observed


def clean_trial(
    profile: np.ndarray,
    tau: float,
    pbftype: str = "thin",
    periodic_kernel: bool = True,
) -> CleanResult:
    """Run CLEAN on a profile for one trial tau.

    :param profile: observed profile.
    :param tau: trial scattering time, in ms.
    :param pbftype: name of the kernel CLEAN assumes.
    :param periodic_kernel: wrap the kernel around the period.
    :return: the CLEAN result for this trial.
    """
    inst_resp, _ = get_instrumental_response(
        profile, PERIOD_MS, **response_widths()
    )
    rest_func = get_restoring_function(
        profile,
        PERIOD_MS,
        instrumental_response_fwhm(PERIOD_MS, **response_widths()),
    )
    return clean(
        profile,
        tau,
        period=PERIOD_MS,
        pbftype=pbftype,
        periodic_kernel=periodic_kernel,
        iter_limit=ITER_LIMIT,
        inst_resp_func=inst_resp,
        rest_func=rest_func,
        onpulse_estimator="spline",
        component_window="onpulse",
    )


def search(
    cases: dict,
    taus: np.ndarray = SEARCH_TAUS_MS,
    processes: int | None = None,
) -> dict[object, tuple[list[CleanResult], TauEstimate]]:
    """Run a tau search for every case, in parallel.

    :param cases: mapping of any hashable key to ``(profile, pbftype)``.
    :param taus: trial taus, in ms, shared by every case.
    :param processes: number of worker processes, or ``None`` for all CPUs.
    :return: for each key, the CLEAN results sorted by tau and the best-tau
        estimate chosen with the default figure-of-merit weights.
    """
    jobs = [
        (key, profile, float(tau), pbftype)
        for key, (profile, pbftype) in cases.items()
        for tau in taus
    ]
    with Pool(processes) as pool:
        outputs = pool.starmap(clean_trial, [(p, t, k) for _, p, t, k in jobs])
    grouped: dict = {}
    for (key, *_), result in zip(jobs, outputs):
        grouped.setdefault(key, []).append(result)
    analyzer = TauSearchAnalyzer()
    found = {}
    for key, results in grouped.items():
        results.sort(key=lambda r: r.tau)
        found[key] = (results, analyzer.estimate_best_tau(results))
    return found


def closest_result(results: list[CleanResult], tau: float) -> CleanResult:
    """Return the trial whose tau is closest to ``tau``.

    :param results: CLEAN results from a search.
    :param tau: the tau to look for, in ms.
    :return: the closest trial.
    """
    return min(results, key=lambda r: abs(r.tau - tau))
