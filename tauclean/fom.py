"""Figures of merit (FOMs) for CLEAN runs and best-tau estimation.

:class:`FigureOfMeritEvaluator` computes the figures of merit of a single
CLEAN run, and :class:`TauSearchAnalyzer` combines them over a grid of trial
scattering times (tau) into a best-tau estimate with an uncertainty.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import norm

from .circular import bin_grid
from .snr import SnrEstimate

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .cleaner import CleanResult


@dataclass(frozen=True)
class FigureOfMeritSet:
    """Figures of merit derived from a single CLEAN run.

    :param consistence: number of profile bins consistent with the off-pulse
        noise (see :meth:`FigureOfMeritEvaluator.consistence`).
    :param positivity: positivity FOM ``f_r`` of the residuals (see
        :meth:`FigureOfMeritEvaluator.positivity`).
    :param skewness: skewness FOM ``gamma`` of the CLEAN components (see
        :meth:`FigureOfMeritEvaluator.skewness`).
    :param total_rms: rms of the final residuals.
    :param initial_off_rms: off-pulse rms of the input profile.
    :param nbins: number of profile bins.
    """

    consistence: int
    positivity: float
    skewness: float
    total_rms: float
    initial_off_rms: float
    nbins: int

    @property
    def combined(self) -> float:
        """Return the mean of the positivity and skewness FOMs (``f_c``)."""
        return (self.positivity + self.skewness) / 2.0

    @property
    def residual_ratio(self) -> float:
        """Return ``total_rms / initial_off_rms`` (the FOM ``r_sigma``)."""
        return self.total_rms / self.initial_off_rms

    @property
    def consistence_fraction(self) -> float:
        """Return ``consistence / nbins`` (the FOM ``r_phi``)."""
        return self.consistence / self.nbins


@dataclass(frozen=True)
class TauEstimate:
    """Selected best tau and uncertainty for a search run.

    :param best_tau: best-estimate scattering time (ms); NaN if no FOM gave
        an estimate.
    :param uncertainty: uncertainty on ``best_tau`` (ms).
    :param snr: peak S/N of the profile, with its trust level (``None`` if
        unavailable).
    :param reliability: plain-language note on how far to trust ``best_tau``
        given the S/N (``None`` if unavailable).
    """

    best_tau: float
    uncertainty: float
    snr: SnrEstimate | None = None
    reliability: str | None = None


@dataclass(frozen=True)
class FigureOfMeritSeries:
    """Search-space values for one FOM across tau trials.

    :param name: short FOM name, e.g. ``"f_r"``; a key of
        :data:`DEFAULT_FOM_WEIGHTS`.
    :param values: FOM value at each trial tau.
    :param label: matplotlib (mathtext) label for plots.
    :param use_jerk: whether the FOM is meant to be searched for its
        3rd-derivative ("jerk") peaks. Informational only: the analysis does
        not read it, and :func:`tauclean.plotting.plot_figures_of_merit`
        keeps its own per-panel setting.
    :param alt_operation: function such as :func:`numpy.argmin` that returns
        the index of the heuristic best tau from ``values``, or ``None`` if
        there is no such fallback.
    """

    name: str
    values: NDArray[np.float64]
    label: str
    use_jerk: bool
    alt_operation: Callable[[NDArray[np.float64]], int] | None


@dataclass(frozen=True)
class FomPeakSearchResult:
    """Outcome of the 3rd-derivative peak search for one FOM series.

    :param tau_estimate: tau estimate (ms) from the series, or ``None`` if
        none could be made.
    :param peak_indices: indices into the tau grid of the derivative peaks.
    :param norm_derivative: absolute derivative normalised to a maximum of
        one, or ``None`` if no derivative was computed.
    :param multi_peak: whether more than one derivative peak was found.
    :param used_heuristic: whether ``tau_estimate`` came from the heuristic
        fallback (``alt_operation``) rather than a derivative peak.
    """

    tau_estimate: float | None
    peak_indices: NDArray[np.intp]
    norm_derivative: NDArray[np.float64] | None
    multi_peak: bool
    used_heuristic: bool


#: Default width, in ln(tau), of the Savitzky-Golay window used to smooth the
#: FOM series before taking its 3rd derivative. A window of 0.4 spans a 49%
#: change in tau. Set in ln(tau) rather than in samples so that the peak
#: search does not depend on how densely the trial taus are sampled.
DEFAULT_SMOOTHING_LN_TAU = 0.4

#: Minimum number of points of the uniform ln(tau) grid onto which a FOM
#: series is resampled for the derivative (more are used for longer series).
MIN_RESAMPLED_POINTS = 241


def _peak_search_grid(
    taus: NDArray[np.float64], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Resample a FOM series onto a uniform grid in ln(tau).

    :param taus: trial taus (ms), in increasing order.
    :param values: FOM value at each trial tau.
    :return: the coordinate of the original grid (ln tau, or tau itself if
        any trial tau is not positive), the uniform coordinate grid and the
        series interpolated onto it.
    """
    coord = np.log(taus) if np.all(taus > 0) else np.asarray(taus, float)
    npts = max(len(values), MIN_RESAMPLED_POINTS)
    uniform = np.linspace(coord[0], coord[-1], npts)
    return coord, uniform, np.interp(uniform, coord, values)


def find_fom_tau_peaks(
    taus: NDArray[np.float64],
    values: NDArray[np.float64],
    *,
    alt_operation: Callable[[NDArray[np.float64]], int] | None = None,
    smoothing_window: float | None = None,
    prominence_bounds: tuple[float | None, float | None] = (0.2, None),
    height_bounds: tuple[float | None, float | None] = (0.05, None),
    polyorder: int = 3,
    deriv_order: int = 3,
    logger: logging.Logger | None = None,
    name: str = "",
) -> FomPeakSearchResult:
    """Locate 3rd-derivative peaks in a FOM series and estimate its best tau.

    This is the single canonical implementation of the smoothing/derivative/
    peak-finding logic used to pick a per-FOM tau estimate; both
    :meth:`TauSearchAnalyzer.estimate_best_tau` and
    :func:`~tauclean.plotting.plot_figures_of_merit` call this function so
    their results stay consistent.

    The series is first resampled onto a uniform grid in ln(tau), then
    smoothed and differentiated with a Savitzky-Golay filter whose window is
    ``smoothing_window`` wide in ln(tau). The result therefore does not
    depend on the number or spacing of the trial taus.

    :param taus: trial taus (ms), in increasing order.
    :param values: FOM value at each trial tau.
    :param alt_operation: heuristic fallback, e.g. :func:`numpy.argmin`,
        returning the index of the chosen tau in ``values``; used when no
        derivative peak is found. ``None`` disables the fallback.
    :param smoothing_window: width of the Savitzky-Golay window, in ln(tau).
        ``None`` uses :data:`DEFAULT_SMOOTHING_LN_TAU`. The window is forced
        to an odd number of samples, larger than ``polyorder`` and no larger
        than the resampled series.
    :param prominence_bounds: ``(min, max)`` prominence of the normalised
        derivative peaks, as for :func:`scipy.signal.find_peaks`.
    :param height_bounds: ``(min, max)`` height of the normalised derivative
        peaks, as for :func:`scipy.signal.find_peaks`.
    :param polyorder: polynomial order of the Savitzky-Golay filter.
    :param deriv_order: derivative order taken by the filter.
    :param logger: logger for warnings; defaults to this module's logger.
    :param name: FOM name, used in log messages.
    :return: the peak search outcome. With one peak the estimate is its tau;
        with several, the tau of the first. With none, or too few points,
        the estimate comes from ``alt_operation`` (or is ``None``). The
        returned ``peak_indices`` are the trial taus nearest the peaks and
        ``norm_derivative`` is the derivative interpolated back onto
        ``taus``; the estimate itself is the peak on the finer grid.
    """
    log = logger or logging.getLogger(__name__)

    if values.size <= polyorder:
        log.warning(
            "Too few FOM points (%d) for derivative-based peak finding for "
            "%s; falling back to heuristic selection.",
            values.size,
            name,
        )
        tau_estimate = None
        if alt_operation is not None:
            tau_estimate = float(np.squeeze(taus[alt_operation(values)]))
        return FomPeakSearchResult(
            tau_estimate, np.array([], dtype=int), None, False, True
        )

    coord, uniform, resampled = _peak_search_grid(taus, values)
    width = (
        DEFAULT_SMOOTHING_LN_TAU
        if smoothing_window is None
        else smoothing_window
    )
    window = round(width / (uniform[1] - uniform[0]))
    window = min(max(window, polyorder + 2), uniform.size)
    if window % 2 == 0:
        window -= 1

    deriv = np.array(
        savgol_filter(
            resampled,
            window_length=window,
            polyorder=polyorder,
            deriv=deriv_order,
        )
    )
    deriv_abs_max = np.abs(deriv).max()
    norm_deriv = (
        np.abs(deriv) / deriv_abs_max
        if deriv_abs_max > 0
        else np.zeros_like(deriv)
    )
    on_grid = np.interp(coord, uniform, norm_deriv)

    peaks, _ = find_peaks(
        norm_deriv, prominence=prominence_bounds, height=height_bounds
    )
    peak_coord = uniform[peaks]
    peak_taus = np.exp(peak_coord) if np.all(taus > 0) else peak_coord
    nearest = np.unique(
        np.abs(coord[None, :] - peak_coord[:, None]).argmin(axis=1)
    ).astype(np.intp)

    if len(peaks) == 1:
        return FomPeakSearchResult(
            float(peak_taus[0]), nearest, on_grid, False, False
        )
    elif len(peaks) > 1:
        log.warning(
            "Multiple peaks in the FOM (%s) derivative. "
            "Using first prominent peak.",
            name,
        )
        return FomPeakSearchResult(
            float(peak_taus[0]), nearest, on_grid, True, False
        )

    log.warning("Unable to find peaks in the FOM (%s) derivative.", name)
    tau_estimate = None
    used_heuristic = False
    if alt_operation is not None:
        log.warning("Resorting to heuristic selection (~ underestimates).")
        tau_estimate = float(np.squeeze(taus[alt_operation(values)]))
        used_heuristic = True
    return FomPeakSearchResult(
        tau_estimate, nearest, on_grid, False, used_heuristic
    )


#: Default threshold, in units of the white-noise expectation of ``f_r``, used
#: to define the over-subtraction onset.
ONSET_K = 3.0

#: Level (in units of the white-noise expectation of ``f_r``) above which the
#: knee fit treats ``f_r`` as saturated and ignores larger trial taus.
ONSET_KTOP = 30.0

#: Nominal weights for combining the per-FOM tau estimates (each in [0, 1]).
#: ``onset`` (over-subtraction onset of ``f_r``) was the most accurate FOM in
#: simulations with gain-scaled CLEAN. ``r_phi`` (fraction of residual points
#: consistent with the off-pulse noise) gets a small weight so that an estimate
#: still exists when the onset is undefined; larger weights bias tau high. The
#: others are available but given zero weight by default. See
#: ``notebooks/fom_revalidation_gain.ipynb``.
DEFAULT_FOM_WEIGHTS = {
    "onset": 1.0,
    "r_phi": 0.1,
    "f_r": 0.0,
    "gamma": 0.0,
    "f_c": 0.0,
    "r_sigma": 0.0,
}

#: Weights used by tauclean before the onset estimator was added.
LEGACY_FOM_WEIGHTS = {
    "onset": 0.0,
    "r_phi": 0.8,
    "f_r": 1.0,
    "gamma": 0.2,
    "f_c": 0.0,
    "r_sigma": 0.5,
}

#: Smallest trial tau worth searching, in profile bins. A scattering tail
#: narrower than this cannot be resolved, and trial taus well below one bin
#: throw the best-tau estimate far off (in simulation, a log grid reaching
#: 0.5 bin or 1 bin often returned ~0.3-0.5 ms for a 1-4 ms truth, whereas
#: grids starting at 1.5 bins or more recovered it). Two bins keeps a margin.
MIN_SEARCH_TAU_BINS = 2.0

#: Default fractional systematic floor added to the nominal uncertainty
#: (about the 5-8% low bias of the onset estimate seen in simulations).
DEFAULT_FRACTIONAL_ERROR_FLOOR = 0.10


def min_search_tau(period: float, nbins: int) -> float:
    """Return the smallest trial tau (ms) worth searching.

    This is :data:`MIN_SEARCH_TAU_BINS` profile bins.

    .. code-block:: python

        from tauclean.fom import min_search_tau

        min_search_tau(period=100.0, nbins=256)  # 0.78125 ms

    :param period: pulse period (ms).
    :param nbins: number of profile bins.
    :return: the minimum trial tau (ms).
    """
    return MIN_SEARCH_TAU_BINS * period / nbins


def positivity_null_expectation(x: float = 1.5, m: float = 1.0) -> float:
    """Return the expected positivity FOM ``f_r`` for white Gaussian noise.

    For a zero-mean Gaussian residual with the same rms as ``off_rms``,
    ``E[f_r] = m * E[z^2 ; z < -x] = m * (x*phi(x) + Q(x))``, where ``phi`` is
    the standard normal density and ``Q`` its upper-tail probability
    (0.261 for ``x=1.5, m=1``).

    :param x: depth of the negative-residual cut, in units of the off-pulse
        rms.
    :param m: positivity scale factor.
    :return: the expected value of ``f_r``.
    """
    return float(m * (x * norm.pdf(x) + norm.sf(x)))


def _threshold_onset(
    taus: NDArray[np.float64],
    f_r: NDArray[np.float64],
    threshold: float,
    log: logging.Logger,
) -> float:
    """Return the interpolated tau where ``f_r`` first exceeds a threshold.

    :param taus: trial taus (ms).
    :param f_r: positivity FOM at each trial tau.
    :param threshold: level of ``f_r`` defining the onset.
    :param log: logger for warnings.
    :return: the onset tau (ms), or NaN if ``f_r`` never exceeds
        ``threshold`` or already does at the first trial tau.
    """
    above = np.flatnonzero(f_r > threshold)  # NaN compares False
    if above.size == 0:
        log.warning(
            "f_r never exceeds the over-subtraction threshold (%.3g); the "
            "search may not extend above the true tau.",
            threshold,
        )
        return float("nan")
    i = int(above[0])
    if i == 0:
        log.warning(
            "f_r already exceeds the over-subtraction threshold (%.3g) at the "
            "smallest trial tau; the search may start above the true tau.",
            threshold,
        )
        return float("nan")
    f0, f1 = f_r[i - 1], f_r[i]
    return float(
        taus[i - 1] + (threshold - f0) / (f1 - f0) * (taus[i] - taus[i - 1])
    )


def _knee_onset(
    taus: NDArray[np.float64],
    f_r: NDArray[np.float64],
    floor: float,
    ktop: float,
    subdivisions: int,
    min_points: int,
    log: logging.Logger,
) -> float:
    """Return the knot of a two-segment linear fit to ``ln f_r`` vs tau.

    :param taus: trial taus (ms).
    :param f_r: positivity FOM at each trial tau.
    :param floor: lower clip applied to ``f_r`` before taking the logarithm.
    :param ktop: level of ``f_r`` above which larger taus are ignored.
    :param subdivisions: knot grid points per trial-tau interval.
    :param min_points: minimum number of trial taus on each side of a knot.
    :param log: logger for warnings.
    :return: the knee tau (ms), or NaN if there are too few points or the
        curve does not steepen.
    """
    n = len(f_r)
    top = np.flatnonzero(f_r > ktop)
    n = min(int(top[0]) + 2, n) if top.size else n
    if n < 2 * min_points + 1:
        log.warning(
            "Too few trial taus below the saturation level of f_r to locate "
            "the over-subtraction knee."
        )
        return float("nan")
    t = taus[:n]
    y = np.log(np.maximum(f_r[:n], floor))
    knots = np.concatenate(
        [
            np.linspace(t[i], t[i + 1], subdivisions, endpoint=False)
            for i in range(min_points - 1, n - min_points)
        ]
    )
    best_sse, best_knot = np.inf, float("nan")
    for knot in knots:
        design = np.column_stack([np.ones(n), t, np.maximum(0.0, t - knot)])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        if coef[2] <= 0:  # the rise must steepen after the knot
            continue
        sse = float(np.sum((design @ coef - y) ** 2))
        if sse < best_sse:
            best_sse, best_knot = sse, float(knot)
    if not np.isfinite(best_knot):
        log.warning("No steepening of f_r found; no over-subtraction knee.")
    return best_knot


def oversubtraction_onset(
    taus: NDArray[np.float64],
    f_r: NDArray[np.float64],
    k: float = ONSET_K,
    x: float = 1.5,
    m: float = 1.0,
    method: str = "knee",
    ktop: float = ONSET_KTOP,
    subdivisions: int = 10,
    min_points: int = 3,
    logger: logging.Logger | None = None,
) -> float:
    """Estimate tau as the point where CLEAN starts to over-subtract.

    Below the true tau ``f_r`` sits near its white-noise expectation
    (:func:`positivity_null_expectation`, ``mu``); above it, CLEAN leaves
    negative holes and ``f_r`` climbs steeply. Two ways of locating that edge:

    ``method="knee"`` (default)
        Fit ``ln f_r`` against tau with a continuous two-segment piecewise
        linear model and return the knot (the point where the curve steepens).
        The fit uses trial taus up to the first where ``f_r > ktop * mu`` (the
        curve flattens at saturation), the floor of the logarithm is
        ``0.05 * mu``, and the knot is searched on a grid of ``subdivisions``
        points per trial interval. Unlike a fixed threshold it still finds the
        edge when ``f_r`` drifts upward before the true tau, which happens at
        large N (low per-bin S/N) and long tau.
    ``method="threshold"``
        The first (interpolated) tau at which ``f_r > k * mu``. Simple, but
        biased high at small tau and low at large N, long tau.

    Both require ``f_r`` to exceed ``k * mu`` somewhere on the grid, i.e. the
    search must extend past the true tau; otherwise NaN is returned (the
    ``threshold`` method also returns NaN if ``f_r`` already exceeds the
    threshold at the smallest trial tau).

    :param taus: trial taus (ms), in increasing order.
    :param f_r: positivity FOM ``f_r`` at each trial tau.
    :param k: onset threshold, in units of ``mu``.
    :param x: depth parameter of ``f_r``, as in
        :func:`positivity_null_expectation`.
    :param m: scale parameter of ``f_r``, as in
        :func:`positivity_null_expectation`.
    :param method: ``"knee"`` or ``"threshold"``.
    :param ktop: saturation level of the knee fit, in units of ``mu``.
    :param subdivisions: knot grid points per trial-tau interval (knee).
    :param min_points: minimum number of trial taus on each side of the knot
        (knee).
    :param logger: logger for warnings; defaults to this module's logger.
    :return: the onset tau (ms), or NaN if it cannot be located.
    :raises ValueError: when ``method`` is not ``"knee"`` or ``"threshold"``.
    """
    log = logger or logging.getLogger(__name__)
    if method not in ("knee", "threshold"):
        raise ValueError(f"Unknown onset method {method!r}")
    taus = np.asarray(taus, dtype=float)
    f_r = np.asarray(f_r, dtype=float)
    mu = positivity_null_expectation(x, m)
    if method == "threshold":
        return _threshold_onset(taus, f_r, k * mu, log)
    if not np.any(f_r > k * mu):
        log.warning(
            "f_r never exceeds the over-subtraction threshold (%.3g); the "
            "search may not extend above the true tau.",
            k * mu,
        )
        return float("nan")
    return _knee_onset(
        taus, f_r, 0.05 * mu, ktop * mu, subdivisions, min_points, log
    )


class FigureOfMeritEvaluator:
    """Evaluate per-run figures of merit.

    :param logger: logger for warnings; defaults to this module's logger.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        """Initialise the evaluator.

        :param logger: logger for warnings; defaults to this module's logger.
        """
        self.logger = logger or logging.getLogger(__name__)

    def consistence(
        self,
        residual: NDArray[np.float64],
        off_rms: float,
        off_mean: float = 0,
        threshold: float = 3.0,
    ) -> int:
        """Count residual bins consistent with the off-pulse noise.

        :param residual: CLEAN residual profile, one value per bin.
        :param off_rms: off-pulse rms.
        :param off_mean: off-pulse mean.
        :param threshold: tolerance, in units of ``off_rms``.
        :return: the number of bins within ``threshold * off_rms`` of
            ``off_mean``.
        """
        consistent_points = abs(residual - off_mean) <= threshold * off_rms
        return int(np.sum(consistent_points.astype(int)))

    def positivity(
        self,
        residual: NDArray[np.float64],
        off_rms: float,
        m: float = 1.0,
        x: float = 1.5,
    ) -> float:
        """Compute the positivity FOM ``f_r`` of the residuals.

        This is ``m / (N * off_rms**2)`` times the sum of the squared
        residuals below ``-x * off_rms``; it measures over-subtraction.

        :param residual: CLEAN residual profile, one value per bin.
        :param off_rms: off-pulse rms.
        :param m: positivity scale factor.
        :param x: depth of the negative-residual cut, in units of
            ``off_rms``.
        :return: the positivity FOM, or NaN (with a warning) if the residuals
            are all zero or ``off_rms`` is zero.
        """
        mask = np.zeros_like(residual)
        mask[residual < -x * off_rms] = 1

        if np.all(residual == 0) or off_rms == 0:
            self.logger.warning(
                "Positivity FOM is undefined (off_rms=%g); setting to NaN.",
                off_rms,
            )
            return np.nan

        return float(
            (m / (len(residual) * off_rms**2)) * np.sum(mask * residual**2)
        )

    def skewness(
        self,
        clean_components: NDArray[np.float64],
        pulsar_period: float = 100.0,
    ) -> float:
        """Compute the skewness FOM ``gamma`` of the CLEAN components.

        The components are treated as a weighted distribution of times on the
        cyclic profile, and its third standardised moment is returned.

        :param clean_components: CLEAN component amplitude in each bin.
        :param pulsar_period: pulse period (ms).
        :return: the skewness, or 0 if there are no components or only one
            non-zero component (undefined).
        """
        if not np.any(clean_components):
            return 0.0

        # The profile is cyclic, so measure each component's offset from the
        # circular mean position, wrapped to [-P/2, P/2). This makes the
        # skewness independent of where the pulse sits in the profile, and
        # equal to the usual linear skewness when no wrapping is involved.
        component_times = bin_grid(len(clean_components), pulsar_period)
        phase = 2 * np.pi * component_times / pulsar_period
        circ_mean = np.arctan2(
            np.sum(clean_components * np.sin(phase)),
            np.sum(clean_components * np.cos(phase)),
        )
        offsets = (phase - circ_mean + np.pi) % (2 * np.pi) - np.pi
        offsets = offsets * pulsar_period / (2 * np.pi)
        moment_1 = np.average(offsets, weights=clean_components)
        moment_2 = np.average(
            (offsets - moment_1) ** 2, weights=clean_components
        )
        moment_3 = np.average(
            (offsets - moment_1) ** 3, weights=clean_components
        )

        if np.count_nonzero(clean_components) == 1:
            self.logger.warning(
                "Clean components skewness is undefined. Setting to 0."
            )
            return 0.0
        return float(moment_3 / (moment_2**1.5))

    def evaluate(
        self,
        residual: NDArray[np.float64],
        clean_components: NDArray[np.float64],
        pulsar_period: float,
        total_rms: float,
        initial_off_rms: float,
        nbins: int,
        off_rms: float,
        off_mean: float = 0.0,
        threshold: float = 3.0,
    ) -> FigureOfMeritSet:
        """Evaluate all per-run figures of merit.

        :param residual: the CLEAN residual profile (as :class:`Cleaner`
            passes it). Both the consistence and the positivity FOM are
            computed from it, so passing the raw profile gives meaningless
            values.
        :param clean_components: CLEAN component amplitude in each bin.
        :param pulsar_period: pulse period (ms).
        :param total_rms: rms of the final residuals.
        :param initial_off_rms: off-pulse rms of the input profile.
        :param nbins: number of profile bins.
        :param off_rms: off-pulse rms used by the consistence and positivity
            FOMs.
        :param off_mean: off-pulse mean for the consistence FOM.
        :param threshold: consistence tolerance, in units of ``off_rms``.
        :return: the figures of merit of the run.
        """
        consistence = self.consistence(
            residual=residual,
            off_rms=off_rms,
            off_mean=off_mean,
            threshold=threshold,
        )
        positivity = self.positivity(residual, off_rms)
        skewness = self.skewness(clean_components, pulsar_period=pulsar_period)
        return FigureOfMeritSet(
            consistence=consistence,
            positivity=positivity,
            skewness=skewness,
            total_rms=total_rms,
            initial_off_rms=initial_off_rms,
            nbins=nbins,
        )


def _local_tau_step(taus: NDArray[np.float64], tau: float) -> float:
    """Return the spacing of the trial-tau grid around ``tau``.

    On a non-uniform grid (e.g. logarithmic) the step differs along the
    grid, so the step of the interval containing ``tau`` is used.

    :param taus: increasing trial scattering times.
    :param tau: scattering time at which to evaluate the grid step.
    :return: the width of the grid interval containing ``tau`` (the nearest
        end interval if ``tau`` lies outside the grid).
    """
    idx = int(np.clip(np.searchsorted(taus, tau), 1, len(taus) - 1))
    return float(taus[idx] - taus[idx - 1])


class TauSearchAnalyzer:
    """Determine the best tau from a sequence of CLEAN results.

    .. code-block:: python

        import numpy as np

        from tauclean import clean
        from tauclean.fom import TauSearchAnalyzer, min_search_tau

        rng = np.random.default_rng(1)
        nbins, period = 256, 100.0
        x = np.arange(nbins) * period / nbins
        profile = np.exp(-0.5 * ((x - 30.0) / 1.5) ** 2)
        profile += rng.normal(0.0, 0.05, nbins)

        taus = np.geomspace(min_search_tau(period, nbins), 10.0, 30)
        results = [clean(profile, tau=t, period=period) for t in taus]
        estimate = TauSearchAnalyzer().estimate_best_tau(results)
        print(estimate.best_tau, estimate.uncertainty)

    :param logger: logger for messages; defaults to this module's logger.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        """Initialise the analyzer.

        :param logger: logger for messages; defaults to this module's logger.
        """
        self.logger = logger or logging.getLogger(__name__)

    def build_series(
        self, results: Sequence[CleanResult]
    ) -> tuple[NDArray[np.float64], list[FigureOfMeritSeries]]:
        """Build the FOM series across a set of trial taus.

        The series are ``f_r`` (positivity), ``gamma`` (skewness), ``f_c``
        (their mean), ``r_sigma`` (residual rms ratio) and ``r_phi``
        (consistent fraction), in that order.

        :param results: CLEAN results, one per trial tau.
        :return: the trial taus (ms) and the FOM series.
        """
        taus = np.array([result.tau for result in results])
        f_r = np.array(
            [result.figures_of_merit.positivity for result in results]
        )
        gamma = np.array(
            [result.figures_of_merit.skewness for result in results]
        )
        f_c = (f_r + gamma) / 2.0
        r_sigma = np.array(
            [result.figures_of_merit.residual_ratio for result in results]
        )
        r_phi = np.array(
            [
                result.figures_of_merit.consistence_fraction
                for result in results
            ]
        )

        return taus, [
            FigureOfMeritSeries("f_r", f_r, r"$f_r$", True, np.argmin),
            FigureOfMeritSeries("gamma", gamma, r"$\Gamma$", True, np.argmin),
            FigureOfMeritSeries(
                "f_c", f_c, r"$f_c = (f_r + \Gamma)/2$", False, None
            ),
            FigureOfMeritSeries(
                "r_sigma",
                r_sigma,
                r"$r_\sigma = \sigma_{\rm offc}/\sigma_{\rm off}$",
                False,
                np.argmin,
            ),
            FigureOfMeritSeries(
                "r_phi",
                r_phi,
                r"$r_\phi=N_f / N_{\rm tot}$",
                False,
                np.argmax,
            ),
        ]

    def _warn_unresolved_taus(self, results: Sequence[CleanResult]) -> None:
        """Warn if the search includes taus below the resolvable minimum.

        :param results: CLEAN results, one per trial tau.
        """
        if not results:
            return
        first = results[0]
        period = getattr(getattr(first, "profile_data", None), "period", None)
        nbins = getattr(first, "nbins", None)
        if period is None or not nbins:
            return  # not enough information to know the bin width
        floor = min_search_tau(period, nbins)
        small = [r.tau for r in results if r.tau < floor]
        if small:
            self.logger.warning(
                "%d of the %d trial taus (down to %g ms) are below %g profile "
                "bins (%g ms); such taus cannot be resolved and can throw the "
                "best-tau estimate far off. Start the search at or above "
                "%g ms.",
                len(small),
                len(results),
                min(small),
                MIN_SEARCH_TAU_BINS,
                floor,
                floor,
            )

    def estimate_best_tau(
        self,
        results: Sequence[CleanResult],
        norm_fom_peak_height: float | None = None,
        norm_fom_peak_prominance: float | None = None,
        smoothing_window: float | None = None,
        fom_weights: dict[str, float] | None = None,
        onset_k: float = ONSET_K,
        onset_method: str = "knee",
        fractional_error_floor: float = DEFAULT_FRACTIONAL_ERROR_FLOOR,
    ) -> TauEstimate:
        """Estimate the best tau as a weighted mean over several FOMs.

        Each figure of merit gives its own tau estimate: the five curves in
        :meth:`build_series` through 3rd-derivative peak finding, and
        ``"onset"`` through :func:`oversubtraction_onset` applied to ``f_r``.
        The estimates are combined with ``fom_weights`` (see
        :data:`DEFAULT_FOM_WEIGHTS`; FOMs not mentioned keep their default
        weight, and a weight of 0 excludes a FOM). FOMs that give no estimate
        are dropped.

        The uncertainty is the weighted standard deviation of the individual
        estimates, the trial-grid step and ``fractional_error_floor`` times the
        best tau, added in quadrature. The floor represents the systematic
        offset of the onset estimator seen in simulation (a few per cent);
        set it to 0 to recover the pure disagreement-plus-grid-step error.

        :param results: CLEAN results, one per trial tau, in increasing tau
            order.
        :param norm_fom_peak_height: upper bound on the height of the
            normalised derivative peaks (``None`` for no bound).
        :param norm_fom_peak_prominance: upper bound on the prominence of
            the normalised derivative peaks (``None`` for no bound).
        :param smoothing_window: Savitzky-Golay window width, in ln(tau);
            see :func:`find_fom_tau_peaks`.
        :param fom_weights: per-FOM weights in [0, 1], overriding
            :data:`DEFAULT_FOM_WEIGHTS`; invalid values are set to 0 with a
            warning and unknown names are ignored with a warning.
        :param onset_k: onset threshold for :func:`oversubtraction_onset`.
        :param onset_method: ``"knee"`` or ``"threshold"``; see
            :func:`oversubtraction_onset`.
        :param fractional_error_floor: fractional systematic floor on the
            uncertainty; see :data:`DEFAULT_FRACTIONAL_ERROR_FLOOR`.
        :return: the best tau and uncertainty (ms), with S/N information
            when the results carry it. Both are NaN if no FOM gave an
            estimate.
        """
        if len(results) < 2:
            self.logger.warning(
                "At least two trial taus are needed to estimate the best tau."
            )
            return self._with_reliability(
                TauEstimate(best_tau=np.nan, uncertainty=np.nan), results
            )
        self._warn_unresolved_taus(results)
        taus, fom_series = self.build_series(results)

        weights_by_name = dict(DEFAULT_FOM_WEIGHTS)
        for key, value in (fom_weights or {}).items():
            if key not in weights_by_name:
                self.logger.warning("Unknown FOM name %r in fom_weights.", key)
                continue
            if not (isinstance(value, (int, float)) and 0 <= value <= 1):
                self.logger.warning(
                    "Weight for FOM=%s is not a number in the range "
                    "0 <= x <= 1! Setting to 0.",
                    key,
                )
                value = 0.0
            weights_by_name[key] = float(value)

        multi_peak_flag = 0
        used_names: list[str] = []
        estimates: list[float] = []

        for series in fom_series:
            if weights_by_name[series.name] <= 0:
                continue
            self.logger.debug(
                "Finding 'best' tau from FOM=%7s via 3rd deriv.", series.name
            )

            result = find_fom_tau_peaks(
                taus,
                series.values,
                alt_operation=series.alt_operation,
                smoothing_window=smoothing_window,
                prominence_bounds=(0.2, norm_fom_peak_prominance),
                height_bounds=(0.05, norm_fom_peak_height),
                logger=self.logger,
                name=series.name,
            )

            if result.multi_peak:
                multi_peak_flag += 1

            if result.tau_estimate is not None:
                used_names.append(series.name)
                estimates.append(result.tau_estimate)
                self.logger.info(
                    "Best tau from metric=%7s is: %.2f ms (wt=%g)",
                    series.name,
                    result.tau_estimate,
                    weights_by_name[series.name],
                )
            else:
                self.logger.debug(
                    "Excluding FOM=%s from further analysis.", series.name
                )

        if weights_by_name["onset"] > 0:
            f_r = next(s.values for s in fom_series if s.name == "f_r")
            onset = oversubtraction_onset(
                taus,
                f_r,
                k=onset_k,
                method=onset_method,
                logger=self.logger,
            )
            if np.isfinite(onset):
                used_names.append("onset")
                estimates.append(onset)
                self.logger.info(
                    "Best tau from metric=%7s is: %.2f ms (wt=%g)",
                    "onset",
                    onset,
                    weights_by_name["onset"],
                )
            else:
                self.logger.debug("Excluding FOM=onset from further analysis.")

        if multi_peak_flag > 0:
            self.logger.info(
                "There were %d FOMs with >1 peaks.",
                multi_peak_flag,
            )

        fom_tau_estimates = np.array(estimates)
        weights = np.array([weights_by_name[name] for name in used_names])
        if fom_tau_estimates.size == 0:
            self.logger.warning(
                "No figure of merit with non-zero weight gave a tau estimate."
            )
            return self._with_reliability(
                TauEstimate(best_tau=np.nan, uncertainty=np.nan), results
            )

        fom_wt_mean_tau = np.average(fom_tau_estimates, weights=weights)
        fom_wt_std_tau = np.sqrt(
            np.average(
                (fom_tau_estimates - fom_wt_mean_tau) ** 2, weights=weights
            )
        )
        d_tau = _local_tau_step(taus, fom_wt_mean_tau)
        wt_err = np.sqrt(
            fom_wt_std_tau**2
            + d_tau**2
            + (fractional_error_floor * fom_wt_mean_tau) ** 2
        )

        self.logger.info(
            "Best overall tau = %.2f +/- %.2f ms  "
            "(weighted mean, weighted error)",
            fom_wt_mean_tau,
            wt_err,
        )
        return self._with_reliability(
            TauEstimate(
                best_tau=float(fom_wt_mean_tau), uncertainty=float(wt_err)
            ),
            results,
        )

    def _with_reliability(
        self, estimate: TauEstimate, results: Sequence[CleanResult]
    ) -> TauEstimate:
        """Attach the profile S/N and a trust note, and log them.

        :param estimate: the tau estimate to annotate.
        :param results: CLEAN results; the first supplies the S/N.
        :return: ``estimate``, with ``snr`` and ``reliability`` set when the
            results carry an S/N.
        """
        snr = getattr(results[0], "snr", None) if len(results) else None
        if snr is None:
            return estimate
        profile = getattr(results[0], "profile_data", None)
        note = snr.note(
            tau=estimate.best_tau,
            bin_width=getattr(profile, "bin_width", None),
            period=getattr(profile, "period", None),
        )
        log = self.logger.info if snr.trusted else self.logger.warning
        log("%s. %s", snr.summary(), note)
        return replace(estimate, snr=snr, reliability=note)
