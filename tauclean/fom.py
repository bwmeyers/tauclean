"""Object-oriented figures-of-merit models and analyzers."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import norm

from .circular import bin_grid
from .snr import SnrEstimate


@dataclass(frozen=True)
class FigureOfMeritSet:
    """Figures of merit derived from a single CLEAN run."""

    consistence: int
    positivity: float
    skewness: float
    total_rms: float
    initial_off_rms: float
    nbins: int

    @property
    def combined(self) -> float:
        return (self.positivity + self.skewness) / 2.0

    @property
    def residual_ratio(self) -> float:
        return self.total_rms / self.initial_off_rms

    @property
    def consistence_fraction(self) -> float:
        return self.consistence / self.nbins


@dataclass(frozen=True)
class TauEstimate:
    """Selected best tau and uncertainty for a search run."""

    best_tau: float
    uncertainty: float
    #: Peak S/N of the profile, with its trust level (None if unavailable).
    snr: SnrEstimate | None = None
    #: Plain-language note on how far to trust ``best_tau`` given the S/N.
    reliability: str | None = None


@dataclass(frozen=True)
class FigureOfMeritSeries:
    """Search-space values for one FOM across tau trials."""

    name: str
    values: np.ndarray
    label: str
    use_jerk: bool
    alt_operation: object | None


@dataclass(frozen=True)
class FomPeakSearchResult:
    """Outcome of the 3rd-derivative peak search for one FOM series."""

    tau_estimate: float | None
    peak_indices: np.ndarray
    norm_derivative: np.ndarray | None
    multi_peak: bool
    used_heuristic: bool


def find_fom_tau_peaks(
    taus: np.ndarray,
    values: np.ndarray,
    *,
    alt_operation=None,
    smoothing_window_size: int | None = None,
    prominence_bounds: tuple[float | None, float | None] = (0.2, None),
    height_bounds: tuple[float | None, float | None] = (0.05, None),
    polyorder: int = 3,
    deriv_order: int = 3,
    logger: logging.Logger | None = None,
    name: str = "",
) -> FomPeakSearchResult:
    """Locate 3rd-derivative peaks in a FOM series and estimate its 'best' tau.

    This is the single canonical implementation of the smoothing/derivative/
    peak-finding logic used to pick a per-FOM tau estimate; both
    ``TauSearchAnalyzer.estimate_best_tau`` and ``plotting.plot_figures_of_merit``
    call this function so their results stay consistent.
    """
    log = logger or logging.getLogger(__name__)

    current_window = smoothing_window_size
    if current_window is None:
        current_window = len(values) // 8
        if current_window <= polyorder:
            current_window = polyorder + 1

    max_window = values.size
    if max_window % 2 == 0:
        max_window -= 1

    if max_window <= polyorder:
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

    current_window = min(current_window, max_window)
    if current_window % 2 == 0:
        current_window -= 1
    if current_window <= polyorder:
        current_window = polyorder + 2
    if current_window > values.size:
        log.error(
            "Smoothing window size (%d) is greater than the number of FOM "
            "values (%d)!",
            current_window,
            values.size,
        )
        current_window = max_window

    deriv = np.array(
        savgol_filter(
            values,
            window_length=current_window,
            polyorder=polyorder,
            deriv=deriv_order,
        )
    )
    deriv_abs_max = np.abs(deriv).max()
    norm_deriv = (
        deriv / deriv_abs_max if deriv_abs_max > 0 else np.zeros_like(deriv)
    )

    pidx, _ = find_peaks(
        np.abs(norm_deriv),
        prominence=prominence_bounds,
        height=height_bounds,
    )

    if len(pidx) == 1:
        return FomPeakSearchResult(
            float(np.squeeze(taus[pidx])),
            pidx,
            np.abs(norm_deriv),
            False,
            False,
        )
    elif len(pidx) > 1:
        log.warning(
            "Multiple peaks in the FOM (%s) derivative. Using first prominent peak.",
            name,
        )
        return FomPeakSearchResult(
            float(np.squeeze(taus[pidx[0]])),
            pidx,
            np.abs(norm_deriv),
            True,
            False,
        )
        # return FomPeakSearchResult(
        #     float(np.mean(taus[pidx[:2]])), pidx, np.abs(norm_deriv), True, False
        # )

    log.warning("Unable to find peaks in the FOM (%s) derivative.", name)
    tau_estimate = None
    used_heuristic = False
    if alt_operation is not None:
        log.warning("Resorting to heuristic selection (~ underestimates).")
        tau_estimate = float(np.squeeze(taus[alt_operation(values)]))
        used_heuristic = True
    return FomPeakSearchResult(
        tau_estimate, pidx, np.abs(norm_deriv), False, used_heuristic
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
    """Smallest trial tau (ms) to search, :data:`MIN_SEARCH_TAU_BINS` bins."""
    return MIN_SEARCH_TAU_BINS * period / nbins


def positivity_null_expectation(x: float = 1.5, m: float = 1.0) -> float:
    """Expected value of the positivity FOM ``f_r`` for pure white Gaussian noise.

    For a zero-mean Gaussian residual with the same rms as ``off_rms``,
    ``E[f_r] = m * E[z^2 ; z < -x] = m * (x*phi(x) + Q(x))``, where ``phi`` is
    the standard normal density and ``Q`` its upper-tail probability
    (0.261 for ``x=1.5, m=1``).
    """
    return float(m * (x * norm.pdf(x) + norm.sf(x)))


def _threshold_onset(taus, f_r, threshold, log):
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
    taus, f_r, floor, ktop, subdivisions, min_points, log
) -> float:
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
    taus: np.ndarray,
    f_r: np.ndarray,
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
    """Evaluate per-run figures of merit."""

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger(__name__)

    def consistence(
        self,
        profile: np.ndarray,
        off_rms: float,
        off_mean: float = 0,
        threshold: float = 3.0,
    ) -> int:
        consistent_points = abs(profile - off_mean) <= threshold * off_rms
        return int(np.sum(consistent_points.astype(int)))

    def positivity(
        self,
        residuals: np.ndarray,
        off_rms: float,
        m: float = 1.0,
        x: float = 1.5,
    ) -> float:
        mask = np.zeros_like(residuals)
        mask[residuals < -x * off_rms] = 1

        if np.all(residuals == 0) or off_rms == 0:
            self.logger.warning(
                "Positivity FOM is undefined (off_rms=%g); setting to NaN.",
                off_rms,
            )
            return np.nan

        return float(
            (m / (len(residuals) * off_rms**2)) * np.sum(mask * residuals**2)
        )

    def skewness(
        self, clean_components: np.ndarray, pulsar_period: float = 100.0
    ) -> float:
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
        profile: np.ndarray,
        clean_components: np.ndarray,
        pulsar_period: float,
        total_rms: float,
        initial_off_rms: float,
        nbins: int,
        off_rms: float,
        off_mean: float = 0.0,
        threshold: float = 3.0,
    ) -> FigureOfMeritSet:
        consistence = self.consistence(
            profile=profile,
            off_rms=off_rms,
            off_mean=off_mean,
            threshold=threshold,
        )
        positivity = self.positivity(profile, off_rms)
        skewness = self.skewness(clean_components, pulsar_period=pulsar_period)
        return FigureOfMeritSet(
            consistence=consistence,
            positivity=positivity,
            skewness=skewness,
            total_rms=total_rms,
            initial_off_rms=initial_off_rms,
            nbins=nbins,
        )


class TauSearchAnalyzer:
    """Determine best tau from a sequence of CLEAN results."""

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger(__name__)

    def build_series(
        self, results
    ) -> tuple[np.ndarray, list[FigureOfMeritSeries]]:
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

    def _warn_unresolved_taus(self, results) -> None:
        """Warn if the search includes taus below the resolvable minimum."""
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
                "best-tau estimate far off. Start the search at or above %g ms.",
                len(small),
                len(results),
                min(small),
                MIN_SEARCH_TAU_BINS,
                floor,
                floor,
            )

    def estimate_best_tau(
        self,
        results,
        norm_fom_peak_height: float | None = None,
        norm_fom_peak_prominance: float | None = None,
        smoothing_window_size: int | None = None,
        fom_weights: dict | None = None,
        onset_k: float = ONSET_K,
        onset_method: str = "knee",
        fractional_error_floor: float = DEFAULT_FRACTIONAL_ERROR_FLOOR,
    ) -> TauEstimate:
        """Weighted-mean best tau from several per-FOM estimates.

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
        offset of the onset estimator seen in simulation (a few per cent); set it
        to 0 to recover the pure disagreement-plus-grid-step error.
        """
        self._warn_unresolved_taus(results)
        taus, fom_series = self.build_series(results)

        weights_by_name = dict(DEFAULT_FOM_WEIGHTS)
        for key, value in (fom_weights or {}).items():
            if key not in weights_by_name:
                self.logger.warning("Unknown FOM name %r in fom_weights.", key)
                continue
            if not (isinstance(value, (int, float)) and 0 <= value <= 1):
                self.logger.warning(
                    "Weight for FOM=%s is not a number in the range 0 <= x <= 1! Setting to 0.",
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
                smoothing_window_size=smoothing_window_size,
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
        d_tau = taus[1] - taus[0]
        wt_err = np.sqrt(
            fom_wt_std_tau**2
            + d_tau**2
            + (fractional_error_floor * fom_wt_mean_tau) ** 2
        )

        self.logger.info(
            "Best overall tau = %.2f +/- %.2f ms  (weighted mean, weighted error)",
            fom_wt_mean_tau,
            wt_err,
        )
        return self._with_reliability(
            TauEstimate(
                best_tau=float(fom_wt_mean_tau), uncertainty=float(wt_err)
            ),
            results,
        )

    def _with_reliability(self, estimate: TauEstimate, results) -> TauEstimate:
        """Attach the profile S/N and a trust note, and log them."""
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
