"""Noise estimation strategies and noise statistics objects."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import stats
from scipy.integrate import trapezoid
from scipy.interpolate import BSpline, splrep

from .circular import wrap_indices

#: Cached result of ``SplineWhitenessNoiseEstimator._estimate``: off-pulse
#: bins, on-pulse bins, spline fit, noise rms, baseline and fallback reason.
_EstimateResult = tuple[
    np.ndarray,
    np.ndarray,
    "SplineFit | None",
    "float | None",
    float,
    "str | None",
]


@dataclass
class NoiseStats:
    """Noise summary values for a profile and selected regions.

    :param baseline: baseline (mean off-pulse level) of the profile.
    :param off_rms: rms of the off-pulse region.
    :param on_rms: rms of the on-pulse region.
    :param off_mean: mean of the off-pulse region.
    :param on_mean: mean of the on-pulse region.
    :param total_mean: mean over the whole profile.
    :param total_rms: rms over the whole profile.
    """

    baseline: float
    off_rms: float
    on_rms: float
    off_mean: float
    on_mean: float
    total_mean: float
    total_rms: float


class NoiseEstimator(ABC):
    """Strategy for identifying profile on/off-pulse regions.

    Subclasses implement :meth:`estimate_regions`.
    """

    @abstractmethod
    def estimate_regions(
        self, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return off-pulse and on-pulse bin indices.

        :param samples: profile samples, one value per phase bin.
        :return: tuple ``(off_bins, on_bins)`` of integer bin index arrays.
        """


class AutoWindowNoiseEstimator(NoiseEstimator):
    """Estimate off-pulse region by minimizing the integrated window area.

    A cyclic sliding window is integrated across the profile; the window
    with the smallest integral is taken as the off-pulse region and all
    other bins as on-pulse.

    .. code-block:: python

        import numpy as np
        from tauclean.noise import AutoWindowNoiseEstimator

        profile = np.random.default_rng(0).normal(size=256)
        profile[100:120] += 5.0
        off_bins, on_bins = AutoWindowNoiseEstimator().estimate_regions(
            profile
        )

    :param windowsize: off-pulse window length in bins. Defaults to one
        eighth of the number of profile bins.
    """

    def __init__(self, windowsize: int | None = None) -> None:
        """Initialize the estimator."""
        self.windowsize = windowsize

    def estimate_regions(
        self, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return off-pulse and on-pulse bin indices.

        :param samples: profile samples, one value per phase bin.
        :return: tuple ``(off_bins, on_bins)`` of integer bin index arrays.
        """
        nbins = len(samples)
        bins = np.arange(nbins)
        windowsize = (
            self.windowsize if self.windowsize is not None else nbins // 8
        )

        integral = np.zeros_like(samples)
        for idx in range(nbins):
            win = (
                np.arange(idx - windowsize // 2, idx + windowsize // 2) % nbins
            )
            integral[idx] = trapezoid(samples[win])

        minidx = np.argmin(integral)
        off_bins = (
            np.arange(minidx - windowsize // 2, minidx + windowsize // 2)
            % nbins
        )
        on_bins = bins[np.logical_not(np.isin(bins, off_bins))]
        return off_bins, on_bins


class UserDefinedOnPulseNoiseEstimator(NoiseEstimator):
    """Infer off-pulse bins from user-defined on-pulse range(s).

    The on-pulse region is the union of one or more ``(start, end)`` bin
    ranges (end-exclusive). Profiles are cyclic, so ``start > end`` selects a
    range that wraps through the end of the profile (e.g. ``900 100`` for 1024
    bins covers bins 900-1023 and 0-99). Everything outside the union is
    off-pulse.

    Either pass a single range as ``UserDefinedOnPulseNoiseEstimator(start,
    end)`` or several as ``UserDefinedOnPulseNoiseEstimator(ranges=[(s1, e1),
    (s2, e2)])``.

    .. code-block:: python

        import numpy as np
        from tauclean.noise import UserDefinedOnPulseNoiseEstimator

        est = UserDefinedOnPulseNoiseEstimator(900, 100)
        off_bins, on_bins = est.estimate_regions(np.zeros(1024))

    :param on_start: first on-pulse bin (inclusive) of a single range.
    :param on_end: last on-pulse bin (exclusive) of a single range.
    :param ranges: sequence of ``(start, end)`` on-pulse bin ranges; mutually
        exclusive with ``on_start``/``on_end``.
    :raises ValueError: when both ``ranges`` and ``on_start``/``on_end`` are
        given, when neither a complete single range nor ``ranges`` is given,
        or when ``ranges`` is empty.
    """

    def __init__(
        self,
        on_start: int | None = None,
        on_end: int | None = None,
        ranges: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Initialize the estimator."""
        if ranges is not None:
            if on_start is not None or on_end is not None:
                raise ValueError(
                    "Provide either on_start/on_end or ranges, not both"
                )
            parsed = [(int(start), int(end)) for start, end in ranges]
        elif on_start is not None and on_end is not None:
            parsed = [(int(on_start), int(on_end))]
        else:
            raise ValueError("Both on_start and on_end are required")
        if not parsed:
            raise ValueError("At least one on-pulse range is required")
        self.ranges = parsed

    @property
    def on_start(self) -> int:
        """Return the start bin of the first on-pulse range."""
        return self.ranges[0][0]

    @property
    def on_end(self) -> int:
        """Return the end bin (exclusive) of the first on-pulse range."""
        return self.ranges[0][1]

    @classmethod
    def from_string(
        cls, onpulse_estimator: str
    ) -> UserDefinedOnPulseNoiseEstimator:
        """Parse ``'START END'`` or comma-separated ``'S1 E1,S2 E2'``.

        ``'START-END'`` is accepted as an alternative to ``'START END'``
        within each range.

        .. code-block:: python

            from tauclean.noise import UserDefinedOnPulseNoiseEstimator

            est = UserDefinedOnPulseNoiseEstimator.from_string("10-20,50 60")

        :param onpulse_estimator: on-pulse range specification in bins.
        :return: estimator for the parsed ranges.
        :raises ValueError: when a range is malformed, has non-integer
            bounds, or no range is found.
        """
        ranges = []
        for text in onpulse_estimator.split(","):
            text = text.strip()
            if not text:
                continue
            parts = text.replace("-", " ").split()
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid on-pulse range {text!r} in "
                    f"{onpulse_estimator!r}: expected 'START END'."
                )
            try:
                ranges.append((int(parts[0]), int(parts[1])))
            except ValueError:
                raise ValueError(
                    f"Invalid on-pulse range {text!r} in "
                    f"{onpulse_estimator!r}: bounds must be integers."
                ) from None
        if not ranges:
            raise ValueError(
                f"No on-pulse ranges found in {onpulse_estimator!r}"
            )
        return cls(ranges=ranges)

    def estimate_regions(
        self, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return off-pulse and on-pulse bin indices.

        :param samples: profile samples, one value per phase bin (only its
            length is used).
        :return: tuple ``(off_bins, on_bins)`` of integer bin index arrays.
        """
        nbins = len(samples)
        bins = np.arange(nbins)
        on_bins = np.concatenate(
            [wrap_indices(start, end, nbins) for start, end in self.ranges]
        )
        if len(self.ranges) > 1:
            on_bins = np.unique(on_bins)
        off_bins = bins[np.logical_not(np.isin(bins, on_bins))]
        return off_bins, on_bins


# --------------------------------------------------------------------------
# Spline + whiteness noise estimator
# --------------------------------------------------------------------------
#
# The approach (a periodic smoothing spline whose smoothness is chosen so the
# residuals are as white as possible, with the on-pulse region taken from the
# spline's maxima and flanking minima) follows the profile analysis in
# ``psrutils`` (https://github.com/cplee1/psrutils, Academic Free License 3.0).
# Only the noise estimation and on/off-pulse definition are used here; this is
# an independent numpy/scipy implementation (no statsmodels dependency).


@dataclass
class SplineFit:
    """Result of the whiteness-optimised spline fit to a profile.

    :param model: spline evaluated at the bin positions.
    :param residuals: profile minus ``model``.
    :param sigma: smoothing parameter (noise rms) of the best fit.
    :param noise: rms of the residuals.
    :param score: whiteness score of the best fit (higher is whiter).
    :param trial_sigmas: smoothing parameters searched.
    :param trial_scores: whiteness score for each trial.
    :param bspline: periodic spline over ``[0, nbins]``.
    """

    model: np.ndarray
    residuals: np.ndarray
    sigma: float
    noise: float
    score: float
    trial_sigmas: np.ndarray
    trial_scores: np.ndarray
    bspline: BSpline


def runs_test_pvalue(x: np.ndarray) -> float:
    """Return the two-sided Wald-Wolfowitz runs-test p-value.

    The test is applied to the signs of ``x`` about its mean. A constant
    sign sequence yields 1.

    :param x: samples to test.
    :return: two-sided p-value.
    """
    above = np.asarray(x) > np.mean(x)
    n1 = int(above.sum())
    n0 = above.size - n1
    if n1 == 0 or n0 == 0:
        return 1.0
    runs = 1 + int(np.count_nonzero(above[1:] != above[:-1]))
    n = n0 + n1
    mean = 2.0 * n0 * n1 / n + 1.0
    var = 2.0 * n0 * n1 * (2.0 * n0 * n1 - n) / (n**2 * (n - 1.0))
    if var <= 0:
        return 1.0
    z = (runs - mean) / np.sqrt(var)
    return float(2.0 * stats.norm.sf(abs(z)))


def ljung_box_pvalue(x: np.ndarray, lags: int) -> float:
    """Return the Ljung-Box p-value for autocorrelation of ``x``.

    :param x: samples to test.
    :param lags: number of autocorrelation lags, clipped to
        ``[1, len(x) - 2]``.
    :return: p-value of the Ljung-Box statistic.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    lags = max(1, min(int(lags), n - 2))
    d = x - x.mean()
    denom = float(np.dot(d, d))
    if denom <= 0:
        return 1.0
    acf = np.array([np.dot(d[:-k], d[k:]) for k in range(1, lags + 1)]) / denom
    q = n * (n + 2.0) * float(np.sum(acf**2 / (n - np.arange(1, lags + 1))))
    return float(stats.chi2.sf(q, lags))


def whiteness_score(x: np.ndarray, lags: int = 20) -> float:
    """Return log10 of the product of the runs-test and Ljung-Box p-values.

    The two tests are not independent, so this is a ranking score (larger is
    whiter), not a p-value.

    :param x: samples (for example fit residuals) to score.
    :param lags: number of lags for the Ljung-Box test.
    :return: whiteness score.
    """
    floor = 1e-300
    return float(
        np.log10(max(runs_test_pvalue(x), floor))
        + np.log10(max(ljung_box_pvalue(x, lags), floor))
    )


def _periodic_spline(
    profile: np.ndarray, sigma: float, degree: int
) -> BSpline:
    """Return a periodic smoothing spline through a profile.

    :param profile: profile samples, one per phase bin.
    :param sigma: noise rms setting the smoothing target
        ``len(profile) * sigma**2``.
    :param degree: spline degree.
    :return: periodic spline over ``[0, len(profile)]``.
    """
    nbins = profile.size
    x = np.arange(nbins + 1, dtype=float)
    y = np.append(profile, profile[0])  # close the period exactly
    tck = splrep(x, y, k=degree, s=nbins * sigma**2, per=True)
    return BSpline(*tck, extrapolate="periodic")


def fit_whitest_spline(
    profile: np.ndarray,
    sigma0: float,
    ntrials: int = 40,
    logspan: float = 5.0,
    degree: int = 5,
    lags: int = 20,
) -> SplineFit:
    """Fit a periodic smoothing spline whose residuals are the whitest.

    The smoothing target is ``nbins * sigma**2`` with ``sigma`` searched on a
    log grid over ``[sigma0 / logspan, sigma0 * logspan]``.

    :param profile: profile samples, one per phase bin.
    :param sigma0: central noise rms of the search grid.
    :param ntrials: number of smoothing levels tried.
    :param logspan: factor by which the grid extends either side of
        ``sigma0``.
    :param degree: spline degree.
    :param lags: number of lags for the Ljung-Box test.
    :return: the best fit and the trial scores.
    :raises ValueError: when no spline fit succeeds.
    """
    profile = np.asarray(profile, dtype=float)
    bins = np.arange(profile.size, dtype=float)
    sigmas = np.logspace(
        np.log10(sigma0 / logspan), np.log10(sigma0 * logspan), ntrials
    )
    scores = np.full(ntrials, -np.inf)
    for i, sigma in enumerate(sigmas):
        try:
            resid = profile - _periodic_spline(profile, sigma, degree)(bins)
        except (ValueError, TypeError):
            continue
        scores[i] = whiteness_score(resid, lags)
    if not np.isfinite(scores).any():
        raise ValueError("No spline fit succeeded")
    best = int(np.argmax(scores))
    spline = _periodic_spline(profile, sigmas[best], degree)
    model = spline(bins)
    resid = profile - model
    return SplineFit(
        model=model,
        residuals=resid,
        sigma=float(sigmas[best]),
        noise=float(np.std(resid)),
        score=float(scores[best]),
        trial_sigmas=sigmas,
        trial_scores=scores,
        bspline=spline,
    )


def _circular_runs(mask: np.ndarray) -> list[np.ndarray]:
    """Return the contiguous True runs of a circular boolean mask.

    :param mask: boolean mask treated as cyclic.
    :return: list of index arrays, one per run.
    """
    n = mask.size
    if not mask.any() or mask.all():
        return [np.flatnonzero(mask)] if mask.any() else []
    start = int(np.flatnonzero(~mask)[0])  # begin at a False bin
    rolled = np.roll(mask, -start)
    edges = np.diff(np.concatenate(([0], rolled.astype(int), [0])))
    begins = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(np.arange(b, e) + start) % n for b, e in zip(begins, ends)]


class SplineWhitenessNoiseEstimator(NoiseEstimator):
    """Off/on-pulse regions from a whiteness-optimised periodic spline.

    1. The sliding-window (:class:`AutoWindowNoiseEstimator`) off-pulse window
       gives a starting baseline and noise level.
    2. A periodic smoothing spline is fitted over a log grid of smoothing
       levels around that noise level; the fit with the whitest residuals
       (runs test and Ljung-Box test) is kept.
    3. Spline maxima above ``sigma_cutoff`` times the residual rms are the
       pulse components; the minima flanking them bound the on-pulse region.
       Gaps between on-pulse regions that stay above ``fill_sigma`` times the
       rms are filled. Everything else is off-pulse.

    If no component is found, or too little off-pulse remains (for example a
    profile scattered across the whole period), the sliding-window regions are
    used instead and ``fallback`` records why.

    Diagnostics of the last call are kept on the instance: ``fit``
    (:class:`SplineFit`), ``noise`` (residual rms), ``baseline`` and
    ``fallback`` (``None`` or a short reason).

    .. code-block:: python

        import numpy as np
        from tauclean.noise import SplineWhitenessNoiseEstimator

        x = np.arange(256)
        profile = 10 * np.exp(-0.5 * ((x - 100) / 5) ** 2)
        profile += np.random.default_rng(0).normal(size=256)
        est = SplineWhitenessNoiseEstimator()
        off_bins, on_bins = est.estimate_regions(profile)

    :param windowsize: window length in bins for the initial sliding-window
        estimate. Defaults to one eighth of the number of bins.
    :param sigma_cutoff: spline maxima must exceed the baseline by this many
        residual rms to count as components.
    :param fill_sigma: gaps between on-pulse regions staying above this many
        residual rms are filled.
    :param ntrials: number of smoothing levels tried.
    :param logspan: factor by which the smoothing search extends either side
        of the initial noise level.
    :param degree: spline degree.
    :param lags: number of lags for the Ljung-Box test.
    :param min_off_fraction: minimum off-pulse fraction of the profile
        before falling back to the sliding-window regions.
    :param oversample: oversampling factor of the grid used to locate spline
        extrema.
    :raises ValueError: when ``ntrials`` is below 2 or ``logspan`` is not
        greater than 1.
    """

    _cache: ClassVar[OrderedDict[tuple, _EstimateResult]] = OrderedDict()
    _cache_size: ClassVar[int] = 8

    def __init__(
        self,
        windowsize: int | None = None,
        sigma_cutoff: float = 2.0,
        fill_sigma: float = 1.0,
        ntrials: int = 40,
        logspan: float = 5.0,
        degree: int = 5,
        lags: int = 20,
        min_off_fraction: float = 1.0 / 32.0,
        oversample: int = 8,
    ) -> None:
        """Initialize the estimator."""
        if ntrials < 2:
            raise ValueError("ntrials must be at least 2")
        if logspan <= 1.0:
            raise ValueError("logspan must be greater than 1")
        self.windowsize = windowsize
        self.sigma_cutoff = sigma_cutoff
        self.fill_sigma = fill_sigma
        self.ntrials = ntrials
        self.logspan = logspan
        self.degree = degree
        self.lags = lags
        self.min_off_fraction = min_off_fraction
        self.oversample = oversample
        self.fit: SplineFit | None = None
        self.noise: float | None = None
        self.baseline: float | None = None
        self.fallback: str | None = None

    def _key(self, samples: np.ndarray) -> tuple:
        """Return the cache key for a profile and the current settings.

        :param samples: profile samples.
        :return: hashable key.
        """
        return (
            samples.tobytes(),
            self.windowsize,
            self.sigma_cutoff,
            self.fill_sigma,
            self.ntrials,
            self.logspan,
            self.degree,
            self.lags,
            self.min_off_fraction,
            self.oversample,
        )

    def estimate_regions(
        self, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return off-pulse and on-pulse bin indices.

        Results are cached across instances; diagnostics are stored on the
        instance (``fit``, ``noise``, ``baseline``, ``fallback``).

        :param samples: profile samples, one value per phase bin.
        :return: tuple ``(off_bins, on_bins)`` of integer bin index arrays.
        """
        samples = np.ascontiguousarray(samples, dtype=float)
        key = self._key(samples)
        cache = SplineWhitenessNoiseEstimator._cache
        if key in cache:
            cache.move_to_end(key)
            result = cache[key]
        else:
            result = self._estimate(samples)
            cache[key] = result
            while len(cache) > self._cache_size:
                cache.popitem(last=False)
        (
            off_bins,
            on_bins,
            self.fit,
            self.noise,
            self.baseline,
            self.fallback,
        ) = result
        return off_bins.copy(), on_bins.copy()

    def _fallback(
        self,
        samples: np.ndarray,
        off0: np.ndarray,
        on0: np.ndarray,
        reason: str,
        fit: SplineFit | None = None,
    ) -> _EstimateResult:
        """Return the sliding-window regions with the reason for falling back.

        :param samples: profile samples.
        :param off0: sliding-window off-pulse bins.
        :param on0: sliding-window on-pulse bins.
        :param reason: short description of why the fallback was used.
        :param fit: spline fit, if one was obtained.
        :return: estimate result tuple.
        """
        noise = float(fit.noise) if fit is not None else None
        baseline = float(np.mean(samples[off0]))
        return off0, on0, fit, noise, baseline, reason

    def _estimate(self, samples: np.ndarray) -> _EstimateResult:
        """Compute off/on-pulse regions and diagnostics without caching.

        :param samples: profile samples.
        :return: estimate result tuple of off-pulse bins, on-pulse bins, spline
            fit, noise rms, baseline and fallback reason.
        """
        nbins = samples.size
        off0, on0 = AutoWindowNoiseEstimator(self.windowsize).estimate_regions(
            samples
        )
        sigma0 = float(np.std(samples[off0]))
        baseline = float(np.mean(samples[off0]))
        if nbins < 16 or not np.isfinite(sigma0) or sigma0 <= 0:
            return self._fallback(samples, off0, on0, "degenerate profile")

        try:
            fit = fit_whitest_spline(
                samples,
                sigma0,
                ntrials=self.ntrials,
                logspan=self.logspan,
                degree=self.degree,
                lags=self.lags,
            )
        except ValueError:
            return self._fallback(samples, off0, on0, "spline fit failed")

        # Extrema of the spline on an oversampled grid (periodic).
        nfine = nbins * self.oversample
        xf = np.arange(nfine) * (nbins / nfine)
        yf = fit.bspline(xf)
        d1 = fit.bspline.derivative()(xf)
        nxt = np.roll(d1, -1)
        is_max = (d1 > 0) & (nxt <= 0)
        is_min = (d1 < 0) & (nxt >= 0)
        maxima = np.flatnonzero(is_max)
        minima = np.flatnonzero(is_min)

        level = self.sigma_cutoff * fit.noise
        maxima = maxima[yf[maxima] - baseline > level]
        if maxima.size == 0:
            return self._fallback(
                samples, off0, on0, "no component above cutoff", fit
            )
        if minima.size == 0:
            return self._fallback(
                samples, off0, on0, "no flanking minima", fit
            )

        # On-pulse (fine grid): from the minimum before each maximum to the
        # minimum after it.
        on_fine = np.zeros(nfine, dtype=bool)
        for m in maxima:
            before = minima[np.searchsorted(minima, m) - 1]  # wraps via -1
            after = minima[np.searchsorted(minima, m) % minima.size]
            if before == after:
                on_fine[:] = True
                break
            span = (after - before) % nfine
            on_fine[(before + np.arange(span + 1)) % nfine] = True

        # Fill gaps that still look like signal.
        for gap in _circular_runs(~on_fine):
            if np.min(yf[gap] - baseline) >= self.fill_sigma * fit.noise:
                on_fine[gap] = True

        on_mask = on_fine[(np.arange(nbins) * self.oversample)]
        min_off = max(2, int(np.ceil(self.min_off_fraction * nbins)))
        if nbins - int(on_mask.sum()) < min_off:
            return self._fallback(
                samples, off0, on0, "no off-pulse region", fit
            )

        on_bins = np.flatnonzero(on_mask)
        off_bins = np.flatnonzero(~on_mask)
        return off_bins, on_bins, fit, float(fit.noise), baseline, None
