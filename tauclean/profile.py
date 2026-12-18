"""Profile domain object with owned noise and region properties."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .noise import NoiseEstimator, NoiseStats


@dataclass
class ProfileData:
    """Hold a pulse profile together with its region and noise state.

    The on/off-pulse regions, baseline and noise statistics are filled in by
    :meth:`initialize_noise`.

    :param samples: the profile intensities, one value per phase bin.
    :param period: pulse period (ms).
    :param off_bins: indices of the off-pulse bins (set by
        :meth:`initialize_noise`).
    :param on_bins: indices of the on-pulse bins (set by
        :meth:`initialize_noise`).
    :param baseline_corrected: ``samples`` minus the off-pulse mean (set by
        :meth:`initialize_noise`).
    :param initial_noise: noise statistics of the baseline-corrected
        profile.
    :param current_noise: noise statistics of the most recent residual.

    .. code-block:: python

        import numpy as np
        from tauclean import ProfileData
        from tauclean.noise import AutoWindowNoiseEstimator

        rng = np.random.default_rng(1)
        samples = rng.normal(size=512)
        samples[100:140] += 20.0
        prof = ProfileData(samples=samples, period=100.0)
        prof.initialize_noise(AutoWindowNoiseEstimator())
        print(prof.nbins, prof.bin_width)
    """

    samples: NDArray[np.float64]
    period: float
    off_bins: NDArray[np.intp] | None = None
    on_bins: NDArray[np.intp] | None = None
    baseline_corrected: NDArray[np.float64] | None = None
    initial_noise: NoiseStats | None = None
    current_noise: NoiseStats | None = None
    _baseline: float = field(default=0.0, init=False, repr=False)

    @property
    def nbins(self) -> int:
        """Return the number of profile bins."""
        return self.samples.size

    @property
    def bin_width(self) -> float:
        """Return the width of one profile bin (ms)."""
        return self.period / self.nbins

    @property
    def baseline(self) -> float:
        """Return the off-pulse mean removed from the profile."""
        return self._baseline

    def initialize_noise(self, estimator: NoiseEstimator) -> None:
        """Estimate regions, remove baseline, and compute initial noise.

        :param estimator: noise estimator used to split the profile into
            off- and on-pulse bins.
        """
        off_bins, on_bins = estimator.estimate_regions(self.samples)
        self.off_bins = off_bins
        self.on_bins = on_bins

        self._baseline = float(np.mean(self.samples[off_bins]))
        self.baseline_corrected = self.samples - self._baseline
        stats = self._compute_stats(self.baseline_corrected)
        self.initial_noise = stats
        self.current_noise = stats

    def update_noise(self, residual: NDArray[np.float64]) -> NoiseStats:
        """Update current noise values using the latest residual.

        :param residual: the residual profile, one value per bin.
        :return: the new noise statistics (also stored on
            ``current_noise``).
        :raises ValueError: when the off- or on-pulse bins are not
            initialised.
        """
        stats = self._compute_stats(residual)
        self.current_noise = stats
        return stats

    def off_pulse(
        self, arr: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        """Return the off-pulse samples of a profile.

        :param arr: profile to select from. Defaults to
            ``baseline_corrected``.
        :return: the values of ``arr`` at the off-pulse bins.
        :raises ValueError: when the off-pulse bins (or, if ``arr`` is not
            given, the baseline-corrected profile) are not initialised.
        """
        data = self._resolve_data(arr)
        return data[self._require_off_bins()]

    def on_pulse(
        self, arr: NDArray[np.float64] | None = None
    ) -> NDArray[np.float64]:
        """Return the on-pulse samples of a profile.

        :param arr: profile to select from. Defaults to
            ``baseline_corrected``.
        :return: the values of ``arr`` at the on-pulse bins.
        :raises ValueError: when the on-pulse bins (or, if ``arr`` is not
            given, the baseline-corrected profile) are not initialised.
        """
        data = self._resolve_data(arr)
        return data[self._require_on_bins()]

    def _compute_stats(self, arr: NDArray[np.float64]) -> NoiseStats:
        """Compute noise statistics of a profile over the stored regions.

        :param arr: profile, one value per bin.
        :return: the off-pulse, on-pulse and total mean and rms.
        :raises ValueError: when the off- or on-pulse bins are not
            initialised.
        """
        off = arr[self._require_off_bins()]
        on = arr[self._require_on_bins()]
        return NoiseStats(
            baseline=self._baseline,
            off_rms=float(np.std(off)),
            on_rms=float(np.std(on)),
            off_mean=float(np.mean(off)),
            on_mean=float(np.mean(on)),
            total_mean=float(np.mean(arr)),
            total_rms=float(np.std(arr)),
        )

    def _resolve_data(
        self, arr: NDArray[np.float64] | None
    ) -> NDArray[np.float64]:
        """Return ``arr``, or the baseline-corrected profile if ``None``.

        :param arr: explicit profile, or ``None``.
        :return: the profile to operate on.
        :raises ValueError: when ``arr`` is ``None`` and the
            baseline-corrected profile is not initialised.
        """
        if arr is not None:
            return arr
        if self.baseline_corrected is None:
            raise ValueError("Baseline-corrected profile is not initialized")
        return self.baseline_corrected

    def _require_off_bins(self) -> NDArray[np.intp]:
        """Return the off-pulse bins.

        :return: indices of the off-pulse bins.
        :raises ValueError: when they are not initialised.
        """
        if self.off_bins is None:
            raise ValueError("Off-pulse bins are not initialized")
        return self.off_bins

    def _require_on_bins(self) -> NDArray[np.intp]:
        """Return the on-pulse bins.

        :return: indices of the on-pulse bins.
        :raises ValueError: when they are not initialised.
        """
        if self.on_bins is None:
            raise ValueError("On-pulse bins are not initialized")
        return self.on_bins
