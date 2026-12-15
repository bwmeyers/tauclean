"""Peak signal-to-noise estimate and a note on how far to trust the result.

The S/N is the peak of the baseline-corrected profile over the rms of the
off-pulse bins, the same definition as the simulated S/N used to validate
tauclean (``docs/validation.rst``). The trust bands below come from that
validation: tau recovery is reliable at S/N of about 50 or higher, marginal
near 20 (biased low, quoted error too small) and fails below that.

The estimate is slightly high at low S/N, because the maximum of a noisy
profile is biased upwards (about 7 % at a true S/N of 50 and 15 % at 10 with
the ``auto`` on/off-pulse estimator), and it is uncertain by roughly 10-15 %
from the finite off-pulse region (a short quiet window can underestimate the
rms and so overestimate the S/N by 25 % or more in unlucky cases). The bands
are expressed in terms of the estimate itself, so neither matters for the
classification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

#: Estimated S/N at or above which tau recovery is reliable (in simulation).
SNR_RELIABLE = 50.0
#: Estimated S/N at or above which recovery is marginal rather than failing.
SNR_MARGINAL = 20.0
#: Smallest tau, in profile bins, covered by the validation (tau/dt >= 16).
MIN_TAU_BINS = 16.0
#: Largest tau, as a fraction of the period, covered by the validation.
MAX_TAU_FRACTION = 0.2

#: Empirical inflation of the 1/sqrt(2 n) error on the off-pulse rms.
_RMS_ERR_FACTOR = 1.4

_LEVEL_NOTES = {
    "reliable": (
        "S/N is high enough for tau recovery to be reliable "
        "(within the validated range)."
    ),
    "marginal": (
        "Marginal S/N: tau is typically biased low by 10-20% and the quoted "
        "uncertainty is too small by roughly 1.5x; treat it as a lower limit."
    ),
    "unreliable": (
        "Low S/N: tau recovery fails in simulation (errors of 50% or more). "
        "Do not rely on this estimate."
    ),
    "unknown": "S/N could not be estimated (zero or undefined off-pulse rms).",
}


@dataclass(frozen=True)
class SnrEstimate:
    """Peak S/N of a profile, its approximate uncertainty and trust level.

    :param snr: peak signal-to-noise ratio.
    :param uncertainty: approximate 1-sigma uncertainty on ``snr``.
    :param level: trust level, one of ``'reliable'``, ``'marginal'``,
        ``'unreliable'`` or ``'unknown'``.

    .. code-block:: python

        from tauclean import SnrEstimate

        est = SnrEstimate(snr=62.0, uncertainty=6.0, level="reliable")
        print(est.summary())
    """

    snr: float
    uncertainty: float
    level: str  # 'reliable', 'marginal', 'unreliable' or 'unknown'

    def summary(self) -> str:
        """Return a one-line description.

        For example ``Peak S/N = 62 +/- 6 (reliable)``.

        :return: the description string.
        """
        if not math.isfinite(self.snr):
            return "Peak S/N undefined (unknown)"
        return (
            f"Peak S/N = {self.snr:.3g} +/- {self.uncertainty:.2g} "
            f"({self.level})"
        )

    def note(
        self,
        tau: float | None = None,
        bin_width: float | None = None,
        period: float | None = None,
    ) -> str:
        """Plain-language note on how far to trust a tau from this profile.

        When ``tau`` is given together with ``bin_width`` and/or ``period``
        (same units as ``tau``) it also warns if tau lies outside the range
        covered by the validation: fewer than 16 profile bins wide, or more
        than 20 % of the period.

        :param tau: scattering time to check against the validated range
            (ms).
        :param bin_width: profile bin width, in the same units as ``tau``.
        :param period: pulse period, in the same units as ``tau``.
        :return: the note text.
        """
        parts = [_LEVEL_NOTES[self.level]]
        if tau is not None and np.isfinite(tau):
            if bin_width and tau / bin_width < MIN_TAU_BINS:
                parts.append(
                    f"tau is only {tau / bin_width:.1f} profile bins wide; "
                    f"below {MIN_TAU_BINS:g} bins it is usually "
                    "overestimated."
                )
            if period and tau / period > MAX_TAU_FRACTION:
                parts.append(
                    f"tau is {100 * tau / period:.0f}% of the period; "
                    f"beyond {100 * MAX_TAU_FRACTION:.0f}% it has not been "
                    "validated."
                )
        return " ".join(parts)

    @property
    def trusted(self) -> bool:
        """Return whether the S/N band is ``'reliable'``."""
        return self.level == "reliable"


def classify_snr(snr: float) -> str:
    """Classify an estimated peak S/N into a trust level.

    :param snr: estimated peak S/N.
    :return: ``'reliable'`` at or above :data:`SNR_RELIABLE`,
        ``'marginal'`` at or above :data:`SNR_MARGINAL`, ``'unreliable'``
        below that, or ``'unknown'`` when ``snr`` is not finite.
    """
    if not math.isfinite(snr):
        return "unknown"
    if snr >= SNR_RELIABLE:
        return "reliable"
    if snr >= SNR_MARGINAL:
        return "marginal"
    return "unreliable"


def estimate_snr(
    baseline_corrected: NDArray[np.float64], off_rms: float, n_off: int
) -> SnrEstimate:
    """Estimate the peak S/N from a baseline-corrected profile.

    The uncertainty combines the finite off-pulse sample (relative error
    ``1.4/sqrt(2 n_off)`` on the rms; the factor 1.4 is empirical, from the
    scatter of the estimate on simulated profiles) and the noise on the
    peak bin itself.

    :param baseline_corrected: profile with the baseline removed.
    :param off_rms: rms of the off-pulse bins, in the profile's units.
    :param n_off: number of off-pulse bins used for ``off_rms``.
    :return: the estimate; ``level`` is ``'unknown'`` when ``off_rms`` is not
        finite and positive.

    .. code-block:: python

        import numpy as np
        from tauclean import estimate_snr

        profile = np.zeros(256)
        profile[100] = 80.0
        est = estimate_snr(profile, off_rms=1.0, n_off=200)
        print(est.level)
    """
    if not (np.isfinite(off_rms) and off_rms > 0):
        return SnrEstimate(float("nan"), float("nan"), "unknown")
    snr = float(np.max(baseline_corrected) / off_rms)
    if snr <= 0 or n_off < 1:
        return SnrEstimate(snr, float("nan"), classify_snr(snr))
    err = float(math.sqrt(_RMS_ERR_FACTOR**2 * snr**2 / (2.0 * n_off) + 1.0))
    return SnrEstimate(snr, err, classify_snr(snr))
