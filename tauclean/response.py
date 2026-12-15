"""Shared signal and instrumental response helpers.

Builds the instrumental response function from boxcar elements (DM
smearing, profile bin width, backend and post-detection averaging) and the
Gaussian restoring function used to reconstruct the intrinsic pulse shape.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from .circular import center_to_origin, circ_convolve

logger = logging.getLogger(__name__)

#: Order matches the r_dm_width/r_pb_width/r_av_width/r_pd_width arguments of
#: get_instrumental_response().
_RESPONSE_ELEMENT_LABELS = (
    "DM smearing",
    "Profile bin width",
    "Backend sampling",
    "Post-detection filtering",
)

#: Above this fraction of the pulse period, a boxcar element is wide enough
#: that its contribution is likely unphysical (a pulsar profile is periodic,
#: so smearing comparable to a full period doesn't have a clean
#: interpretation).
_WIDTH_PERIOD_WARN_FRACTION = 0.5


@dataclass(frozen=True)
class ResponseComponent:
    """A single named contribution to the instrumental response function.

    :param label: human-readable name of the contribution (e.g. "DM
        smearing").
    :param width: boxcar width of the contribution, in ms.
    :param response: unit-area response of this contribution alone, sampled
        on the same time grid as the total response and centred on bin
        ``size // 2``.
    """

    label: str
    width: float
    response: np.ndarray


_UPSCALE_FACTOR = 10
_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def _fwhm_to_sigma(fwhm: float) -> float:
    """Convert a full width at half maximum to Gaussian sigma.

    :param fwhm: full width at half maximum, in any unit.
    :return: the equivalent Gaussian standard deviation, in the same unit.
    """
    return fwhm / _FWHM_PER_SIGMA


def response_fwhm(response: np.ndarray, pulse_period: float) -> float:
    """Measure the full width at half maximum of a sampled response.

    ``response`` is periodic and may peak anywhere (the output of
    :func:`get_instrumental_response` is centred on ``size // 2``). The
    half-maximum crossings either side of the peak are located by linear
    interpolation between samples, walking outwards with wrap-around.

    :param response: the periodic response, one period sampled uniformly.
    :param pulse_period: the pulse period, in ms.
    :return: the full width at half maximum, in ms.
    :raises ValueError: when the response has no finite positive peak.

    .. code-block:: python

        import numpy as np
        from tauclean.response import response_fwhm

        box = np.zeros(100)
        box[45:55] = 1.0
        response_fwhm(box, pulse_period=100.0)  # about 10 ms
    """
    response = np.asarray(response, dtype=float)
    n = response.size
    peak_idx = int(np.argmax(response))
    peak = response[peak_idx]
    if n < 2 or not np.isfinite(peak) or peak <= 0:
        raise ValueError("Response must have a finite positive peak.")
    half = 0.5 * peak
    rolled = np.roll(response, n // 2 - peak_idx)
    centre = n // 2

    def _crossing(step: int) -> float:
        """Find the half-maximum crossing distance (bins) in one direction.

        :param step: ``-1`` to walk left of the peak or ``+1`` to walk right.
        :return: the distance from the peak to the crossing, in bins.
        """
        i = centre
        for _ in range(n // 2):
            nxt = i + step
            if not 0 <= nxt < n:
                break
            if rolled[nxt] < half:
                frac = (rolled[i] - half) / (rolled[i] - rolled[nxt])
                return abs(i - centre) + frac
            i = nxt
        return float(n // 2)

    width_bins = _crossing(-1) + _crossing(+1)
    return width_bins * pulse_period / n


def gaussian(x: np.ndarray, mu: float = 0, sigma: float = 1) -> np.ndarray:
    """Calculate a unit-area Gaussian shape over ``x``.

    :param x: the coordinates at which to evaluate the Gaussian.
    :param mu: the centre of the Gaussian, in the units of ``x``.
    :param sigma: the standard deviation, in the units of ``x``.
    :return: the Gaussian evaluated at ``x``.
    """
    amp = 1.0 / (np.sqrt(2 * np.pi) * sigma)
    return amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def dm_delay(dm: float, lo: float, hi: float) -> float:
    """Calculate the dispersion delay between two frequencies.

    :param dm: the dispersion measure, in pc cm^-3.
    :param lo: the lower frequency, in GHz.
    :param hi: the higher frequency, in GHz.
    :return: the delay of ``lo`` relative to ``hi``, in ms.
    """
    k = 4.148808
    return k * dm * (lo ** (-2) - hi ** (-2))


def channel_dm_smear(dm: float, freq: float, bw: float, nchan: int) -> float:
    """Calculate the dispersive smearing across the lowest channel.

    ``freq`` is the centre frequency of the whole band and ``bw`` its total
    bandwidth, split into ``nchan`` equal channels. The lowest channel spans
    ``freq - bw/2`` to ``freq - bw/2 + bw/nchan`` and has the worst
    smearing.

    :param dm: the dispersion measure, in pc cm^-3.
    :param freq: the centre frequency of the whole band, in GHz.
    :param bw: the total bandwidth, in GHz.
    :param nchan: the number of equal-width frequency channels.
    :return: the smearing across the lowest channel, in ms.
    """
    chan_bw = bw / nchan
    lo = freq - bw / 2
    return dm_delay(dm, lo, lo + chan_bw)


def response_widths(
    period: float,
    nbins: int,
    dm: float = 0.0,
    freq: float = 1.4,
    bw: float = 0.256,
    nchan: int = 1024,
    native_dt_us: float = 0.0,
    post_dt_us: float = 0.0,
    coherent: bool = False,
) -> dict[str, float]:
    """Derive the instrumental response component widths, in ms.

    The returned keys match the width arguments of
    :func:`get_instrumental_response`, so the result can be passed as
    ``get_instrumental_response(profile, period, **widths)``.

    * ``r_dm_width``: dispersive smearing across the lowest channel, from
      ``dm``, ``freq``, ``bw`` and ``nchan``. Zero if ``coherent``, since
      coherent dedispersion removes intra-channel smearing.
    * ``r_pb_width``: folded profile bin width, ``period / nbins``.
    * ``r_av_width``: backend time averaging before folding (``native_dt_us``,
      microseconds).
    * ``r_pd_width``: any additional post-detection averaging
      (``post_dt_us``, microseconds).

    :param period: the pulse period, in ms.
    :param nbins: the number of bins in the folded profile.
    :param dm: the dispersion measure, in pc cm^-3.
    :param freq: the centre frequency of the band, in GHz.
    :param bw: the total bandwidth, in GHz.
    :param nchan: the number of frequency channels across ``bw``.
    :param native_dt_us: the backend time averaging before folding, in
        microseconds.
    :param post_dt_us: any additional post-detection averaging, in
        microseconds.
    :param coherent: whether coherent dedispersion was used, which removes
        intra-channel DM smearing.
    :return: a mapping with keys ``r_dm_width``, ``r_pb_width``,
        ``r_av_width`` and ``r_pd_width``, each a width in ms.
    :raises ValueError: when an input is non-finite or a width would be
        negative, when ``period`` or ``nbins`` is not positive, or when the
        band does not lie above 0 GHz.

    .. code-block:: python

        from tauclean.response import response_widths

        widths = response_widths(period=100.0, nbins=256, dm=50.0)
        sorted(widths)
        # ['r_av_width', 'r_dm_width', 'r_pb_width', 'r_pd_width']
    """
    for name, value in (
        ("period", period),
        ("dm", dm),
        ("freq", freq),
        ("bw", bw),
        ("native_dt_us", native_dt_us),
        ("post_dt_us", post_dt_us),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")
    if period <= 0 or nbins <= 0:
        raise ValueError("period and nbins must be positive")
    if native_dt_us < 0 or post_dt_us < 0:
        raise ValueError("native_dt_us and post_dt_us must be >= 0")
    if dm < 0:
        raise ValueError("dm must be >= 0")

    if coherent:
        dm_width = 0.0
    else:
        if bw <= 0 or nchan <= 0 or freq - bw / 2 <= 0:
            raise ValueError(
                "freq, bw and nchan must describe a band above 0 GHz"
            )
        dm_width = channel_dm_smear(dm, freq, bw, nchan)
    return {
        "r_dm_width": float(dm_width),
        "r_pb_width": float(period / nbins),
        "r_av_width": float(native_dt_us) / 1000.0,
        "r_pd_width": float(post_dt_us) / 1000.0,
    }


def get_instrumental_response(
    profile: np.ndarray,
    pulse_period: float,
    r_dm_width: float,
    r_pb_width: float,
    r_av_width: float,
    r_pd_width: float,
    fast: bool = False,
    return_components: bool = False,
) -> (
    tuple[np.ndarray, float]
    | tuple[np.ndarray, float, list[ResponseComponent]]
):
    """Compute the instrumental response function.

    The response is the circular convolution of one boxcar per non-zero
    width, normalised to unit area.

    If ``return_components`` is True, a third value is returned: a list of
    :class:`ResponseComponent` objects, one per named contribution with a
    non-zero width (e.g. DM smearing, profile bin width), decimated onto the
    same time grid as the returned response. This is intended for
    visualising how each element shapes the total response - see
    :func:`tauclean.plotting.plot_instrumental_response`.

    The profile is cyclic, so boxcars are built with wrapped indices and
    combined by circular convolution. The returned arrays are centred on bin
    ``len(profile) // 2``; use :func:`tauclean.circular.center_to_origin` to
    move the zero lag to index 0 before circularly convolving with a profile.

    :param profile: the pulse profile; only its length (and, with ``fast``,
        its peak position) is used.
    :param pulse_period: the pulse period, in ms.
    :param r_dm_width: the DM smearing boxcar width, in ms.
    :param r_pb_width: the profile bin boxcar width, in ms.
    :param r_av_width: the backend sampling boxcar width, in ms.
    :param r_pd_width: the post-detection filtering boxcar width, in ms.
    :param fast: if True, skip the construction and return a delta function
        at the profile peak, with width ``pulse_period / len(profile)``.
    :param return_components: if True, also return the per-element
        :class:`ResponseComponent` list (empty when ``fast`` is True).
    :return: a tuple ``(response, width)`` where ``response`` is the
        unit-area response sampled at the profile bins and ``width`` is its
        equivalent width (area / peak), in ms. With ``return_components``, a
        third element holds the list of :class:`ResponseComponent`.
    :raises ValueError: when a width is non-finite, or when no width is
        greater than zero.

    .. code-block:: python

        import numpy as np
        from tauclean.response import (
            get_instrumental_response,
            response_widths,
        )

        profile = np.zeros(256)
        widths = response_widths(period=100.0, nbins=256, dm=50.0)
        response, width = get_instrumental_response(profile, 100.0, **widths)
    """
    if fast:
        decimated_resp = np.zeros_like(profile)
        decimated_resp[np.argmax(profile)] = 1
        resp_width = pulse_period / len(profile)
        if return_components:
            return decimated_resp, resp_width, []
        return decimated_resp, resp_width

    raw_elements = np.array(
        [r_dm_width, r_pb_width, r_av_width, r_pd_width], dtype=float
    )
    if not np.all(np.isfinite(raw_elements)):
        raise ValueError("All instrumental response widths must be finite.")

    named_elements = [
        (label, width)
        for label, width in zip(_RESPONSE_ELEMENT_LABELS, raw_elements)
        if width > 0
    ]
    if not named_elements:
        raise ValueError(
            "At least one instrumental response width must be > 0."
        )

    elements = [width for _, width in named_elements]
    logger.debug("Restoring elements = %s ms", elements)
    for label, element in named_elements:
        if element >= pulse_period:
            logger.warning(
                "%s width (%g ms) is >= the pulse period (%g ms); its "
                "contribution will be truncated to span the full period, "
                "which is likely unphysical.",
                label,
                element,
                pulse_period,
            )
        elif element >= _WIDTH_PERIOD_WARN_FRACTION * pulse_period:
            logger.warning(
                "%s width (%g ms) is comparable to the pulse period (%g ms); "
                "the resulting response may be unreliable.",
                label,
                element,
                pulse_period,
            )
    narrowest_element = min(elements)
    oversamp_nbins = int(_UPSCALE_FACTOR * (pulse_period / narrowest_element))
    oversamp_dt = pulse_period / oversamp_nbins
    logger.debug("Upsampled nbins=%s & dt=%sms", oversamp_nbins, oversamp_dt)

    raw_contributions = []
    response = None
    for label, element in named_elements:
        width_bins = min(
            oversamp_nbins, max(1, int(np.round(element / oversamp_dt)))
        )
        contribution = np.zeros(oversamp_nbins)
        first = -(width_bins // 2)
        contribution[np.arange(first, first + width_bins) % oversamp_nbins] = 1
        raw_contributions.append((label, element, contribution))
        if response is None:
            response = contribution
        else:
            response = circ_convolve(response, contribution)

    response = response / response.sum()
    oversampled_x = np.linspace(
        0, pulse_period, oversamp_nbins, endpoint=False
    )
    original_x = np.linspace(0, pulse_period, profile.size, endpoint=False)

    def _decimate(origin_centred: np.ndarray) -> np.ndarray:
        """Decimate an origin-centred response onto the profile grid.

        :param origin_centred: response on the oversampled grid with its zero
            lag at index 0.
        :return: the response on the profile grid, centred on bin
            ``profile.size // 2``.
        """
        # Close the cycle so interpolation near the end wraps to bin 0.
        xs = np.append(oversampled_x, pulse_period)
        ys = np.append(origin_centred, origin_centred[0])
        out = PchipInterpolator(xs, ys)(original_x)
        out = np.nan_to_num(out, nan=0, posinf=0, neginf=0)
        return np.roll(out, profile.size // 2)

    decimated_resp = _decimate(response)
    decimated_resp = decimated_resp / trapezoid(
        y=decimated_resp, dx=pulse_period / profile.size
    )
    resp_width = trapezoid(dx=oversamp_dt, y=response) / response.max()

    if return_components:
        dt = pulse_period / profile.size
        components = []
        for label, element, contribution in raw_contributions:
            if contribution.sum() > 0:
                contribution = contribution / contribution.sum()
            decimated_comp = _decimate(contribution)
            area = trapezoid(y=decimated_comp, dx=dt)
            if area > 0:
                decimated_comp = decimated_comp / area
            components.append(
                ResponseComponent(
                    label=label, width=element, response=decimated_comp
                )
            )
        return decimated_resp, resp_width, components

    return decimated_resp, resp_width


def instrumental_response_fwhm(
    pulse_period: float,
    r_dm_width: float,
    r_pb_width: float,
    r_av_width: float,
    r_pd_width: float,
) -> float:
    """Measure the FWHM of the response built from boxcar elements.

    Measured on the finely oversampled response (the same construction as
    :func:`get_instrumental_response`) rather than the bin-sampled output,
    since sampling at the profile bin width biases the half-maximum
    crossings when the response is only a few bins wide.

    :param pulse_period: the pulse period, in ms.
    :param r_dm_width: the DM smearing boxcar width, in ms.
    :param r_pb_width: the profile bin boxcar width, in ms.
    :param r_av_width: the backend sampling boxcar width, in ms.
    :param r_pd_width: the post-detection filtering boxcar width, in ms.
    :return: the full width at half maximum of the response, in ms.
    :raises ValueError: when a width is non-finite or negative, or when no
        width is greater than zero.

    .. code-block:: python

        from tauclean.response import (
            instrumental_response_fwhm,
            response_widths,
        )

        widths = response_widths(period=100.0, nbins=256, dm=50.0)
        fwhm = instrumental_response_fwhm(100.0, **widths)
    """
    widths = np.array(
        [r_dm_width, r_pb_width, r_av_width, r_pd_width], dtype=float
    )
    if not np.all(np.isfinite(widths)) or np.any(widths < 0):
        raise ValueError("Response widths must be finite and >= 0.")
    widths = widths[widths > 0]
    if widths.size == 0:
        raise ValueError(
            "At least one instrumental response width must be > 0."
        )
    nbins = int(_UPSCALE_FACTOR * (pulse_period / widths.min()))
    dt = pulse_period / nbins
    response = None
    for width in widths:
        n = min(nbins, max(1, int(np.round(width / dt))))
        box = np.zeros(nbins)
        box[np.arange(-(n // 2), -(n // 2) + n) % nbins] = 1
        response = box if response is None else circ_convolve(response, box)
    return response_fwhm(response, pulse_period)


def get_restoring_function(
    profile: np.ndarray,
    pulse_period: float,
    inst_resp_fwhm: float,
) -> np.ndarray:
    """Generate the restoring function for pulse shape reconstruction.

    As in classic CLEAN, the restoring function is a Gaussian whose full
    width at half maximum equals that of the resolution being retained, here
    the instrumental response (see :func:`response_fwhm`). The FWHM is
    floored at the profile's native bin width, since a restoring function
    narrower than one bin cannot meaningfully smooth the per-bin CLEAN
    components and produces a jagged reconstruction.

    The Gaussian is summed over neighbouring periods so its tails wrap around
    the cycle, and normalised to unit area.

    :param profile: the pulse profile; only its length is used.
    :param pulse_period: the pulse period, in ms.
    :param inst_resp_fwhm: the FWHM of the instrumental response, in ms, for
        example from :func:`instrumental_response_fwhm`.
    :return: the restoring function sampled at the profile bins, centred on
        bin ``len(profile) // 2``.
    :raises ValueError: when ``inst_resp_fwhm`` is not finite and positive,
        or the normalisation area is invalid.

    .. code-block:: python

        import numpy as np
        from tauclean.response import get_restoring_function

        profile = np.zeros(256)
        rest = get_restoring_function(profile, 100.0, inst_resp_fwhm=1.5)
    """
    inst_resp_width = inst_resp_fwhm
    if not np.isfinite(inst_resp_width) or inst_resp_width <= 0:
        raise ValueError("Instrumental response width must be finite and > 0.")

    bin_width = pulse_period / len(profile)
    if inst_resp_width < bin_width:
        logger.debug(
            "Restoring function width (%g ms) is narrower than the profile "
            "bin width (%g ms); flooring to the bin width.",
            inst_resp_width,
            bin_width,
        )
        inst_resp_width = bin_width

    upfact = 10
    nbins = upfact * len(profile)
    # Time axis whose every ``upfact``-th sample is a bin centre, with zero at
    # bin ``len(profile) // 2`` (where ``reconstruct`` expects the peak). For
    # an odd number of bins this differs from a symmetric span of the period,
    # which would put the peak half a bin off a sample and make the peak
    # location depend on rounding.
    bin_width_ms = pulse_period / len(profile)
    x = bin_width_ms * (np.arange(nbins) / upfact - len(profile) // 2)
    sigma = _fwhm_to_sigma(inst_resp_width)
    # Sum neighbouring periods so the Gaussian tails wrap around the cycle.
    rest_func = sum(
        gaussian(x, mu=k * pulse_period, sigma=sigma) for k in (-1, 0, 1)
    )
    decimated = rest_func[::upfact]
    dt = pulse_period / len(profile)
    area = trapezoid(y=decimated, dx=dt)
    if area <= 0 or not np.isfinite(area):
        raise ValueError("Restoring function has invalid normalization area.")
    return decimated / area


def reconstruct(
    clean_components: np.ndarray,
    rest_func: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct the intrinsic pulse shape from clean components.

    ``rest_func`` must have the same length as ``clean_components`` and be
    centred on bin ``size // 2``. Convolution is circular, so components near
    one edge of the profile contribute to the other. The result is scaled so
    its largest absolute value is 1.

    :param clean_components: the CLEAN component amplitudes per bin.
    :param rest_func: the restoring function, centred on bin ``size // 2``.
        If None, a delta function is used and a warning is logged.
    :return: the reconstructed pulse profile, peak-normalised.
    :raises ValueError: when ``rest_func`` and ``clean_components`` differ in
        shape.

    .. code-block:: python

        import numpy as np
        from tauclean.response import get_restoring_function, reconstruct

        cc = np.zeros(256)
        cc[100] = 1.0
        rest = get_restoring_function(cc, 100.0, inst_resp_fwhm=1.5)
        profile = reconstruct(cc, rest)
    """
    if rest_func is None:
        logger.warning(
            "No valid restoring function provided, using a delta function"
        )
        rest_func = np.zeros_like(clean_components)
        rest_func[rest_func.size // 2] = 1

    if rest_func.shape != clean_components.shape:
        raise ValueError(
            "rest_func and clean_components must have the same length, got "
            f"{rest_func.size} and {clean_components.size}"
        )
    reconstruction = circ_convolve(
        clean_components, center_to_origin(rest_func)
    )
    peak = np.max(np.abs(reconstruction))
    if peak <= 0 or not np.isfinite(peak):
        return reconstruction
    return reconstruction / peak
