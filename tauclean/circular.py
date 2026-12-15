"""Helpers for treating pulsar profiles as cyclic (periodic) arrays.

Convention: a circular response/kernel is defined on the same bins as the
profile, with its reference point (the "zero lag") at index 0. Convolving a
profile with such a function therefore does not shift the profile.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def bin_grid(nbins: int, period: float = 1.0) -> NDArray[np.float64]:
    """Return the bin start times ``period * i / nbins`` of a cyclic profile.

    The endpoint is excluded: bin ``nbins`` is identical to bin 0, so the
    spacing is exactly ``period / nbins``.

    :param nbins: number of profile bins.
    :param period: profile period (any time unit, e.g. ms).
    :return: array of ``nbins`` bin start times, in the units of ``period``.

    .. code-block:: python

        >>> from tauclean.circular import bin_grid
        >>> bin_grid(4, period=100.0).tolist()
        [0.0, 25.0, 50.0, 75.0]
    """
    return period * np.arange(nbins) / nbins


def circ_convolve(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Circularly convolve two equal-length arrays via FFT.

    :param a: first 1-D array.
    :param b: second 1-D array, the same length as ``a``.
    :return: the circular convolution of ``a`` and ``b``, same length.
    :raises ValueError: when the inputs are not 1-D arrays of identical
        length.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(
            "circ_convolve requires 1-D arrays of identical length, got "
            f"{a.shape} and {b.shape}"
        )
    return np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b), n=a.size)


def circ_shift_to(
    arr: NDArray[np.generic], from_idx: int, to_idx: int
) -> NDArray[np.generic]:
    """Cyclically shift an array so one sample lands on a chosen index.

    :param arr: array to shift.
    :param from_idx: index of the sample to move (bins).
    :param to_idx: index the sample at ``from_idx`` should land on (bins).
    :return: the shifted array (a new array).
    """
    return np.roll(arr, int(to_idx) - int(from_idx))


def center_to_origin(
    arr: ArrayLike, center_idx: int | None = None
) -> NDArray[np.generic]:
    """Move a function centred at ``center_idx`` to index 0.

    :param arr: array holding the function.
    :param center_idx: index of the function centre (bins). Defaults to
        ``arr.size // 2``.
    :return: the cyclically shifted array with the centre at index 0.
    """
    arr = np.asarray(arr)
    if center_idx is None:
        center_idx = arr.size // 2
    return circ_shift_to(arr, center_idx, 0)


def wrap_indices(start: int, end: int, nbins: int) -> NDArray[np.intp]:
    """Return bin indices from ``start`` up to (excluding) ``end``, wrapping.

    If ``start < end`` this matches ``np.arange(start, end)``. If
    ``start > end`` the range wraps through the end of the profile. Indices
    are taken modulo ``nbins``, except that ``end == nbins`` is allowed as an
    exclusive upper bound; ``start == end`` gives an empty range.

    :param start: first bin index (bins).
    :param end: exclusive end bin index (bins).
    :param nbins: number of bins in the cyclic profile.
    :return: integer array of bin indices.
    :raises ValueError: when ``nbins`` is not positive.

    .. code-block:: python

        >>> from tauclean.circular import wrap_indices
        >>> wrap_indices(8, 2, 10).tolist()
        [8, 9, 0, 1]
    """
    if nbins <= 0:
        raise ValueError("nbins must be positive")
    if 0 <= start <= end <= nbins:
        return np.arange(start, end)
    start = int(start) % nbins
    end = int(end) % nbins
    if start <= end:
        return np.arange(start, end)
    return np.concatenate([np.arange(start, nbins), np.arange(0, end)])
