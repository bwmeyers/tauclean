"""Kernel class hierarchy and registry for scattering models."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.integrate import simpson as simps

logger = logging.getLogger(__name__)

#: Number of scattering times of tail to include when wrapping a kernel
#: around the pulse period (exp(-14) ~ 1e-6).
_TAIL_TAUS = 14.0

#: A cap on the number of extra periods allowed to be folded/wrapped.
_MAX_WRAPS = 500


def _first_index_at_or_after(t: np.ndarray, value: float) -> int:
    """Return the index of the first sample of ``t`` that is >= ``value``.

    :param t: increasing time grid.
    :param value: time to locate.
    :return: the index of the first sample at or after ``value``.
    :raises ValueError: if the grid ends before ``value`` (the grid is too
        short for this kernel and scattering time).
    """
    idx = np.flatnonzero(t >= value)
    if idx.size == 0:
        raise ValueError(
            f"Time grid ends at {t[-1]:g}, before the kernel feature at "
            f"{value:g}; the grid is too short for this kernel and tau."
        )
    return int(idx[0])


def _smooth(
    fn1: np.ndarray,
    fn2: np.ndarray,
    scale: float,
    x_array: np.ndarray,
    x_offset: float = 0,
    peak_idx: int = 0,
) -> np.ndarray:
    """Blend two kernel curves with a tanh step and renormalize the rise.

    :param fn1: first curve, used before ``x_offset``.
    :param fn2: second curve, used after ``x_offset``.
    :param scale: scattering time setting the blend width, in the units of
        ``x_array``.
    :param x_array: abscissa values (time since onset).
    :param x_offset: centre of the blend, in the units of ``x_array``.
    :param peak_idx: index of the peak; values before it are rescaled from
        ``fn1`` to match the blended value at the peak.
    :return: blended curve.
    """
    k = (0.09 / scale) * 30
    blend = 0.5 * (1 + np.tanh(k * (x_array - x_offset)))
    smoothed = fn1 + blend * (fn2 - fn1)
    smoothed[:peak_idx] = (
        fn1[:peak_idx] / np.max(fn1[:peak_idx]) * smoothed[peak_idx]
    )
    return smoothed


@dataclass(frozen=True)
class Kernel(ABC):
    """Abstract scattering kernel with shared normalization/causality logic.

    Pulsar profiles are cyclic, so by default (``periodic=True``) the kernel
    is evaluated as the sum over wraps, ``sum_k h(t + k * period)``, which
    carries scattering tails that run past the end of the profile back to its
    start. The kernel is then normalized to unit area over one period. The
    period is inferred from a uniform grid as ``len(x) * dx``. Set
    ``periodic=False`` for the plain single-period kernel.

    Instances are callable: ``kernel(x, tau, x0=0)`` returns the normalized
    kernel sampled on ``x``.

    :param name: kernel name.
    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    """

    name: str
    periodic: bool = True

    @abstractmethod
    def _evaluate(self, t: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return unnormalized kernel values.

        :param t: time since the kernel onset, ``x - x0``.
        :param tau: scattering time, in the units of ``t``.
        :param x0: kernel onset on the ``x`` axis, in the units of ``t``.
        :return: unnormalized kernel values at ``t``.
        """

    def _linear(self, x: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return the single-period kernel, zero before ``x0``, unit area.

        Non-finite values are set to zero.

        :param x: sample positions, in the units of ``tau``.
        :param tau: scattering time.
        :param x0: kernel onset on the ``x`` axis.
        :return: kernel values normalized to unit area when the integral is
            positive.
        """
        t = x - x0
        h = self._evaluate(t, tau, x0)
        h[np.where(np.isnan(h) | np.isinf(h))] = 0
        h[x < x0] = 0

        integral = simps(x=t, y=h)
        if integral > 0:
            h = h / integral
        return h

    def _wrapped(
        self, x: np.ndarray, tau: float, x0: float
    ) -> np.ndarray | None:
        """Return the kernel summed over wraps of the pulse period.

        The period is inferred as ``len(x) * dx`` from a uniform grid.

        :param x: uniformly spaced sample positions, in the units of ``tau``.
        :param tau: scattering time.
        :param x0: kernel onset on the ``x`` axis.
        :return: folded kernel with unit area over one period, or None when
            ``x`` has fewer than two points or is not uniformly increasing.
        """
        nbins = len(x)
        if nbins < 2:
            return None
        dx = x[1] - x[0]
        if dx <= 0 or not np.allclose(np.diff(x), dx, rtol=1e-6, atol=0):
            return None
        period = nbins * dx

        n_wraps = int(np.ceil(_TAIL_TAUS * abs(tau) / period)) + 1
        if n_wraps > _MAX_WRAPS:
            logger.warning(
                "tau=%g is very large relative to the period (%g); limiting "
                "kernel wrapping to %d periods.",
                tau,
                period,
                _MAX_WRAPS,
            )
            n_wraps = _MAX_WRAPS

        extended = x[0] + dx * np.arange((n_wraps + 1) * nbins)
        h = self._linear(extended, tau, x0)
        # h is normalized to unit area over all wraps, so the folded kernel
        # has unit area over one period.
        return h.reshape(n_wraps + 1, nbins).sum(axis=0)

    def __call__(self, x: np.ndarray, tau: float, x0: float = 0) -> np.ndarray:
        """Evaluate the normalized kernel on ``x``.

        With ``periodic=True`` and a uniform grid the kernel is folded around
        the period ``len(x) * dx``; otherwise the plain single-period kernel
        is returned. Either way the kernel has unit area.

        .. code-block:: python

            import numpy as np
            from tauclean.kernels import get_kernel

            x = np.arange(256) * 0.5
            h = get_kernel("thin")(x, tau=10.0)

        :param x: sample positions (for example time in ms).
        :param tau: scattering time, in the units of ``x``.
        :param x0: kernel onset on the ``x`` axis, in the units of ``x``.
        :return: kernel values at ``x``.
        """
        x = np.asarray(x, dtype=float)
        if self.periodic:
            folded = self._wrapped(x, tau, x0)
            if folded is not None:
                return folded
        return self._linear(x, tau, x0)


class ThinKernel(Kernel):
    """Thin-screen (exponential) scattering kernel.

    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    """

    def __init__(self, periodic: bool = True) -> None:
        """Initialize the kernel."""
        super().__init__(name="thin", periodic=periodic)

    def _evaluate(self, t: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return unnormalized kernel values (``x0`` is unused)."""
        _ = x0
        return (1 / tau) * np.exp(-t / tau)


class ThickKernel(Kernel):
    """Thick-screen scattering kernel.

    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    """

    def __init__(self, periodic: bool = True) -> None:
        """Initialize the kernel."""
        super().__init__(name="thick", periodic=periodic)

    def _evaluate(self, t: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return unnormalized kernel values (``x0`` is unused)."""
        _ = x0
        old_settings = np.seterr(divide="ignore", invalid="ignore")
        h = np.sqrt((np.pi * tau) / (4 * t**3)) * np.exp(
            -tau * np.pi**2 / (16 * t)
        )
        np.seterr(**old_settings)
        return h


class UniformKernel(Kernel):
    """Uniform scattering medium kernel.

    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    """

    def __init__(self, periodic: bool = True) -> None:
        """Initialize the kernel."""
        super().__init__(name="uniform", periodic=periodic)

    def _evaluate(self, t: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return unnormalized kernel values (``x0`` is unused)."""
        _ = x0
        old_settings = np.seterr(divide="ignore", invalid="ignore")
        h = np.sqrt((np.pi**5 * tau**3) / (8 * t**5)) * np.exp(
            -tau * np.pi**2 / (4 * t)
        )
        np.seterr(**old_settings)
        return h


class ThickExpKernel(Kernel):
    """Thick-screen kernel with an exponential tail.

    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    """

    def __init__(self, periodic: bool = True) -> None:
        """Initialize the kernel."""
        super().__init__(name="thick_exp", periodic=periodic)

    def _evaluate(self, t: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return unnormalized kernel values."""
        expdelay = np.log(4 / np.pi)
        old_settings = np.seterr(divide="ignore", invalid="ignore")
        h1 = np.sqrt((np.pi * tau) / (4 * t**3)) * np.exp(
            -tau * np.pi**2 / (16 * t)
        )
        h1[np.where(np.isnan(h1))] = 0
        np.seterr(**old_settings)

        pbfmax = x0 + np.pi**2 * tau / 24
        pbfmax_idx = _first_index_at_or_after(t, pbfmax)
        decay_start_idx = _first_index_at_or_after(t, pbfmax + expdelay * tau)
        decay_amp = h1[decay_start_idx]
        decay_time = t[decay_start_idx]

        h2 = np.exp(-t / tau)
        h2 = (h2 / h2[decay_start_idx]) * decay_amp
        h2[np.where(np.isnan(h2))] = 0
        return _smooth(
            h1, h2, tau, t, x_offset=decay_time, peak_idx=pbfmax_idx
        )


class UniformExpKernel(Kernel):
    """Uniform-medium kernel with an exponential tail.

    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    """

    def __init__(self, periodic: bool = True) -> None:
        """Initialize the kernel."""
        super().__init__(name="uniform_exp", periodic=periodic)

    def _evaluate(self, t: np.ndarray, tau: float, x0: float) -> np.ndarray:
        """Return unnormalized kernel values."""
        expdelay = np.log(2)
        old_settings = np.seterr(divide="ignore", invalid="ignore")
        h1 = np.sqrt((np.pi**5 * tau**3) / (8 * t**5)) * np.exp(
            -tau * np.pi**2 / (4 * t)
        )
        h1[np.where(np.isnan(h1))] = 0
        np.seterr(**old_settings)

        pbfmax = x0 + np.pi**2 * tau / 10
        pbfmax_idx = _first_index_at_or_after(t, pbfmax)
        decay_start_idx = _first_index_at_or_after(t, pbfmax + expdelay * tau)
        decay_amp = h1[decay_start_idx]
        decay_time = t[decay_start_idx]

        h2 = np.exp(-t / tau)
        h2 = (h2 / h2[decay_start_idx]) * decay_amp
        h2[np.where(np.isnan(h2))] = 0
        return _smooth(
            h1, h2, tau, t, x_offset=decay_time, peak_idx=pbfmax_idx
        )


class KernelRegistry:
    """Kernel lookup registry.

    Maps the names ``thin``, ``thick``, ``uniform``, ``thick_exp`` and
    ``uniform_exp`` to kernel classes.

    .. code-block:: python

        from tauclean.kernels import KernelRegistry

        names = KernelRegistry.choices()
        kernel = KernelRegistry.get("thick", periodic=False)
    """

    _registry: ClassVar[dict[str, type[Kernel]]] = {
        "thin": ThinKernel,
        "thick": ThickKernel,
        "uniform": UniformKernel,
        "thick_exp": ThickExpKernel,
        "uniform_exp": UniformExpKernel,
    }

    @classmethod
    def choices(cls) -> list[str]:
        """Return the registered kernel names.

        :return: list of kernel names.
        """
        return list(cls._registry.keys())

    @classmethod
    def get(cls, name: str, periodic: bool = True) -> Kernel:
        """Return a new kernel instance for a registered name.

        :param name: registered kernel name.
        :param periodic: wrap the kernel around the pulse period (default),
            or use the plain single-period kernel if False.
        :return: kernel instance.
        :raises ValueError: when ``name`` is not registered.
        """
        try:
            return cls._registry[name](periodic=periodic)
        except KeyError as exc:
            options = ", ".join(sorted(cls._registry.keys()))
            raise ValueError(
                f"Unknown kernel '{name}'. Available: {options}"
            ) from exc


def get_kernel(name: str, periodic: bool = True) -> Kernel:
    """Return the kernel registered under ``name``.

    Convenience wrapper around :meth:`KernelRegistry.get`.

    .. code-block:: python

        from tauclean.kernels import get_kernel

        kernel = get_kernel("thin", periodic=True)

    :param name: registered kernel name.
    :param periodic: wrap the kernel around the pulse period (default), or
        use the plain single-period kernel if False.
    :return: kernel instance.
    :raises ValueError: when ``name`` is not registered.
    """
    return KernelRegistry.get(name, periodic=periodic)
