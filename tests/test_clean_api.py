"""Integration tests for the canonical CLEAN API."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from tauclean.clean_api import clean
from tauclean.cleaner import CleanResult
from tauclean.kernels import get_kernel


@pytest.mark.parametrize(
    ("pbftype", "tau"),
    [
        ("thin", 20.0),
        ("thick", 1.0),
        ("uniform", 3.0),
    ],
)
def test_clean_returns_finite_typed_result(
    simulated_profile_factory: Callable[[str, float], np.ndarray],
    pbftype: str,
    tau: float,
) -> None:
    result = clean(
        simulated_profile_factory(pbftype, tau),
        tau,
        period=500.0,
        pbftype=pbftype,
        iter_limit=25,
    )

    assert isinstance(result, CleanResult)
    assert result.tau == tau
    assert result.pbftype == pbftype
    assert result.niter <= 25
    assert result.ncc > 0
    assert np.all(np.isfinite(result.recon))
    assert np.isfinite(result.init_off_rms)
    assert np.isfinite(result.off_rms)


def test_clean_honors_iteration_limit(thin_profile: np.ndarray) -> None:
    result = clean(
        thin_profile,
        20.0,
        period=500.0,
        iter_limit=1,
    )

    assert result.niter == 1


def test_clean_does_not_subtract_below_noise_threshold() -> None:
    profile = np.zeros(64)
    profile[:32] = 2.5
    profile[32:] = np.tile([-1.0, 1.0], 16)

    result = clean(
        profile,
        1.0,
        period=64.0,
        pbftype="thin",
        onpulse_estimator="0 32",
        component_window="onpulse",
    )

    assert result.niter == 0
    assert result.ncc == 0
    assert np.all(result.cc == 0)
    assert result.gamma == 0.0


@pytest.mark.parametrize("gain", [0.0, -0.05, np.nan])
def test_clean_rejects_nonpositive_or_nonfinite_gain(
    thin_profile: np.ndarray, gain: float
) -> None:
    with pytest.raises(ValueError, match="gain must be a finite positive"):
        clean(thin_profile, 20.0, period=500.0, gain=gain)


def test_clean_tracks_component_history(thin_profile: np.ndarray) -> None:
    result = clean(
        thin_profile,
        20.0,
        period=500.0,
        iter_limit=3,
        track_components=True,
    )

    assert result.component_history is not None
    assert len(result.component_history) == result.niter
    assert result.component_history.components[0].iteration == 1


def test_explicit_kernel_overrides_pbftype(thin_profile: np.ndarray) -> None:
    result = clean(
        thin_profile,
        20.0,
        period=500.0,
        pbftype="thin",
        kernel=get_kernel("thick"),
        iter_limit=1,
    )

    assert result.pbftype == "thick"


def test_clean_rejects_unknown_kernel(thin_profile: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Unknown kernel"):
        clean(thin_profile, 20.0, pbftype="unknown")


def _cyclic_scattered_profile(shift: int, nbins: int = 512) -> np.ndarray:
    from tauclean.circular import bin_grid, circ_convolve
    from tauclean.response import gaussian

    period = 500.0
    x = bin_grid(nbins, period)
    pulse = gaussian(x, 100.0, 6.0)
    kernel = get_kernel("thin")(x, 25.0)
    scattered = circ_convolve(pulse, kernel / kernel.sum())
    scattered = scattered / scattered.max()
    noise = np.random.default_rng(7).normal(0, 0.01, nbins)
    return np.roll(scattered + noise, shift)


@pytest.mark.parametrize("shift", [-20, 100, 250, 400])
def test_clean_is_shift_invariant(shift: int) -> None:
    kwargs = {"period": 500.0, "pbftype": "thin", "iter_limit": 300}
    base = clean(_cyclic_scattered_profile(0), 25.0, **kwargs)
    rolled = clean(_cyclic_scattered_profile(shift), 25.0, **kwargs)

    assert rolled.niter == base.niter
    np.testing.assert_allclose(
        rolled.recon, np.roll(base.recon, shift), atol=1e-6
    )
    np.testing.assert_allclose(rolled.cc, np.roll(base.cc, shift), atol=1e-9)


def test_clean_handles_pulse_straddling_profile_edge() -> None:
    # Pulse at phase ~0.2 with a long tail, rolled so the peak is near bin 0.
    profile = _cyclic_scattered_profile(-100)
    result = clean(profile, 25.0, period=500.0, pbftype="thin", iter_limit=300)

    assert result.ncc > 0
    assert np.all(np.isfinite(result.recon))
    # The recovered peak sits at the edge and its flanks wrap smoothly.
    peak = int(np.argmax(result.recon))
    assert min(peak, 512 - peak) <= 15
    assert result.recon[-1] > 0.5
    assert result.recon[0] > 0.5


def test_parse_component_window_wraps_and_validates() -> None:
    from tauclean.cleaner import _parse_component_window

    on = np.arange(10)
    off = np.arange(10, 20)
    mask = _parse_component_window("90-10", 100, on, off)
    assert mask.sum() == 20
    assert mask[95] and mask[5] and not mask[50]

    mask = _parse_component_window("90-10,40-45", 100, on, off)
    assert mask.sum() == 25

    for bad in ("10-10", "10-101", "100-5", "-5-10"):
        with pytest.raises(ValueError):
            _parse_component_window(bad, 100, on, off)


def test_clean_component_window_wrapping_the_profile_edge() -> None:
    profile = _cyclic_scattered_profile(-100)
    result = clean(
        profile,
        25.0,
        period=500.0,
        pbftype="thin",
        iter_limit=300,
        component_window="440-60",
    )
    allowed = np.zeros(512, dtype=bool)
    allowed[440:] = True
    allowed[:60] = True
    assert result.ncc > 0
    assert not np.any(result.cc[~allowed])


def test_clean_accepts_multiple_onpulse_ranges() -> None:
    profile = _cyclic_scattered_profile(-100)
    result = clean(
        profile,
        25.0,
        period=500.0,
        pbftype="thin",
        iter_limit=300,
        onpulse_estimator="440 512,0 120",
    )
    assert result.nbins_on == 72 + 120
    assert result.nbins_off == 512 - result.nbins_on


@pytest.mark.parametrize("periodic", [True, False])
def test_clean_result_records_periodic_kernel_choice(periodic: bool) -> None:
    result = clean(
        _cyclic_scattered_profile(0),
        25.0,
        period=500.0,
        iter_limit=20,
        periodic_kernel=periodic,
    )

    assert result.periodic_kernel is periodic


def test_clean_rejects_unknown_component_scaling(
    thin_profile: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="component_scaling"):
        clean(thin_profile, 20.0, period=500.0, component_scaling="nope")


@pytest.mark.parametrize("scaling", ["rms", "gain"])
def test_clean_component_scaling_sets_subtracted_peak(
    thin_profile: np.ndarray, scaling: str
) -> None:
    """'gain' subtracts gain x the residual peak (= the recorded component
    amplitude); 'rms' subtracts a fixed peak equal to the initial off rms."""
    result = clean(
        thin_profile,
        20.0,
        period=500.0,
        gain=0.05,
        track_components=True,
        component_scaling=scaling,
    )
    history = result.component_history
    assert history is not None and len(history.components) > 0
    for comp in history.components[:5]:
        peak = float(np.max(comp.subtracted_response))
        expected = (
            comp.component_amplitude
            if scaling == "gain"
            else result.init_off_rms
        )
        assert peak == pytest.approx(expected, rel=1e-6)


def test_clean_default_scaling_is_gain(thin_profile: np.ndarray) -> None:
    result = clean(
        thin_profile, 20.0, period=500.0, gain=0.05, track_components=True
    )
    comp = result.component_history.components[0]
    assert float(np.max(comp.subtracted_response)) == pytest.approx(
        comp.component_amplitude, rel=1e-6
    )


@pytest.mark.parametrize("scaling", ["gain", "rms"])
@pytest.mark.parametrize("threshold", [3.0, 4.0])
def test_clean_result_is_independent_of_component_tracking(
    thin_profile: np.ndarray, scaling: str, threshold: float
) -> None:
    """Tracking components updates the full noise statistics every iteration,
    whereas the untracked loop only updates the off-pulse mean and rms. The two
    must give identical results."""
    kwargs = dict(
        period=500.0, gain=0.05, threshold=threshold, component_scaling=scaling
    )
    plain = clean(thin_profile, 20.0, **kwargs)
    tracked = clean(thin_profile, 20.0, track_components=True, **kwargs)

    assert plain.niter == tracked.niter > 1
    for name in ("residual", "cc", "recon"):
        np.testing.assert_array_equal(
            getattr(plain, name), getattr(tracked, name)
        )
    for name in (
        "off_rms",
        "off_mean",
        "on_rms",
        "on_mean",
        "total_mean",
        "total_rms",
    ):
        assert getattr(plain, name) == getattr(tracked, name)
    assert plain.figures_of_merit == tracked.figures_of_merit


def test_clean_accepts_spline_onpulse_estimator(thin_profile) -> None:
    result = clean(
        thin_profile, 20.0, period=500.0, gain=0.05, onpulse_estimator="spline"
    )

    assert result.on_bins.size + result.off_bins.size == thin_profile.size
    assert result.off_rms > 0


def test_figures_of_merit_use_the_initial_off_pulse_noise(
    thin_profile,
) -> None:
    from tauclean.fom import FigureOfMeritEvaluator

    # Over-subtracting trial: the residual's off-pulse rms moves away from the
    # initial one, but the stopping limit and the f_r normalisation must not.
    result = clean(thin_profile, 120.0, period=500.0, gain=0.05)

    evaluator = FigureOfMeritEvaluator()
    expected = evaluator.positivity(result.residual, result.init_off_rms)
    assert result.figures_of_merit.positivity == pytest.approx(expected)
    assert result.off_rms != pytest.approx(result.init_off_rms)
