"""Tests for pulse-region noise estimators."""

from __future__ import annotations

import numpy as np
import pytest

from tauclean.noise import (
    AutoWindowNoiseEstimator,
    UserDefinedOnPulseNoiseEstimator,
)


def test_user_defined_estimator_partitions_profile() -> None:
    samples = np.zeros(10)

    off_bins, on_bins = UserDefinedOnPulseNoiseEstimator(
        3, 7
    ).estimate_regions(samples)

    np.testing.assert_array_equal(on_bins, [3, 4, 5, 6])
    np.testing.assert_array_equal(off_bins, [0, 1, 2, 7, 8, 9])
    assert not np.intersect1d(off_bins, on_bins).size


def test_user_defined_estimator_parses_cli_value() -> None:
    estimator = UserDefinedOnPulseNoiseEstimator.from_string("4 9")

    assert (estimator.on_start, estimator.on_end) == (4, 9)


def test_auto_window_estimator_selects_quiet_region() -> None:
    samples = np.zeros(32)
    samples[12:20] = 50.0

    off_bins, on_bins = AutoWindowNoiseEstimator(
        windowsize=8
    ).estimate_regions(samples)

    assert len(off_bins) == 8
    assert not np.intersect1d(off_bins, on_bins).size
    assert np.all(samples[off_bins] == 0.0)


def test_user_defined_estimator_wraps_through_profile_end() -> None:
    samples = np.zeros(10)

    off_bins, on_bins = UserDefinedOnPulseNoiseEstimator(
        8, 2
    ).estimate_regions(samples)

    np.testing.assert_array_equal(sorted(on_bins), [0, 1, 8, 9])
    np.testing.assert_array_equal(off_bins, [2, 3, 4, 5, 6, 7])
    assert not np.intersect1d(off_bins, on_bins).size


def test_user_defined_estimator_full_profile_end_bound() -> None:
    _, on_bins = UserDefinedOnPulseNoiseEstimator(0, 10).estimate_regions(
        np.zeros(10)
    )
    assert on_bins.size == 10


def test_user_defined_estimator_multiple_ranges() -> None:
    estimator = UserDefinedOnPulseNoiseEstimator(ranges=[(1, 3), (6, 8)])

    off_bins, on_bins = estimator.estimate_regions(np.zeros(10))

    np.testing.assert_array_equal(on_bins, [1, 2, 6, 7])
    np.testing.assert_array_equal(off_bins, [0, 3, 4, 5, 8, 9])


def test_user_defined_estimator_multiple_ranges_wrap_and_overlap() -> None:
    estimator = UserDefinedOnPulseNoiseEstimator(
        ranges=[(8, 2), (1, 4), (6, 7)]
    )

    off_bins, on_bins = estimator.estimate_regions(np.zeros(10))

    np.testing.assert_array_equal(on_bins, [0, 1, 2, 3, 6, 8, 9])
    np.testing.assert_array_equal(off_bins, [4, 5, 7])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4 9", [(4, 9)]),
        ("4-9", [(4, 9)]),
        ("100 200,400 450", [(100, 200), (400, 450)]),
        (" 900 100 , 10-20 ", [(900, 100), (10, 20)]),
    ],
)
def test_user_defined_estimator_from_string_ranges(text, expected) -> None:
    assert (
        UserDefinedOnPulseNoiseEstimator.from_string(text).ranges == expected
    )


@pytest.mark.parametrize("text", ["", " , ", "4", "1 2 3", "a b", "1 2,3"])
def test_user_defined_estimator_from_string_rejects_bad_input(text) -> None:
    with pytest.raises(ValueError):
        UserDefinedOnPulseNoiseEstimator.from_string(text)


def test_user_defined_estimator_constructor_validation() -> None:
    with pytest.raises(ValueError):
        UserDefinedOnPulseNoiseEstimator()
    with pytest.raises(ValueError):
        UserDefinedOnPulseNoiseEstimator(1, 2, ranges=[(3, 4)])
    with pytest.raises(ValueError):
        UserDefinedOnPulseNoiseEstimator(ranges=[])


# --- SplineWhitenessNoiseEstimator -----------------------------------------


def _gaussian_profile(nbins=256, snr=50.0, centre=100, width=6.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(nbins)
    clean = np.exp(-0.5 * ((x - centre) / width) ** 2)
    return clean, clean + rng.normal(0.0, 1.0 / snr, nbins), 1.0 / snr


def test_spline_estimator_partitions_and_finds_pulse() -> None:
    from tauclean.noise import SplineWhitenessNoiseEstimator

    clean, samples, sigma = _gaussian_profile()
    estimator = SplineWhitenessNoiseEstimator()
    off_bins, on_bins = estimator.estimate_regions(samples)

    assert estimator.fallback is None
    assert not np.intersect1d(off_bins, on_bins).size
    assert off_bins.size + on_bins.size == samples.size
    # the peak is on-pulse and no bin with real signal is left in the off-pulse
    assert 100 in on_bins
    assert np.all(clean[off_bins] < 2 * sigma)
    # the noise is recovered
    assert np.std(samples[off_bins]) == pytest.approx(sigma, rel=0.15)
    assert estimator.noise == pytest.approx(sigma, rel=0.15)


def test_spline_estimator_handles_pulse_wrapping_the_period() -> None:
    from tauclean.noise import SplineWhitenessNoiseEstimator

    clean, samples, sigma = _gaussian_profile(centre=2)
    off_bins, on_bins = SplineWhitenessNoiseEstimator().estimate_regions(
        samples
    )

    assert {0, 1, 2, 255} <= set(on_bins.tolist())
    assert np.all(clean[off_bins] < 2 * sigma)


def test_spline_estimator_falls_back_without_a_component() -> None:
    from tauclean.noise import SplineWhitenessNoiseEstimator

    rng = np.random.default_rng(1)
    samples = rng.normal(0.0, 1.0, 256)
    estimator = SplineWhitenessNoiseEstimator()
    off_bins, on_bins = estimator.estimate_regions(samples)
    off_ref, on_ref = AutoWindowNoiseEstimator().estimate_regions(samples)

    assert estimator.fallback is not None
    np.testing.assert_array_equal(off_bins, off_ref)
    np.testing.assert_array_equal(on_bins, on_ref)


def test_spline_estimator_is_deterministic_and_cached() -> None:
    from tauclean.noise import SplineWhitenessNoiseEstimator

    _, samples, _ = _gaussian_profile(seed=3)
    first = SplineWhitenessNoiseEstimator().estimate_regions(samples)
    second = SplineWhitenessNoiseEstimator().estimate_regions(samples)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_spline_estimator_validates_arguments() -> None:
    from tauclean.noise import SplineWhitenessNoiseEstimator

    with pytest.raises(ValueError):
        SplineWhitenessNoiseEstimator(ntrials=1)
    with pytest.raises(ValueError):
        SplineWhitenessNoiseEstimator(logspan=1.0)


def test_whiteness_score_prefers_white_noise() -> None:
    from tauclean.noise import whiteness_score

    rng = np.random.default_rng(2)
    white = rng.normal(size=400)
    correlated = np.convolve(white, np.ones(10) / 10, mode="same")
    assert whiteness_score(white) > whiteness_score(correlated)
