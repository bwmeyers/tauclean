"""Tests for figures-of-merit evaluation and tau selection."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tauclean.fom import (
    FigureOfMeritEvaluator,
    FigureOfMeritSet,
    TauSearchAnalyzer,
    find_fom_tau_peaks,
)


@pytest.fixture
def evaluator() -> FigureOfMeritEvaluator:
    return FigureOfMeritEvaluator()


def test_consistence_counts_values_within_threshold(
    evaluator: FigureOfMeritEvaluator,
) -> None:
    residual = np.array([0.0, 0.5, -0.5, 4.0])

    assert evaluator.consistence(residual, off_rms=1.0, threshold=3.0) == 3


def test_positivity_handles_zero_and_negative_residuals(
    evaluator: FigureOfMeritEvaluator,
) -> None:
    assert np.isnan(evaluator.positivity(np.zeros(4), off_rms=1.0))
    assert evaluator.positivity(np.array([0.0, -3.0]), off_rms=1.0) > 0


def test_skewness_of_single_component_is_zero(
    evaluator: FigureOfMeritEvaluator,
) -> None:
    components = np.zeros(8)
    components[3] = 1.0

    assert evaluator.skewness(components) == 0.0


def test_figure_of_merit_set_exposes_derived_values() -> None:
    fom = FigureOfMeritSet(
        consistence=8,
        positivity=2.0,
        skewness=4.0,
        total_rms=3.0,
        initial_off_rms=1.5,
        nbins=10,
    )

    assert fom.combined == 3.0
    assert fom.residual_ratio == 2.0
    assert fom.consistence_fraction == 0.8


def test_tau_search_builds_expected_series() -> None:
    analyzer = TauSearchAnalyzer()
    results = [
        SimpleNamespace(
            tau=float(tau),
            figures_of_merit=FigureOfMeritSet(
                consistence=10 - tau,
                positivity=float(tau),
                skewness=float(-tau),
                total_rms=2.0,
                initial_off_rms=1.0,
                nbins=10,
            ),
        )
        for tau in (1, 2, 3)
    ]

    taus, series = analyzer.build_series(results)

    np.testing.assert_array_equal(taus, [1.0, 2.0, 3.0])
    assert [item.name for item in series] == [
        "f_r",
        "gamma",
        "f_c",
        "r_sigma",
        "r_phi",
    ]


def test_tau_search_short_grid_falls_back_to_heuristics() -> None:
    analyzer = TauSearchAnalyzer()
    fom = FigureOfMeritSet(8, 1.0, -1.0, 2.0, 1.0, 10)
    results = [
        SimpleNamespace(tau=float(tau), figures_of_merit=fom)
        for tau in (1, 2, 3)
    ]

    estimate = analyzer.estimate_best_tau(results)

    assert np.isfinite(estimate.best_tau)
    assert estimate.uncertainty >= 1.0


def _spread_components(center: int, nbins: int = 256) -> np.ndarray:
    comps = np.zeros(nbins)
    for offset, amp in {
        -3: 0.5,
        -1: 1.0,
        0: 3.0,
        1: 1.0,
        2: 0.5,
        6: 0.8,
    }.items():
        comps[(center + offset) % nbins] = amp
    return comps


@pytest.mark.parametrize("center", [20, 128, 250, 3])
def test_skewness_is_independent_of_position_in_cyclic_profile(
    evaluator: FigureOfMeritEvaluator, center: int
) -> None:
    reference = evaluator.skewness(
        _spread_components(128), pulsar_period=500.0
    )
    assert reference > 0

    shifted = evaluator.skewness(
        _spread_components(center), pulsar_period=500.0
    )

    assert shifted == pytest.approx(reference, rel=1e-6)


def test_skewness_matches_linear_value_away_from_edges(
    evaluator: FigureOfMeritEvaluator,
) -> None:
    comps = _spread_components(128)
    t = 500.0 * np.arange(comps.size) / comps.size
    mean = np.average(t, weights=comps)
    expected = (
        np.average((t - mean) ** 3, weights=comps)
        / np.average((t - mean) ** 2, weights=comps) ** 1.5
    )

    assert evaluator.skewness(comps, pulsar_period=500.0) == pytest.approx(
        expected, rel=1e-6
    )


def test_positivity_null_expectation_matches_monte_carlo() -> None:
    from tauclean.fom import positivity_null_expectation

    rng = np.random.default_rng(0)
    z = rng.standard_normal(2_000_000)
    mc = np.mean(z**2 * (z < -1.5))
    assert positivity_null_expectation() == pytest.approx(0.2611, abs=1e-4)
    assert positivity_null_expectation() == pytest.approx(mc, rel=0.01)
    assert positivity_null_expectation(m=2.0) == pytest.approx(
        2 * positivity_null_expectation()
    )


def test_oversubtraction_onset_interpolates_threshold_crossing() -> None:
    from tauclean.fom import oversubtraction_onset, positivity_null_expectation

    thr = 3.0 * positivity_null_expectation()
    taus = np.array([1.0, 2.0, 3.0, 4.0])
    f_r = np.array([0.1, 0.2, thr - 0.5, thr + 0.5])  # crosses mid-way 3 -> 4
    assert oversubtraction_onset(
        taus, f_r, method="threshold"
    ) == pytest.approx(3.5)


def test_oversubtraction_onset_nan_when_edge_not_bracketed() -> None:
    from tauclean.fom import oversubtraction_onset

    taus = np.array([1.0, 2.0, 3.0])
    flat = np.array([0.1, 0.1, 0.1])
    high = np.array([9.0, 9.0, 9.0])
    for method in ("knee", "threshold"):
        assert np.isnan(oversubtraction_onset(taus, flat, method=method))
    assert np.isnan(oversubtraction_onset(taus, high, method="threshold"))


def test_oversubtraction_onset_rejects_unknown_method() -> None:
    from tauclean.fom import oversubtraction_onset

    with pytest.raises(ValueError):
        oversubtraction_onset(np.arange(5.0), np.ones(5), method="nope")


@pytest.mark.parametrize("drift", [0.0, 0.08])
def test_knee_onset_finds_edge_despite_pre_edge_drift(drift: float) -> None:
    """f_r that drifts up before the edge still has its knee located at the
    edge, where a fixed threshold would fire early."""
    from tauclean.fom import oversubtraction_onset, positivity_null_expectation

    mu = positivity_null_expectation()
    taus = np.linspace(0.5, 15.0, 59)
    edge = 10.0
    ln_f = (
        np.log(2.0 * mu)
        + drift * np.maximum(taus, 0)
        + np.where(taus > edge, 0.9 * (taus - edge), 0.0)
    )
    f_r = np.exp(ln_f)
    assert f_r.max() > 3 * mu
    knee = oversubtraction_onset(taus, f_r)
    assert knee == pytest.approx(edge, abs=0.6)
    if drift > 0:
        # the threshold method crosses early on the drifting curve
        thr = oversubtraction_onset(taus, f_r, method="threshold")
        assert thr < edge - 1.0


def _fake_results(f_r_values, taus):
    return [
        SimpleNamespace(
            tau=float(t),
            figures_of_merit=FigureOfMeritSet(
                consistence=8,
                positivity=float(f),
                skewness=0.5,
                total_rms=1.2,
                initial_off_rms=1.0,
                nbins=10,
            ),
        )
        for t, f in zip(taus, f_r_values)
    ]


def test_estimate_best_tau_uses_onset_and_weights() -> None:
    analyzer = TauSearchAnalyzer()
    taus = np.linspace(1.0, 10.0, 10)
    f_r = 0.1 * np.exp(1.2 * np.maximum(0.0, taus - 5.0))  # edge at tau=5
    results = _fake_results(f_r, taus)

    onset_only = analyzer.estimate_best_tau(
        results,
        fom_weights={"onset": 1.0, "r_phi": 0.0},
        fractional_error_floor=0.0,
    )
    assert 4.0 < onset_only.best_tau < 6.0
    # single estimate: error is just the grid step
    assert onset_only.uncertainty == pytest.approx(1.0)

    with_floor = analyzer.estimate_best_tau(
        results, fom_weights={"onset": 1.0, "r_phi": 0.0}
    )
    assert with_floor.uncertainty > onset_only.uncertainty


def test_estimate_best_tau_all_weights_zero_returns_nan() -> None:
    analyzer = TauSearchAnalyzer()
    results = _fake_results([0.1] * 5, np.arange(1.0, 6.0))
    zero = {
        k: 0.0 for k in ("onset", "r_phi", "f_r", "gamma", "f_c", "r_sigma")
    }
    est = analyzer.estimate_best_tau(results, fom_weights=zero)
    assert np.isnan(est.best_tau)


def test_analyzer_warns_about_taus_below_resolvable_minimum(caplog) -> None:
    from types import SimpleNamespace

    from tauclean.fom import MIN_SEARCH_TAU_BINS, min_search_tau

    def result(tau):
        return SimpleNamespace(
            tau=tau, nbins=512, profile_data=SimpleNamespace(period=128.0)
        )

    analyzer = TauSearchAnalyzer()
    floor = min_search_tau(128.0, 512)
    assert floor == pytest.approx(MIN_SEARCH_TAU_BINS * 0.25)

    with caplog.at_level("WARNING"):
        analyzer._warn_unresolved_taus([result(0.1), result(0.3), result(2.0)])
    assert "2 of the 3 trial taus" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        analyzer._warn_unresolved_taus([result(1.0), result(2.0)])
    assert caplog.text == ""


def test_estimate_best_tau_error_uses_local_step_on_a_log_grid() -> None:
    analyzer = TauSearchAnalyzer()
    taus = np.geomspace(1.0, 100.0, 41)
    f_r = 0.1 * np.exp(1.2 * np.maximum(0.0, taus - 30.0))  # edge at tau=30
    results = _fake_results(f_r, taus)

    est = analyzer.estimate_best_tau(
        results,
        fom_weights={"onset": 1.0, "r_phi": 0.0},
        fractional_error_floor=0.0,
    )

    i = np.searchsorted(taus, est.best_tau)
    local_step = taus[i] - taus[i - 1]
    assert est.uncertainty == pytest.approx(local_step)
    # The first step of the grid is much smaller than the step near tau=30.
    assert est.uncertainty > 5 * (taus[1] - taus[0])


def test_estimate_best_tau_with_a_single_result_is_undefined() -> None:
    analyzer = TauSearchAnalyzer()
    results = _fake_results([0.1], [5.0])

    est = analyzer.estimate_best_tau(results)

    assert np.isnan(est.best_tau)
    assert np.isnan(est.uncertainty)


def _declining_plateau(taus: np.ndarray) -> np.ndarray:
    """Return a plateau at 1 that falls smoothly around tau = 4 ms."""
    return 1.0 - 0.8 / (1.0 + np.exp(-(np.log(taus / 6.0)) / 0.25))


@pytest.mark.parametrize(
    "grid",
    [
        np.geomspace(0.5, 40.0, 61),
        np.geomspace(0.5, 40.0, 241),
        np.linspace(0.5, 40.0, 150),
    ],
    ids=["log61", "log241", "linear150"],
)
def test_peak_search_does_not_depend_on_the_grid(grid):
    """The same curve gives the same estimate however it is sampled."""
    reference = np.geomspace(0.5, 40.0, 241)
    expected = find_fom_tau_peaks(
        reference, _declining_plateau(reference), alt_operation=np.argmax
    ).tau_estimate
    got = find_fom_tau_peaks(
        grid, _declining_plateau(grid), alt_operation=np.argmax
    )
    assert got.tau_estimate == pytest.approx(expected, rel=0.06)
    assert got.norm_derivative.shape == grid.shape
    assert np.all(got.peak_indices < grid.size)


def test_peak_search_window_is_set_in_ln_tau():
    """An explicit smoothing window means the same on any grid density."""
    estimates = []
    for npts in (61, 241):
        taus = np.geomspace(0.5, 40.0, npts)
        estimates.append(
            find_fom_tau_peaks(
                taus, _declining_plateau(taus), smoothing_window=0.6
            ).tau_estimate
        )
    assert estimates[0] == pytest.approx(estimates[1], rel=0.03)
