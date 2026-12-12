"""Tests for the peak S/N estimate and its trust note."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from tauclean import (
    SNR_MARGINAL,
    SNR_RELIABLE,
    SnrEstimate,
    TauSearchAnalyzer,
    classify_snr,
    clean,
    estimate_snr,
)
from tauclean.plotting import _snr_text_and_color


def test_estimate_snr_is_peak_over_off_pulse_rms() -> None:
    profile = np.zeros(256)
    profile[100] = 80.0
    est = estimate_snr(profile, off_rms=2.0, n_off=64)

    assert est.snr == pytest.approx(40.0)
    assert est.level == "marginal"
    # peak-bin noise (1) plus the finite-off-pulse term; always positive
    assert 1.0 < est.uncertainty < 0.5 * est.snr


@pytest.mark.parametrize(
    ("snr", "level"),
    [
        (SNR_RELIABLE + 0.1, "reliable"),
        (SNR_RELIABLE, "reliable"),
        (SNR_RELIABLE - 0.1, "marginal"),
        (SNR_MARGINAL, "marginal"),
        (SNR_MARGINAL - 0.1, "unreliable"),
        (3.0, "unreliable"),
        (float("nan"), "unknown"),
    ],
)
def test_classify_snr_bands(snr: float, level: str) -> None:
    assert classify_snr(snr) == level


@pytest.mark.parametrize("off_rms", [0.0, float("nan"), -1.0])
def test_estimate_snr_undefined_without_a_noise_estimate(off_rms) -> None:
    est = estimate_snr(np.ones(16), off_rms=off_rms, n_off=8)

    assert np.isnan(est.snr)
    assert est.level == "unknown"
    assert "could not be estimated" in est.note()
    assert "undefined" in est.summary()


def test_notes_say_how_far_to_trust_the_result() -> None:
    assert "reliable" in SnrEstimate(80, 8, "reliable").note()
    marginal = SnrEstimate(30, 4, "marginal").note()
    assert "biased low" in marginal and "lower limit" in marginal
    assert "Do not rely" in SnrEstimate(8, 1, "unreliable").note()
    assert SnrEstimate(80, 8, "reliable").trusted
    assert not SnrEstimate(30, 4, "marginal").trusted


def test_note_warns_when_tau_is_outside_the_validated_range() -> None:
    good = SnrEstimate(80, 8, "reliable")

    assert "bins wide" not in good.note(tau=5.0, bin_width=0.2, period=100.0)
    narrow = good.note(tau=0.4, bin_width=0.2, period=100.0)
    assert "2.0 profile bins wide" in narrow
    wide = good.note(tau=30.0, bin_width=0.2, period=100.0)
    assert "30% of the period" in wide
    # no tau given, or no scale given: no extra warnings
    assert good.note() == good.note(tau=0.4)


def test_summary_reports_value_uncertainty_and_level() -> None:
    assert (
        SnrEstimate(62.0, 6.0, "reliable").summary()
        == "Peak S/N = 62 +/- 6 (reliable)"
    )


def test_clean_result_carries_the_snr(thin_profile: np.ndarray) -> None:
    result = clean(thin_profile, 20.0, period=500.0, gain=0.05, iter_limit=50)

    assert result.snr is not None
    # the fixture profile is simulated at S/N = 200
    assert result.snr.level == "reliable"
    assert 100 < result.snr.snr < 400
    assert result.snr.snr == pytest.approx(
        np.max(result.profile_data.baseline_corrected) / result.init_off_rms
    )


def test_noisy_profile_is_not_reliable(rng) -> None:
    x = np.arange(256)
    profile = 10.0 * np.exp(-0.5 * ((x - 60) / 4.0) ** 2) + rng.normal(
        0.0, 1.0, x.size
    )
    result = clean(profile, 10.0, period=100.0, gain=0.05, iter_limit=50)

    assert result.snr.level == "unreliable"
    assert result.snr.snr < SNR_MARGINAL


def test_best_tau_estimate_carries_snr_and_logs_a_warning(
    clean_results, caplog
) -> None:
    analyzer = TauSearchAnalyzer(logger=logging.getLogger("snr-test"))
    with caplog.at_level("INFO", logger="snr-test"):
        estimate = analyzer.estimate_best_tau(clean_results)

    assert estimate.snr is clean_results[0].snr
    assert estimate.reliability == estimate.snr.note(
        tau=estimate.best_tau,
        bin_width=clean_results[0].profile_data.bin_width,
        period=clean_results[0].profile_data.period,
    )
    messages = [r for r in caplog.records if "Peak S/N" in r.getMessage()]
    assert len(messages) == 1
    expected = logging.INFO if estimate.snr.trusted else logging.WARNING
    assert messages[0].levelno == expected


def test_snr_annotation_text_and_colour() -> None:
    assert _snr_text_and_color(None) == (None, None)
    text, color = _snr_text_and_color(SnrEstimate(62.0, 6.0, "reliable"))
    assert text == "Peak S/N = 62 +/- 6 (reliable)"
    assert color == "tab:green"
    assert _snr_text_and_color(SnrEstimate(5.0, 1.0, "unreliable"))[1] == (
        "tab:red"
    )
