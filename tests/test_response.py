"""Tests for instrumental response helpers."""

from __future__ import annotations

import numpy as np
import pytest

from tauclean.response import (
    ResponseComponent,
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
    reconstruct,
    response_fwhm,
)

PERIOD_MS = 500.0
NBINS = 1024
DT_MS = PERIOD_MS / NBINS


def _profile_with_peak(peak_idx: int = NBINS // 2) -> np.ndarray:
    profile = np.zeros(NBINS)
    profile[peak_idx] = 1.0
    return profile


def _area(response: np.ndarray) -> float:
    return float(np.trapz(y=response, dx=DT_MS))


def _effective_width(response: np.ndarray) -> float:
    return _area(response) / float(np.max(response))


def test_instrumental_response_rejects_non_finite_widths() -> None:
    profile = _profile_with_peak()

    with pytest.raises(ValueError, match="finite"):
        get_instrumental_response(
            profile,
            PERIOD_MS,
            r_dm_width=np.nan,
            r_pb_width=0.25,
            r_av_width=0.2,
            r_pd_width=0.1,
            fast=False,
        )


def test_instrumental_response_rejects_non_positive_widths() -> None:
    profile = _profile_with_peak()

    with pytest.raises(ValueError, match=r"> 0"):
        get_instrumental_response(
            profile,
            PERIOD_MS,
            r_dm_width=0.0,
            r_pb_width=-1.0,
            r_av_width=0.0,
            r_pd_width=-2.0,
            fast=False,
        )


def test_single_boxcar_response_is_normalized_and_centered() -> None:
    profile = _profile_with_peak()

    response, resp_width = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=3.0,
        r_pb_width=0.0,
        r_av_width=0.0,
        r_pd_width=0.0,
        fast=False,
    )

    assert np.all(np.isfinite(response))
    assert np.min(response) >= -1e-12
    assert np.isclose(_area(response), 1.0, rtol=2e-3)
    assert abs(int(np.argmax(response)) - NBINS // 2) <= 4
    assert resp_width > 0


def test_two_equal_boxcars_broaden_response() -> None:
    profile = _profile_with_peak()

    one_boxcar, _ = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=3.0,
        r_pb_width=0.0,
        r_av_width=0.0,
        r_pd_width=0.0,
        fast=False,
    )
    two_boxcars, _ = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=3.0,
        r_pb_width=3.0,
        r_av_width=0.0,
        r_pd_width=0.0,
        fast=False,
    )

    assert np.isclose(_area(one_boxcar), 1.0, rtol=2e-3)
    assert np.isclose(_area(two_boxcars), 1.0, rtol=2e-3)
    assert _effective_width(two_boxcars) > _effective_width(one_boxcar)


def test_mixed_boxcars_are_finite_and_order_robust() -> None:
    profile = _profile_with_peak()

    resp_a, width_a = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=2.0,
        r_pb_width=3.5,
        r_av_width=6.0,
        r_pd_width=0.0,
        fast=False,
    )
    resp_b, width_b = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=3.5,
        r_pb_width=6.0,
        r_av_width=2.0,
        r_pd_width=0.0,
        fast=False,
    )

    assert np.all(np.isfinite(resp_a))
    assert np.all(np.isfinite(resp_b))
    assert np.min(resp_a) >= -1e-12
    assert np.min(resp_b) >= -1e-12
    assert np.isclose(_area(resp_a), 1.0, rtol=2e-3)
    assert np.isclose(_area(resp_b), 1.0, rtol=2e-3)
    assert np.isclose(width_a, width_b, rtol=2e-2)
    assert np.allclose(resp_a, resp_b, rtol=3e-2, atol=2e-4)


def test_width_comparable_to_period_logs_warning(caplog) -> None:
    profile = _profile_with_peak()

    with caplog.at_level("WARNING", logger="tauclean.response"):
        get_instrumental_response(
            profile,
            PERIOD_MS,
            r_dm_width=0.6 * PERIOD_MS,
            r_pb_width=1.0,
            r_av_width=0.0,
            r_pd_width=0.0,
            fast=False,
        )

    assert any(
        "comparable to the pulse period" in record.message
        for record in caplog.records
    )


def test_width_exceeding_period_logs_stronger_warning(caplog) -> None:
    profile = _profile_with_peak()

    with caplog.at_level("WARNING", logger="tauclean.response"):
        get_instrumental_response(
            profile,
            PERIOD_MS,
            r_dm_width=1.5 * PERIOD_MS,
            r_pb_width=1.0,
            r_av_width=0.0,
            r_pd_width=0.0,
            fast=False,
        )

    assert any(
        "will be truncated to span the full period" in record.message
        for record in caplog.records
    )


def test_return_components_yields_labelled_component_per_nonzero_width() -> (
    None
):
    profile = _profile_with_peak()

    response, resp_width, components = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=2.0,
        r_pb_width=0.0,
        r_av_width=6.0,
        r_pd_width=0.0,
        fast=False,
        return_components=True,
    )

    labels = [component.label for component in components]
    assert labels == ["DM smearing", "Backend sampling"]
    assert all(isinstance(c, ResponseComponent) for c in components)
    assert [c.width for c in components] == [2.0, 6.0]
    for component in components:
        assert component.response.shape == response.shape
        assert np.all(np.isfinite(component.response))
        assert np.isclose(_area(component.response), 1.0, rtol=2e-3)
    assert resp_width > 0


def test_fast_mode_with_return_components_yields_no_components() -> None:
    profile = _profile_with_peak()

    response, resp_width, components = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=np.nan,
        r_pb_width=np.nan,
        r_av_width=np.nan,
        r_pd_width=np.nan,
        fast=True,
        return_components=True,
    )

    assert components == []
    assert np.count_nonzero(response) == 1
    assert resp_width > 0


def test_fast_mode_returns_delta_at_profile_peak() -> None:
    peak_idx = 123
    profile = _profile_with_peak(peak_idx=peak_idx)

    response, resp_width = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=np.nan,
        r_pb_width=np.nan,
        r_av_width=np.nan,
        r_pd_width=np.nan,
        fast=True,
    )

    assert np.count_nonzero(response) == 1
    assert int(np.argmax(response)) == peak_idx
    assert np.isclose(resp_width, DT_MS)


def test_get_restoring_function_matches_requested_fwhm() -> None:
    profile = _profile_with_peak()
    fwhm = 4.0

    rest_func = get_restoring_function(profile, PERIOD_MS, fwhm)

    assert np.isclose(_area(rest_func), 1.0, rtol=2e-3)
    assert np.isclose(response_fwhm(rest_func, PERIOD_MS), fwhm, rtol=2e-2)


def test_response_fwhm_of_boxcar_is_its_width() -> None:
    profile = np.zeros(NBINS)
    response, _ = get_instrumental_response(
        profile, PERIOD_MS, 0.0, 8 * DT_MS, 0.0, 0.0
    )

    assert np.isclose(response_fwhm(response, PERIOD_MS), 8 * DT_MS, rtol=0.1)


def test_get_restoring_function_rejects_invalid_width() -> None:
    profile = _profile_with_peak()

    with pytest.raises(ValueError, match=r"finite and > 0"):
        get_restoring_function(profile, PERIOD_MS, np.nan)


def test_reconstruct_handles_zero_components_without_nan() -> None:
    clean_components = np.zeros(NBINS)

    reconstruction = reconstruct(clean_components)

    assert np.all(np.isfinite(reconstruction))
    assert np.allclose(reconstruction, 0.0)


@pytest.mark.parametrize("nbins", [255, 256])
@pytest.mark.parametrize("index", [0, 3, 128, 252])
def test_reconstruct_places_component_without_shift(
    nbins: int, index: int
) -> None:
    profile = np.zeros(nbins)
    components = np.zeros(nbins)
    components[index] = 1.0
    rest = get_restoring_function(profile, PERIOD_MS, 4 * PERIOD_MS / nbins)

    reconstruction = reconstruct(components, rest)

    assert np.argmax(reconstruction) == index


def test_reconstruct_wraps_across_profile_edge() -> None:
    nbins = 256
    components = np.zeros(nbins)
    components[0] = 1.0
    rest = get_restoring_function(components, PERIOD_MS, 8 * PERIOD_MS / nbins)

    reconstruction = reconstruct(components, rest)

    assert reconstruction[1] == pytest.approx(reconstruction[-1])
    assert reconstruction[2] == pytest.approx(reconstruction[-2])
    assert reconstruction[-1] > 0.5


def test_reconstruct_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        reconstruct(np.ones(8), np.ones(9))


def test_restoring_function_tails_wrap() -> None:
    profile = np.zeros(128)
    rest = get_restoring_function(profile, PERIOD_MS, 0.6 * PERIOD_MS)

    assert np.isclose(np.trapz(y=rest, dx=PERIOD_MS / 128), 1.0, rtol=2e-3)
    assert rest[0] == pytest.approx(rest[-1], rel=0.1)


def test_instrumental_response_boxcar_wraps_and_is_centred() -> None:
    profile = np.zeros(256)
    response, _ = get_instrumental_response(
        profile, PERIOD_MS, 0.0, 20 * PERIOD_MS / 256, 0.0, 0.0
    )
    peak_region = np.flatnonzero(response > 0.5 * response.max())
    # An even-width boxcar is centred half a bin below the middle bin.
    assert abs(peak_region.mean() - 128) <= 1.5
    assert np.isclose(np.trapz(y=response, dx=PERIOD_MS / 256), 1.0, rtol=2e-3)


def test_instrumental_response_wide_boxcar_is_periodic() -> None:
    profile = np.zeros(256)
    response, _ = get_instrumental_response(
        profile, PERIOD_MS, 0.0, 0.9 * PERIOD_MS, 0.0, 0.0
    )
    shifted = np.roll(response, -128)
    assert shifted[0] > 0
    assert shifted[-1] > 0
    assert np.all(np.isfinite(response))


def test_response_widths_derived_from_observing_setup() -> None:
    from tauclean.response import channel_dm_smear, dm_delay, response_widths

    widths = response_widths(
        128.0,
        512,
        dm=50.0,
        freq=0.154,
        bw=0.03072,
        nchan=3072,
        native_dt_us=100.0,
        post_dt_us=40.0,
    )

    lo = 0.154 - 0.03072 / 2
    assert widths["r_dm_width"] == pytest.approx(
        dm_delay(50.0, lo, lo + 0.03072 / 3072)
    )
    assert widths["r_dm_width"] == pytest.approx(
        channel_dm_smear(50.0, 0.154, 0.03072, 3072)
    )
    assert widths["r_pb_width"] == pytest.approx(0.25)
    assert widths["r_av_width"] == pytest.approx(0.1)
    assert widths["r_pd_width"] == pytest.approx(0.04)


def test_response_widths_coherent_has_no_dm_smearing() -> None:
    from tauclean.response import response_widths

    widths = response_widths(128.0, 512, dm=500.0, coherent=True)

    assert widths["r_dm_width"] == 0.0
    assert widths["r_pb_width"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"native_dt_us": -1.0},
        {"post_dt_us": -1.0},
        {"dm": -5.0},
        {"post_dt_us": float("nan")},
        {"bw": 0.0},
        {"nchan": 0},
        {"freq": 0.1, "bw": 0.256},
    ],
)
def test_response_widths_rejects_invalid_inputs(kwargs) -> None:
    from tauclean.response import response_widths

    with pytest.raises(ValueError):
        response_widths(128.0, 512, **kwargs)


def test_response_widths_feed_get_instrumental_response() -> None:
    from tauclean.response import response_widths

    widths = response_widths(
        PERIOD_MS,
        256,
        dm=10.0,
        freq=1.4,
        bw=0.256,
        nchan=1024,
        native_dt_us=50.0,
        post_dt_us=20.0,
    )
    profile = np.zeros(256)

    response, width = get_instrumental_response(profile, PERIOD_MS, **widths)

    assert response.shape == profile.shape
    assert width > 0


def test_instrumental_response_fwhm_matches_widest_boxcar() -> None:
    fwhm = instrumental_response_fwhm(PERIOD_MS, 0.62, 0.25, 0.1, 0.0)

    assert np.isclose(fwhm, 0.619, rtol=0.02)


def test_instrumental_response_fwhm_rejects_all_zero() -> None:
    with pytest.raises(ValueError):
        instrumental_response_fwhm(PERIOD_MS, 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("nbins", [255, 256, 257])
def test_restoring_function_peaks_on_the_central_bin(nbins: int) -> None:
    rest = get_restoring_function(
        np.zeros(nbins), PERIOD_MS, 4 * PERIOD_MS / nbins
    )

    assert np.argmax(rest) == nbins // 2
    # Symmetric about the peak bin, so no sub-bin offset (and no ties).
    for k in (1, 2, 5):
        assert rest[nbins // 2 - k] == pytest.approx(rest[nbins // 2 + k])
    assert rest[nbins // 2] > rest[nbins // 2 + 1]
