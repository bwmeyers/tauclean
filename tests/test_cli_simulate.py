"""Tests for simulated-profile helpers and CLI parser."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tauclean.scripts import cli_simulate
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
    write_data,
)


def test_simulation_helpers_generate_finite_profile_and_files(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    intrinsic = create_intrinsic_pulse([20], [3.0], [1.0], nbins=64)
    kernel, scattered, observed = create_scattered_profile(
        intrinsic,
        tau=2.0,
        rest_width=1.0,
        period=64.0,
        snr=100.0,
    )

    assert all(
        np.all(np.isfinite(values)) for values in (kernel, scattered, observed)
    )
    write_data(intrinsic, kernel, scattered, observed, "thin", 2.0)
    assert (tmp_path / "sim-profile_thin-tau2.txt").exists()


def test_simulate_main_parses_and_writes_data(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli_simulate, "plot_simulated", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "simulate",
            "-N",
            "64",
            "-m",
            "20",
            "-w",
            "3",
            "-a",
            "1",
            "-t",
            "2",
            "--write",
        ],
    )

    cli_simulate.main()

    assert (tmp_path / "sim-profile_thin-tau2.txt").exists()


def test_simulate_module_help_exits_successfully() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "tauclean.scripts.cli_simulate", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "scattering time scale" in completed.stdout


def _noiseless(intrinsic, tau, period=500.0, **kwargs):
    _, scattered, _ = create_scattered_profile(
        intrinsic,
        tau=tau,
        rest_width=period / len(intrinsic),
        period=period,
        snr=1e12,
        **kwargs,
    )
    return scattered


def test_scattering_tail_wraps_past_profile_end() -> None:
    nbins = 256
    intrinsic = create_intrinsic_pulse([nbins - 10], [2.0], [1.0], nbins=nbins)
    scattered = _noiseless(intrinsic, tau=40.0)

    assert np.argmax(scattered) >= nbins - 10
    # Power from the tail re-emerges at the start of the profile.
    assert scattered[:20].max() > 0.1 * scattered.max()
    # Total flux is conserved by the cyclic convolution.
    assert scattered.sum() == pytest.approx(intrinsic.sum(), rel=1e-6)


@pytest.mark.parametrize("shift", [-30, 17, 128, 200])
def test_scattered_profile_is_shift_equivariant(shift: int) -> None:
    nbins = 256
    intrinsic = create_intrinsic_pulse([60], [3.0], [1.0], nbins=nbins)
    base = _noiseless(intrinsic, tau=30.0)
    rolled = _noiseless(np.roll(intrinsic, shift), tau=30.0)

    np.testing.assert_allclose(rolled, np.roll(base, shift), atol=1e-9)


def test_causal_kernel_does_not_move_peak_earlier() -> None:
    nbins = 256
    intrinsic = create_intrinsic_pulse([100], [3.0], [1.0], nbins=nbins)
    scattered = _noiseless(intrinsic, tau=30.0)

    assert np.argmax(scattered) >= np.argmax(intrinsic)


def test_periodic_kernel_changes_thick_screen_and_can_be_disabled() -> None:
    nbins = 256
    intrinsic = create_intrinsic_pulse([200], [2.0], [1.0], nbins=nbins)
    kwargs = {
        "tau": 150.0,
        "rest_width": 2.0,
        "period": 500.0,
        "snr": 1e12,
        "pbftype": "thick",
    }

    _, s_per, _ = create_scattered_profile(intrinsic, **kwargs)
    _, s_lin, _ = create_scattered_profile(
        intrinsic, periodic_kernel=False, **kwargs
    )

    assert s_per.sum() == pytest.approx(intrinsic.sum(), rel=1e-6)
    assert s_lin.sum() == pytest.approx(intrinsic.sum(), rel=1e-6)
    assert not np.allclose(s_per, s_lin, rtol=1e-2, atol=1e-3)


def _boxcar_widths(period: float, nbins: int, **kw: float) -> dict[str, float]:
    base = {
        "r_dm_width": 0.0,
        "r_pb_width": period / nbins,
        "r_av_width": 0.0,
        "r_pd_width": 0.0,
    }
    base.update(kw)
    return base


def test_boxcar_simulation_conserves_area_and_position() -> None:
    nbins, period = 256, 128.0
    intrinsic = create_intrinsic_pulse([100], [3.0], [1.0], nbins=nbins)

    _, scattered, _ = create_scattered_profile(
        intrinsic,
        tau=0.01,
        widths=_boxcar_widths(period, nbins, r_dm_width=1.0),
        period=period,
    )

    assert np.isclose(scattered.sum(), intrinsic.sum(), rtol=1e-3)
    assert abs(int(np.argmax(scattered)) - 100) <= 1


def test_boxcar_simulation_broadens_by_the_boxcar_widths() -> None:
    nbins, period = 512, 128.0
    intrinsic = create_intrinsic_pulse([200], [3.0], [1.0], nbins=nbins)
    x = np.arange(nbins)

    def sigma(widths: dict[str, float]) -> float:
        _, s, _ = create_scattered_profile(
            intrinsic, tau=0.01, widths=widths, period=period
        )
        mean = (x * s).sum() / s.sum()
        return float(np.sqrt(((x - mean) ** 2 * s).sum() / s.sum()))

    dt = period / nbins
    narrow = sigma(_boxcar_widths(period, nbins))
    wide = sigma(_boxcar_widths(period, nbins, r_dm_width=8 * dt))

    # A boxcar of width w adds variance w^2 / 12 (in bins^2) to the pulse.
    assert wide**2 - narrow**2 == pytest.approx(8**2 / 12, rel=0.1)


def test_scattered_profile_requires_a_response() -> None:
    intrinsic = create_intrinsic_pulse([20], [3.0], [1.0], nbins=64)
    with pytest.raises(ValueError, match="widths"):
        create_scattered_profile(intrinsic, tau=2.0, period=64.0)


def test_boxcar_simulation_rejects_even_oversample() -> None:
    intrinsic = create_intrinsic_pulse([20], [3.0], [1.0], nbins=64)
    with pytest.raises(ValueError, match="odd"):
        create_scattered_profile(
            intrinsic,
            tau=2.0,
            widths=_boxcar_widths(64.0, 64),
            period=64.0,
            oversample=4,
        )


def test_simulate_requires_component_arguments(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["simulate", "-N", "64", "-t", "2"])

    with pytest.raises(SystemExit) as excinfo:
        cli_simulate.main()

    assert excinfo.value.code == 2
    assert "required" in capsys.readouterr().err


def test_simulation_is_reproducible_with_an_rng() -> None:
    intrinsic = create_intrinsic_pulse([20], [3.0], [1.0], nbins=64)
    kwargs = {"tau": 2.0, "rest_width": 1.0, "period": 64.0, "snr": 50.0}

    first = create_scattered_profile(
        intrinsic, rng=np.random.default_rng(7), **kwargs
    )[2]
    second = create_scattered_profile(
        intrinsic, rng=np.random.default_rng(7), **kwargs
    )[2]
    other = create_scattered_profile(
        intrinsic, rng=np.random.default_rng(8), **kwargs
    )[2]

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_simulate_options_reach_the_core_code(tmp_path, monkeypatch) -> None:
    captured: dict[str, object] = {}
    original = cli_simulate.create_scattered_profile

    def spy(intrinsic, tau, **kwargs):
        captured.update(kwargs, tau=tau, nbins=len(intrinsic))
        return original(intrinsic, tau, **kwargs)

    monkeypatch.setattr(cli_simulate, "create_scattered_profile", spy)
    monkeypatch.setattr(
        cli_simulate, "plot_simulated", lambda *args, **kwargs: None
    )
    out = tmp_path / "sims"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "simulate",
            *["--nbins", "64"],
            *["--positions", "20"],
            *["--widths", "3"],
            *["--amplitudes", "1"],
            *["--kernel", "thick"],
            *["--tau", "2"],
            *["--period", "64"],
            *["--dm", "50"],
            *["--freq", "0.154"],
            *["--bandwidth", "0.03072"],
            *["--nchan", "3072"],
            *["--native-dt", "200"],
            *["--post-dt", "300"],
            *["--snr", "80"],
            *["--outdir", str(out)],
            "--write",
        ],
    )

    cli_simulate.main()

    widths = captured["widths"]
    assert captured["nbins"] == 64
    assert captured["tau"] == 2.0
    assert captured["pbftype"] == "thick"
    assert captured["period"] == 64.0
    assert captured["snr"] == 80.0
    assert widths["r_dm_width"] > 0
    assert widths["r_av_width"] == pytest.approx(0.2)
    assert widths["r_pd_width"] == pytest.approx(0.3)
    assert (out / "sim-profile_thick-tau2.txt").exists()


def test_simulate_coherent_removes_dm_smearing(monkeypatch) -> None:
    widths: dict[str, float] = {}
    original = cli_simulate.response_widths

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        widths.update(result)
        return result

    monkeypatch.setattr(cli_simulate, "response_widths", spy)
    monkeypatch.setattr(
        cli_simulate, "plot_simulated", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *["simulate", "-N", "64", "-m", "20", "-w", "3", "-a", "1"],
            "-d",
            "50",
            "--coherent",
        ],
    )

    cli_simulate.main()

    assert widths["r_dm_width"] == 0.0
