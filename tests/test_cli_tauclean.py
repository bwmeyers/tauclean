"""Tests for the tauclean command-line workflow."""

from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
import pytest

from tauclean.scripts.cli_tauclean import execute_tauclean, main


def _args(profile: str, **overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "profile": profile,
        "tau": 20.0,
        "search": None,
        "period": 500.0,
        "dm": 0.0,
        "freq": 1.4,
        "bandwidth": 0.256,
        "nchan": 1024,
        "coherent": True,
        "native_dt": 100.0,
        "post_dt": 0.0,
        "kernel": "thin",
        "no_periodic_kernel": False,
        "onpulse": "auto",
        "cc_window": None,
        "component_scaling": "gain",
        "clean_threshold": 3.0,
        "gain": 0.05,
        "iter_lim": 2,
        "ncpus": 1,
        "fast_response": False,
        "outdir": ".",
        "plots": ["none"],
        "nowrite": True,
        "truth": None,
        "fom_weights": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_execute_tauclean_runs_single_tau_serially(
    thin_profile: np.ndarray, tmp_path, serial_pool
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    execute_tauclean(_args(str(profile)))


def test_tauclean_main_parses_and_executes(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tauclean",
            str(profile),
            "--tau",
            "20",
            "--period",
            "500",
            "--onpulse",
            "auto",
            "--iter-lim",
            "2",
            "--ncpus",
            "1",
            "--nowrite",
            "--plots",
            "none",
        ],
    )

    main()


@pytest.mark.parametrize("scaling", ["gain", "rms"])
def test_execute_tauclean_accepts_component_scaling(
    thin_profile: np.ndarray, tmp_path, serial_pool, scaling: str
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    execute_tauclean(_args(str(profile), component_scaling=scaling))


@pytest.mark.parametrize(
    "search",
    [(20.0, 10.0, 1.0), (1.0, 10.0, 0.0), (0.0, 10.0, 1.0)],
)
def test_execute_tauclean_rejects_invalid_search_ranges(
    thin_profile: np.ndarray, tmp_path, search
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with pytest.raises(SystemExit):
        execute_tauclean(_args(str(profile), tau=None, search=search))


@pytest.mark.parametrize(
    "search",
    [(20.0, 10.0, 1.0), (1.0, 10.0, 0.0), (0.0, 10.0, 1.0)],
)
def test_invalid_search_ranges_exit_with_an_error_status(
    thin_profile: np.ndarray, tmp_path, search
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with pytest.raises(SystemExit) as excinfo:
        execute_tauclean(_args(str(profile), tau=None, search=search))

    assert excinfo.value.code == 1


def test_plots_and_outdir_options_control_the_output(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    out = tmp_path / "results"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tauclean",
            str(profile),
            "--tau",
            "20",
            "--period",
            "500",
            "--iter-lim",
            "2",
            "--ncpus",
            "1",
            "-O",
            str(out),
            "--plots",
            "components",
            "response",
        ],
    )

    main()

    names = {path.name for path in out.iterdir()}
    assert "instrumental_response.png" in names
    assert "clean_components_thin-tau20.png" in names
    assert "clean_components_thin-tau20.txt" in names
    assert not any(
        n.startswith(("reconstruction", "clean_residuals"))
        for n in names
        if n.endswith(".png")
    )
    assert not any(
        n.endswith(".png") for n in {p.name for p in tmp_path.iterdir()}
    )


def test_plots_none_cannot_be_combined_with_other_kinds(
    thin_profile: np.ndarray, tmp_path, monkeypatch
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    monkeypatch.setattr(
        sys, "argv", ["tauclean", str(profile), "--plots", "none", "fom"]
    )

    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code == 2


def test_tauclean_module_help_exits_successfully() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "tauclean.scripts.cli_tauclean", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "Deconvolution options" in completed.stdout


def test_cli_reports_the_snr_and_its_trust_level(
    thin_profile: np.ndarray, tmp_path, serial_pool, caplog
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with caplog.at_level("INFO", logger="tauclean.scripts.cli_tauclean"):
        execute_tauclean(_args(str(profile)))

    lines = [
        r.getMessage() for r in caplog.records if "Peak S/N" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "(reliable)" in lines[0]


def test_cli_search_reports_the_snr_with_the_best_tau(
    thin_profile: np.ndarray, tmp_path, serial_pool, caplog
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with caplog.at_level("INFO"):
        execute_tauclean(
            _args(
                str(profile), tau=None, search=[10.0, 30.0, 5.0], iter_lim=50
            )
        )

    assert any("Peak S/N" in r.getMessage() for r in caplog.records)


def _capture_response_widths(monkeypatch) -> dict[str, float]:
    """Record the widths the CLI passes to get_instrumental_response."""
    import tauclean.scripts.cli_tauclean as cli

    captured: dict[str, float] = {}
    original = cli.get_instrumental_response

    def spy(profile, period, **kwargs):
        if not kwargs.get("return_components"):
            captured.update(kwargs)
        return original(profile, period, **kwargs)

    monkeypatch.setattr(cli, "get_instrumental_response", spy)
    return captured


def test_response_components_are_passed_through(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch
) -> None:
    from tauclean.response import channel_dm_smear

    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    captured = _capture_response_widths(monkeypatch)

    execute_tauclean(
        _args(
            str(profile),
            coherent=False,
            dm=50.0,
            freq=0.154,
            bandwidth=0.03072,
            nchan=3072,
            native_dt=200.0,
            post_dt=300.0,
        )
    )

    assert captured["r_dm_width"] == pytest.approx(
        channel_dm_smear(50.0, 0.154, 0.03072, 3072)
    )
    assert captured["r_dm_width"] > 0
    assert captured["r_pb_width"] == pytest.approx(500.0 / len(thin_profile))
    assert captured["r_av_width"] == pytest.approx(0.2)
    assert captured["r_pd_width"] == pytest.approx(0.3)


def test_coherent_flag_removes_dm_smearing(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    captured = _capture_response_widths(monkeypatch)

    execute_tauclean(_args(str(profile), coherent=True, dm=50.0))

    assert captured["r_dm_width"] == 0.0


@pytest.mark.parametrize("option", ["native_dt", "post_dt"])
def test_negative_response_time_is_rejected(
    thin_profile: np.ndarray, tmp_path, option: str
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with pytest.raises(SystemExit):
        execute_tauclean(_args(str(profile), **{option: -1.0}))


def test_post_dt_option_is_parsed(monkeypatch) -> None:
    import tauclean.scripts.cli_tauclean as cli

    seen = {}
    monkeypatch.setattr(
        cli, "execute_tauclean", lambda a: seen.update(vars(a))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tauclean",
            "p.txt",
            "--tau",
            "20",
            "--post-dt",
            "250",
            "--native-dt",
            "50",
        ],
    )

    cli.main()

    assert seen["post_dt"] == 250.0
    assert seen["native_dt"] == 50.0


def _spy_clean_taus(monkeypatch) -> list[float]:
    import tauclean.scripts.cli_tauclean as cli

    taus: list[float] = []
    original = cli.clean

    def spy(data, tau, **kwargs):
        taus.append(float(tau))
        return original(data, tau, **kwargs)

    monkeypatch.setattr(cli, "clean", spy)
    return taus


def test_search_minimum_is_raised_to_resolvable_tau(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch, caplog
) -> None:
    from tauclean.fom import min_search_tau

    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    taus = _spy_clean_taus(monkeypatch)
    floor = min_search_tau(500.0, len(thin_profile))

    with caplog.at_level("WARNING", logger="tauclean.scripts.cli_tauclean"):
        execute_tauclean(_args(str(profile), tau=None, search=(0.1, 3.0, 0.5)))

    assert min(taus) == pytest.approx(floor)
    assert "search minimum is raised" in caplog.text


def test_search_above_the_minimum_is_unchanged(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch, caplog
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    taus = _spy_clean_taus(monkeypatch)

    with caplog.at_level("WARNING", logger="tauclean.scripts.cli_tauclean"):
        execute_tauclean(_args(str(profile), tau=None, search=(5.0, 7.0, 1.0)))

    assert min(taus) == pytest.approx(5.0)
    assert "search minimum is raised" not in caplog.text


def test_search_entirely_below_resolvable_tau_is_rejected(
    thin_profile: np.ndarray, tmp_path
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with pytest.raises(SystemExit) as exc:
        execute_tauclean(
            _args(str(profile), tau=None, search=(0.05, 0.5, 0.1))
        )

    assert exc.value.code == 1


def test_single_tau_below_resolvable_minimum_warns(
    thin_profile: np.ndarray, tmp_path, serial_pool, caplog
) -> None:
    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)

    with caplog.at_level("WARNING", logger="tauclean.scripts.cli_tauclean"):
        execute_tauclean(_args(str(profile), tau=0.2))

    assert "cannot be resolved" in caplog.text


def test_cli_options_reach_the_core_code(
    thin_profile: np.ndarray, tmp_path, serial_pool, monkeypatch
) -> None:
    import tauclean.scripts.cli_tauclean as cli

    profile = tmp_path / "profile.txt"
    np.savetxt(profile, thin_profile)
    clean_kwargs: dict[str, object] = {}
    widths: dict[str, float] = {}
    original_clean = cli.clean
    original_response = cli.get_instrumental_response

    def spy_clean(data, tau, **kwargs):
        clean_kwargs.update(kwargs)
        return original_clean(data, tau, **kwargs)

    def spy_response(data, period, **kwargs):
        if not kwargs.get("return_components"):
            widths.update(kwargs)
        return original_response(data, period, **kwargs)

    monkeypatch.setattr(cli, "clean", spy_clean)
    monkeypatch.setattr(cli, "get_instrumental_response", spy_response)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tauclean",
            str(profile),
            "--tau",
            "20",
            "--period",
            "500",
            "--dm",
            "50",
            "--freq",
            "0.154",
            "--bandwidth",
            "0.03072",
            "--nchan",
            "3072",
            "--native-dt",
            "200",
            "--post-dt",
            "300",
            "--clean-threshold",
            "4.5",
            "--gain",
            "0.05",
            "--iter-lim",
            "3",
            "--ncpus",
            "1",
            "--plots",
            "none",
            "--nowrite",
        ],
    )

    cli.main()

    assert clean_kwargs["threshold"] == 4.5
    assert clean_kwargs["iter_limit"] == 3
    assert clean_kwargs["gain"] == 0.05
    assert clean_kwargs["period"] == 500.0
    assert widths["r_av_width"] == pytest.approx(0.2)
    assert widths["r_pd_width"] == pytest.approx(0.3)
    from tauclean.response import channel_dm_smear

    assert widths["r_dm_width"] == pytest.approx(
        channel_dm_smear(50.0, 0.154, 0.03072, 3072)
    )
