"""Tests for the notebooks/experiments package and the recovery benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

experiments = pytest.importorskip("experiments")

from experiments import (  # noqa: E402
    Benchmark,
    SimConfig,
    code_version,
    make_scheme,
    pool_size,
    success,
)
from experiments import runner  # noqa: E402
from experiments.check import run_check  # noqa: E402

from dataclasses import replace  # noqa: E402

from tauclean import DEFAULT_FOM_WEIGHTS  # noqa: E402


def test_pool_size_is_capped_at_four() -> None:
    assert pool_size() == 4
    assert pool_size(64) == 4
    assert pool_size(2) == 2
    assert pool_size(0) == 4
    assert pool_size(-3) == 1


def test_make_scheme_zero_fills_and_rejects_unknown() -> None:
    w = make_scheme(onset=1.0)
    assert w["onset"] == 1.0
    assert w["r_phi"] == 0.0
    assert set(w) == set(DEFAULT_FOM_WEIGHTS)
    with pytest.raises(KeyError):
        make_scheme(nonsense=1.0)


def test_success_counts_nan_as_failure() -> None:
    v = pd.Series([1.0, 1.1, 1.3, np.nan])
    assert success(v, tol=0.15) == pytest.approx(0.5)


def test_code_version_is_stable() -> None:
    assert code_version() == code_version()
    assert len(code_version()) == 12


def test_cache_is_reused_then_invalidated_by_code_or_config(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_run_grid(cfg, shapes, ratios, axis, n_real, seed0, ncpus=None):
        calls.append(1)
        return [{"seed": seed0 + i, "shape": "s"} for i in range(n_real)]

    monkeypatch.setattr(runner, "run_grid", fake_run_grid)
    cfg = SimConfig()
    path = tmp_path / "c.pkl"
    args = (path, cfg, {"narrow": ()}, [8], "dt", 4, 100)
    quiet = lambda *_: None  # noqa: E731

    first = runner.run_cached(*args, log=quiet)
    runner.run_cached(*args, log=quiet)
    assert len(calls) == 1
    assert [r["split"] for r in first] == ["dev", "dev", "val", "val"]

    runner.run_cached(path, replace(cfg, snr=10.0), *args[2:], log=quiet)  # config change
    assert len(calls) == 2

    monkeypatch.setattr(runner, "code_version", lambda: "changed")  # code change
    runner.run_cached(path, replace(cfg, snr=10.0), *args[2:], log=quiet)
    assert len(calls) == 3


def test_benchmark_cache_paths_encode_estimator_and_snr() -> None:
    b = Benchmark(estimator="spline", snr=50.0)
    assert "spline_snr50_main" in b._path("main")
    assert b.sim_config(1024).nbins == 1024
    assert b.sim_config().onpulse == "spline"


def test_small_benchmark_recovers_tau(tmp_path) -> None:
    """Fast regression check: the onset recovers tau for resolved scattering.

    Three shapes at tau/dt = 32 and 64 (N = 256, S/N = 100, one realisation)
    on a coarse trial grid, so the tolerance is looser (30 %) than in the full
    benchmark; it guards against a broken CLEAN/FOM/onset chain.
    """
    from experiments import tidy

    bench = Benchmark(
        nbins=256, grid=(1.0, 50.0, 50), shapes=("narrow", "medium", "double (equal)"),
        ratios=(32, 64), n_real=1, cache_dir=str(tmp_path),
    )
    recs = bench.run_main(ncpus=2, log=lambda *_: None)
    assert len(recs) == 6

    df = tidy(recs, {"onset": make_scheme(onset=1.0), "default": make_scheme(**DEFAULT_FOM_WEIGHTS)})
    for scheme in ("onset", "default"):
        v = df[df.scheme == scheme]["est_over_true"]
        assert success(v, tol=0.30) == 1.0, (scheme, v.tolist())
        assert 0.8 < v.median() < 1.1


@pytest.mark.slow
@pytest.mark.parametrize("estimator", ["auto", "spline"])
def test_standing_benchmark_meets_thresholds(estimator: str) -> None:
    """Full benchmark (about 4 minutes per estimator; cached in notebooks/data)."""
    import os

    cwd = os.getcwd()
    os.chdir(os.path.join(os.path.dirname(experiments.__file__), ".."))
    try:
        assert run_check(replace(Benchmark(), estimator=estimator), ncpus=4, log=print)
    finally:
        os.chdir(cwd)
