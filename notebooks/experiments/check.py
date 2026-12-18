"""Pass/fail check of the standing benchmark against recorded thresholds.

The thresholds are floors set a little below the results obtained with the
current package defaults (onset weight 1.0, r_phi 0.1, knee ``ktop = 30``,
gain-scaled CLEAN, frozen stopping noise) at S/N = 100, N = 512, over 6 shapes
x 8 realisations. They are meant to catch regressions, not to define the
method's accuracy; update them deliberately (with the evidence) when the
defaults change.

Run from ``notebooks/``::

    python -m experiments.check --estimator auto
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace

import numpy as np

from tauclean import DEFAULT_FOM_WEIGHTS

from .benchmark import Benchmark
from .schemes import make_scheme, success, tidy


@dataclass(frozen=True)
class Threshold:
    name: str
    scheme: str  # 'onset' or 'default'
    regime: str  # 'main' (by tau/dt) or 'stress'
    ratio: float | None  # tau/dt for the main grid
    metric: str  # 'success', 'median_lo', 'median_hi', 'nan'
    bound: float  # success/median_lo: >= bound; median_hi/nan: <= bound


def _t(scheme, regime, ratio, metric, bound):
    nm = f"{scheme} {metric} ({regime}" + (f", tau/dt={ratio:g})" if ratio else ")")
    return Threshold(nm, scheme, regime, ratio, metric, bound)


#: Floors for the 'auto' estimator (S/N = 100). Observed: onset success 0.98 /
#: 1.00 / 1.00 and default 0.81 / 1.00 / 1.00 at tau/dt = 16 / 32 / 64; stress
#: 1.00; median tau_hat/tau 0.93-0.95.
THRESHOLDS = {
    "auto": [
        _t("onset", "main", 16, "success", 0.90),
        _t("onset", "main", 32, "success", 0.95),
        _t("onset", "main", 64, "success", 0.95),
        _t("default", "main", 16, "success", 0.70),
        _t("default", "main", 32, "success", 0.95),
        _t("default", "main", 64, "success", 0.95),
        _t("default", "main", 32, "median_lo", 0.85),
        _t("default", "main", 32, "median_hi", 1.05),
        _t("default", "main", 64, "median_lo", 0.85),
        _t("default", "main", 64, "median_hi", 1.05),
        _t("default", "main", 32, "nan", 0.0),
        _t("onset", "stress", None, "success", 0.95),
        _t("default", "stress", None, "success", 0.95),
        _t("default", "stress", None, "nan", 0.0),
    ],
}


def _spline_floor(t: Threshold) -> Threshold:
    # The spline estimator is a little weaker at tau/dt = 16 (onset 0.92, default 0.75).
    if t.ratio == 16 and t.metric == "success":
        return replace(t, bound=0.85 if t.scheme == "onset" else 0.65)
    return t


THRESHOLDS["spline"] = [_spline_floor(t) for t in THRESHOLDS["auto"]]


def evaluate_benchmark(main: list[dict], stress: list[dict]):
    """Per-threshold observed value, for the default weights and the onset alone."""
    schemes = {"onset": make_scheme(onset=1.0), "default": make_scheme(**DEFAULT_FOM_WEIGHTS)}
    dm = tidy(main, schemes, floor=0.10)
    ds = tidy(stress, schemes, floor=0.10)
    return dm, ds


def observed(t: Threshold, dm, ds) -> float:
    d = ds if t.regime == "stress" else dm
    d = d[d.scheme == t.scheme]
    if t.ratio is not None:
        d = d[d.ratio == t.ratio]
    v = d["est_over_true"]
    if t.metric == "success":
        return success(v)
    if t.metric in ("median_lo", "median_hi"):
        return float(np.nanmedian(v))
    if t.metric == "nan":
        return float(v.isna().mean())
    raise ValueError(t.metric)


def run_check(bench: Benchmark, ncpus=None, log=print) -> bool:
    """Run (or load) the benchmark and compare with the thresholds."""
    if bench.estimator not in THRESHOLDS:
        raise ValueError(f"no thresholds recorded for estimator {bench.estimator!r}")
    main, stress = bench.run(ncpus=ncpus, log=log)
    dm, ds = evaluate_benchmark(main, stress)
    ok_all = True
    for t in THRESHOLDS[bench.estimator]:
        val = observed(t, dm, ds)
        ok = val <= t.bound if t.metric in ("median_hi", "nan") else val >= t.bound
        ok_all &= ok
        cmp = "<=" if t.metric in ("median_hi", "nan") else ">="
        log(f"{'PASS' if ok else 'FAIL'}  {t.name:55s} {val:6.3f} {cmp} {t.bound:.3f}")
    return bool(ok_all)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--estimator", default="auto", choices=sorted(THRESHOLDS))
    p.add_argument("--ncpus", type=int, default=None, help="at most 4 are ever used")
    a = p.parse_args(argv)
    return 0 if run_check(replace(Benchmark(), estimator=a.estimator), ncpus=a.ncpus) else 1


if __name__ == "__main__":
    sys.exit(main())
