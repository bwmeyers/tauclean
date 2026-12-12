"""Offline evaluation of FOM weighting schemes on stored search records."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from tauclean import TauSearchAnalyzer
from tauclean.fom import FigureOfMeritSet

from .sim import QUIET

#: Searches with fewer successful trials than this give no estimate.
MIN_OK_TRIALS = 8

#: Default success tolerance: |tau_hat / tau - 1| < TOL.
TOL = 0.15


# --------------------------------------------------------------------------
# Offline evaluation of weighting schemes
# --------------------------------------------------------------------------
def rebuild_results(taus: np.ndarray, foms: np.ndarray) -> list:
    """Lightweight stand-ins for CleanResult (all the analyzer needs)."""
    return [
        SimpleNamespace(
            tau=float(t),
            figures_of_merit=FigureOfMeritSet(
                consistence=row[0],
                positivity=row[1],
                skewness=row[2],
                total_rms=row[3],
                initial_off_rms=row[4],
                nbins=int(row[5]),
            ),
        )
        for t, row in zip(taus, foms)
    ]


def _zero_weights() -> dict:
    return {k: 0.0 for k in ("onset", "r_phi", "f_r", "gamma", "f_c", "r_sigma")}


def make_scheme(**weights) -> dict:
    """A full weight dict, all zero except those given."""
    w = _zero_weights()
    unknown = set(weights) - set(w)
    if unknown:
        raise KeyError(f"unknown FOM name(s): {sorted(unknown)}")
    w.update(weights)
    return w


def evaluate(records: list[dict], schemes: dict[str, dict], floor: float = 0.0):
    """Best tau for every record under every scheme.

    Returns a list of flat dict rows (tidy format; ``pd.DataFrame(rows)``).
    ``est_over_true`` is NaN when the scheme returns no estimate.
    """
    analyzer = TauSearchAnalyzer(logger=QUIET)
    rows = []
    for rec in records:
        base = {
            k: rec[k]
            for k in ("shape", "ratio", "seed", "tau_true", "tau_over_dt", "tau_over_w", "nbins")
        }
        if len(rec["taus"]) < MIN_OK_TRIALS:
            for name in schemes:
                rows.append({**base, "scheme": name, "best": np.nan,
                             "err": np.nan, "est_over_true": np.nan})
            continue
        results = rebuild_results(rec["taus"], rec["foms"])
        for name, w in schemes.items():
            try:
                est = analyzer.estimate_best_tau(
                    results, fom_weights=w, fractional_error_floor=floor
                )
                best, err = est.best_tau, est.uncertainty
            except Exception:
                best, err = np.nan, np.nan
            rows.append({**base, "scheme": name, "best": best, "err": err,
                         "est_over_true": best / rec["tau_true"]})
    return rows


def fom_curves(rec: dict) -> dict:
    """Named FOM curves (f_r, gamma, f_c, r_sigma, r_phi) for one record."""
    taus, series = TauSearchAnalyzer(logger=QUIET).build_series(
        rebuild_results(rec["taus"], rec["foms"])
    )
    return {"tau": taus, **{s.name: np.asarray(s.values, float) for s in series}}


# --------------------------------------------------------------------------
# Tidy tables and summaries
# --------------------------------------------------------------------------
def tidy(records: list[dict], schemes: dict[str, dict], floor: float = 0.0) -> pd.DataFrame:
    """:func:`evaluate` as a DataFrame with the dev/val ``split`` and an ordered ``scheme``."""
    df = pd.DataFrame(evaluate(records, schemes, floor=floor))
    df["split"] = np.repeat([r["split"] for r in records], len(schemes))
    df["scheme"] = pd.Categorical(df["scheme"], list(schemes), ordered=True)
    return df


def success(v: pd.Series, tol: float = TOL) -> float:
    """Fraction within ``tol`` of the truth; NaN counts as a failure."""
    return float(((v - 1).abs() < tol).mean())


def summarize(g: pd.DataFrame, tol: float = TOL) -> pd.Series:
    """Success, median ratio, 1-sigma half-width and NaN rate of ``est_over_true``."""
    v = g["est_over_true"]
    return pd.Series({
        "success": success(v, tol),
        "median": v.median(),
        "half_width": 0.5 * (v.quantile(0.84) - v.quantile(0.16)),
        "nan": v.isna().mean(),
    })
