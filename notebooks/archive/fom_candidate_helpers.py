"""Helpers for prototyping candidate figures of merit (``fom_candidate_metrics.ipynb``).

Two candidates, both computed from the CLEAN *residual only* (never the
reconstruction):

1. ``f_r+``: the positive-excess mirror of the package's ``f_r``. Together with
   the over-subtraction onset of ``f_r`` it brackets a plateau of acceptable tau.
2. Residual whiteness: lagged autocorrelation of the on-pulse residual, expressed
   in units of its white-noise standard error (which grows as the on-pulse region
   shrinks), referenced to the off-pulse residual.

Per-trial raw statistics are stored so every estimator built from them can be
evaluated offline without re-running CLEAN.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from cpu_limit import pool_size

import fom_scheme_helpers as fh
from tauclean import clean, get_kernel
from tauclean.fom import oversubtraction_onset, positivity_null_expectation

CAND_X = (1.0, 1.5, 2.0)  # thresholds (in off-pulse sigma) for f_r+
K_LAGS = 5  # autocorrelation lags 1..K


def _lag_stat(r: np.ndarray, mask: np.ndarray, k: int):
    """Mean lag-k product (in units of the off-pulse variance) over pairs
    (i, i+k) with both bins in ``mask`` (cyclic), and the number of pairs."""
    pair = mask & np.roll(mask, -k)
    n = int(pair.sum())
    if n == 0:
        return np.nan, 0
    return float((r * np.roll(r, -k))[pair].mean()), n


def candidate_metrics(res, rng=None) -> np.ndarray:
    """Flat vector of candidate statistics for one CLEAN result.

    Layout: [fr_pos(x) for x in CAND_X] + [z_on(1..K)] + [n_pairs_on(1..K)] +
            [W_on, W_all, n_on, W_off, n_off_pairs_1, z1_all]

    ``z_on(k)`` is the on-pulse lag-k product mean minus the off-pulse one, in
    units of its white-noise standard error sqrt(1/n_on + 1/n_off), so for
    white noise it is ~N(0, 1) and ``W_on = mean(z_on**2)`` is ~chi2_K / K.
    ``W_all`` uses every bin. ``W_off`` is the same statistic for the off-pulse
    bins alone (a check that the off-pulse noise is white).
    """
    sig = res.off_rms
    r = (np.asarray(res.profile, float) - res.off_mean) / sig
    N = r.size
    on = np.zeros(N, bool)
    on[res.on_bins] = True
    off = np.zeros(N, bool)
    off[res.off_bins] = True

    fr_pos = [float(np.sum(r[r > x] ** 2) / N) for x in CAND_X]

    z_on, n_pairs, z_all, z_off = [], [], [], []
    n_off1 = 0
    for k in range(1, K_LAGS + 1):
        r_on, n_on_k = _lag_stat(r, on, k)
        r_off, n_off_k = _lag_stat(r, off, k)
        if k == 1:
            n_off1 = n_off_k
        if n_on_k and n_off_k:
            z_on.append((r_on - r_off) / np.sqrt(1.0 / n_on_k + 1.0 / n_off_k))
        else:
            z_on.append(np.nan)
        z_off.append(r_off * np.sqrt(n_off_k) if n_off_k else np.nan)
        n_pairs.append(n_on_k)
        r_all, n_all = _lag_stat(r, np.ones(N, bool), k)
        z_all.append(r_all * np.sqrt(n_all))
    w_on = float(np.nanmean(np.square(z_on))) if np.any(np.isfinite(z_on)) else np.nan
    w_all = float(np.mean(np.square(z_all)))
    w_off = float(np.nanmean(np.square(z_off))) if np.any(np.isfinite(z_off)) else np.nan

    return np.array(
        fr_pos + z_on + n_pairs
        + [w_on, w_all, float(on.sum()), w_off, float(n_off1), z_all[0]],
        float,
    )


_IDX = {}
_i = 0
for _x in CAND_X:
    _IDX[f"fr_pos_{_x:g}"] = _i; _i += 1
for _k in range(1, K_LAGS + 1):
    _IDX[f"z_on_{_k}"] = _i; _i += 1
for _k in range(1, K_LAGS + 1):
    _IDX[f"n_pairs_{_k}"] = _i; _i += 1
for _n in ("W_on", "W_all", "n_on", "W_off", "n_off", "z1_all"):
    _IDX[_n] = _i; _i += 1
N_CAND = _i


def col(rec: dict, name: str) -> np.ndarray:
    """One candidate statistic against trial tau for a record."""
    return rec["cand"][:, _IDX[name]]


# --------------------------------------------------------------------------
# CLEAN runs
# --------------------------------------------------------------------------
def run_search_ext(cfg: fh.SchemeConfig, profile: np.ndarray, taus, rng, onpulse="auto"):
    resp, rest = fh.response_funcs(cfg, profile)
    kernel = get_kernel(cfg.kernel, periodic=cfg.periodic_kernel)
    taus_ok, foms, cand = [], [], []
    for t in taus:
        try:
            r = clean(
                profile, float(t), period=cfg.period, gain=cfg.gain, kernel=kernel,
                inst_resp_func=resp, rest_func=rest, logger=fh._QUIET,
                iter_limit=cfg.iter_limit, onpulse_estimator=onpulse,
            )
        except Exception:
            continue
        f = r.figures_of_merit
        taus_ok.append(float(t))
        foms.append([getattr(f, n) for n in fh._FOM_FIELDS])
        cand.append(candidate_metrics(r, rng))
    return np.array(taus_ok), np.array(foms, float), np.array(cand, float)


def onpulse_string(cfg, components, tau, profile, window):
    """User-style on-pulse window 'START END' (bins) picked by eye from the
    observed profile: from ``pre`` x W_eq before its (smoothed) peak to
    ``post`` x W_eq plus ``post_tau`` x tau after it. ``window=None`` -> 'auto'."""
    if window is None:
        return "auto"
    pre, post, post_tau = window
    w_bins = fh.equivalent_width(cfg, components) / cfg.dt
    smooth = np.convolve(np.r_[profile[-2:], profile, profile[:2]], np.ones(5) / 5, mode="valid")
    peak = int(np.argmax(smooth))
    start = int(round(peak - pre * w_bins))
    end = int(round(peak + post * w_bins + post_tau * tau / cfg.dt))
    n = cfg.nbins
    if end - start >= n - 8:  # leave a few off-pulse bins
        end = start + n - 8
    return f"{start % n} {end % n}"


def _trial(job):
    cfg, shape, components, ratio, axis, seed, window = job
    rng = np.random.default_rng(seed)
    tau_true = fh.tau_from_ratio(cfg, components, ratio, axis)
    profile, _ = fh.make_profile(cfg, components, tau_true, rng)
    grid = np.linspace(cfg.grid_lo, cfg.grid_hi, cfg.grid_n)
    onpulse = onpulse_string(cfg, components, tau_true, profile, window)
    taus, foms, cand = run_search_ext(cfg, profile, grid, rng, onpulse)
    return dict(
        shape=shape, ratio=ratio, seed=seed, tau_true=tau_true, nbins=cfg.nbins,
        tau_over_dt=tau_true / cfg.dt,
        tau_over_w=tau_true / fh.equivalent_width(cfg, components),
        taus=taus, foms=foms, cand=cand,
    )


def run_grid_ext(cfg, shapes, ratios, axis="dt", n_real=10, seed0=1000, ncpus=None, onpulse=None):
    jobs = [
        (cfg, name, comps, float(r), axis, seed0 + i, onpulse)
        for name, comps in shapes.items() for r in ratios for i in range(n_real)
    ]
    with mp.Pool(pool_size(ncpus)) as pool:
        return pool.map(_trial, jobs, chunksize=1)


# --------------------------------------------------------------------------
# Offline estimators
# --------------------------------------------------------------------------
def _last_crossing_down(taus, y, thr):
    """tau where y last falls below thr (linear interpolation), i.e. the last
    point above thr and its successor. NaN if y is never above thr or never
    comes back below it."""
    above = np.where(y >= thr)[0]
    if len(above) == 0 or above[-1] == len(y) - 1:
        return np.nan
    i = above[-1]
    y0, y1 = y[i], y[i + 1]
    return float(taus[i] + (y0 - thr) / (y0 - y1) * (taus[i + 1] - taus[i]))


def plateau_edges(rec: dict, x: float = 1.5, kpos: float = 3.0):
    """(tau_lo, tau_hi) in ms. tau_hi: over-subtraction onset of f_r (package
    knee detector). tau_lo: where f_r+ (threshold ``x`` sigma) last falls below
    ``kpos`` x its white-noise expectation, searching up to tau_hi when that is
    known. Either may be NaN."""
    taus = rec["taus"]
    f_r = rec["foms"][:, 1]
    hi = oversubtraction_onset(taus, f_r)
    fp = col(rec, f"fr_pos_{x:g}")
    thr = kpos * positivity_null_expectation(x)
    m = taus <= hi if np.isfinite(hi) else np.ones_like(taus, bool)
    lo = _last_crossing_down(taus[m], fp[m], thr) if m.sum() >= 3 else np.nan
    return lo, hi


def whiteness_curve(rec: dict, which: str = "on"):
    """Whiteness statistic W against trial tau: 'on' = on-pulse window (z-scored
    against the off-pulse residual), 'all' = whole profile."""
    return col(rec, "W_all" if which == "all" else "W_on")


def whiteness_min(taus, curve, smooth: int = 3):
    """tau at the minimum of the (running-mean smoothed) curve; NaN if the curve
    is not finite or its minimum sits on the first/last trial."""
    c = np.asarray(curve, float)
    c = np.where(c > 0, np.log10(np.where(c > 0, c, 1.0)), np.nan)  # W spans decades
    ok = np.isfinite(c)
    if ok.sum() < 5:
        return np.nan
    cs = np.where(ok, c, np.nan)
    k = np.ones(smooth) / smooth
    sm = np.convolve(np.nan_to_num(cs, nan=np.nanmax(cs)), k, mode="same")
    i = int(np.argmin(sm[1:-1])) + 1
    return float(taus[i])
