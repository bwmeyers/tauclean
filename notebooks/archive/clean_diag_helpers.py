"""Helpers for the CLEAN-settings / large-N diagnosis notebook
(``clean_settings_diagnosis.ipynb``).

For every (shape, tau, N, noise realisation) the same noisy profile is cleaned
under several CLEAN configurations (a *mode* x a stopping *threshold*), over a
fixed absolute trial-tau grid. Alongside the package FOMs and the candidate
statistics of ``fom_candidate_helpers`` it records diagnostics that use the
*simulation truth* (where the signal really is, the true noise sigma) to say
*where* CLEAN put its components and where the residual went negative.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np

from cpu_limit import pool_size

import fom_candidate_helpers as fc
import fom_scheme_helpers as fh
from tauclean import clean, get_kernel

# CLEAN configurations: name -> (use a user-defined on-pulse window?, component_window)
MODES = {
    "auto": (False, None),                  # package default: 'auto' on-pulse (7/8 of profile), cc anywhere
    "window": (True, None),                 # user on-pulse window; noise from the large off region; cc anywhere
    "window+cc": (True, "onpulse"),         # as above, and components restricted to the on-pulse window
}

DIAG_NAMES = [
    "init_rms_ratio",     # init_off_rms / true sigma (bias of the noise estimate)
    "final_rms_ratio",    # final off_rms / true sigma
    "niter",
    "ncc",                # unique component bins
    "spur_flux_frac",     # fraction of component flux (cc) placed in truly empty bins
    "n_spur_bins",        # number of unique component bins in truly empty bins
    "res_signal",         # mean residual over signal bins   (units of true sigma)
    "res_empty",          # mean residual over truly empty bins
    "res_all",            # mean residual over all bins
    "res_on",             # mean residual over the on-pulse region used by CLEAN
    "off_mean",           # final off-pulse mean / true sigma
]
_D = {n: i for i, n in enumerate(DIAG_NAMES)}


def dcol(rec: dict, name: str) -> np.ndarray:
    return rec["diag"][:, _D[name]]


def _diagnostics(res, clean_sig: np.ndarray, sigma: float) -> np.ndarray:
    sig_mask = clean_sig > 2.0 * sigma
    empty = clean_sig < 0.5 * sigma
    r = np.asarray(res.profile, float) / sigma
    cc = np.asarray(res.cc, float)
    tot = cc.sum()
    spur = cc[empty].sum() / tot if tot > 0 else np.nan
    on = np.asarray(res.on_bins, int)
    return np.array([
        res.init_off_rms / sigma,
        res.off_rms / sigma,
        float(res.niter),
        float(res.ncc),
        spur,
        float(np.count_nonzero(cc[empty])),
        r[sig_mask].mean() if sig_mask.any() else np.nan,
        r[empty].mean() if empty.any() else np.nan,
        r.mean(),
        r[on].mean() if on.size else np.nan,
        res.off_mean / sigma,
    ])


def run_search_diag(cfg, profile, clean_sig, sigma, taus, thr, onpulse, cc_window, rng, scaling="rms"):
    resp, rest = fh.response_funcs(cfg, profile)
    kernel = get_kernel(cfg.kernel, periodic=cfg.periodic_kernel)
    taus_ok, foms, cand, diag = [], [], [], []
    for t in taus:
        try:
            r = clean(
                profile, float(t), period=cfg.period, gain=cfg.gain, kernel=kernel,
                inst_resp_func=resp, rest_func=rest, logger=fh._QUIET,
                iter_limit=cfg.iter_limit, threshold=thr,
                onpulse_estimator=onpulse, component_window=cc_window,
                component_scaling=scaling,
            )
        except Exception:
            continue
        f = r.figures_of_merit
        taus_ok.append(float(t))
        foms.append([getattr(f, n) for n in fh._FOM_FIELDS])
        cand.append(fc.candidate_metrics(r, rng))
        diag.append(_diagnostics(r, clean_sig, sigma))
    return np.array(taus_ok), np.array(foms, float), np.array(cand, float), np.array(diag, float)


def _trial(job):
    cfg, shape, components, tau_ms, mode, thr, seed, window, scaling = job
    rng = np.random.default_rng(seed)
    profile, clean_sig = fh.make_profile(cfg, components, tau_ms, rng)   # same noise for every mode/thr
    sigma = clean_sig.max() / cfg.snr
    use_window, cc_window = MODES[mode]
    onpulse = fc.onpulse_string(cfg, components, tau_ms, profile, window if use_window else None)
    grid = np.linspace(cfg.grid_lo, cfg.grid_hi, cfg.grid_n)
    taus, foms, cand, diag = run_search_diag(
        cfg, profile, clean_sig, sigma, grid, thr, onpulse, cc_window, np.random.default_rng(seed + 1), scaling
    )
    return dict(
        shape=shape, tau_true=float(tau_ms), nbins=cfg.nbins, mode=mode, thr=float(thr), seed=seed, scaling=scaling,
        tau_over_dt=tau_ms / cfg.dt, tau_over_w=tau_ms / fh.equivalent_width(cfg, components),
        sigma=sigma, taus=taus, foms=foms, cand=cand, diag=diag,
    )


def run_grid_diag(cfg, shapes, taus_ms, modes, thresholds, n_real=4, seed0=1000, window=(3.0, 3.0, 3.0), ncpus=None, scalings=("rms",)):
    jobs = [
        (cfg, name, comps, float(t), m, float(thr), seed0 + i, window, sc)
        for name, comps in shapes.items() for t in taus_ms for m in modes for thr in thresholds
        for sc in scalings for i in range(n_real)
    ]
    with mp.Pool(pool_size(ncpus)) as pool:
        return pool.map(_trial, jobs, chunksize=1)
