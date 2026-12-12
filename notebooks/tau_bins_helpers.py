"""Helpers for the tau-vs-number-of-phase-bins notebook.

These live in a module (not the notebook) so that ``multiprocessing`` workers
can import them under the ``spawn`` start method used on macOS/Windows.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np

from cpu_limit import pool_size

from tauclean.fom import LEGACY_FOM_WEIGHTS
from tauclean.fom import oversubtraction_onset as pkg_onset

from tauclean import (
    TauSearchAnalyzer,
    clean,
    get_instrumental_response,
    get_kernel,
    get_restoring_function,
)
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
)

# Silence the very chatty per-run CLEAN logging
logging.getLogger("tauclean").setLevel(logging.ERROR)
for _name in list(logging.root.manager.loggerDict):
    if _name.startswith("tauclean"):
        logging.getLogger(_name).setLevel(logging.ERROR)
        logging.getLogger(_name).handlers.clear()

MIN_OK_TRIALS = 8  # need this many successful CLEAN runs to attempt an estimate

_QUIET = logging.getLogger("tauclean_nb_quiet")
_QUIET.setLevel(logging.CRITICAL)
_QUIET.addHandler(logging.NullHandler())
_QUIET.propagate = False


@dataclass(frozen=True)
class SimConfig:
    period: float = 100.0  # ms
    n_hi: int = 8192  # resolution of the "truth" signal
    pulse_phase: float = 0.8  # late in the period so the scattering tail wraps
    # Wrap the PBF around the pulse period (tauclean's default), both when
    # simulating and when CLEAN builds its trial kernels.
    periodic_kernel: bool = True
    # CLEAN iteration limit (tauclean's default is 1000; it can truncate the
    # cleaning at high S/N, which matters for the over-subtraction edge).
    iter_limit: int = 1000
    sigma_ms: float = 2.0  # intrinsic Gaussian std. dev.
    kernel: str = "thin"
    snr_ref: float = 100.0  # peak S/N of the profile when folded at n_ref bins
    n_ref: int = 1024
    snr_mode: str = "integrated"  # or "peak"
    # Optional multi-component intrinsic pulse: ((phase, sigma_ms, amp), ...).
    # If None, a single Gaussian from pulse_phase / sigma_ms is used.
    components: tuple | None = None


def hires_intrinsic(cfg: SimConfig) -> np.ndarray:
    """Noise-free intrinsic pulse at high resolution (peak normalised to 1),
    built with tauclean's own ``create_intrinsic_pulse``."""
    comps = cfg.components or ((cfg.pulse_phase, cfg.sigma_ms, 1.0),)
    bins_per_ms = cfg.n_hi / cfg.period
    intrinsic = create_intrinsic_pulse(
        [ph * cfg.n_hi for ph, _, _ in comps],
        [sig * bins_per_ms for _, sig, _ in comps],
        [amp for _, _, amp in comps],
        nbins=cfg.n_hi,
    )
    return intrinsic / intrinsic.max()


def hires_scattered(cfg: SimConfig, tau: float) -> np.ndarray:
    """Noise-free scattered profile at high time resolution.

    Uses tauclean's cyclic ``create_scattered_profile`` (circular convolution
    with a periodic PBF, so the tail wraps from the end of the profile back to
    its start). Noise is added later, after folding, so the S/N is not applied
    here. The tiny restoring-function width (one high-res sample) is
    negligible: the real bin-width smearing comes from folding."""
    _, scattered, _ = create_scattered_profile(
        hires_intrinsic(cfg),
        tau,
        cfg.period / cfg.n_hi,
        pbftype=cfg.kernel,
        period=cfg.period,
        snr=1e15,  # effectively noise-free
        periodic_kernel=cfg.periodic_kernel,
    )
    return scattered


def fold(hires: np.ndarray, nbins: int) -> np.ndarray:
    """Fold to ``nbins`` by averaging the high-res samples in each bin."""
    return hires.reshape(nbins, -1).mean(axis=1)


def noise_sigma(cfg: SimConfig, hires: np.ndarray, nbins: int) -> float:
    """Per-bin noise std. dev. at ``nbins``.

    'integrated': the same total data are folded differently, so averaging
    k = n_hi/nbins samples lowers per-bin noise by sqrt(k). The noise level is
    calibrated so the peak S/N at ``cfg.n_ref`` bins equals ``cfg.snr_ref``.
    'peak': peak S/N is held at ``cfg.snr_ref`` at every nbins.
    """
    if cfg.snr_mode == "peak":
        return fold(hires, nbins).max() / cfg.snr_ref
    sigma_ref = fold(hires, cfg.n_ref).max() / cfg.snr_ref
    return sigma_ref * np.sqrt(nbins / cfg.n_ref)


def make_profile(cfg: SimConfig, tau: float, nbins: int, rng) -> tuple:
    hires = hires_scattered(cfg, tau)
    clean_sig = fold(hires, nbins)
    sigma = noise_sigma(cfg, hires, nbins)
    return clean_sig, clean_sig + rng.normal(0, sigma, nbins), sigma


def response_funcs(profile: np.ndarray, period: float):
    """Instrumental response + restoring function for a coherently
    de-dispersed profile: only the profile bin width contributes."""
    bin_w = period / len(profile)
    resp, width = get_instrumental_response(
        profile,
        period,
        r_dm_width=0.0,
        r_pb_width=bin_w,
        r_av_width=0.0,
        r_pd_width=0.0,
    )
    return resp, get_restoring_function(profile, period, width)


def tau_grid(tau_true: float, lo=0.25, hi=2.5, n=19) -> np.ndarray:
    """Trial taus, bracketing the true value (as a user would after a
    first look at the profile)."""
    return np.linspace(lo * tau_true, hi * tau_true, n)


def _clean_one(args):
    """CLEAN at one tau; returns None if CLEAN itself fails (e.g. a degenerate
    component), which is itself informative at coarse resolution."""
    profile, tau, kw = args
    try:
        return clean(profile, tau, **kw)
    except Exception:
        return None


def search(profile, taus, cfg: SimConfig, pool=None, return_results=False):
    """Run CLEAN over ``taus`` and estimate the best tau.

    Returns (best, err) or (best, err, results). best/err are NaN on failure.
    """
    resp, rest = response_funcs(profile, cfg.period)
    kw = dict(
        period=cfg.period,
        kernel=get_kernel(cfg.kernel, periodic=cfg.periodic_kernel),
        inst_resp_func=resp,
        rest_func=rest,
        logger=_QUIET,
        iter_limit=cfg.iter_limit,
    )
    jobs = [(profile, t, kw) for t in taus]
    results = pool.map(_clean_one, jobs) if pool else [
        _clean_one(j) for j in jobs
    ]
    results = sorted((r for r in results if r is not None), key=lambda r: r.tau)
    if len(results) < MIN_OK_TRIALS:
        nan = (np.nan, np.nan)
        return (*nan, results) if return_results else nan
    try:
        est = TauSearchAnalyzer(logger=_QUIET).estimate_best_tau(results)
        best, err = est.best_tau, est.uncertainty
    except Exception:
        best, err = np.nan, np.nan
    return (best, err, results) if return_results else (best, err)


def _trial(args):
    """One (nbins, tau_true, seed) trial, serial inside (pool parallelises
    over trials)."""
    cfg, nbins, tau_true, seed, grid = args
    rng = np.random.default_rng(seed)
    _, prof, _ = make_profile(cfg, tau_true, nbins, rng)
    taus = tau_grid(tau_true) if grid is None else grid
    best, err = search(prof, taus, cfg)
    return nbins, tau_true, seed, best, err


def run_trials(
    cfg, nbins_list, taus_true, n_real, ncpus=None, seed0=1000, grid=None
):
    """If ``grid`` is given it is used as the (blind) trial-tau grid for every
    case; otherwise the grid brackets each true tau."""
    jobs = [
        (cfg, n, t, seed0 + i, grid)
        for n in nbins_list
        for t in taus_true
        for i in range(n_real)
    ]
    with mp.Pool(pool_size(ncpus)) as pool:
        out = pool.map(_trial, jobs, chunksize=1)
    return np.array(out)


# ---------------------------------------------------------------------------
# Per-FOM tau estimates (to see which figure of merit, if any, is misleading)
# ---------------------------------------------------------------------------
FOM_NAMES = ["f_r", "gamma", "f_c", "r_sigma", "r_phi"]
# "combined" is the pre-onset (legacy-weight) combination, kept so earlier notebooks stay
# comparable; "onset" is the fixed-threshold onset; "onset_knee" is the package default.
ESTIMATORS = ["combined"] + FOM_NAMES + ["onset", "onset_knee"]


def residual_noise_stat(result) -> float:
    """Exploratory 'is the residual noise-like?' statistic (not a package FOM).

    After CLEAN, a correct tau leaves residuals whose on-pulse rms matches the
    off-pulse rms (ratio -> 1). Under-subtraction leaves positive structure and
    over-subtraction leaves negative holes; both raise the on-pulse rms.
    """
    return abs(result.on_rms / result.off_rms - 1.0)


# Expected value of f_r for pure Gaussian noise: E[z^2 ; z < -1.5] = 1.5*phi(1.5) + Q(1.5)
F_R_WHITE = 1.5 * 0.129518 + 0.066807  # ~0.261
ONSET_K = 3.0  # chosen a priori (not tuned): "clearly above the noise floor"


def oversubtraction_onset(
    taus, f_r, k: float = ONSET_K, expected: float = F_R_WHITE
) -> float:
    """Exploratory estimator: the tau at which the positivity FOM f_r first
    rises above ``k`` x its white-noise expectation, i.e. where CLEAN starts to
    leave negative holes in the residual (over-subtraction). Linear
    interpolation between grid points. NaN if it never does."""
    thr = k * expected
    f_r = np.asarray(f_r, float)
    above = np.where(f_r > thr)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan
    i = above[0]
    f0, f1 = f_r[i - 1], f_r[i]
    return float(taus[i - 1] + (thr - f0) / (f1 - f0) * (taus[i] - taus[i - 1]))


def estimates_from_results(results) -> dict:
    """Best-tau estimate from each FOM individually, the package's combined
    estimate, and the exploratory over-subtraction-onset estimate."""
    from tauclean.fom import find_fom_tau_peaks

    out = {k: np.nan for k in ESTIMATORS}
    out["combined_err"] = np.nan
    if len(results) < MIN_OK_TRIALS:
        return out
    analyzer = TauSearchAnalyzer(logger=_QUIET)
    taus, series = analyzer.build_series(results)
    for s in series:
        try:
            r = find_fom_tau_peaks(
                taus, np.asarray(s.values, float), alt_operation=s.alt_operation,
                prominence_bounds=(0.2, None), height_bounds=(0.05, None),
                logger=_QUIET, name=s.name,
            )
            if r.tau_estimate is not None:
                out[s.name] = r.tau_estimate
        except Exception:
            pass
    try:
        est = analyzer.estimate_best_tau(
            results, fom_weights=LEGACY_FOM_WEIGHTS, fractional_error_floor=0.0
        )
        out["combined"], out["combined_err"] = est.best_tau, est.uncertainty
    except Exception:
        pass
    f_r = next(s.values for s in series if s.name == "f_r")
    out["onset"] = oversubtraction_onset(taus, f_r)
    out["onset_knee"] = pkg_onset(taus, f_r, logger=_QUIET)
    return out


def search_detailed(profile, taus, cfg: SimConfig):
    resp, rest = response_funcs(profile, cfg.period)
    kw = dict(period=cfg.period,
              kernel=get_kernel(cfg.kernel, periodic=cfg.periodic_kernel),
              inst_resp_func=resp, rest_func=rest, logger=_QUIET,
              iter_limit=cfg.iter_limit)
    results = [_clean_one((profile, t, kw)) for t in taus]
    results = sorted((r for r in results if r is not None), key=lambda r: r.tau)
    return estimates_from_results(results), results


def _trial_detailed(args):
    cfg, nbins, tau_true, seed, grid = args
    rng = np.random.default_rng(seed)
    _, prof, _ = make_profile(cfg, tau_true, nbins, rng)
    taus = tau_grid(tau_true) if grid is None else grid
    est, _ = search_detailed(prof, taus, cfg)
    return [nbins, tau_true, seed] + [est[k] for k in ESTIMATORS]


def run_trials_detailed(cfg, nbins_list, taus_true, n_real, ncpus=None,
                        seed0=1000, grid=None):
    """Columns: nbins, tau_true, seed, then one column per ESTIMATORS entry."""
    jobs = [(cfg, n, t, seed0 + i, grid)
            for n in nbins_list for t in taus_true for i in range(n_real)]
    with mp.Pool(pool_size(ncpus)) as pool:
        return np.array(pool.map(_trial_detailed, jobs, chunksize=1))


# ---------------------------------------------------------------------------
# f_r curves (for exploring the over-subtraction onset metric)
# ---------------------------------------------------------------------------
def _trial_fr(args):
    """One trial: positivity f_r(tau) for several values of the threshold
    parameter x, plus simple residual statistics at each trial tau."""
    from tauclean.fom import FigureOfMeritEvaluator

    cfg, nbins, tau_true, seed, grid, xs = args
    rng = np.random.default_rng(seed)
    _, prof, _ = make_profile(cfg, tau_true, nbins, rng)
    taus = tau_grid(tau_true) if grid is None else grid
    resp, rest = response_funcs(prof, cfg.period)
    kw = dict(period=cfg.period,
              kernel=get_kernel(cfg.kernel, periodic=cfg.periodic_kernel),
              inst_resp_func=resp, rest_func=rest, logger=_QUIET,
              iter_limit=cfg.iter_limit)
    results = [_clean_one((prof, t, kw)) for t in taus]
    results = sorted((r for r in results if r is not None), key=lambda r: r.tau)
    ev = FigureOfMeritEvaluator(logger=_QUIET)
    fr = np.array([[ev.positivity(r.profile, r.off_rms, m=1.0, x=x) for x in xs]
                   for r in results]).reshape(len(results), len(xs))
    # fraction of ALL bins below -1.5 sigma_off, and mean residual / sigma_off
    st = np.array([[np.mean(r.profile < -1.5 * r.off_rms),
                    np.mean(r.profile) / r.off_rms,
                    r.niter] for r in results]).reshape(len(results), 3)
    return nbins, tau_true, seed, np.array([r.tau for r in results]), fr, st


def run_fr_curves(cfg, nbins_list, taus_true, n_real, xs=(1.0, 1.5, 2.0),
                  ncpus=None, seed0=1000, grid=None):
    """List of (nbins, tau_true, seed, taus, fr[n_tau, len(xs)], stats[n_tau, 3: neg-frac, mean/sigma, niter])."""
    jobs = [(cfg, n, t, seed0 + i, grid, tuple(xs))
            for n in nbins_list for t in taus_true for i in range(n_real)]
    with mp.Pool(pool_size(ncpus)) as pool:
        return pool.map(_trial_fr, jobs, chunksize=1)
