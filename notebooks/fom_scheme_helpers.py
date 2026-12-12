"""Helpers for the FOM-weighting-scheme notebook (``fom_weighting_scheme.ipynb``).

Lives in a module (not the notebook) so ``multiprocessing`` workers can import
it under the ``spawn`` start method.

Design: CLEAN is run once per (pulse shape, tau, realisation) over a trial-tau
grid, and the raw figure-of-merit values of every trial are stored. Any
weighting scheme can then be evaluated *offline* by rebuilding light-weight
result objects and calling ``TauSearchAnalyzer.estimate_best_tau``, so
comparing many weightings costs no extra CLEAN runs.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from cpu_limit import pool_size

from tauclean import (
    TauSearchAnalyzer,
    clean,
    get_instrumental_response,
    get_kernel,
    get_restoring_function,
)
from tauclean.fom import FigureOfMeritSet
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
)

for _name in ["tauclean", *list(logging.root.manager.loggerDict)]:
    if _name.startswith("tauclean"):
        logging.getLogger(_name).setLevel(logging.ERROR)
        logging.getLogger(_name).handlers.clear()

_QUIET = logging.getLogger("fom_scheme_quiet")
_QUIET.setLevel(logging.CRITICAL)
_QUIET.addHandler(logging.NullHandler())
_QUIET.propagate = False

MIN_OK_TRIALS = 8

# Intrinsic pulse shapes: tuples of Gaussian components (phase, sigma_ms, amp).
# Extend or edit freely; each is scaled to unit peak. Phases are chosen late in
# the period so the scattering tail wraps (the profile is cyclic).
PULSE_SHAPES: dict[str, tuple] = {
    "narrow": ((0.60, 0.8, 1.0),),
    "medium": ((0.60, 2.0, 1.0),),
    "wide": ((0.60, 5.0, 1.0),),
    "double (equal)": ((0.55, 1.5, 1.0), (0.65, 1.5, 1.0)),
    "double (unequal)": ((0.55, 1.5, 1.0), (0.64, 2.5, 0.4)),
    "triple": ((0.50, 1.2, 0.6), (0.58, 1.5, 1.0), (0.68, 2.5, 0.5)),
    "asymmetric": ((0.60, 1.5, 1.0), (0.62, 4.0, 0.35)),
}


@dataclass(frozen=True)
class SchemeConfig:
    """Everything that defines the simulation and the CLEAN set-up."""

    period: float = 100.0  # ms
    nbins: int = 512  # profile bins -> dt = period / nbins
    n_hi: int = 16384  # hi-res "truth" grid (must be a multiple of nbins)
    snr: float = 100.0  # peak S/N of the *observed* (scattered) profile
    kernel: str = "thin"  # PBF used to simulate AND to deconvolve
    periodic_kernel: bool = True
    iter_limit: int = 20000
    gain: float = 0.01
    onpulse: str = "auto"  # on-pulse estimator: 'auto', 'spline' or 'START END'

    # --- instrumental response actually present in the simulated data (ms) ---
    # (the profile-bin boxcar, period/nbins, is always present from folding)
    dm_smear: float = 0.0  # intra-channel DM smearing
    backend_dt: float = 0.0  # backend sampling
    post_det: float = 0.0  # post-detection filtering

    # --- what CLEAN assumes, as multiples of the true widths above ---
    # 1.0 = perfectly known response; use e.g. 0.5 / 2.0 to test mismatch.
    assumed_scale: float = 1.0

    # --- trial-tau grid: fixed and absolute (ms), since tau is not known a
    # priori. Every case is searched over the same grid. ---
    grid_lo: float = 0.2
    grid_hi: float = 50.0
    grid_n: int = 250

    @property
    def dt(self) -> float:
        return self.period / self.nbins


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
def intrinsic_pulse(cfg: SchemeConfig, components: tuple) -> np.ndarray:
    bins_per_ms = cfg.n_hi / cfg.period
    pulse = create_intrinsic_pulse(
        [ph * cfg.n_hi for ph, _, _ in components],
        [s * bins_per_ms for _, s, _ in components],
        [a for _, _, a in components],
        nbins=cfg.n_hi,
    )
    return pulse / pulse.max()


def equivalent_width(cfg: SchemeConfig, components: tuple) -> float:
    """Area / peak of the intrinsic pulse, in ms."""
    p = intrinsic_pulse(cfg, components)
    return float(p.sum() * cfg.period / cfg.n_hi / p.max())


def _boxcar_smear(x: np.ndarray, width_ms: float, period: float) -> np.ndarray:
    """Circular boxcar smoothing at the resolution of ``x``."""
    k = int(round(width_ms / (period / x.size)))
    if k <= 1:
        return x
    box = np.zeros(x.size)
    box[np.arange(-(k // 2), -(k // 2) + k) % x.size] = 1.0 / k
    return np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(box), n=x.size)


def make_profile(cfg: SchemeConfig, components: tuple, tau: float, rng):
    """Noisy folded profile and the noise-free one."""
    _, hires, _ = create_scattered_profile(
        intrinsic_pulse(cfg, components),
        tau,
        cfg.period / cfg.n_hi,
        pbftype=cfg.kernel,
        period=cfg.period,
        snr=1e15,
        periodic_kernel=cfg.periodic_kernel,
    )
    for w in (cfg.dm_smear, cfg.backend_dt, cfg.post_det):
        if w > 0:
            hires = _boxcar_smear(hires, w, cfg.period)
    clean_sig = hires.reshape(cfg.nbins, -1).mean(axis=1)  # bin-width boxcar
    sigma = clean_sig.max() / cfg.snr
    return clean_sig + rng.normal(0.0, sigma, cfg.nbins), clean_sig


def response_funcs(cfg: SchemeConfig, profile: np.ndarray):
    """Instrumental response + restoring function *as assumed by CLEAN*."""
    s = cfg.assumed_scale
    resp, width = get_instrumental_response(
        profile,
        cfg.period,
        r_dm_width=s * cfg.dm_smear,
        r_pb_width=cfg.dt,  # known exactly
        r_av_width=s * cfg.backend_dt,
        r_pd_width=s * cfg.post_det,
    )
    return resp, get_restoring_function(profile, cfg.period, width)


# --------------------------------------------------------------------------
# One CLEAN search -> raw FOM values
# --------------------------------------------------------------------------
_FOM_FIELDS = (
    "consistence",
    "positivity",
    "skewness",
    "total_rms",
    "initial_off_rms",
    "nbins",
)


def run_search(cfg: SchemeConfig, profile: np.ndarray, taus: np.ndarray):
    """CLEAN at every trial tau. Returns (taus_ok, array[n_ok, 6])."""
    resp, rest = response_funcs(cfg, profile)
    kernel = get_kernel(cfg.kernel, periodic=cfg.periodic_kernel)
    taus_ok, rows = [], []
    for t in taus:
        try:
            r = clean(
                profile,
                float(t),
                period=cfg.period,
                gain=cfg.gain,
                kernel=kernel,
                inst_resp_func=resp,
                rest_func=rest,
                logger=_QUIET,
                iter_limit=cfg.iter_limit,
                onpulse_estimator=cfg.onpulse,
            )
        except Exception:  # degenerate component etc.: drop the trial
            continue
        f = r.figures_of_merit
        taus_ok.append(float(t))
        rows.append([getattr(f, name) for name in _FOM_FIELDS])
    return np.array(taus_ok), np.array(rows, float)


def tau_from_ratio(cfg, components, ratio: float, axis: str) -> float:
    """``axis='width'``: tau = ratio x intrinsic equivalent width.
    ``axis='dt'``: tau = ratio x profile bin width. ``axis='ms'``: tau = ratio
    (absolute, in ms)."""
    if axis == "width":
        return ratio * equivalent_width(cfg, components)
    if axis == "dt":
        return ratio * cfg.dt
    if axis == "ms":
        return float(ratio)
    raise ValueError(f"axis must be 'width' or 'dt', not {axis!r}")


def _trial(job):
    cfg, shape, components, ratio, axis, seed = job
    rng = np.random.default_rng(seed)
    tau_true = tau_from_ratio(cfg, components, ratio, axis)
    profile, _ = make_profile(cfg, components, tau_true, rng)
    grid = np.linspace(cfg.grid_lo, cfg.grid_hi, cfg.grid_n)
    taus, foms = run_search(cfg, profile, grid)
    return dict(
        shape=shape,
        ratio=ratio,
        seed=seed,
        tau_true=tau_true,
        nbins=cfg.nbins,
        tau_over_dt=tau_true / cfg.dt,
        tau_over_w=tau_true / equivalent_width(cfg, components),
        taus=taus,
        foms=foms,
    )


def run_grid(
    cfg: SchemeConfig,
    shapes: dict[str, tuple],
    ratios,
    axis: str = "width",
    n_real: int = 10,
    seed0: int = 1000,
    ncpus: int | None = None,
) -> list[dict]:
    """Run every (shape, ratio, realisation). Parallel over trials."""
    jobs = [
        (cfg, name, comps, float(r), axis, seed0 + i)
        for name, comps in shapes.items()
        for r in ratios
        for i in range(n_real)
    ]
    with mp.Pool(pool_size(ncpus)) as pool:
        return pool.map(_trial, jobs, chunksize=1)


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
    analyzer = TauSearchAnalyzer(logger=_QUIET)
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
    taus, series = TauSearchAnalyzer(logger=_QUIET).build_series(
        rebuild_results(rec["taus"], rec["foms"])
    )
    return {"tau": taus, **{s.name: np.asarray(s.values, float) for s in series}}
