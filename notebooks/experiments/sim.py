"""Simulation set-up: pulse shapes, the experiment configuration and profiles.

Lives in a module (not a notebook) so ``multiprocessing`` workers can import it
under the ``spawn`` start method.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from tauclean import (
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
)
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
)

for _name in ["tauclean", *list(logging.root.manager.loggerDict)]:
    if _name.startswith("tauclean"):
        logging.getLogger(_name).setLevel(logging.ERROR)
        logging.getLogger(_name).handlers.clear()

#: A logger that discards everything (CLEAN is run thousands of times).
QUIET = logging.getLogger("experiments_quiet")
QUIET.setLevel(logging.CRITICAL)
QUIET.addHandler(logging.NullHandler())
QUIET.propagate = False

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
class SimConfig:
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
def intrinsic_pulse(cfg: SimConfig, components: tuple) -> np.ndarray:
    bins_per_ms = cfg.n_hi / cfg.period
    pulse = create_intrinsic_pulse(
        [ph * cfg.n_hi for ph, _, _ in components],
        [s * bins_per_ms for _, s, _ in components],
        [a for _, _, a in components],
        nbins=cfg.n_hi,
    )
    return pulse / pulse.max()


def equivalent_width(cfg: SimConfig, components: tuple) -> float:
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


def make_profile(cfg: SimConfig, components: tuple, tau: float, rng):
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


def response_funcs(cfg: SimConfig, profile: np.ndarray):
    """Instrumental response + restoring function *as assumed by CLEAN*."""
    s = cfg.assumed_scale
    resp, _ = get_instrumental_response(
        profile,
        cfg.period,
        r_dm_width=s * cfg.dm_smear,
        r_pb_width=cfg.dt,  # known exactly
        r_av_width=s * cfg.backend_dt,
        r_pd_width=s * cfg.post_det,
    )
    return resp, get_restoring_function(
        profile, cfg.period, instrumental_response_fwhm(
            cfg.period,
            s * cfg.dm_smear,
            cfg.dt,
            s * cfg.backend_dt,
            s * cfg.post_det,
        )
    )




#: Backwards-compatible name used by the archived notebooks.
SchemeConfig = SimConfig
