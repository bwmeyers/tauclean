"""Run CLEAN searches over a fixed trial-tau grid, with a code-aware cache.

CLEAN is run once per (pulse shape, tau, realisation) over a trial-tau grid and
the raw figure-of-merit values of every trial are stored. Any weighting scheme
can then be evaluated offline (:mod:`experiments.schemes`), so comparing many
weightings costs no extra CLEAN runs.

Caches are keyed on the experiment configuration **and** a hash of the
``tauclean`` source that determines the result (:func:`code_version`), so a
change to CLEAN, the figures of merit or the noise estimators invalidates them
instead of silently serving stale numbers.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path

import numpy as np

from tauclean import clean, get_kernel

from .cpu import pool_size
from .sim import (
    QUIET,
    SimConfig,
    equivalent_width,
    make_profile,
    response_funcs,
)

#: tauclean modules whose behaviour determines a search result.
_CODE_FILES = (
    "cleaner.py", "clean_api.py", "fom.py", "noise.py", "profile.py",
    "kernels.py", "response.py", "circular.py", "components.py",
    "scripts/cli_simulate.py",
)


def code_version() -> str:
    """Short hash of the tauclean source files that determine search results."""
    import tauclean

    root = Path(tauclean.__file__).parent
    h = hashlib.sha256()
    for name in _CODE_FILES:
        h.update(name.encode())
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------
# One CLEAN search -> raw FOM values
# --------------------------------------------------------------------------
FOM_FIELDS = (
    "consistence",
    "positivity",
    "skewness",
    "total_rms",
    "initial_off_rms",
    "nbins",
)


def run_search(cfg: SimConfig, profile: np.ndarray, taus: np.ndarray):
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
                logger=QUIET,
                iter_limit=cfg.iter_limit,
                onpulse_estimator=cfg.onpulse,
            )
        except Exception:  # degenerate component etc.: drop the trial
            continue
        f = r.figures_of_merit
        taus_ok.append(float(t))
        rows.append([getattr(f, name) for name in FOM_FIELDS])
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
    cfg: SimConfig,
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
# Cached grid
# --------------------------------------------------------------------------
def run_cached(
    path: str | os.PathLike,
    cfg: SimConfig,
    shapes: dict[str, tuple],
    ratios,
    axis: str,
    n_real: int,
    seed0: int,
    ncpus: int | None = None,
    rerun: bool = False,
    log=print,
) -> list[dict]:
    """:func:`run_grid` with a pickle cache at ``path``.

    The cache is reused only if the configuration *and* :func:`code_version`
    match; otherwise it is recomputed and overwritten. Each record gets a
    ``split`` field, ``"dev"`` for the first half of the seeds and ``"val"`` for
    the rest, so tuning can be done on one half and confirmed on the other.
    """
    path = Path(path)
    key = dict(cfg=cfg, shapes=shapes, ratios=list(ratios), axis=axis, n_real=n_real, seed0=seed0)
    code = code_version()
    recs = None
    if path.exists() and not rerun:
        saved = pickle.load(open(path, "rb"))
        if saved.get("key") == key and saved.get("code") == code:
            recs = saved["records"]
            log(f"[{path.stem}] loaded {len(recs)} searches (code {code})")
        else:
            why = "configuration" if saved.get("key") != key else f"code ({saved.get('code')} -> {code})"
            log(f"[{path.stem}] cache is stale: {why} changed; re-running")
    if recs is None:
        t0 = time.time()
        recs = run_grid(cfg, shapes, ratios, axis, n_real, seed0, ncpus)
        path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(dict(key=key, code=code, records=recs), open(path, "wb"))
        log(f"[{path.stem}] ran {len(recs)} searches in {(time.time() - t0) / 60:.1f} min (code {code})")
    for r in recs:
        r["split"] = "dev" if r["seed"] - seed0 < n_real // 2 else "val"
    return recs
