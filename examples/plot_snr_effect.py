"""Plot how S/N changes a tauclean reconstruction of a thin-screen pulse.

A single Gaussian pulse is scattered by a thin screen for each scattering
time in ``TAU_OVER_DT`` (tau / dt) and each S/N in ``SNRS``. For every case a
tau search is run around the true tau, the best tau is chosen with the default
figure-of-merit weights (``DEFAULT_FOM_WEIGHTS``), and the reconstruction at
that tau is plotted against the intrinsic pulse.

Run from the repository root with:

    .venv/bin/python examples/plot_snr_effect.py -o snr_effect.png
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tauclean.circular import bin_grid
from tauclean.clean_api import clean
from tauclean.fom import TauSearchAnalyzer, min_search_tau
from tauclean.response import (
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
)
from tauclean.response import response_widths as tauclean_response_widths
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
)

NBINS = 512
PERIOD_MS = 128.0
DT_MS = PERIOD_MS / NBINS  # 0.25 ms

TAU_OVER_DT = (4, 8, 16, 32, 64)
TAU_MS = tuple(n * DT_MS for n in TAU_OVER_DT)  # 1, 2, 8, 16 ms
SNRS = (10, 20, 50, 100)

PBF = "thin"
PULSE_CENTRE = NBINS // 4  # bin 128
PULSE_WIDTH = 3.0  # std. dev. in bins
SEED = 12345

# Trial taus (ms) for the search: one log-spaced grid shared by every case, so
# the search does not depend on the true tau (about 8% steps). It starts at the
# smallest resolvable tau, which tauclean enforces for its own searches.
SEARCH_TAUS_MS = np.geomspace(min_search_tau(PERIOD_MS, NBINS), 40.0, 61)
# Matches the tauclean CLI default iteration limit.
ITER_LIMIT = 100000

# Noise / on-pulse estimation method passed to CLEAN: "auto" (quietest
# sliding window) or "spline" (whiteness-optimised spline fit).
NOISE_ESTIMATOR = "spline"

# Where CLEAN components may be placed: None (anywhere), "onpulse",
# "offpulse", "all", or "START-END[,START-END...]" bin ranges.
COMPONENT_WINDOW = "onpulse"

# Observing set-up, from which the instrumental response components (as in
# get_instrumental_response) are derived rather than set by hand:
#   r_dm: DM smearing across the lowest channel (zero if COHERENT),
#   r_pb: folded profile bin width (period / nbins),
#   r_av: backend sampling/averaging time before folding,
#   r_pd: any additional post-detection averaging.
COHERENT = False  # True: coherently dedispersed, no intra-channel DM smearing
DM = 20.0  # pc cm^-3 (not used if COHERENT)
FREQ_GHZ = 154.24e-3
BW_GHZ = 30.72e-3
NCHAN = 3072
NATIVE_DT_US = 100.0  # backend time resolution before folding (0 = not modelled)
POST_DET_MS = 0.0  # additional post-detection averaging (0 = none)


def response_widths() -> dict[str, float]:
    """Return the instrumental response component widths in ms."""
    return tauclean_response_widths(
        PERIOD_MS,
        NBINS,
        dm=DM,
        freq=FREQ_GHZ,
        bw=BW_GHZ,
        nchan=NCHAN,
        native_dt_us=NATIVE_DT_US,
        post_dt_us=POST_DET_MS * 1000.0,
        coherent=COHERENT,
    )


def simulate(tau_ms: float, snr: float):
    """Return the intrinsic pulse and the noisy scattered profile."""
    np.random.seed(SEED)
    intrinsic = create_intrinsic_pulse(
        [PULSE_CENTRE], [PULSE_WIDTH], [1.0], nbins=NBINS
    )
    _, _, observed = create_scattered_profile(
        intrinsic,
        tau_ms,
        # The simulated smoothing is a Gaussian whose width is the quadrature
        # sum of the response components, as in the ``simulate`` CLI.
        rest_width=float(np.sqrt(sum(w**2 for w in response_widths().values()))),
        pbftype=PBF,
        period=PERIOD_MS,
        snr=snr,
    )
    return intrinsic, observed


def _clean_trial(profile: np.ndarray, tau: float):
    inst_resp, _ = get_instrumental_response(
        profile,
        PERIOD_MS,
        **response_widths(),
    )
    rest_func = get_restoring_function(
        profile,
        PERIOD_MS,
        instrumental_response_fwhm(PERIOD_MS, **response_widths()),
    )
    return clean(
        profile,
        tau,
        period=PERIOD_MS,
        pbftype=PBF,
        iter_limit=ITER_LIMIT,
        inst_resp_func=inst_resp,
        rest_func=rest_func,
        onpulse_estimator=NOISE_ESTIMATOR,
        component_window=COMPONENT_WINDOW,
    )


def run_grid(processes: int | None = None):
    """Run the tau search for every (tau, S/N) pair.

    :return: ``intrinsic``, ``observed`` (keyed by (i, j)), ``grouped``
        (CLEAN results per case, sorted by tau) and ``estimates`` (the
        default-weighted best-tau estimate per case).
    """
    intrinsic = None
    observed = {}
    jobs = []
    for i, tau in enumerate(TAU_MS):
        for j, snr in enumerate(SNRS):
            intr, obs = simulate(tau, snr)
            intrinsic = intr
            observed[i, j] = obs
            for trial in SEARCH_TAUS_MS:
                jobs.append(((i, j), obs, float(trial)))

    with Pool(processes) as pool:
        outputs = pool.starmap(
            _clean_trial, [(obs, trial) for _, obs, trial in jobs]
        )

    grouped: dict = {}
    for (key, _, _), result in zip(jobs, outputs):
        grouped.setdefault(key, []).append(result)

    analyzer = TauSearchAnalyzer()
    estimates = {}
    for key, results in grouped.items():
        results.sort(key=lambda r: r.tau)
        estimates[key] = analyzer.estimate_best_tau(results)

    return intrinsic, observed, grouped, estimates


def _best_result(grouped, estimates, i, j):
    """Return the grid trial closest to the chosen best tau for one case."""
    est = estimates[i, j]
    return min(grouped[i, j], key=lambda r: abs(r.tau - est.best_tau))


def _new_grid():
    return plt.subplots(
        len(TAU_MS),
        len(SNRS),
        figsize=(3.2 * len(SNRS), 2.6 * len(TAU_MS)),
        sharex=True,
    )


def _shade_regions(ax, x, result) -> None:
    """Shade the on-pulse and off-pulse bins CLEAN used for this result."""
    for bins, colour, alpha, label in (
        (result.on_bins, "C1", 0.15, "on-pulse"),
        (result.off_bins, "C0", 0.10, "off-pulse"),
    ):
        mask = np.zeros(NBINS, dtype=bool)
        mask[bins] = True
        ax.fill_between(
            x,
            0,
            1,
            where=mask,
            transform=ax.get_xaxis_transform(),
            color=colour,
            alpha=alpha,
            lw=0,
            label=label,
        )
    ax.set_xlim(0, PERIOD_MS)


def _label_panel(ax, i: int, j: int, est) -> None:
    """Add the tau estimate, row/column labels and axis labels."""
    if np.isfinite(est.uncertainty):
        tau_txt = (
            rf"$\hat\tau$ = {est.best_tau:.2f} "
            rf"$\pm$ {est.uncertainty:.2f} ms"
        )
    else:
        tau_txt = rf"$\hat\tau$ = {est.best_tau:.2f} ms"
    ax.text(
        0.96,
        0.96,
        tau_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.7},
    )
    if i == 0:
        ax.set_title(f"S/N = {SNRS[j]}")
    if j == 0:
        ax.set_ylabel(
            rf"$\tau$ = {TAU_MS[i]:g} ms" + f"\n($\\tau/dt$ = {TAU_OVER_DT[i]})"
        )
    if i == len(TAU_MS) - 1:
        ax.set_xlabel("Time (ms)")
    ax.set_yticks([])


def _finish(fig, axes, title: str, out_path: str) -> None:
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        f"{title} ({NBINS} bins, P = {PERIOD_MS:g} ms, default FOM weights)",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot(intrinsic, observed, grouped, estimates, out_path: str) -> None:
    x = bin_grid(NBINS, PERIOD_MS)
    fig, axes = _new_grid()

    for i in range(len(TAU_MS)):
        for j in range(len(SNRS)):
            ax = axes[i, j]
            best = _best_result(grouped, estimates, i, j)

            ax.plot(x, observed[i, j], color="0.75", lw=0.6)
            ax.plot(
                x,
                intrinsic,
                ls="--",
                color="C0",
                lw=1.0,
                label="intrinsic",
            )
            ax.plot(
                x,
                best.recon,
                ls=":",
                color="k",
                lw=1.2,
                label="reconstruction",
            )
            ax.axhline(0, color="r", lw=0.5, ls=":")
            _shade_regions(ax, x, best)
            _label_panel(ax, i, j, estimates[i, j])

    _finish(fig, axes, "Thin-screen reconstruction vs S/N", out_path)


def plot_residuals(grouped, estimates, out_path: str) -> None:
    """Same layout as :func:`plot`, showing the post-CLEAN residuals.

    Each panel shows the residual profile at the chosen best tau, the CLEAN
    threshold band (``off_mean`` +/- ``threshold`` x ``off_rms``) and the
    on-pulse and off-pulse regions. The y-range is +/- twice the threshold.
    """
    x = bin_grid(NBINS, PERIOD_MS)
    fig, axes = _new_grid()

    for i in range(len(TAU_MS)):
        for j in range(len(SNRS)):
            ax = axes[i, j]
            best = _best_result(grouped, estimates, i, j)
            half_band = best.threshold * best.off_rms

            _shade_regions(ax, x, best)
            ax.fill_between(
                x,
                best.off_mean - half_band,
                best.off_mean + half_band,
                color="0.8",
                lw=0,
                zorder=1,
                label="CLEAN threshold",
            )
            ax.plot(
                x, best.profile, color="k", lw=0.7, label="residual", zorder=2
            )
            ax.axhline(0, color="r", lw=0.5, ls=":")
            ax.set_ylim(-2 * half_band, 2 * half_band)
            _label_panel(ax, i, j, estimates[i, j])

    _finish(fig, axes, "Post-CLEAN residuals vs S/N", out_path)


def print_summary(estimates) -> None:
    print(
        f"{'tau (ms)':>9} {'tau/dt':>7} {'S/N':>5} "
        f"{'best tau':>9} {'uncert.':>8} {'reliability':>12}"
    )
    for i, tau in enumerate(TAU_MS):
        for j, snr in enumerate(SNRS):
            est = estimates[i, j]
            print(
                f"{tau:9.3g} {TAU_OVER_DT[i]:7d} {snr:5d} "
                f"{est.best_tau:9.3f} {est.uncertainty:8.3f} "
                f"{(est.reliability or '-'):>12}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-o", "--output", default="snr_effect.png", help="output PNG path"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    parser.add_argument(
        "--residuals-output",
        default=None,
        help="residuals PNG path (default: <output>_residuals.png)",
    )
    args = parser.parse_args()

    intrinsic, observed, grouped, estimates = run_grid(args.processes)
    print_summary(estimates)
    plot(intrinsic, observed, grouped, estimates, args.output)
    print(f"Wrote {args.output}")
    residuals_path = args.residuals_output or str(
        Path(args.output).with_name(Path(args.output).stem + "_residuals.png")
    )
    plot_residuals(grouped, estimates, residuals_path)
    print(f"Wrote {residuals_path}")


if __name__ == "__main__":
    main()
