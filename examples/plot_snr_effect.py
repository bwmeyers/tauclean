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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tauclean.circular import bin_grid
from tauclean.clean_api import clean
from tauclean.fom import TauSearchAnalyzer
from tauclean.response import (
    get_instrumental_response,
    get_restoring_function,
)
from tauclean.scripts.cli_simulate import (
    create_intrinsic_pulse,
    create_scattered_profile,
)

NBINS = 512
PERIOD_MS = 128.0
DT_MS = PERIOD_MS / NBINS  # 0.25 ms

TAU_OVER_DT = (4, 8, 32, 64)
TAU_MS = tuple(n * DT_MS for n in TAU_OVER_DT)  # 1, 2, 8, 16 ms
SNRS = (10, 20, 50, 100)

PBF = "thin"
PULSE_CENTRE = NBINS // 4  # bin 128
PULSE_WIDTH = 3.0  # std. dev. in bins
SEED = 12345

# Trial taus for the search, as fractions of the true tau.
SEARCH_FRACTIONS = np.linspace(0.5, 2.0, 31)
# Matches the tauclean CLI default iteration limit.
ITER_LIMIT = 100000

# Noise / on-pulse estimation method passed to CLEAN: "auto" (quietest
# sliding window) or "spline" (whiteness-optimised spline fit).
NOISE_ESTIMATOR = "spline"

# Instrumental response components (ms), as in get_instrumental_response:
# DM smearing, profile bin width, backend averaging, post-detection.
# Coherently dedispersed data have no DM smearing. The profile bin width is
# the simulation's restoring width. Zero disables a component.
DM_WIDTH_MS = 0.0
PB_WIDTH_MS = DT_MS
AV_WIDTH_MS = 0.0
PD_WIDTH_MS = 0.0


def simulate(tau_ms: float, snr: float):
    """Return the intrinsic pulse and the noisy scattered profile."""
    np.random.seed(SEED)
    intrinsic = create_intrinsic_pulse(
        [PULSE_CENTRE], [PULSE_WIDTH], [1.0], nbins=NBINS
    )
    _, _, observed = create_scattered_profile(
        intrinsic,
        tau_ms,
        rest_width=DT_MS,  # coherently dedispersed, so only the bin width
        pbftype=PBF,
        period=PERIOD_MS,
        snr=snr,
    )
    return intrinsic, observed


def _clean_trial(profile: np.ndarray, tau: float):
    inst_resp, inst_width = get_instrumental_response(
        profile,
        PERIOD_MS,
        r_dm_width=DM_WIDTH_MS,
        r_pb_width=PB_WIDTH_MS,
        r_av_width=AV_WIDTH_MS,
        r_pd_width=PD_WIDTH_MS,
    )
    rest_func = get_restoring_function(profile, PERIOD_MS, inst_width)
    return clean(
        profile,
        tau,
        period=PERIOD_MS,
        pbftype=PBF,
        iter_limit=ITER_LIMIT,
        inst_resp_func=inst_resp,
        rest_func=rest_func,
        onpulse_estimator=NOISE_ESTIMATOR,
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
            for trial in tau * SEARCH_FRACTIONS:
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


def plot(intrinsic, observed, grouped, estimates, out_path: str) -> None:
    x = bin_grid(NBINS, PERIOD_MS)
    fig, axes = plt.subplots(
        len(TAU_MS),
        len(SNRS),
        figsize=(3.2 * len(SNRS), 2.6 * len(TAU_MS)),
        sharex=True,
    )

    for i, tau in enumerate(TAU_MS):
        for j, snr in enumerate(SNRS):
            ax = axes[i, j]
            est = estimates[i, j]
            results = grouped[i, j]
            # Plot the grid trial closest to the chosen best tau.
            best = min(results, key=lambda r: abs(r.tau - est.best_tau))

            obs = observed[i, j]
            recon = best.recon

            ax.plot(x, obs, color="0.75", lw=0.6)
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
                recon,
                ls=":",
                color="k",
                lw=1.2,
                label="reconstruction",
            )
            ax.axhline(0, color="r", lw=0.5, ls=":")
            on_mask = np.zeros(NBINS, dtype=bool)
            on_mask[best.on_bins] = True
            ax.fill_between(
                x,
                0,
                1,
                where=on_mask,
                transform=ax.get_xaxis_transform(),
                color="C1",
                alpha=0.15,
                lw=0,
                label="on-pulse",
            )
            off_mask = np.zeros(NBINS, dtype=bool)
            off_mask[best.off_bins] = True
            ax.fill_between(
                x,
                0,
                1,
                where=off_mask,
                transform=ax.get_xaxis_transform(),
                color="C0",
                alpha=0.10,
                lw=0,
                label="off-pulse",
            )
            ax.set_xlim(0, PERIOD_MS)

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
                ax.set_title(f"S/N = {snr}")
            if j == 0:
                ax.set_ylabel(
                    rf"$\tau$ = {tau:g} ms" + f"\n($\\tau/dt$ = {TAU_OVER_DT[i]})"
                )
            if i == len(TAU_MS) - 1:
                ax.set_xlabel("Time (ms)")
            ax.set_yticks([])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False
    )
    fig.suptitle(
        f"Thin-screen reconstruction vs S/N "
        f"({NBINS} bins, P = {PERIOD_MS:g} ms, default FOM weights)",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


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
    args = parser.parse_args()

    intrinsic, observed, grouped, estimates = run_grid(args.processes)
    print_summary(estimates)
    plot(intrinsic, observed, grouped, estimates, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
