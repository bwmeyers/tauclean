"""Check the tau uncertainties with many noise realisations.

The same thin-screen pulse is simulated with ``--trials`` different noise
seeds and a tau search is run on each. The left panel histograms the
recovered taus; the right panel histograms the pulls, (recovered - true) /
uncertainty, which should be centred on zero with unit width if the quoted
uncertainties are honest. The fraction of trials within one uncertainty of
the truth is printed (about 68% if well calibrated).

Run from the repository root with:

    .venv/bin/python examples/plot_noise_realisations.py -o noise.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from _common import search, simulate


def main() -> None:
    """Run the Monte Carlo and write the histograms."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-t", "--tau", type=float, default=6.0, help="true tau (ms)"
    )
    parser.add_argument(
        "--snr",
        type=float,
        nargs="+",
        default=[20.0, 50.0, 100.0, 200.0],
        help="pulse S/N values, one row of panels each",
    )
    parser.add_argument(
        "--trials", type=int, default=30, help="number of noise seeds"
    )
    parser.add_argument(
        "-o", "--output", default="noise.png", help="output PNG path"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    args = parser.parse_args()

    cases = {
        (snr, seed): (simulate(args.tau, snr, seed=seed)[1], "thin")
        for snr in args.snr
        for seed in range(args.trials)
    }
    found = search(cases, processes=args.processes)

    nrow = len(args.snr)
    fig, axes = plt.subplots(
        nrow, 2, figsize=(10, 3.0 * nrow), squeeze=False, sharex="col"
    )
    grid = np.linspace(-4, 4, 200)
    for row, snr in enumerate(args.snr):
        best = np.array(
            [found[snr, s][1].best_tau for s in range(args.trials)]
        )
        unc = np.array(
            [found[snr, s][1].uncertainty for s in range(args.trials)]
        )
        ok = np.isfinite(best) & np.isfinite(unc) & (unc > 0)
        pull = (best[ok] - args.tau) / unc[ok]
        print(
            f"S/N {snr:5g}: median {np.median(best[ok]):6.3f} ms, "
            f"scatter {np.std(best[ok]):.3f}, median uncertainty "
            f"{np.median(unc[ok]):.3f}; pull mean {pull.mean():+.2f}, "
            f"std {pull.std():.2f}, {np.mean(np.abs(pull) < 1):.0%} within "
            f"1 sigma ({ok.sum()}/{args.trials} usable)"
        )

        left, right = axes[row]
        left.hist(best[ok], bins="auto", color="C0", alpha=0.8)
        left.axvline(args.tau, color="k", ls="--", label="truth")
        left.axvline(
            np.median(best[ok]), color="r", ls="-.", label="median recovered"
        )
        left.set_ylabel(f"S/N = {snr:g}\ntrials")
        right.hist(pull, bins="auto", color="C0", alpha=0.8, density=True)
        right.plot(
            grid,
            np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi),
            "k--",
            label="unit normal",
        )
        right.set_ylabel("density")
        right.text(
            0.96,
            0.94,
            f"mean {pull.mean():+.2f}, std {pull.std():.2f}\n"
            f"{np.mean(np.abs(pull) < 1):.0%} within 1$\\sigma$",
            transform=right.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "w", "alpha": 0.7},
        )
        if row == 0:
            left.legend(frameon=False, fontsize=8, loc="upper left")
            right.legend(frameon=False, fontsize=8, loc="upper left")
    axes[-1, 0].set_xlabel(r"recovered $\tau$ (ms)")
    axes[-1, 1].set_xlabel(r"pull = (recovered $-$ true) / uncertainty")
    fig.suptitle(
        f"{args.trials} noise realisations per S/N "
        f"(true tau = {args.tau:g} ms)"
    )
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
