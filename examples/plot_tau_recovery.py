"""Plot the recovered scattering time against the true one.

A Gaussian pulse is scattered by a thin screen for a range of true taus and
S/N values. For each case a tau search is run and the best tau chosen with the
default figure-of-merit weights. The recovered tau (with its uncertainty) is
plotted against the true tau, with the one-to-one line and the smallest
resolvable tau marked.

Run from the repository root with:

    .venv/bin/python examples/plot_tau_recovery.py -o tau_recovery.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from _common import DT_MS, NBINS, PERIOD_MS, search, simulate

from tauclean.fom import min_search_tau

#: True taus, in units of the bin width, spaced evenly in log.
TAU_OVER_DT = (4, 6, 8, 12, 16, 24, 32, 48, 64)
SNRS = (10, 20, 30, 50, 100)


def main() -> None:
    """Run the searches and write the recovery plot."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-o", "--output", default="tau_recovery.png", help="output PNG path"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    args = parser.parse_args()

    true_taus = [n * DT_MS for n in TAU_OVER_DT]
    cases = {
        (i, j): (simulate(tau, snr)[1], "thin")
        for i, tau in enumerate(true_taus)
        for j, snr in enumerate(SNRS)
    }
    found = search(cases, processes=args.processes)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for j, snr in enumerate(SNRS):
        est = [found[i, j][1] for i in range(len(true_taus))]
        ax.errorbar(
            true_taus,
            [e.best_tau for e in est],
            yerr=[
                e.uncertainty if np.isfinite(e.uncertainty) else 0 for e in est
            ],
            fmt="o",
            ms=4,
            capsize=2,
            color=f"C{j}",
            label=f"S/N = {snr}",
        )
        for tau, e in zip(true_taus, est):
            print(
                f"S/N {snr:4d}  true {tau:7.3f}  best {e.best_tau:7.3f} "
                f"+/- {e.uncertainty:6.3f}  {e.reliability or '-'}"
            )

    lims = (
        0.8 * min_search_tau(PERIOD_MS, NBINS),
        true_taus[-1] * 1.4,
    )
    ax.plot(lims, lims, "k--", lw=0.8, label="recovered = true")
    ax.axvline(
        min_search_tau(PERIOD_MS, NBINS),
        color="0.5",
        ls=":",
        label="smallest resolvable tau",
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=lims,
        ylim=lims,
        xlabel=r"true $\tau$ (ms)",
        ylabel=r"recovered $\tau$ (ms)",
        title=f"Thin-screen tau recovery ({NBINS} bins, P = {PERIOD_MS:g} ms)",
    )
    ax.set_aspect("equal")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
