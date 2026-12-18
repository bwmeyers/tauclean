"""Plot what happens when CLEAN assumes the wrong scattering kernel.

The same Gaussian pulse is scattered by each of the kernels in ``KERNELS``
(rows) and cleaned assuming each of them in turn (columns). For every pair a
tau search picks the best tau and the reconstruction at that tau is drawn
against the intrinsic pulse. The diagonal is the matched case; off-diagonal
panels show the bias from kernel mismatch.

Run from the repository root with:

    .venv/bin/python examples/plot_kernel_comparison.py -o kernels.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from _common import PERIOD_MS, closest_result, search, simulate

from tauclean.circular import bin_grid

KERNELS = ("thin", "thick", "uniform")


def main() -> None:
    """Run the searches and write the kernel comparison plot."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-t", "--tau", type=float, default=4.0, help="true tau (ms)"
    )
    parser.add_argument("--snr", type=float, default=100.0, help="pulse S/N")
    parser.add_argument(
        "-o", "--output", default="kernels.png", help="output PNG path"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    args = parser.parse_args()

    intrinsic = None
    observed = {}
    for true in KERNELS:
        intrinsic, observed[true] = simulate(args.tau, args.snr, pbftype=true)
    cases = {
        (true, assumed): (observed[true], assumed)
        for true in KERNELS
        for assumed in KERNELS
    }
    found = search(cases, processes=args.processes)

    x = bin_grid(len(intrinsic), PERIOD_MS)
    n = len(KERNELS)
    fig, axes = plt.subplots(
        n, n, figsize=(3.4 * n, 2.6 * n), sharex=True, squeeze=False
    )
    for r, true in enumerate(KERNELS):
        for c, assumed in enumerate(KERNELS):
            ax = axes[r, c]
            results, est = found[true, assumed]
            best = closest_result(results, est.best_tau)
            ax.plot(x, observed[true], color="0.75", lw=0.6, label="observed")
            ax.plot(x, intrinsic, "--", color="C0", lw=1, label="intrinsic")
            ax.plot(x, best.recon, ":", color="k", lw=1.2, label="recon")
            ax.axhline(0, color="r", lw=0.5, ls=":")
            ax.set_xlim(0, PERIOD_MS)
            ax.set_yticks([])
            ax.text(
                0.96,
                0.96,
                rf"$\hat\tau$ = {est.best_tau:.2f} "
                rf"$\pm$ {est.uncertainty:.2f} ms",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                bbox={"boxstyle": "round", "facecolor": "w", "alpha": 0.7},
            )
            if r == c:
                # Matched kernel: thick green frame and a tinted background.
                ax.set_facecolor("#eef7ee")
                for spine in ax.spines.values():
                    spine.set_edgecolor("C2")
                    spine.set_linewidth(2.5)
            if r == 0:
                ax.set_title(f"assumed: {assumed}")
            if c == 0:
                ax.set_ylabel(f"true: {true}")
            if r == n - 1:
                ax.set_xlabel("Time (ms)")
            print(
                f"true {true:8s} assumed {assumed:8s} "
                f"best {est.best_tau:7.3f} +/- {est.uncertainty:6.3f} ms"
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        f"Kernel mismatch (true tau = {args.tau:g} ms, S/N = {args.snr:g}); "
        "matched kernels highlighted in green"
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
