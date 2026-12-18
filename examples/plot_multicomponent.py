"""Plot CLEAN's deconvolution of a multi-component pulse.

Three Gaussian components, two of them blended, are scattered by a thin
screen. A tau search picks the best tau and the reconstruction at that tau is
shown against the intrinsic pulse, together with the CLEAN components and
the post-CLEAN residual.

Run from the repository root with:

    .venv/bin/python examples/plot_multicomponent.py -o multicomponent.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from _common import PERIOD_MS, closest_result, search, simulate

from tauclean.circular import bin_grid

#: Component centres (bins), standard deviations (bins) and amplitudes. The
#: first two overlap; the third is isolated and weaker.
CENTRES = (90, 112, 200)
WIDTHS = (4.0, 6.0, 5.0)
AMPLITUDES = (1.0, 0.7, 0.4)


def main() -> None:
    """Run the search and write the multi-component plot."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-t", "--tau", type=float, default=4.0, help="true tau (ms)"
    )
    parser.add_argument("--snr", type=float, default=100.0, help="pulse S/N")
    parser.add_argument(
        "-o", "--output", default="multicomponent.png", help="output PNG"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    args = parser.parse_args()

    intrinsic, observed = simulate(
        args.tau,
        args.snr,
        centres=CENTRES,
        widths=WIDTHS,
        amplitudes=AMPLITUDES,
    )
    results, est = search({0: (observed, "thin")}, processes=args.processes)[0]
    best = closest_result(results, est.best_tau)
    print(
        f"true tau {args.tau:g} ms, best {est.best_tau:.3f} "
        f"+/- {est.uncertainty:.3f} ms; {best.ncc} CLEAN components"
    )

    x = bin_grid(len(intrinsic), PERIOD_MS)
    scale = intrinsic.max() / best.recon.max()
    fig, (top, mid, bot) = plt.subplots(
        3,
        1,
        figsize=(9, 8),
        sharex=True,
        height_ratios=(3, 1.5, 1.5),
    )
    top.plot(x, observed, color="0.75", lw=0.7, label="observed")
    top.plot(x, intrinsic, "--", color="C0", lw=1.2, label="intrinsic")
    top.plot(
        x, best.recon * scale, ":", color="k", lw=1.5, label="reconstruction"
    )
    top.set_title(
        f"Multi-component deconvolution (true tau = {args.tau:g} ms, "
        rf"$\hat\tau$ = {est.best_tau:.2f} $\pm$ {est.uncertainty:.2f} ms)"
    )
    top.legend(frameon=False)

    mid.vlines(x, 0, best.cc, color="C3", lw=1)
    mid.set_ylabel("CLEAN\ncomponents")

    half_band = best.threshold * best.off_rms
    bot.axhspan(
        best.off_mean - half_band,
        best.off_mean + half_band,
        color="0.85",
        label="CLEAN threshold",
    )
    bot.plot(x, best.residual, color="k", lw=0.7, label="residual")
    bot.set_ylabel("residual")
    bot.set_xlabel("Time (ms)")
    bot.set_xlim(0, PERIOD_MS)
    bot.set_ylim(-2 * half_band, 2 * half_band)
    bot.legend(frameon=False, loc="upper right", ncol=2)
    top.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
