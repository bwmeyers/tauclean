"""Plot how the observing set-up shapes the instrumental response.

For a few observing set-ups (incoherent at two DMs, coherently dedispersed,
and with extra post-detection averaging) the instrumental response and the
Gaussian restoring function that CLEAN restores with are drawn on the profile
bin grid, with the response FWHM printed for each. The response combines
boxcars for DM smearing across a channel, the folded bin width, the backend
averaging time and any post-detection averaging.

Run from the repository root with:

    .venv/bin/python examples/plot_instrumental_response.py -o response.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from _common import (
    BW_GHZ,
    DT_MS,
    FREQ_GHZ,
    NATIVE_DT_US,
    NBINS,
    NCHAN,
    PERIOD_MS,
)

from tauclean.response import (
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
)
from tauclean.response import response_widths as tauclean_response_widths

#: Set-ups to compare: label -> keyword arguments to ``response_widths``.
SETUPS = {
    "incoherent, DM 20": {"dm": 20.0},
    "incoherent, DM 100": {"dm": 100.0},
    "coherent": {"dm": 100.0, "coherent": True},
    "incoherent, DM 20 + 1 ms averaging": {"dm": 20.0, "post_dt_us": 1000.0},
}


def main() -> None:
    """Build each response and write the comparison plot."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-o", "--output", default="response.png", help="output PNG path"
    )
    parser.add_argument(
        "--half-range", type=float, default=12.0, help="plot +/- this (ms)"
    )
    args = parser.parse_args()

    profile = np.zeros(NBINS)
    x = (np.arange(NBINS) - NBINS // 2) * DT_MS
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    print(f"{'set-up':36s} {'r_dm':>7} {'r_pb':>7} {'r_av':>7} {'FWHM':>7}")
    for ax, (label, kwargs) in zip(axes.flatten(), SETUPS.items()):
        widths = tauclean_response_widths(
            PERIOD_MS,
            NBINS,
            freq=FREQ_GHZ,
            bw=BW_GHZ,
            nchan=NCHAN,
            native_dt_us=NATIVE_DT_US,
            **kwargs,
        )
        response, _ = get_instrumental_response(profile, PERIOD_MS, **widths)
        fwhm = instrumental_response_fwhm(PERIOD_MS, **widths)
        restoring = get_restoring_function(profile, PERIOD_MS, fwhm)
        ax.step(
            x,
            response / response.max(),
            where="mid",
            color="C0",
            label="instrumental response",
        )
        ax.plot(
            x,
            restoring / restoring.max(),
            color="C1",
            ls="--",
            label="restoring function",
        )
        ax.set_title(label, fontsize=10)
        ax.text(
            0.96,
            0.94,
            f"FWHM = {fwhm:.2f} ms",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox={"boxstyle": "round", "facecolor": "w", "alpha": 0.7},
        )
        print(
            f"{label:36s} {widths['r_dm_width']:7.3f} "
            f"{widths['r_pb_width']:7.3f} {widths['r_av_width']:7.3f} "
            f"{fwhm:7.3f}"
        )
    for ax in axes[1]:
        ax.set_xlabel("Time offset (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("peak-normalised")
    axes[0, 0].set_xlim(-args.half_range, args.half_range)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(
        f"Instrumental response ({NBINS} bins, P = {PERIOD_MS:g} ms, "
        f"{FREQ_GHZ * 1e3:g} MHz, {NCHAN} channels)"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
