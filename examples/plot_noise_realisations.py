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
    parser.add_argument("--snr", type=float, default=50.0, help="pulse S/N")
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
        seed: (simulate(args.tau, args.snr, seed=seed)[1], "thin")
        for seed in range(args.trials)
    }
    found = search(cases, processes=args.processes)
    best = np.array([found[s][1].best_tau for s in cases])
    unc = np.array([found[s][1].uncertainty for s in cases])
    ok = np.isfinite(best) & np.isfinite(unc) & (unc > 0)
    pull = (best[ok] - args.tau) / unc[ok]

    print(
        f"true {args.tau:g} ms: median recovered {np.median(best[ok]):.3f}, "
        f"scatter {np.std(best[ok]):.3f}, median quoted "
        f"uncertainty {np.median(unc[ok]):.3f} ms"
    )
    print(
        f"pull mean {pull.mean():+.2f}, std {pull.std():.2f}; "
        f"{np.mean(np.abs(pull) < 1):.0%} within 1 sigma "
        f"({ok.sum()} of {args.trials} trials usable)"
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.hist(best[ok], bins="auto", color="C0", alpha=0.8)
    left.axvline(args.tau, color="k", ls="--", label="truth")
    left.axvline(
        np.median(best[ok]), color="r", ls="-.", label="median recovered"
    )
    left.set(xlabel=r"recovered $\tau$ (ms)", ylabel="trials")
    left.legend(frameon=False)

    right.hist(pull, bins="auto", color="C0", alpha=0.8, density=True)
    grid = np.linspace(-4, 4, 200)
    right.plot(
        grid,
        np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi),
        "k--",
        label="unit normal",
    )
    right.set(xlabel=r"pull = (recovered $-$ true) / uncertainty")
    right.set_ylabel("density")
    right.legend(frameon=False)
    fig.suptitle(
        f"{ok.sum()} noise realisations (true tau = {args.tau:g} ms, "
        f"S/N = {args.snr:g})"
    )
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
