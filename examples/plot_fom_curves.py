"""Plot the figures of merit across a tau search for one simulated pulse.

Shows how tauclean picks its best tau: one thin-screen pulse is simulated, a
tau search is run, and the figures of merit are drawn against trial tau with
the true tau, the chosen best tau and its uncertainty marked. A text table of
the same values is written next to the plot.

Run from the repository root with:

    .venv/bin/python examples/plot_fom_curves.py -O fom_curves
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

from _common import search, simulate

from tauclean.plotting import plot_figures_of_merit


def main() -> None:
    """Run the search and write the figure-of-merit plot and table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-t", "--tau", type=float, default=4.0, help="true tau (ms)"
    )
    parser.add_argument("--snr", type=float, default=50.0, help="pulse S/N")
    parser.add_argument(
        "-O", "--outdir", default="fom_curves", help="output directory"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    args = parser.parse_args()

    _, observed = simulate(args.tau, args.snr)
    results, est = search({0: (observed, "thin")}, processes=args.processes)[0]
    print(
        f"true tau {args.tau:g} ms, best {est.best_tau:.3f} "
        f"+/- {est.uncertainty:.3f} ms ({est.reliability or '-'})"
    )
    plot_figures_of_merit(
        results,
        true_tau=args.tau,
        best_tau=est.best_tau,
        best_tau_err=est.uncertainty,
        output_dir=args.outdir,
    )
    print(f"Wrote tauclean_fom.png and tauclean_fom.txt in {args.outdir}/")


if __name__ == "__main__":
    main()
