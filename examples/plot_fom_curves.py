"""Plot the figures of merit across a tau search for one simulated pulse.

Shows how tauclean picks its best tau: one thin-screen pulse is simulated, a
tau search is run, and the figures of merit are drawn against trial tau with
the true tau, the chosen best tau and its uncertainty marked. A text table of
the same values is written next to the plot.

The weights used to combine the per-FOM estimates can be changed with
``-w NAME=VALUE`` (repeatable), for example to see the effect of weighting
``r_sigma``. Weights must lie in [0, 1]. Names are those in
``tauclean.DEFAULT_FOM_WEIGHTS``; FOMs not named keep their default weight.

Run from the repository root with:

    .venv/bin/python examples/plot_fom_curves.py -O fom_curves
    .venv/bin/python examples/plot_fom_curves.py -w onset=0.5 -w r_sigma=1
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

from _common import search, simulate

from tauclean.fom import DEFAULT_FOM_WEIGHTS, TauSearchAnalyzer
from tauclean.plotting import plot_figures_of_merit


def parse_weights(items: list[str]) -> dict[str, float]:
    """Parse repeated ``NAME=VALUE`` options into a weights dictionary.

    :param items: strings such as ``"r_sigma=2"``.
    :return: the weights by FOM name.
    :raises SystemExit: if an item is malformed or names an unknown FOM.
    """
    weights = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or name not in DEFAULT_FOM_WEIGHTS:
            known = ", ".join(DEFAULT_FOM_WEIGHTS)
            raise SystemExit(
                f"bad weight {item!r}; use NAME=VALUE, NAME in: {known}"
            )
        try:
            weights[name] = float(value)
        except ValueError:
            raise SystemExit(f"bad weight value in {item!r}") from None
    return weights


def main() -> None:
    """Run the search and write the figure-of-merit plot and table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-t", "--tau", type=float, default=4.0, help="true tau (ms)"
    )
    parser.add_argument("--snr", type=float, default=50.0, help="pulse S/N")
    parser.add_argument(
        "-w",
        "--weight",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="FOM weight override, e.g. r_sigma=2 (repeatable)",
    )
    parser.add_argument(
        "-O", "--outdir", default="fom_curves", help="output directory"
    )
    parser.add_argument(
        "-j", "--processes", type=int, default=None, help="worker processes"
    )
    args = parser.parse_args()
    weights = parse_weights(args.weight)
    used = {**DEFAULT_FOM_WEIGHTS, **weights}
    print("weights: " + ", ".join(f"{k}={v:g}" for k, v in used.items()))

    _, observed = simulate(args.tau, args.snr)
    results, est = search({0: (observed, "thin")}, processes=args.processes)[0]
    if weights:
        est = TauSearchAnalyzer().estimate_best_tau(
            results, fom_weights=weights
        )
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
