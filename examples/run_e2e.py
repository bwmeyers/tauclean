"""Simulate a scattered pulsar profile, then run ``tauclean`` on it.

This reproduces what a user does at the command line: it runs the
``simulate`` command to write a noisy, scattered profile, then runs the
``tauclean`` command on that file, either at the true tau or as a search
over a range of trial taus. Everything is written to an output directory.

Run from the repository root with, for example:

    .venv/bin/python examples/run_e2e.py -t 8 -s 1 20 1 -O e2e_run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    :return: the parser, with defaults matching a typical LOFAR-like set-up.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sim = parser.add_argument_group("Simulation")
    sim.add_argument("-N", "--nbins", type=int, default=2048)
    sim.add_argument(
        "-m",
        "--positions",
        nargs="+",
        type=int,
        default=[1024],
        help="Gaussian component centres (bins)",
    )
    sim.add_argument(
        "-w",
        "--widths",
        nargs="+",
        type=float,
        default=[20.0],
        help="Gaussian component widths, std. dev. (bins)",
    )
    sim.add_argument(
        "-a",
        "--amplitudes",
        nargs="+",
        type=float,
        default=[1.0],
        help="Gaussian component amplitudes",
    )
    sim.add_argument(
        "-k", "--kernel", default="thin", help="PBF type (thin, thick, ...)"
    )
    sim.add_argument(
        "-t", "--tau", type=float, default=1.5, help="True tau (ms)"
    )
    sim.add_argument("--snr", type=float, default=100.0)
    sim.add_argument("--seed", type=int, default=12345)

    obs = parser.add_argument_group("Observation")
    obs.add_argument("-p", "--period", type=float, default=100.0, help="ms")
    obs.add_argument("-d", "--dm", type=float, default=50.0, help="pc/cm^3")
    obs.add_argument("-f", "--freq", type=float, default=0.154, help="GHz")
    obs.add_argument(
        "-b", "--bandwidth", type=float, default=0.03072, help="GHz"
    )
    obs.add_argument(
        "--coherent",
        action="store_true",
        help="Coherently dedispersed data: no intra-channel DM smearing",
    )
    obs.add_argument("-n", "--nchan", type=int, default=3072)
    obs.add_argument(
        "--native-dt",
        type=float,
        default=0.0,
        help="Backend time averaging (microseconds)",
    )
    obs.add_argument(
        "--post-dt",
        type=float,
        default=0.0,
        help="Post-detection time averaging (microseconds)",
    )

    clean = parser.add_argument_group("tauclean")
    clean.add_argument(
        "-s",
        "--search",
        nargs=3,
        type=float,
        metavar=("MIN", "MAX", "STEP"),
        help="Search this range of trial taus (ms) instead of using --tau",
    )
    clean.add_argument("-T", "--clean-threshold", type=float, default=3.0)
    clean.add_argument(
        "--plots",
        nargs="+",
        default=["all"],
        help="Plots for tauclean to make (see tauclean --help)",
    )
    parser.add_argument(
        "-O",
        "--outdir",
        type=Path,
        default=Path("e2e_run"),
        help="Directory to run in and write all outputs to",
    )
    return parser


def run(command: list[str], cwd: Path) -> None:
    """Echo and run a command, stopping the script if it fails.

    :param command: the program and its arguments.
    :param cwd: the directory to run it in.
    :raises subprocess.CalledProcessError: if the command fails.
    """
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    """Run the simulation and then the deconvolution."""
    args = build_parser().parse_args()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    simulate = [sys.executable, "-m", "tauclean.scripts.cli_simulate"]
    tauclean = [sys.executable, "-m", "tauclean.scripts.cli_tauclean"]

    print("== Step 1/2: simulating scattered profile ==")
    sim_args = [
        *["-N", str(args.nbins)],
        *["-m", *map(str, args.positions)],
        *["-w", *map(str, args.widths)],
        *["-a", *map(str, args.amplitudes)],
        *["-k", args.kernel],
        *["-t", str(args.tau)],
        *["-p", str(args.period)],
        *["-d", str(args.dm)],
        *["-f", str(args.freq)],
        *["-b", str(args.bandwidth)],
        *["-n", str(args.nchan)],
        *["--native-dt", str(args.native_dt)],
        *["--post-dt", str(args.post_dt)],
        *(["--coherent"] if args.coherent else []),
        *["--snr", str(args.snr)],
        *["--seed", str(args.seed)],
        "--save-plot",
        "--write",
    ]
    run([*simulate, *sim_args], cwd=outdir)

    # The simulator formats tau with %g in the file name.
    profile = outdir / f"sim-profile_{args.kernel}-tau{args.tau:g}.txt"
    if not profile.exists():
        raise SystemExit(f"Expected simulated profile not found: {profile}")
    print(f"Simulated profile: {profile}")

    print("== Step 2/2: running tauclean ==")
    common = [
        str(profile),
        *["-p", str(args.period)],
        *["-d", str(args.dm)],
        *["-f", str(args.freq)],
        *["-b", str(args.bandwidth)],
        *["-n", str(args.nchan)],
        *["--native-dt", str(args.native_dt)],
        *["--post-dt", str(args.post_dt)],
        *(["--coherent"] if args.coherent else []),
        *["-k", args.kernel],
        *["--clean-threshold", str(args.clean_threshold)],
        *["--plots", *args.plots],
    ]
    if args.search:
        mode = ["-s", *map(str, args.search), "--truth", str(args.tau)]
    else:
        mode = ["-t", str(args.tau)]
    run([*tauclean, *common, *mode], cwd=outdir)

    print(f"Done. Outputs written to: {outdir}")


if __name__ == "__main__":
    main()
