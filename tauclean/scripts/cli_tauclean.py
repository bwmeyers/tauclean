"""Command-line interface for deconvolving pulsar profiles with CLEAN.

The command is installed as ``tauclean``. It loads a folded profile, builds
the instrumental response from the observing set-up, runs CLEAN for one trial
scattering time (or a search over many, in parallel), estimates the best
scattering time from figures of merit, then plots and writes the results.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import sys
from collections.abc import Sequence

import numpy as np

from .. import plotting
from ..clean_api import clean
from ..cleaner import CleanResult
from ..fom import (
    DEFAULT_FOM_WEIGHTS,
    MIN_SEARCH_TAU_BINS,
    TauSearchAnalyzer,
    min_search_tau,
)
from ..kernels import KernelRegistry, get_kernel
from ..response import (
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
    response_widths,
)

# Set up the logging configuration
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
fmt = logging.Formatter(
    "%(asctime)s [pid %(process)d] :: %(name)s [%(lineno)d] :: "
    "%(levelname)s - %(message)s"
)
ch = logging.StreamHandler()
ch.setFormatter(fmt)
ch.setLevel(logging.INFO)
logger.addHandler(ch)

tau_search_analyzer = TauSearchAnalyzer(logger=logger)

_VALID_FOM_NAMES = ("onset", "r_phi", "f_r", "gamma", "f_c", "r_sigma")

#: The kinds of plot selectable with ``--plots``.
_PLOT_KINDS = ("fom", "response", "residuals", "components", "reconstruction")


def _selected_plots(selection: Sequence[str]) -> set[str]:
    """Resolve the ``--plots`` selection into a set of plot kinds.

    :param selection: values given to ``--plots``: any of the plot kinds,
        ``"all"`` or ``"none"``.
    :return: the plot kinds to make.
    """
    chosen = set(selection)
    if "all" in chosen:
        return set(_PLOT_KINDS)
    return chosen & set(_PLOT_KINDS)


def _parse_fom_weights(spec: str) -> dict[str, float]:
    """Parse a comma-separated ``NAME=WEIGHT`` string into a weight dict.

    :param spec: comma-separated ``NAME=WEIGHT`` pairs, e.g.
        ``"f_r=1.0,gamma=0.2"``. Empty items are ignored.
    :return: mapping of figure-of-merit name to weight.
    :raises argparse.ArgumentTypeError: when a pair has no ``=``, the name is
        not a known figure of merit, or the weight is not a float in
        [0, 1].
    """
    weights = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise argparse.ArgumentTypeError(
                f"Invalid FOM weight specification {pair!r}; "
                "expected NAME=WEIGHT"
            )
        name, _, value = pair.partition("=")
        name = name.strip()
        if name not in _VALID_FOM_NAMES:
            raise argparse.ArgumentTypeError(
                f"Unknown FOM name {name!r}; expected one of "
                f"{', '.join(_VALID_FOM_NAMES)}"
            )
        try:
            weight = float(value.strip())
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid weight {value!r} for FOM {name!r}; must be a float"
            )
        if not (0 <= weight <= 1):
            raise argparse.ArgumentTypeError(
                f"Weight for FOM {name!r} must be in the range [0, 1], "
                f"got {weight}"
            )
        weights[name] = weight
    return weights


def main() -> None:
    """Run the ``tauclean`` command-line tool.

    Parses the command-line arguments and passes them to
    :func:`execute_tauclean`. The profile file must hold a single column with
    one value per line, and exactly one of ``--tau`` (a single trial) or
    ``--search`` (a range of trials) is required. Run ``tauclean --help`` for
    all options.

    .. code-block:: console

        tauclean profile.txt -p 100 -t 5.0
        tauclean profile.txt -p 100 -s 1 20 0.5 --ncpus 4
    """
    parser = argparse.ArgumentParser(
        prog="tauclean",
        description="A tool for deconvolving pulsar pulse profiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    obs_group = parser.add_argument_group(
        "Observing and de-dispersion details"
    )

    parser.add_argument(
        "profile",
        help="The data file containing the folded pulse profile. "
        "Expects a single column, one value per line.",
    )

    # Option group for observation and processing details
    obs_group.add_argument(
        "-p",
        "--period",
        metavar="PERIOD",
        type=float,
        default=100.0,
        help="Pulsar period (in ms)",
    )

    obs_group.add_argument(
        "-d",
        "--dm",
        metavar="DM",
        type=float,
        default=0.0,
        help="Pulsar dispersion measure (in pc/cm^3). Sets the DM smearing "
        "across the lowest channel (ignored with --coherent).",
    )

    obs_group.add_argument(
        "--coherent",
        action="store_true",
        default=False,
        help="Whether the data are coherently de-dispersed. If so, there is "
        "no intra-channel dispersive smearing, so the DM smearing term of "
        "the instrumental response is zero and the DM, frequency, "
        "bandwidth and channel options are not used.",
    )

    obs_group.add_argument(
        "-f",
        "--freq",
        metavar="FREQ",
        type=float,
        default=1.4,
        help="Centre frequency of the observing band (in GHz).",
    )

    obs_group.add_argument(
        "-b",
        "--bandwidth",
        metavar="BW",
        type=float,
        default=0.256,
        help="Observing bandwidth (in GHz).",
    )

    obs_group.add_argument(
        "-n",
        "--nchan",
        metavar="NCHAN",
        type=int,
        default=1024,
        help="Number of frequency channels across the bandwidth (sets the "
        "channel width used for the DM smearing).",
    )

    obs_group.add_argument(
        "--native-dt",
        metavar="NATIVE_TIME_RES",
        type=float,
        default=0.0,
        help="Native time resolution of output data from back-end "
        "(pre-folding), in microseconds. Sets the backend time averaging "
        "term (r_av) of the instrumental response; 0 (default) omits it.",
    )

    obs_group.add_argument(
        "--post-dt",
        metavar="POST_DET_TIME",
        type=float,
        default=0.0,
        help="Additional post-detection time averaging applied to the data, "
        "in microseconds. Sets the post-detection term (r_pd) of the "
        "instrumental response; use 0 for none.",
    )

    # Option group specifying configuration of deconvolution, and how to
    # perform it (i.e. to search or not)
    clean_group = parser.add_argument_group("Deconvolution options")
    tau_group = clean_group.add_mutually_exclusive_group(required=True)
    tau_group.add_argument(
        "-t",
        "--tau",
        metavar="TAU",
        type=float,
        default=None,
        help="Nominal pulse broadening time scale to use when deconvolving "
        "profile (in ms)",
    )

    tau_group.add_argument(
        "-s",
        "--search",
        metavar=("MIN", "MAX", "STEP_SIZE"),
        nargs=3,
        type=float,
        default=None,
        help="Pulse broadening time scale search parameters: "
        "minimum tau (in ms), maximum tau (in ms), step (in ms)",
    )

    clean_group.add_argument(
        "-k",
        "--kernel",
        metavar="PBF_TYPE",
        default="thin",
        choices=KernelRegistry.choices(),
        help="The type of PBF kernel to use during the deconvolution. "
        "A '_exp' suffix implies a modified PBF that asymptotes to a "
        "thin-screen approximation at large times.",
    )

    clean_group.add_argument(
        "--no-periodic-kernel",
        action="store_true",
        help="Use a single-period PBF instead of wrapping it around the "
        "pulse period (the default, since pulse profiles are cyclic).",
    )

    clean_group.add_argument(
        "-o",
        "--onpulse",
        metavar="'START END[,START END...]', 'auto' or 'spline'",
        type=str,
        default="auto",
        help="Boundaries of the on-pulse region. Format as 'START END', or "
        "if set to 'auto', will automatically compute on- and off-pulse "
        "regions from the quietest sliding window, or 'spline' to define "
        "them from a whiteness-optimised spline fit to the profile. The "
        "profile is cyclic, so START may be larger than END to wrap through "
        "the end of the profile (e.g. '900 100'). Multiple ranges can be "
        "given as a comma-separated list (e.g. '100 200,400 450').",
    )

    clean_group.add_argument(
        "-T",
        "--clean-threshold",
        metavar="CLEAN_THRESH",
        type=float,
        default=3.0,
        help="On-pulse data threshold (units of off-pulse rms noise) to "
        "stop cleaning.",
    )

    clean_group.add_argument(
        "-g",
        "--gain",
        metavar="LOOP_GAIN",
        type=float,
        default=0.01,
        help="Loop gain (scaling factor << 1) used to weight component "
        "subtraction. Values around 0.01 are empirically good.",
    )

    clean_group.add_argument(
        "--iter-lim",
        metavar="ITER_LIM",
        type=int,
        default=100000,
        help="Limit the number of iterations for each trial value, regardless "
        "of convergence factors.",
    )

    clean_group.add_argument(
        "--component-scaling",
        choices=("gain", "rms"),
        default="gain",
        help="How the amount subtracted per CLEAN iteration is set: 'gain' "
        "subtracts gain x the current residual peak (classic CLEAN); 'rms' "
        "subtracts a fixed amount scaled to the off-pulse rms (the previous "
        "behaviour: fewer iterations, but it over-subtracts at large "
        "N/tau).",
    )

    clean_group.add_argument(
        "--cc-window",
        metavar="WINDOW",
        type=str,
        default=None,
        help="Restrict where clean components may be placed. One of "
        "'onpulse'/'on', 'offpulse'/'off', 'all'/'total', or a "
        "comma-separated list of 'START-END' bin ranges (end-exclusive), "
        "e.g. '100-200,400-450'. A range with START > END wraps through the "
        "end of the profile (e.g. '900-100'). Defaults to no restriction.",
    )

    clean_group.add_argument(
        "--ncpus",
        type=int,
        default=mp.cpu_count(),
        help="Number of CPUs to use for parallel trial deconvolution. "
        "Defaults to all available cores.",
    )

    clean_group.add_argument(
        "--fast-response",
        action="store_true",
        default=False,
        help="Use a fast (delta function) instrumental response during "
        "deconvolution instead of modelling DM smearing/sampling effects.",
    )

    clean_group.add_argument(
        "--fom-weights",
        metavar="NAME=WEIGHT[,NAME=WEIGHT...]",
        type=_parse_fom_weights,
        default=None,
        help="Override the default figure-of-merit weights used to select "
        "the best tau from a search. Comma-separated NAME=WEIGHT pairs "
        f"(names: {', '.join(_VALID_FOM_NAMES)}), e.g. "
        "'f_r=1.0,gamma=0.2'. Weights must be floats in [0, 1]; 0 excludes "
        "a FOM. FOMs not mentioned keep their default weight (defaults: "
        + ", ".join(f"{k}={v:g}" for k, v in DEFAULT_FOM_WEIGHTS.items())
        + "). 'onset' is the over-subtraction onset of f_r.",
    )

    output_group = parser.add_argument_group("Output options")
    output_group.add_argument(
        "-O",
        "--outdir",
        metavar="DIR",
        default=".",
        help="Directory to write all plots and output files to (created if "
        "it does not exist). Defaults to the current directory.",
    )

    output_group.add_argument(
        "--plots",
        metavar="KIND",
        nargs="+",
        choices=(*_PLOT_KINDS, "all", "none"),
        default=["all"],
        help="Which plots to make: any of "
        + ", ".join(_PLOT_KINDS)
        + " (fom needs a search over several taus), or 'all' (default) or "
        "'none'.",
    )

    output_group.add_argument(
        "--nowrite",
        action="store_true",
        default=False,
        help="Do not write reconstructed profiles or clean components to "
        "disk.",
    )

    other_group = parser.add_argument_group("Other options")
    other_group.add_argument(
        "--truth",
        type=float,
        default=None,
        help="Truth value (for debugging).",
    )

    args = parser.parse_args()
    if "none" in args.plots and len(args.plots) > 1:
        parser.error("--plots: 'none' cannot be combined with other kinds")

    execute_tauclean(args)


def execute_tauclean(args: argparse.Namespace) -> None:
    """Run the deconvolution, analysis, plotting and output for ``tauclean``.

    Loads the profile, validates the trial scattering times, derives the
    instrumental response and restoring function, runs CLEAN for each trial
    tau in a process pool, estimates the best tau from the figures of merit
    (for a search), then makes the diagnostic plots and writes the output
    files unless disabled.

    :param args: parsed command-line arguments, as produced by the parser in
        :func:`main`.
    :raises SystemExit: when the search range is invalid, the maximum tau is
        not above the smallest resolvable tau, or the instrumental response
        settings are invalid.
    """
    # Load the data (assumes single column, 1 bin per line)
    data = np.loadtxt(args.profile)
    nbins = len(data)

    # Check tau values and adjust if necessary
    if args.tau is None:
        tau_min = args.search[0]
        tau_max = args.search[1]
        step = args.search[2]

        if tau_max <= tau_min:
            logger.error("Maximum tau is <= minimum tau")
            sys.exit(1)
        elif tau_min <= 0:
            logger.error("Minimum tau is <= 0 ms")
            sys.exit(1)
        elif step <= 0:
            logger.error("Step size must be >= 0 ms")
            sys.exit(1)
        else:
            # Trial taus much smaller than the profile bins cannot be resolved
            # and make the best-tau estimate unreliable, so raise the minimum.
            floor = min_search_tau(args.period, nbins)
            if tau_max <= floor:
                logger.error(
                    "Maximum tau (%g ms) is not above the smallest resolvable "
                    "tau (%g profile bins = %g ms)",
                    tau_max,
                    MIN_SEARCH_TAU_BINS,
                    floor,
                )
                sys.exit(1)
            if tau_min < floor:
                logger.warning(
                    "Minimum tau (%g ms) is below %g profile bins (%g ms). "
                    "Such taus cannot be resolved and can throw the best-tau "
                    "estimate far off, so the search minimum is raised to "
                    "%g ms.",
                    tau_min,
                    MIN_SEARCH_TAU_BINS,
                    floor,
                    floor,
                )
                tau_min = floor
            taus = np.arange(tau_min, tau_max + step, step)
    else:
        taus = [args.tau]
        floor = min_search_tau(args.period, nbins)
        if args.tau < floor:
            logger.warning(
                "tau (%g ms) is below %g profile bins (%g ms) and cannot be "
                "resolved; the deconvolution will be unreliable.",
                args.tau,
                MIN_SEARCH_TAU_BINS,
                floor,
            )
    ntaus = len(taus)
    if ntaus > 1:
        logger.info(
            "Will search %s scattering time scales, %s-%s ms, inclusive",
            ntaus,
            tau_min,
            tau_max,
        )
    logger.info("Loop gain factor = %s", args.gain)

    # The four components of the instrumental response (all in ms)
    try:
        widths = response_widths(
            args.period,
            nbins,
            dm=args.dm,
            freq=args.freq,
            bw=args.bandwidth,
            nchan=args.nchan,
            native_dt_us=args.native_dt,
            post_dt_us=args.post_dt,
            coherent=args.coherent,
        )
    except ValueError as e:
        logger.error("Invalid instrumental response settings: %s", e)
        sys.exit(1)

    logger.info("Native profile time resolution: %g ms", widths["r_pb_width"])
    if args.coherent:
        logger.info("Coherently dedispersed: no intra-channel DM smearing")
    else:
        logger.info(
            "DM smearing within lowest channel: %g ms", widths["r_dm_width"]
        )
    logger.info("Backend time averaging: %g ms", widths["r_av_width"])
    logger.info("Post-detection time averaging: %g ms", widths["r_pd_width"])

    inst_resp_fn, inst_resp_width = get_instrumental_response(
        data,
        args.period,
        fast=args.fast_response,
        **widths,
    )
    inst_resp_fwhm = instrumental_response_fwhm(args.period, **widths)
    restoring_fn = get_restoring_function(data, args.period, inst_resp_fwhm)

    logger.info(
        "Effective instrumental response width (area/peak): %g ms",
        inst_resp_width,
    )
    logger.info(
        "Restoring function (Gaussian) FWHM, matched to the response FWHM: "
        "%g ms",
        inst_resp_fwhm,
    )

    kernel = get_kernel(args.kernel, periodic=not args.no_periodic_kernel)

    # Setup for the deconvolution (maybe distributed over multiple processes)
    clean_kwargs = {
        "period": args.period,
        "gain": args.gain,
        "kernel": kernel,
        "iter_limit": args.iter_lim,
        "threshold": args.clean_threshold,
        "inst_resp_func": inst_resp_fn,
        "rest_func": restoring_fn,
        "onpulse_estimator": args.onpulse,
        "component_window": args.cc_window,
        "component_scaling": args.component_scaling,
    }

    # Create a master list that will contain the output for each trial
    result_list = []

    # Define a small callback function that simply appends output from
    # Pool workers to "master" list
    def log_results(worker_results: CleanResult) -> None:
        """Log and store the result of one finished trial.

        :param worker_results: the CLEAN result for one trial tau.
        """
        logger.debug("Finished work for tau=%s", worker_results.tau)
        result_list.append(worker_results)

    logger.info("Starting deconvolution cycles...")
    # Create worker pool, where the number of workers is given by the user,
    # or based on the number of CPUs available
    logger.debug("Creating a pool of %s workers", args.ncpus)
    with mp.Pool(processes=args.ncpus) as pool:
        for tau in taus:
            logger.debug("Started async. job for tau=%g ms", tau)
            pool.apply_async(
                clean, (data, tau), clean_kwargs, callback=log_results
            )
        pool.close()
        pool.join()
    logger.debug("Worker pool closed.")

    # Sort the results based on the trial value of tau
    logger.info("Done. Sorting output...")
    sorted_results = sorted(result_list, key=lambda r: r.tau)

    logger.info("Attempting to determine best tau from figures-of-merit...")
    if ntaus > 1:
        tau_estimate = tau_search_analyzer.estimate_best_tau(
            sorted_results, fom_weights=args.fom_weights
        )
        best = tau_estimate.best_tau
        err = tau_estimate.uncertainty
        if not np.isfinite(err):
            logger.warning(
                "Undefined uncertainty. "
                "Review figures of merit - perhaps adjust your search bounds?"
            )
        if err > best:
            logger.warning(
                "Uncertainty is larger than nominal value. "
                "Review figures of merit - perhaps adjust your search bounds?"
            )
    else:
        fom_set = sorted_results[0].figures_of_merit
        logger.info("f_r ~ positivity: %s", fom_set.positivity)
        logger.info("gamma ~ skewness: %s", fom_set.skewness)
        logger.info("f_c = (f_r + gamma)/2: %s", fom_set.combined)
        logger.info(
            "nf ~ consistence: %s (%s%%)",
            fom_set.consistence,
            100 * fom_set.consistence / sorted_results[0].nbins_on,
        )
        single_snr = sorted_results[0].snr
        if single_snr is not None:
            log_snr = logger.info if single_snr.trusted else logger.warning
            log_snr("%s. %s", single_snr.summary(), single_snr.note())

    # Make the requested diagnostic plots and write relevant files to disk
    plots = _selected_plots(args.plots)
    outdir = args.outdir

    if "fom" in plots:
        if len(taus) > 1:
            logger.info("Plotting figures of merit...")
            plotting.plot_figures_of_merit(
                sorted_results,
                true_tau=args.truth,
                best_tau=best,
                best_tau_err=err,
                output_dir=outdir,
            )
        else:
            logger.info(
                "Skipping the figure-of-merit plot: it needs a search over "
                "more than one tau."
            )

    if "response" in plots:
        logger.info("Plotting instrumental response...")
        try:
            plot_resp, plot_resp_width, plot_resp_components = (
                get_instrumental_response(
                    data,
                    args.period,
                    return_components=True,
                    **widths,
                )
            )
            plotting.plot_instrumental_response(
                plot_resp,
                plot_resp_width,
                args.period,
                components=plot_resp_components,
                restoring_func=restoring_fn,
                restoring_width=inst_resp_fwhm,
                output_dir=outdir,
            )
        except ValueError as e:
            logger.warning("Could not plot instrumental response: %s", e)

    if "residuals" in plots:
        logger.info("Plotting clean residuals...")
        plotting.plot_clean_residuals(
            data, sorted_results, period=args.period, output_dir=outdir
        )

    if "components" in plots:
        logger.info("Plotting clean components...")
        plotting.plot_clean_components(
            sorted_results, period=args.period, output_dir=outdir
        )

    if "reconstruction" in plots:
        logger.info("Plotting profile reconstruction...")
        plotting.plot_reconstruction(
            sorted_results, data, period=args.period, output_dir=outdir
        )

    if not args.nowrite:
        logger.debug(
            "Writing output products (reconstruction + clean component list)"
        )
        plotting.write_output(sorted_results, output_dir=outdir)


if __name__ == "__main__":
    main()
