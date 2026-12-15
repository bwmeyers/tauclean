"""Command-line tool and helpers to simulate scattered pulsar profiles.

An intrinsic pulse (a sum of Gaussian components) is scattered by a pulse
broadening function (PBF), smoothed by the instrumental response and given
noise. The result is a test profile for ``tauclean``. The command is
installed as ``simulate``; the helper functions can also be used directly.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson as simps
from scipy.interpolate import PchipInterpolator

from ..circular import bin_grid, circ_convolve
from ..kernels import Kernel, KernelRegistry, get_kernel
from ..response import gaussian, response_widths

logger = logging.getLogger(__name__)


def create_intrinsic_pulse(
    position: list[float] | np.ndarray,
    width: list[float] | np.ndarray,
    amps: list[float] | np.ndarray,
    nbins: int = 2048,
) -> np.ndarray:
    """Simulate an intrinsic pulse shape made of Gaussian components.

    Each component is a Gaussian of unit peak, scaled by its amplitude. If
    several positions are given but only one width (or one amplitude), that
    value is used for every component and a warning is logged.

    .. code-block:: python

        from tauclean.scripts.cli_simulate import create_intrinsic_pulse

        pulse = create_intrinsic_pulse(
            [500, 560], [20.0, 30.0], [1.0, 0.5], nbins=1024
        )

    :param position: centroid (mean) of each Gaussian component, in bins.
    :param width: width (standard deviation) of each Gaussian component, in
        bins.
    :param amps: peak amplitude of each Gaussian component.
    :param nbins: desired number of bins in the profile.
    :return: the intrinsic emission profile, of length ``nbins``.
    """
    x = bin_grid(nbins, nbins)

    f = np.zeros_like(x)

    # If a list of positions have been given, but only one value for the
    # width, then create an array of widths that are all the same
    if len(position) > 1 and len(width) == 1:
        logger.warning("Will use same width for each component")
        width = np.repeat(width, len(position))

    # Similarly for the amplitudes
    if len(position) > 1 and len(amps) == 1:
        logger.warning("Will use same amplitude for each component")
        amps = np.repeat(amps, len(position))

    # For each (position, width, amplitude) set, create and add a component
    # to the intrinsic pulse profile
    for p, w, a in zip(position, width, amps):
        logger.debug("added gaussian comp.")
        g = gaussian(x, float(p), float(w))
        f += a * (g / g.max())

    return f


def _scatter_with_boxcars(
    intrinsic: np.ndarray,
    kernel: Kernel,
    tau: float,
    widths: dict[str, float],
    period: float,
    oversample: int,
) -> np.ndarray:
    """Return the noise-free scattered profile for the boxcar response.

    The pulse is interpolated onto a grid ``oversample`` times finer than the
    profile, convolved (circularly) with the PBF and the DM-smearing, backend
    and post-detection boxcars, and averaged over the cells of each profile
    bin. The bin average is the ``r_pb`` boxcar, so ``r_pb_width`` is not
    applied again.

    :param intrinsic: intrinsic emission profile.
    :param kernel: PBF kernel, called as ``kernel(time_ms, tau)``.
    :param tau: pulse broadening time scale, in ms.
    :param widths: instrumental response component widths, in ms, with keys
        ``r_dm_width``, ``r_av_width`` and ``r_pd_width`` (missing keys are
        treated as zero).
    :param period: pulsar period, in ms.
    :param oversample: number of fine-grid cells per profile bin.
    :return: the scattered profile, with the same length as ``intrinsic``.
    :raises ValueError: if ``oversample`` is not a positive odd integer.
    """
    nbins = len(intrinsic)
    if oversample < 1 or oversample % 2 == 0:
        raise ValueError("oversample must be a positive odd integer.")
    nfine = nbins * oversample
    dt_fine = period / nfine

    # Fine cell k sits at (k - (oversample - 1) / 2) * dt_fine, so the mean
    # time of the cells in bin i is exactly the bin time i * period / nbins.
    t_bins = (np.arange(nfine) - (oversample - 1) / 2) / oversample  # in bins
    xs = np.append(np.arange(nbins), nbins)
    ys = np.append(intrinsic, intrinsic[0])
    with np.errstate(all="ignore"):  # flat (all-zero) stretches
        fine_intrinsic = np.nan_to_num(
            PchipInterpolator(xs, ys)(t_bins % nbins)
        )

    response = kernel(np.arange(nfine) * dt_fine, tau)
    for key in ("r_dm_width", "r_av_width", "r_pd_width"):
        width = float(widths.get(key, 0.0))
        if width <= 0:
            continue
        ncells = min(nfine, max(1, int(np.round(width / dt_fine))))
        box = np.zeros(nfine)
        first = -(ncells // 2)
        box[np.arange(first, first + ncells) % nfine] = 1.0
        response = circ_convolve(response, box / box.sum())

    fine = circ_convolve(fine_intrinsic, response / response.sum())
    return fine.reshape(nbins, oversample).mean(axis=1)


def create_scattered_profile(
    intrinsic: np.ndarray,
    tau: float,
    rest_width: float | None = None,
    pbftype: str = "thin",
    period: float = 100.0,
    snr: float = 500.0,
    periodic_kernel: bool = True,
    widths: dict[str, float] | None = None,
    oversample: int = 15,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scatter an intrinsic profile with a PBF, then add noise.

    The profile is treated as cyclic: the scattering tail wraps from the end
    of the profile back to its start. An unknown ``pbftype`` is logged and
    replaced by the thin-screen PBF.

    .. code-block:: python

        from tauclean.response import response_widths
        from tauclean.scripts.cli_simulate import (
            create_intrinsic_pulse,
            create_scattered_profile,
        )

        pulse = create_intrinsic_pulse([500], [20.0], [1.0], nbins=1024)
        widths = response_widths(100.0, 1024, dm=20.0)
        pbf, scattered, observed = create_scattered_profile(
            pulse, 5.0, widths=widths, period=100.0, snr=100.0
        )

    :param intrinsic: intrinsic emission profile.
    :param tau: desired pulse broadening time scale, in ms.
    :param rest_width: standard deviation of a Gaussian telescope response,
        in ms. Used only if ``widths`` is not given.
    :param pbftype: the type of PBF to use (see
        :class:`~tauclean.kernels.KernelRegistry`).
    :param period: pulsar period, in ms.
    :param snr: nominal desired signal-to-noise ratio.
    :param periodic_kernel: wrap the scattering kernel around the pulse
        period (default) rather than using a single-period PBF.
    :param widths: instrumental response component widths in ms, with keys
        ``r_dm_width``, ``r_pb_width``, ``r_av_width`` and ``r_pd_width``
        (see :func:`~tauclean.response.response_widths`). If given, the
        profile is simulated with the same model CLEAN assumes: the
        intrinsic pulse is convolved with the PBF and the DM, backend and
        post-detection boxcars on a finer grid, and then integrated over each
        profile bin (the ``r_pb`` boxcar), rather than smoothed by a Gaussian
        ``rest_width``.
    :param oversample: number of fine-grid cells per profile bin used for the
        boxcar model (should be odd so bins are centred on a cell).
    :param rng: random number generator used for the noise. If omitted, the
        global NumPy random state is used, so callers can seed it with
        ``np.random.seed``.
    :return: the PBF (normalised to unit area), the noise-free scattered
        profile and the scattered profile with noise added.
    :raises ValueError: if neither ``widths`` nor ``rest_width`` is given, or
        if ``oversample`` is not a positive odd integer.
    """
    nbins = len(intrinsic)

    x = bin_grid(nbins, period)

    # Decide which PBF model to use
    try:
        kernel = get_kernel(pbftype, periodic=periodic_kernel)
    except ValueError:
        logger.error("Invalid PBF type requested (%s)", pbftype)
        logger.warning("Defaulting to thin screen...")
        kernel = get_kernel("thin", periodic=periodic_kernel)
    h = kernel(x, tau)

    # Both responses have their zero lag at bin 0 and the profile is cyclic,
    # so circular convolution neither truncates the scattering tail at the
    # profile edge nor shifts the profile. The causal kernel therefore moves
    # the peak later by an amount that depends on tau and the PBF shape.
    if widths is not None:
        scattered = _scatter_with_boxcars(
            intrinsic, kernel, tau, widths, period, oversample
        )
    elif rest_width is not None:
        # The observed pulse shape is the convolution of:
        # - the true signal,
        # - the telescope response function,
        # - the scattering kernel, and
        # - some Gaussian radiometer noise
        lag = (x + 0.5 * period) % period - 0.5 * period
        restoring_function = gaussian(lag, 0.0, rest_width)
        response = circ_convolve(intrinsic, restoring_function) / np.sum(
            restoring_function
        )
        scattered = circ_convolve(response, h) / np.sum(h)
    else:
        raise ValueError("Provide either `widths` or `rest_width`.")

    # And do the same for the PBF, then re-normalise it to unit area
    h = h / simps(x=x, y=h)

    # Add noise to produce a profile with approximately the signal-to-noise
    # ratio desired
    noise_source = np.random if rng is None else rng
    observed = np.copy(scattered) + noise_source.normal(
        0, scattered.max() / snr, scattered.size
    )

    return h, scattered, observed


def plot_simulated(
    intrinsic: np.ndarray,
    kernel: np.ndarray,
    scattered: np.ndarray,
    observed: np.ndarray,
    tau: float,
    pbftype: str,
    snr: float,
    period: float = 100.0,
    xunit: str = "time",
    dm: float | None = None,
    freq: float | None = None,
    bw: float | None = None,
    save: bool = False,
    output_dir: str | os.PathLike[str] = ".",
) -> None:
    """Plot the simulated data in the desired units.

    Shows the intrinsic pulse, the PBF, the scattered profile and the noisy
    observed profile. The figure is shown, or saved to
    ``simulated-profile_<pbftype>-tau<tau>.png`` in ``output_dir`` if
    ``save`` is true.

    :param intrinsic: intrinsic emission profile.
    :param kernel: scattering kernel (PBF) used.
    :param scattered: scattered profile (convolution of intrinsic and
        kernel).
    :param observed: a scattered profile with noise added (i.e. the observed
        profile).
    :param tau: pulse broadening time scale, in ms.
    :param pbftype: pulse broadening function type.
    :param snr: nominal signal-to-noise ratio of the observed profile.
    :param period: pulsar period, in ms.
    :param xunit: what units to plot along the x-axis: ``"time"`` (ms),
        ``"phase"`` or ``"bins"``.
    :param dm: pulsar dispersion measure, in pc/cm^3 (only used in the
        annotation).
    :param freq: centre observing frequency, in GHz (only used in the
        annotation).
    :param bw: observing bandwidth, in GHz (only used in the annotation).
    :param save: whether to save the plot to disk rather than show it.
    :param output_dir: directory to save the plot to, created if needed.
    """
    nbins = len(intrinsic)

    if xunit == "phase":
        x = bin_grid(nbins)
        xlab = "Phase"
    elif xunit == "time":
        x = bin_grid(nbins, period)
        xlab = "Time (ms)"
    elif xunit == "bins":
        x = np.arange(nbins)
        xlab = "Bins"
    else:
        logger.error("Unknown x-unit: %s", xunit)
        sys.exit(1)

    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.5)

    # Extra headroom for the top row titles when a secondary bin axis is shown
    title_pad = 10 if xunit != "bins" else None

    ax_int = fig.add_subplot(gs[0, 0])
    ax_ker = fig.add_subplot(gs[0, 1], sharex=ax_int)
    ax_sim = fig.add_subplot(gs[0, 2], sharex=ax_int)
    ax_obs = fig.add_subplot(gs[1, :])

    # Bins are linear in both "time" and "phase" units, so a simple scale
    # factor converts between them for the secondary (top) bin axis
    if xunit == "time":
        bins_per_unit = nbins / period
    elif xunit == "phase":
        bins_per_unit = nbins
    else:
        bins_per_unit = None

    def add_bin_axis(ax: plt.Axes) -> None:
        """Add a secondary top axis labelled in profile bins.

        :param ax: the axes to which the bin axis is added.
        """
        if bins_per_unit is None:
            return
        secax = ax.secondary_xaxis(
            "top",
            functions=(
                lambda v: v * bins_per_unit,
                lambda v: v / bins_per_unit,
            ),
        )
        # secax tick positions are in its own (bin) units, so the bottom
        # axis' ticks must be converted before being applied here
        bin_ticks = ax.get_xticks() * bins_per_unit
        secax.set_xticks(bin_ticks)
        secax.set_xticklabels([f"{round(b):d}" for b in bin_ticks])
        secax.set_xlabel("Bins")

    ax_int.plot(x, intrinsic, color="C0")
    ax_int.set_title("Intrinsic pulse", pad=title_pad)
    ax_int.set_ylabel("Intensity")
    ax_int.set_xlabel(xlab)
    ax_int.set_xlim(0, x.max())
    step = x.max() / 4.0
    ax_int.set_xticks(np.arange(0, x.max() + step, step))
    add_bin_axis(ax_int)

    ax_ker.plot(x, kernel, color="C1", label=rf"$\rm \tau = {tau:g} ms$")
    ax_ker.set_title("Scattering kernel", pad=title_pad)
    ax_ker.set_xlabel(xlab)
    ax_ker.legend()
    add_bin_axis(ax_ker)

    ax_sim.plot(x, scattered, color="C2")
    ax_sim.set_title("Scattered profile", pad=title_pad)
    ax_sim.set_xlabel(xlab)
    add_bin_axis(ax_sim)

    ax_obs.plot(x, observed, color="k")
    ax_obs.set_title(
        rf"Observed pulse profile (noise added, $\rm SNR \approx {snr}$)",
        pad=title_pad,
    )
    ax_obs.axhline(0, ls="--", color="r", lw=1)
    step = x.max() / 8.0
    ax_obs.set_xticks(np.arange(0, x.max() + step, step))
    ax_obs.set_xlim(0, x.max())
    ax_obs.grid(True)
    ax_obs.set_xlabel(xlab)
    add_bin_axis(ax_obs)

    info_lines = [rf"Period = {period:g} ms"]
    if dm is not None:
        info_lines.append(rf"DM = {dm:g} pc cm$^{{-3}}$")
    if freq is not None:
        info_lines.append(rf"Freq = {freq:g} GHz")
    if bw is not None:
        info_lines.append(rf"BW = {bw:g} GHz")
    ax_obs.text(
        0.98,
        0.95,
        "\n".join(info_lines),
        transform=ax_obs.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.7},
    )

    plt.subplots_adjust(wspace=0.25)
    if save:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            directory / f"simulated-profile_{pbftype}-tau{tau:g}.png",
            dpi=300,
            bbox_inches="tight",
        )
    else:
        plt.show()


def write_data(
    intrinsic: np.ndarray,
    kernel: np.ndarray,
    scattered: np.ndarray,
    observed: np.ndarray,
    pbftype: str,
    tau: float,
    output_dir: str | os.PathLike[str] = ".",
) -> None:
    """Write all of the simulated results to text files.

    Four single-column files are written to ``output_dir``:
    ``sim-intrinsic_<pbftype>-tau<tau>.txt``,
    ``sim-kernel_<pbftype>-tau<tau>.txt``,
    ``sim-scattered_<pbftype>-tau<tau>.txt`` and
    ``sim-profile_<pbftype>-tau<tau>.txt`` (the noisy observed profile).

    .. code-block:: python

        import numpy as np
        from tauclean.scripts.cli_simulate import write_data

        profile = np.zeros(8)
        write_data(profile, profile, profile, profile, "thin", 5.0)
        # writes sim-profile_thin-tau5.txt (and three sibling files)

    :param intrinsic: intrinsic emission profile.
    :param kernel: scattering kernel (PBF) used.
    :param scattered: scattered profile (convolution of intrinsic and
        kernel).
    :param observed: a scattered profile with noise added (i.e. the observed
        profile).
    :param pbftype: pulse broadening function type.
    :param tau: pulse broadening time scale, in ms.
    :param output_dir: directory to write the files to, created if needed.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{pbftype}-tau{tau:g}"
    np.savetxt(directory / f"sim-intrinsic_{stem}.txt", intrinsic)
    np.savetxt(directory / f"sim-kernel_{stem}.txt", kernel)
    np.savetxt(directory / f"sim-scattered_{stem}.txt", scattered)
    np.savetxt(directory / f"sim-profile_{stem}.txt", observed)

    logger.info(
        "Wrote final scattered profile to: %s",
        directory / f"sim-profile_{stem}.txt",
    )


def main() -> None:
    """Run the ``simulate`` command-line tool.

    Simulates an intrinsic pulse of Gaussian components, scatters it with the
    chosen PBF and the instrumental response derived from the observing
    set-up, adds noise, then plots the result and optionally writes it to
    text files. Run ``simulate --help`` for all options.

    .. code-block:: console

        simulate -N 1024 -m 500 -w 20 -a 1 -t 5 -p 100 --snr 100 --write

    :raises SystemExit: if an unknown x-axis unit is requested.
    """
    parser = argparse.ArgumentParser(
        prog="simulate", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "-N",
        "--nbins",
        type=int,
        default=2048,
        help="number of profile bins",
    )
    parser.add_argument(
        "-m",
        "--positions",
        metavar="POSITION",
        nargs="+",
        type=int,
        required=True,
        help="centre positions of gaussian components (in bins)",
    )
    parser.add_argument(
        "-w",
        "--widths",
        metavar="WIDTH",
        nargs="+",
        type=float,
        required=True,
        help="widths (std. dev.) of gaussian components (in bins)",
    )
    parser.add_argument(
        "-a",
        "--amplitudes",
        metavar="AMPLITUDE",
        nargs="+",
        type=float,
        required=True,
        help="amplitudes of gaussian components",
    )
    parser.add_argument(
        "-k",
        "--kernel",
        metavar="PBF_TYPE",
        default="thin",
        choices=KernelRegistry.choices(),
        help="The type of PBF kernel to scatter the pulse with. "
        "A '_exp' suffix implies a modified PBF that asymptotes to a "
        "thin-screen approximation at large times.",
    )
    parser.add_argument(
        "--no-periodic-kernel",
        action="store_true",
        help="Use a single-period PBF instead of wrapping it around the "
        "pulse period (the default, since pulse profiles are cyclic).",
    )
    parser.add_argument(
        "-t",
        "--tau",
        metavar="TAU",
        type=float,
        default=5.0,
        help="scattering time scale (in ms)",
    )
    parser.add_argument(
        "-p",
        "--period",
        metavar="PERIOD",
        type=float,
        default=100.0,
        help="pulsar period (in ms)",
    )
    parser.add_argument(
        "-d",
        "--dm",
        metavar="DM",
        type=float,
        default=0.0,
        help="pulsar dispersion measure (in pc/cm^3). Sets the DM smearing "
        "across the lowest channel (ignored with --coherent).",
    )
    parser.add_argument(
        "--coherent",
        action="store_true",
        default=False,
        help="simulate coherently de-dispersed data: no intra-channel "
        "dispersive smearing, so the DM, frequency, bandwidth and channel "
        "options are not used.",
    )
    parser.add_argument(
        "-f",
        "--freq",
        metavar="FREQ",
        type=float,
        default=1.4,
        help="centre observing frequency (in GHz)",
    )
    parser.add_argument(
        "-b",
        "--bandwidth",
        metavar="BW",
        type=float,
        default=0.256,
        help="observing bandwidth (in GHz)",
    )
    parser.add_argument(
        "-n",
        "--nchan",
        type=int,
        default=1024,
        help="number of frequency channels",
    )
    parser.add_argument(
        "--native-dt",
        metavar="NATIVE_TIME_RES",
        type=float,
        default=0.0,
        help="backend time averaging before folding, in microseconds "
        "(0 = not included in the smoothing of the simulated profile)",
    )
    parser.add_argument(
        "--post-dt",
        metavar="POST_DET_TIME",
        type=float,
        default=0.0,
        help="additional post-detection time averaging, in microseconds "
        "(0 = none)",
    )
    parser.add_argument(
        "--snr",
        metavar="SNR",
        type=float,
        default=500.0,
        help="Desired signal-to-noise ratio",
    )
    parser.add_argument(
        "-x",
        "--xunit",
        default="time",
        choices=["time", "phase", "bins"],
        help="plot x-axis units",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Seed for the random number generator that draws the noise, so "
        "a simulation can be reproduced.",
    )
    parser.add_argument(
        "-O",
        "--outdir",
        metavar="DIR",
        default=".",
        help="Directory to write the plot and data files to (created if it "
        "does not exist).",
    )
    parser.add_argument(
        "--save-plot",
        action="store_true",
        default=False,
        help="Switch to save plot to disk rather than just show",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        default=False,
        help="Write the data (intrinsic, kernel, convolution and noisy) to "
        "files",
    )

    args = parser.parse_args()

    logger.setLevel(logging.DEBUG)
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s :: %(name)s :: %(levelname)s - %(message)s"
    )
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if len(args.widths) != len(args.positions):
        logger.warning(
            "Provided different number of widths than positions, selecting "
            "first width"
        )
        args.widths = [args.widths[0]]

    if len(args.amplitudes) != len(args.positions):
        logger.warning(
            "Provided different number of amplitudes than positions, "
            "selecting first amplitude"
        )
        args.amplitudes = [args.amplitudes[0]]

    # The instrumental response components, applied as the boxcars CLEAN
    # assumes (the DM smearing is that of the lowest, i.e. worst, channel).
    widths = response_widths(
        args.period,
        args.nbins,
        dm=args.dm,
        freq=args.freq,
        bw=args.bandwidth,
        nchan=args.nchan,
        native_dt_us=args.native_dt,
        post_dt_us=args.post_dt,
        coherent=args.coherent,
    )
    logger.info("Time sample: %g ms", widths["r_pb_width"])
    if args.coherent:
        logger.info("Coherently dedispersed: no intra-channel DM smearing")
    else:
        logger.info(
            "Dispersion smearing in lowest channel: %g ms",
            widths["r_dm_width"],
        )
    logger.info("Backend time averaging: %g ms", widths["r_av_width"])
    logger.info("Post-detection time averaging: %g ms", widths["r_pd_width"])

    i = create_intrinsic_pulse(
        args.positions, args.widths, args.amplitudes, nbins=args.nbins
    )
    k, s, o = create_scattered_profile(
        i,
        args.tau,
        widths=widths,
        pbftype=args.kernel,
        period=args.period,
        snr=args.snr,
        periodic_kernel=not args.no_periodic_kernel,
        rng=np.random.default_rng(args.seed),
    )

    plot_simulated(
        i,
        k,
        s,
        o,
        args.tau,
        args.kernel,
        snr=args.snr,
        period=args.period,
        xunit=args.xunit,
        dm=args.dm,
        freq=args.freq,
        bw=args.bandwidth,
        save=args.save_plot,
        output_dir=args.outdir,
    )

    if args.write:
        write_data(i, k, s, o, args.kernel, args.tau, output_dir=args.outdir)


if __name__ == "__main__":
    main()
