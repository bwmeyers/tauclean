"""Plotting and text-output helpers for CLEAN results.

Each ``plot_*`` function saves figures to ``output_dir`` (the current
working directory by default, created if it does not exist) and returns
whether the last figure was closed successfully, which is used by the tests.
It returns False, after logging a warning, when there are no results to plot.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from .circular import bin_grid
from .cleaner import CleanResult
from .fom import (
    ONSET_K,
    TauSearchAnalyzer,
    find_fom_tau_peaks,
    oversubtraction_onset,
    positivity_null_expectation,
)
from .kernels import get_kernel
from .response import ResponseComponent
from .snr import SnrEstimate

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

_SNR_COLORS = {
    "reliable": "tab:green",
    "marginal": "darkorange",
    "unreliable": "tab:red",
    "unknown": "tab:gray",
}


def _output_path(output_dir: str | os.PathLike[str], name: str) -> Path:
    """Return ``name`` inside ``output_dir``, creating the directory.

    :param output_dir: directory to write into.
    :param name: file name (an absolute ``name`` overrides ``output_dir``).
    :return: the full path of the output file.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def _snr_text_and_color(
    snr: SnrEstimate | None,
) -> tuple[str, str] | tuple[None, None]:
    """Build the annotation text and colour for an S/N estimate.

    :param snr: the S/N estimate, or None if absent.
    :return: a ``(text, colour)`` pair, or ``(None, None)`` when ``snr`` is
        None.
    """
    if snr is None:
        return None, None
    return snr.summary(), _SNR_COLORS[snr.level]


def plot_figures_of_merit(
    results: list[CleanResult],
    true_tau: float | None = None,
    best_tau: float | None = None,
    best_tau_err: float | None = None,
    output_dir: str | os.PathLike[str] = ".",
    filename: str = "tauclean_fom.png",
    table_filename: str = "tauclean_fom.txt",
) -> bool:
    """Plot the figures of merit against tau and write them to a text file.

    Saves the plot and a table of the figures of merit to ``output_dir``
    (``tauclean_fom.png`` and ``tauclean_fom.txt`` by default). Each panel
    shows one figure of merit, with the prominent peaks of its third
    derivative or its optimum marked.

    :param results: the CLEAN results, one per trial tau.
    :param true_tau: the true scattering time, in ms, drawn as a vertical
        line if given.
    :param best_tau: the best-fit scattering time, in ms, drawn as a vertical
        line if given.
    :param best_tau_err: the uncertainty on ``best_tau``, in ms, drawn as a
        shaded band if given.
    :param output_dir: directory to write the files to, created if needed.
    :param filename: name of the plot, within ``output_dir``.
    :param table_filename: name of the text table, within ``output_dir``.
    :return: True if the figure was closed successfully, False if there
        were no results to plot.

    .. code-block:: python

        from tauclean.plotting import plot_figures_of_merit

        plot_figures_of_merit(results, best_tau=1.2, best_tau_err=0.1)
    """
    if not results:
        logger.warning("No results to plot the figures of merit for.")
        return False
    taus, base_foms = tau_search_analyzer.build_series(results)
    f_r = base_foms[0].values
    gamma = base_foms[1].values
    f_c = base_foms[2].values
    niter = [a.niter for a in results]
    nuniq = [a.ncc for a in results]
    r_sigma = base_foms[3].values
    r_phi = base_foms[4].values

    foms = [
        {
            "name": "f_r",
            "values": np.array(f_r),
            "label": r"$f_r$",
            "use_jerk": True,
            "alt_operation": np.argmin,
            "ylims": None,
        },
        {
            "name": "gamma",
            "values": np.array(gamma),
            "label": r"$\Gamma$",
            "use_jerk": True,
            "alt_operation": np.argmin,
            "ylims": None,
        },
        {
            "name": "f_c",
            "values": np.array(f_c),
            "label": r"$f_c = (f_r + \Gamma)/2$",
            "use_jerk": False,
            "alt_operation": None,
            "ylims": None,
        },
        {
            "name": "r_sigma",
            "values": np.array(r_sigma),
            "label": r"$r_\sigma = \sigma_{\rm offc}/\sigma_{\rm off}$",
            "use_jerk": True,
            "alt_operation": np.argmin,
            "ylims": (1, 3),
        },
        {
            "name": "niter",
            "values": np.array(niter),
            "label": r"$N_{\rm iter}$",
            "use_jerk": False,
            "alt_operation": None,
            "ylims": None,
        },
        {
            "name": "r_phi",
            "values": np.array(r_phi),
            "label": r"$r_\phi=N_f / N_{\rm tot}$",
            "use_jerk": True,
            "alt_operation": np.argmax,
            "ylims": None,
        },
    ]

    min_tau_step = min(np.diff(taus))

    # f_r is the primary figure of merit and the busiest panel, so it gets
    # a 2x2 block of a 3x3 grid; the other figures of merit are smaller.
    fig = plt.figure(figsize=(20, 12))
    grid = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.4)
    axs = [fig.add_subplot(grid[0:2, 0:2])]
    for slot in (
        grid[0, 2],
        grid[1, 2],
        grid[2, 0],
        grid[2, 1],
        grid[2, 2],
    ):
        axs.append(fig.add_subplot(slot, sharex=axs[0]))
    twin_axes = []
    for fom, ax in zip(foms, axs):
        result = None
        ax.plot(taus, fom["values"], marker="o", color="C0", label="FOM")
        ax.set_ylabel(fom["label"], fontsize=20)

        if fom["use_jerk"]:
            tax = ax.twinx()
            twin_axes.append(tax)
            result = find_fom_tau_peaks(
                taus,
                fom["values"],
                alt_operation=fom["alt_operation"],
                logger=logger,
                name=fom["name"],
            )

            if result.norm_derivative is not None:
                tax.plot(
                    taus,
                    result.norm_derivative,
                    ls=":",
                    color="k",
                    label="|norm. 3rd deriv.|",
                )
                tax.scatter(
                    taus[result.peak_indices],
                    result.norm_derivative[result.peak_indices],
                    color="C1",
                    ls="--",
                    label="prominent peak(s)",
                    zorder=0.4,
                )
                tax.set_ylabel("abs(normalsed 3rd deriv.)")
        elif fom["alt_operation"] is not None:
            fn = fom["alt_operation"]
            idx = fn(fom["values"])
            ax.plot(
                taus[idx], fom["values"][idx], marker="*", ms=10, color="C1"
            )

        # Plot the current FOM's best tau as a vertical dashed line,
        # regardless of whether it was found via the derivative or alt_op
        if (
            result is not None
            and result.peak_indices is not None
            and len(result.peak_indices) > 0
        ):
            fom_tau_idx = result.peak_indices[
                0
            ]  # Use the first prominent peak
        elif fom["alt_operation"] is not None:
            fom_tau_idx = fom["alt_operation"](fom["values"])
        else:
            fom_tau_idx = np.argmin(
                fom["values"]
            )  # Default to min if no method

        ax.axvline(
            taus[fom_tau_idx],
            color="C1",
            ls=":",
            label="this FOM's best tau",
            zorder=0.4,
        )

        if fom["name"] == "f_r":
            # Over-subtraction onset: where f_r first exceeds k x its
            # white-noise expectation.
            threshold = ONSET_K * positivity_null_expectation()
            ax.set_yscale("log")
            ax.axhline(
                threshold,
                color="C2",
                ls="--",
                lw=1,
                label=(
                    rf"onset threshold ({ONSET_K:g}$\times$ noise "
                    "expectation)"
                ),
            )
            onset_tau = oversubtraction_onset(
                taus, fom["values"], logger=logger
            )
            if np.isfinite(onset_tau):
                ax.axvline(
                    onset_tau,
                    color="C2",
                    ls="-.",
                    label=f"onset tau = {onset_tau:.3g}",
                    zorder=0.4,
                )

        if fom["ylims"] is not None:
            ax.set_ylim(fom["ylims"])

        if true_tau is not None:
            ax.axvline(true_tau, color="k", ls="--", label="truth", zorder=0.5)

        if best_tau is not None:
            ax.axvline(
                best_tau, color="r", ls="-.", label="best tau", zorder=0.5
            )

        if best_tau_err is not None:
            ylims = ax.get_ylim()
            ax.fill_betweenx(
                ylims,
                best_tau - best_tau_err,
                best_tau + best_tau_err,
                color="0.1",
                alpha=0.3,
                label="best tau err.",
                zorder=0.49,
            )
            ax.set_ylim(ylims)

    axs[0].set_xlim(min(taus) - min_tau_step, max(taus) + min_tau_step)
    for ax in (axs[0], axs[2], *axs[3:]):
        ax.set_xlabel(r"$\tau\ {\rm (ms)}$", fontsize=20)
    axs[1].tick_params(labelbottom=False)
    title = "Figures of Merit summary"
    if best_tau is not None and best_tau_err is not None:
        title += f" :: best fit tau = ${best_tau:g} \\pm {best_tau_err:g}$ ms"
    snr_text, snr_color = _snr_text_and_color(
        getattr(results[0], "snr", None) if results else None
    )
    fig.suptitle(title, fontsize=16)
    if snr_text is not None:
        axs[0].set_title(
            snr_text, fontsize=13, color=snr_color, fontweight="bold"
        )

    # One shared legend below the panels, rather than inside any of them.
    entries: dict[str, object] = {}
    for ax in (*axs, *twin_axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    fig.legend(
        list(entries.values()),
        list(entries),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        fontsize=12,
    )

    plt.savefig(_output_path(output_dir, filename), bbox_inches="tight")
    plt.close(fig)

    # In this case, also write the figures of merit to a file
    header_fmt = (
        "{0:<7}  {1:<8}  {2:<8} {3:<8} {4:<8}  {5:<5}  {6:<5} {7:<7}\n"
    )
    line_fmt = (
        "{0:7.5f} {1: 8.6f} {2: 8.6f} {3: 8.6f} {4: 8.6f} "
        "{5:<5d} {6:<5d} {7:7.5f}\n"
    )
    with open(_output_path(output_dir, table_filename), "w") as f:
        f.write(
            header_fmt.format(
                "#tau",
                "f_r",
                "gamma",
                "f_c",
                "sigma_c",
                "niter",
                "nuniq",
                "nf_frac",
            )
        )
        f.writelines(
            line_fmt.format(
                t,
                f_r[i],
                gamma[i],
                f_c[i],
                r_sigma[i],
                niter[i],
                nuniq[i],
                r_phi[i],
            )
            for i, t in enumerate(taus)
        )

    # For the purposes of testing, return whether the figure was closed
    # successfully (implying nothing broke)
    return not plt.fignum_exists(fig.number)


def plot_clean_residuals(
    initial_data: np.ndarray,
    results: list[CleanResult],
    period: float = 100.0,
    output_dir: str | os.PathLike[str] = ".",
) -> bool:
    """Plot the initial data and post-CLEAN residuals for each tau.

    Saves one ``clean_residuals_<pbftype>-tau<tau>.png`` per result to
    ``output_dir``, with the CLEAN threshold and off-pulse
    regions highlighted.

    :param initial_data: the original profile, one value per bin.
    :param results: the CLEAN results, one per trial tau.
    :param period: the pulse period, in ms.
    :param output_dir: directory to write the plots to, created if needed.
    :return: True if the last figure was closed successfully, False if there
        were no results to plot.

    .. code-block:: python

        from tauclean.plotting import plot_clean_residuals

        plot_clean_residuals(profile, results, period=100.0)
    """
    if not results:
        logger.warning("No results to plot residuals for.")
        return False
    nbins = len(initial_data)
    x = bin_grid(nbins, period)
    taus = np.array([a.tau for a in results])
    residuals = np.array([a.residual for a in results])
    off_rms = np.array([a.off_rms for a in results])
    off_mean = np.array([a.off_mean for a in results])
    thresh = np.array([a.threshold for a in results])
    pbftype = np.array([a.pbftype for a in results])

    pos_thresh = off_mean + thresh * off_rms
    neg_thresh = off_mean - thresh * off_rms

    for i, t in enumerate(taus):
        fig, (ax1, ax2) = plt.subplots(
            nrows=1, ncols=2, sharex="all", figsize=(20, 8)
        )
        fig.suptitle(rf"Residuals ($\rm \tau = {t:g}\ ms$)")

        _highlight_offpulse(ax1, results[i].off_bins, nbins, period)
        _highlight_offpulse(ax2, results[i].off_bins, nbins, period)
        ax1.plot(x, initial_data, label="initial data")
        ax1.plot(x, residuals[i], label="post-clean residuals")
        ax1.fill_between(
            x,
            neg_thresh[i],
            pos_thresh[i],
            color="0.8",
            label="CLEAN threshold",
        )
        ax1.set_xlabel("Time (ms)")
        ax1.set_xlim(0, period)
        ax1.legend()

        ax2.plot(x, initial_data, label="initial data")
        ax2.plot(x, residuals[i], label="post-clean residuals")
        ax2.fill_between(
            x,
            neg_thresh[i],
            pos_thresh[i],
            color="0.8",
            label="CLEAN threshold",
        )
        ax2.axhline(0, color="k", ls=":", lw=1)
        ax2.set_xlabel("Time (ms)")
        ax2.legend()
        ax2.set_ylim(-2 * thresh[i] * off_rms[i], 2 * thresh[i] * off_rms[i])

        plt.savefig(
            _output_path(
                output_dir, f"clean_residuals_{pbftype[i]}-tau{t:g}.png"
            ),
            bbox_inches="tight",
        )
        plt.close(fig)

    # For the purposes of testing, return whether the figure was closed
    # successfully (implying nothing broke)
    return not plt.fignum_exists(fig.number)


def _highlight_offpulse(
    ax: Axes, off_bins: np.ndarray, nbins: int, period: float
) -> None:
    """Shade the off-pulse regions on an axis.

    :param ax: the axis to draw on.
    :param off_bins: the indices of the off-pulse bins.
    :param nbins: the total number of profile bins.
    :param period: the pulse period, in ms.
    """
    off_mask = np.zeros(nbins, dtype=bool)
    off_mask[off_bins] = True
    boundaries = np.diff(np.r_[False, off_mask, False].astype(int))
    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1)
    bin_width = period / nbins

    for index, (start, end) in enumerate(zip(starts, ends)):
        ax.axvspan(
            start * bin_width,
            end * bin_width,
            color="C2",
            alpha=0.15,
            label="off-pulse region(s)" if index == 0 else "_nolegend_",
            zorder=0,
        )


def plot_clean_components(
    results: list[CleanResult],
    period: float = 100.0,
    output_dir: str | os.PathLike[str] = ".",
) -> bool:
    """Plot the CLEAN components for each tau.

    Saves one ``clean_components_<pbftype>-tau<tau>.png`` per result to
    ``output_dir``.

    :param results: the CLEAN results, one per trial tau.
    :param period: the pulse period, in ms.
    :param output_dir: directory to write the plots to, created if needed.
    :return: True if the last figure was closed successfully, False if there
        were no results to plot.

    .. code-block:: python

        from tauclean.plotting import plot_clean_components

        plot_clean_components(results, period=100.0)
    """
    if not results:
        logger.warning("No results to plot CLEAN components for.")
        return False
    taus = np.array([a.tau for a in results])
    clean_components = np.array([a.cc for a in results])
    nunique = np.array([a.ncc for a in results])
    ntotal = np.array([a.niter for a in results])
    pbftype = np.array([a.pbftype for a in results])

    nbins = len(clean_components[0])
    x = bin_grid(nbins, period)

    for i, t in enumerate(taus):
        fig, ax = plt.subplots(1, 1, figsize=(20, 8))

        ax.vlines(x, ymin=0, ymax=clean_components[i], color="k")
        ax.set_ylim(0, None)
        ax.set_xlim(x.min(), x.max())
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Clean component amplitude")
        title = (
            rf"$\tau$ = {t:g} ms,  "
            f"total components added = {ntotal[i]},  "
            f"unique components = {nunique[i]}"
        )
        ax.set_title(title)

        plt.savefig(
            _output_path(
                output_dir, f"clean_components_{pbftype[i]}-tau{t:g}.png"
            ),
            bbox_inches="tight",
        )
        plt.close(fig)

    # For the purposes of testing, return whether the figure was closed
    # successfully (implying nothing broke)
    return not plt.fignum_exists(fig.number)


def plot_reconstruction(
    results: list[CleanResult],
    original: np.ndarray,
    period: float = 100.0,
    output_dir: str | os.PathLike[str] = ".",
) -> bool:
    """Plot the reconstructed profile for each tau against the original.

    Saves one ``reconstruction_<pbftype>-tau<tau>.png`` per result to
    ``output_dir``, with the scaled PBF and restoring function overlaid.
    Falls back to the ``thin`` kernel if a result's PBF type is unknown.

    :param results: the CLEAN results, one per trial tau.
    :param original: the original profile, one value per bin.
    :param period: the pulse period, in ms.
    :param output_dir: directory to write the plots to, created if needed.
    :return: True if the last figure was closed successfully, False if there
        were no results to plot.

    .. code-block:: python

        from tauclean.plotting import plot_reconstruction

        plot_reconstruction(results, profile, period=100.0)
    """
    if not results:
        logger.warning("No results to plot reconstructions for.")
        return False
    taus = np.array([a.tau for a in results])
    recons = np.array([a.recon for a in results])
    restoring = np.array([a.rest_func for a in results])
    residuals = np.array([a.residual for a in results])
    pbftype = np.array([a.pbftype for a in results])
    periodic = [a.periodic_kernel for a in results]

    nbins = len(recons[0])
    x = bin_grid(nbins, period)

    for i, t in enumerate(taus):
        try:
            kernel = get_kernel(pbftype[i], periodic=periodic[i])
        except ValueError as e:
            logger.error(e)
            logger.warning(
                "Cannot find pbf function '%s'! Assuming 'thin' model.",
                pbftype[i],
            )
            kernel = get_kernel("thin", periodic=periodic[i])
        rest = np.roll(restoring[i], -np.argmax(restoring[i]) + len(x) // 40)
        pbf = kernel(x, t, x0=x[len(x) // 20])
        pbf_scaled = (pbf / pbf.max()) * 0.3
        recon = residuals[i] + recons[i]
        rest_scaled = (rest / rest.max()) * pbf_scaled.max()

        fig, ax = plt.subplots(1, 1, figsize=(20, 8))
        ax.plot(
            x,
            recon,
            color="k",
            label="reconstruction",
        )
        ax.plot(
            x,
            original,
            color="k",
            alpha=0.3,
            label="original",
        )
        ax.plot(
            x,
            pbf_scaled,
            color="C0",
            alpha=0.5,
            ls=":",
            label="PBF (scaled, shifted)",
        )
        ax.plot(
            x,
            rest_scaled,
            color="C1",
            alpha=0.5,
            ls="--",
            label="restoring function (scaled, shifted)",
        )

        ax.axhline(0, ls=":", lw=1, color="k")
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Time (ms)", fontsize=15)
        ax.set_ylabel("Intensity", fontsize=15)
        ax.set_title(rf"Profile reconstruction for $\rm \tau = {t:g}\ ms$")
        snr_text, snr_color = _snr_text_and_color(
            getattr(results[i], "snr", None)
        )
        if snr_text is not None:
            ax.text(
                0.01,
                0.97,
                snr_text,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=14,
                color=snr_color,
                fontweight="bold",
            )
        ax.legend(fontsize=15)

        plt.savefig(
            _output_path(
                output_dir, f"reconstruction_{pbftype[i]}-tau{t:g}.png"
            ),
            bbox_inches="tight",
        )
        plt.close(fig)

    # For the purposes of testing, return whether the figure was closed
    # successfully (implying nothing broke)
    return not plt.fignum_exists(fig.number)


def plot_instrumental_response(
    response: np.ndarray,
    width: float,
    period: float,
    components: list[ResponseComponent] | None = None,
    restoring_func: np.ndarray | None = None,
    restoring_width: float | None = None,
    filename: str = "instrumental_response.png",
    output_dir: str | os.PathLike[str] = ".",
) -> bool:
    """Plot the total instrumental response and (optionally) its components.

    :param response: the decimated total instrumental response function.
    :param width: the equivalent width (area/peak) of the total response,
        in ms.
    :param period: the pulsar period, in ms (used to build the time axis).
    :param components: per-element contributions, as returned by
        ``get_instrumental_response(..., return_components=True)``. If
        omitted or empty, only the total response is plotted.
    :param restoring_func: the restoring function, as returned by
        ``get_restoring_function()``. If provided, it is plotted alongside
        the instrumental response on a second panel.
    :param restoring_width: the FWHM of the
        restoring function, in ms, used in the legend label. Required if
        ``restoring_func`` is provided.
    :param filename: name of the figure, within ``output_dir``.
    :param output_dir: directory to write the figure to, created if needed.
    :return: True if the figure was closed successfully.

    .. code-block:: python

        import numpy as np
        from tauclean.plotting import plot_instrumental_response
        from tauclean.response import (
            get_instrumental_response,
            response_widths,
        )

        profile = np.zeros(256)
        widths = response_widths(period=100.0, nbins=256, dm=50.0)
        response, width, comps = get_instrumental_response(
            profile, 100.0, return_components=True, **widths
        )
        plot_instrumental_response(
            response, width, 100.0, components=comps
        )
    """
    x = bin_grid(len(response), period)

    ncols = 2 if restoring_func is not None else 1
    fig, axs = plt.subplots(1, ncols, figsize=(10 * ncols, 6))
    ax = axs[0] if ncols > 1 else axs

    for component in components or []:
        ax.plot(
            x,
            component.response,
            ls="--",
            alpha=0.7,
            label=f"{component.label} (width={component.width:.3g} ms)",
        )

    ax.plot(
        x,
        response,
        color="k",
        lw=2,
        label=f"Total (width={width:.3g} ms)",
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Normalised response")
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, None)
    ax.set_title("Instrumental response function")
    ax.legend()

    if restoring_func is not None:
        rax = axs[1]
        # The restoring function is centred on the array; shift its peak
        # to the centre of the array so it is easy to see against the axis
        shifted = np.roll(
            restoring_func,
            -np.argmax(restoring_func) + len(restoring_func) // 2,
        )
        label = "Restoring function"
        if restoring_width is not None:
            label += f" (FWHM={restoring_width:.3g} ms)"
        rax.plot(x, shifted, color="C1", lw=2, label=label)
        rax.plot(
            x,
            response,
            color="k",
            lw=2,
            ls=":",
            label=f"Instrumental response (width={width:.3g} ms)",
        )
        rax.set_xlabel("Time (ms)")
        rax.set_ylabel("Normalised amplitude")
        rax.set_xlim(x.min(), x.max())
        rax.set_title("Restoring function")
        rax.legend()

    plt.savefig(_output_path(output_dir, filename), bbox_inches="tight")
    plt.close(fig)

    # For the purposes of testing, return whether the figure was closed
    # successfully (implying nothing broke)
    return not plt.fignum_exists(fig.number)


def write_output(
    results: list[CleanResult],
    output_dir: str | os.PathLike[str] = ".",
) -> None:
    """Write the CLEAN components and reconstructions to text files.

    Writes ``clean_components_<pbftype>-tau<tau>.txt`` and
    ``reconstruction_<pbftype>-tau<tau>.txt`` (reconstruction and residual
    columns, with the S/N summary in the header when available) per result
    to ``output_dir``.

    :param results: the CLEAN results, one per trial tau.
    :param output_dir: directory to write the files to, created if needed.

    .. code-block:: python

        from tauclean.plotting import write_output

        write_output(results)
    """
    taus = np.array([a.tau for a in results])
    clean_components = np.array([a.cc for a in results])
    pbftype = np.array([a.pbftype for a in results])
    # stack the reconstructed profile with the residuals
    recon_resid = np.array(
        [np.column_stack((a.recon, a.residual)) for a in results]
    )

    for i, t in enumerate(taus):
        np.savetxt(
            _output_path(
                output_dir, f"clean_components_{pbftype[i]}-tau{t:g}.txt"
            ),
            clean_components[i],
        )
        np.savetxt(
            _output_path(
                output_dir, f"reconstruction_{pbftype[i]}-tau{t:g}.txt"
            ),
            recon_resid[i],
            header="Recon Residuals"
            + (
                f"\n{results[i].snr.summary()}"
                if getattr(results[i], "snr", None) is not None
                else ""
            ),
        )
