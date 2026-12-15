"""Canonical object-oriented cleaner service."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .circular import (
    bin_grid,
    center_to_origin,
    circ_convolve,
    wrap_indices,
)
from .components import ComponentHistory, SubtractedComponent
from .fom import FigureOfMeritEvaluator, FigureOfMeritSet
from .kernels import Kernel
from .noise import (
    AutoWindowNoiseEstimator,
    SplineWhitenessNoiseEstimator,
    UserDefinedOnPulseNoiseEstimator,
)
from .profile import ProfileData
from .response import gaussian, reconstruct
from .snr import SnrEstimate, estimate_snr

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    fmt = logging.Formatter(
        "%(asctime)s [pid %(process)d] :: %(name)s [%(lineno)d] :: "
        "%(levelname)s - %(message)s"
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)


@dataclass
class CleanResult:
    """Typed output for a single CLEAN run at one tau value."""

    profile: np.ndarray
    init_off_rms: float
    init_on_rms: float
    nbins: int
    nbins_on: int
    nbins_off: int
    rest_func: np.ndarray
    inst_resp_func: np.ndarray
    tau: float
    pbftype: str
    niter: int
    cc: np.ndarray
    ncc: int
    off_bins: np.ndarray
    on_bins: np.ndarray
    off_rms: float
    off_mean: float
    on_rms: float
    on_mean: float
    total_mean: float
    total_rms: float
    recon: np.ndarray
    threshold: float
    profile_data: ProfileData
    figures_of_merit: FigureOfMeritSet
    component_history: ComponentHistory | None = None
    periodic_kernel: bool = True
    snr: SnrEstimate | None = None

    @property
    def nf(self) -> int:
        return self.figures_of_merit.consistence

    @property
    def fr(self) -> float:
        return self.figures_of_merit.positivity

    @property
    def gamma(self) -> float:
        return self.figures_of_merit.skewness


@dataclass
class Cleaner:
    """Service class for CLEAN deconvolution at one trial tau."""

    period: float
    rest_func: np.ndarray | None = None
    inst_resp_func: np.ndarray | None = None
    gain: float = 0.01
    threshold: float = 3.0
    kernel: Kernel | None = None
    iter_limit: int = 1000
    onpulse_estimator: str = "auto"
    component_window: str | None = None
    track_components: bool = False
    logger: logging.Logger | None = None
    # How the amount subtracted per iteration is set (peak of the unit-peak
    # response placed at the current residual maximum):
    #   "gain" - ``gain * residual peak``: classic Hogbom CLEAN, so the recorded
    #            component amplitude is what was subtracted and the step shrinks
    #            as the residual approaches the stopping threshold (default).
    #   "rms"  - a fixed ``init_off_rms`` per iteration (the original behaviour).
    #            Fewer iterations at high S/N, but ``gain`` does not control the
    #            subtraction, the recorded component weights differ from what was
    #            subtracted, and the fixed step over-subtracts at large N / tau.
    component_scaling: str = "gain"

    def run(self, data: np.ndarray | ProfileData, tau: float) -> CleanResult:
        active_logger = self.logger or logger
        fom_evaluator = FigureOfMeritEvaluator(logger=active_logger)

        if not np.isfinite(self.gain) or self.gain <= 0:
            raise ValueError("CLEAN gain must be a finite positive number")
        if self.component_scaling not in ("rms", "gain"):
            raise ValueError(
                "component_scaling must be 'rms' or 'gain', got "
                f"{self.component_scaling!r}"
            )

        if isinstance(data, ProfileData):
            profile_data = data
        else:
            profile_data = ProfileData(
                samples=np.asarray(data), period=self.period
            )

        if self.kernel is None:
            raise ValueError("Cleaner requires a kernel object")

        period = profile_data.period
        nbins = profile_data.nbins
        prof_dt = period / nbins
        x = bin_grid(nbins, period)

        active_logger.debug("Computing PBF template for tau=%g ms", tau)
        filter_guess = self.kernel(x, tau)
        pbftype = self.kernel.name

        active_logger.debug(
            "Estimating initial profile statistics for tau=%g ms", tau
        )
        if self.onpulse_estimator == "auto":
            estimator = AutoWindowNoiseEstimator()
        elif self.onpulse_estimator == "spline":
            estimator = SplineWhitenessNoiseEstimator()
        else:
            estimator = UserDefinedOnPulseNoiseEstimator.from_string(
                self.onpulse_estimator
            )

        profile_data.initialize_noise(estimator)
        off_pulse_bins = profile_data.off_bins
        on_pulse_bins = profile_data.on_bins
        if off_pulse_bins is None or on_pulse_bins is None:
            raise ValueError("Profile noise regions were not initialized")

        if (
            profile_data.baseline_corrected is None
            or profile_data.initial_noise is None
        ):
            raise ValueError("Profile noise properties are not initialized")

        profile = np.copy(profile_data.baseline_corrected)
        init_off_rms = profile_data.initial_noise.off_rms
        init_on_rms = profile_data.initial_noise.on_rms

        component_mask = _parse_component_window(
            self.component_window, nbins, on_pulse_bins, off_pulse_bins
        )

        clean_components = np.zeros_like(profile)
        delta = np.zeros_like(profile)
        delta[delta.size // 2] = 1.0

        inst_resp_func = self.inst_resp_func
        rest_func = self.rest_func
        if inst_resp_func is None:
            active_logger.warning(
                "No valid instrumental response function defined. "
                "Assuming a delta function."
            )
            inst_resp_func = delta

        active_logger.debug(
            "instr. response function area: %f (should be 1)",
            np.trapz(x=x, y=inst_resp_func),
        )

        if rest_func is None:
            active_logger.warning(
                "No valid restoring function defined. Assuming a Gaussian with "
                "sigma = 2x profile time resolution."
            )
            rest_func = gaussian(x, x[x.size // 2], 2 * prof_dt)

        active_logger.debug(
            "restoring function area: %f (should be 1)",
            np.trapz(x=x, y=rest_func),
        )

        # Circular response with zero lag at index 0: the instrumental
        # response (centred on bin nbins//2) convolved with the kernel.
        preconv = circ_convolve(
            center_to_origin(inst_resp_func), filter_guess
        )
        preconv = preconv / np.sum(preconv)

        # The response peaks ``peak_lag`` bins after its zero lag (the PBF
        # tail and the boxcars delay it). A CLEAN component marks the arrival
        # time of the intrinsic emission, i.e. the zero lag of the response,
        # so it is placed ``peak_lag`` bins before the residual maximum that
        # the response peak must be subtracted from.
        peak_lag = int(np.argmax(preconv))
        if peak_lag > nbins // 2:
            peak_lag -= nbins

        niter = 0
        component_history = (
            ComponentHistory() if self.track_components else None
        )

        # The stopping and eligibility limits use the *initial* off-pulse mean
        # and rms, which are held fixed for the whole run. Re-measuring the
        # off-pulse noise on the evolving residual would let over-subtraction
        # that spills into the off-pulse region (negative lobes) inflate the
        # rms, raise the limit and stop CLEAN early, which caps the very
        # over-subtraction signal the figures of merit look for. The noise of
        # the final residual is still reported on the result.
        initial_noise = profile_data.current_noise
        if initial_noise is None:
            raise ValueError("Profile noise properties are not initialized")
        off_mean = initial_noise.off_mean
        off_rms = initial_noise.off_rms

        active_logger.debug("Initiating clean loop for tau=%g ms", tau)
        while True:
            if (self.iter_limit is not None) and (niter >= self.iter_limit):
                active_logger.warning(
                    "Reached iteration limit for tau=%g ms", tau
                )
                break

            if not _keep_cleaning(
                np.max(profile[on_pulse_bins]),
                off_mean,
                off_rms,
                threshold=self.threshold,
            ):
                break
            noise_limit = max(0.0, off_mean + self.threshold * off_rms)
            eligible = profile > noise_limit
            if component_mask is not None:
                eligible &= component_mask
            if not np.any(eligible):
                break

            search_profile = np.where(eligible, profile, -np.inf)
            imax = np.argmax(search_profile)
            dmax = profile[imax]
            niter += 1
            cc_amp = dmax * self.gain

            cc_idx = (imax - peak_lag) % nbins
            temp_clean_comp = np.zeros_like(clean_components)
            temp_clean_comp[cc_idx] = cc_amp
            clean_components[cc_idx] += cc_amp

            # The component is the circular response placed with its zero
            # lag on the CLEAN component, which puts its peak on imax.
            component1 = np.roll(preconv, cc_idx)
            didx = peak_lag
            component = component1
            component_peak = component.max()
            if not np.isfinite(component_peak) or component_peak <= 0:
                active_logger.error(
                    "Convolved CLEAN component is degenerate (peak=%s) for "
                    "tau=%g ms.",
                    component_peak,
                    tau,
                )
                active_logger.debug(
                    "The trial tau is likely too small relative to "
                    "the profile time resolution/actual scattering time."
                )
                raise ValueError(
                    f"Degenerate CLEAN component for tau={tau:g} ms "
                    f"(peak={component_peak})"
                )
            if self.component_scaling == "gain":
                component = cc_amp * (component / component_peak)
            else:
                component = init_off_rms * (component / component_peak)

            if component.size != profile.size:
                active_logger.error(
                    "CLEAN component shape (%d) is not the same as the profile (%d)!",
                    component.size,
                    profile.size,
                )
                raise ValueError

            cleaned = profile - component

            if component_history is not None:
                current_noise = profile_data.update_noise(cleaned)
                component_history.add(
                    SubtractedComponent(
                        iteration=niter,
                        peak_index=int(imax),
                        peak_value=float(dmax),
                        component_amplitude=float(cc_amp),
                        alignment_offset=int(didx),
                        clean_component=temp_clean_comp.copy(),
                        instrumental_response=inst_resp_func.copy(),
                        kernel_response=filter_guess.copy(),
                        impulse_response=preconv.copy(),
                        raw_convolved_response=component1.copy(),
                        subtracted_response=component.copy(),
                        residual_max=float(np.max(cleaned)),
                        residual_off_rms=float(current_noise.off_rms),
                    )
                )

            profile = cleaned

        if niter == 0:
            active_logger.debug(
                "No profile samples exceeded the CLEAN noise threshold "
                "for tau=%g ms",
                tau,
            )
        elif niter == 1:
            active_logger.warning(
                "Clean cycle only lasted 1 iteration - something probably went wrong!"
            )
        elif self.iter_limit is not None and niter >= self.iter_limit:
            active_logger.warning(
                "Clean cycle terminated prematurely for tau=%g ms", tau
            )
        else:
            active_logger.debug(
                "Clean cycle terminated successfully for tau=%g ms", tau
            )

        n_unique = np.count_nonzero(clean_components)

        final_noise = profile_data.update_noise(profile)

        figures_of_merit = fom_evaluator.evaluate(
            profile=profile,
            clean_components=clean_components,
            pulsar_period=period,
            total_rms=final_noise.total_rms,
            initial_off_rms=init_off_rms,
            nbins=nbins,
            off_rms=initial_noise.off_rms,
            off_mean=initial_noise.off_mean,
            threshold=self.threshold,
        )
        recon = reconstruct(clean_components, rest_func)

        return CleanResult(
            profile=profile,
            init_off_rms=init_off_rms,
            init_on_rms=init_on_rms,
            nbins=nbins,
            nbins_on=len(on_pulse_bins),
            nbins_off=len(off_pulse_bins),
            rest_func=rest_func,
            inst_resp_func=inst_resp_func,
            tau=tau,
            pbftype=pbftype,
            niter=niter,
            cc=clean_components,
            ncc=n_unique,
            off_bins=off_pulse_bins,
            on_bins=on_pulse_bins,
            off_rms=final_noise.off_rms,
            off_mean=final_noise.off_mean,
            on_rms=final_noise.on_rms,
            on_mean=final_noise.on_mean,
            total_mean=final_noise.total_mean,
            total_rms=final_noise.total_rms,
            recon=recon,
            threshold=self.threshold,
            profile_data=profile_data,
            figures_of_merit=figures_of_merit,
            component_history=component_history,
            periodic_kernel=self.kernel.periodic,
            snr=estimate_snr(
                profile_data.baseline_corrected,
                init_off_rms,
                len(off_pulse_bins),
            ),
        )


_COMPONENT_WINDOW_KEYWORDS = {
    "onpulse": "on",
    "on": "on",
    "offpulse": "off",
    "off": "off",
    "all": "all",
    "total": "all",
}


def _parse_component_window(
    spec: str | None,
    nbins: int,
    on_bins: np.ndarray,
    off_bins: np.ndarray,
) -> np.ndarray | None:
    """Resolve a clean-component window spec into a boolean bin mask.

    ``spec`` may be one of 'onpulse'/'on', 'offpulse'/'off', 'all'/'total',
    or a comma-separated list of 'START-END' bin ranges (end-exclusive).
    Profiles are cyclic, so a range with START > END wraps through the end of
    the profile (e.g. '900-100'). Returns None if no restriction is requested 
    (i.e. all bins allowed).
    """
    if spec is None:
        return None

    key = spec.strip().lower()
    if key in _COMPONENT_WINDOW_KEYWORDS:
        kind = _COMPONENT_WINDOW_KEYWORDS[key]
        if kind == "all":
            return None
        mask = np.zeros(nbins, dtype=bool)
        mask[on_bins if kind == "on" else off_bins] = True
        return mask

    mask = np.zeros(nbins, dtype=bool)
    ranges = [r.strip() for r in spec.split(",") if r.strip()]
    if not ranges:
        raise ValueError(
            f"Invalid clean component window specification: {spec!r}"
        )
    for r in ranges:
        parts = r.split("-")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid range {r!r} in clean component window specification "
                f"{spec!r}. Expected 'START-END', comma-separated for multiple "
                "ranges, or one of 'onpulse'/'on', 'offpulse'/'off', "
                "'all'/'total'."
            )
        try:
            start, end = int(parts[0]), int(parts[1])
        except ValueError:
            raise ValueError(
                f"Invalid range {r!r} in clean component window specification "
                f"{spec!r}: bounds must be integers."
            )
        if start < 0 or start >= nbins or end < 0 or end > nbins or start == end:
            raise ValueError(
                f"Range {r!r} is out of bounds for a profile with {nbins} bins."
            )
        mask[wrap_indices(start, end, nbins)] = True

    if not mask.any():
        raise ValueError(
            f"Clean component window specification {spec!r} does not allow "
            "any bins."
        )
    return mask


def _keep_cleaning(
    datamax: float, off_mean: float, off_rms: float, threshold: float = 3.0
) -> bool:
    """Keep cleaning while the on-pulse maximum exceeds the noise limit."""
    return datamax > off_mean + threshold * off_rms
