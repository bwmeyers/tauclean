"""
########################################################
# Licensed under the Academic Free License version 3.0 #
########################################################

----------------
tauclean module.
----------------

This module contains the functionality required by the 'tauclean' and 'simulate' scripts.
"""

__author__ = "Bradley W. Meyers"

try:
    from tauclean._version import __version__
except ImportError:
    __version__ = "0.0.0.dev0"

from .clean_api import clean
from .cleaner import Cleaner, CleanResult
from .components import ComponentHistory, SubtractedComponent
from .fom import (
    DEFAULT_FOM_WEIGHTS,
    LEGACY_FOM_WEIGHTS,
    FigureOfMeritEvaluator,
    FigureOfMeritSeries,
    FigureOfMeritSet,
    TauEstimate,
    TauSearchAnalyzer,
    oversubtraction_onset,
    positivity_null_expectation,
)
from .kernels import Kernel, KernelRegistry, get_kernel
from .noise import (
    AutoWindowNoiseEstimator,
    NoiseEstimator,
    NoiseStats,
    SplineWhitenessNoiseEstimator,
    UserDefinedOnPulseNoiseEstimator,
)
from .profile import ProfileData
from .snr import (
    SNR_MARGINAL,
    SNR_RELIABLE,
    SnrEstimate,
    classify_snr,
    estimate_snr,
)
from .response import (
    ResponseComponent,
    channel_dm_smear,
    dm_delay,
    gaussian,
    get_instrumental_response,
    get_restoring_function,
    instrumental_response_fwhm,
    reconstruct,
    response_fwhm,
    response_widths,
)

__all__ = [
    "DEFAULT_FOM_WEIGHTS",
    "LEGACY_FOM_WEIGHTS",
    "oversubtraction_onset",
    "positivity_null_expectation",
    "AutoWindowNoiseEstimator",
    "CleanResult",
    "Cleaner",
    "ComponentHistory",
    "FigureOfMeritEvaluator",
    "FigureOfMeritSeries",
    "FigureOfMeritSet",
    "Kernel",
    "KernelRegistry",
    "NoiseEstimator",
    "NoiseStats",
    "ProfileData",
    "ResponseComponent",
    "SNR_MARGINAL",
    "SNR_RELIABLE",
    "SnrEstimate",
    "SplineWhitenessNoiseEstimator",
    "SubtractedComponent",
    "TauEstimate",
    "TauSearchAnalyzer",
    "UserDefinedOnPulseNoiseEstimator",
    "__version__",
    "classify_snr",
    "channel_dm_smear",
    "clean",
    "dm_delay",
    "estimate_snr",
    "gaussian",
    "get_instrumental_response",
    "get_kernel",
    "get_restoring_function",
    "instrumental_response_fwhm",
    "reconstruct",
    "response_fwhm",
    "response_widths",
]

__citation__ = """
If you make use of this tauclean implementation, please cite the following paper as appropriate:

% Original method description, implementation (in FORTRAN) and tests on simulated and real data.
@ARTICLE{2003ApJ...584..782B,
       author = {{Bhat}, N.~D.~R. and {Cordes}, J.~M. and {Chatterjee}, S.},
        title = "{A CLEAN-based Method for Deconvolving Interstellar Pulse Broadening from Radio Pulses}",
      journal = {The Astrophysical Journal},
     keywords = {ISM: Structure, Methods: Data Analysis, Stars: Pulsars: General, 
                Radio Continuum: General, Scattering, Astrophysics},
         year = "2003",
        month = "Feb",
       volume = {584},
        pages = {782-790},
          doi = {10.1086/345775},
archivePrefix = {arXiv},
       eprint = {astro-ph/0207451},
 primaryClass = {astro-ph},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2003ApJ...584..782B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

% A recent Pythonic implementation with more robust uncertainty estimation and optimal value selection.
@ARTICLE{2024ApJ...962..131Y,
       author = {{Young}, Olivia and {Lam}, Michael T.},
        title = "{Redeveloping a CLEAN Deconvolution Algorithm for Scatter-broadened Radio Pulsar Signals}",
      journal = {The Astrophysical Journal},
     keywords = {Radio pulsars, Interstellar medium, Deconvolution, Interstellar scattering, 1353, 847, 1910, 854, Astrophysics - High Energy Astrophysical Phenomena},
         year = 2024,
        month = feb,
       volume = {962},
       number = {2},
          eid = {131},
        pages = {131},
          doi = {10.3847/1538-4357/ad1ce7},
archivePrefix = {arXiv},
       eprint = {2306.06046},
 primaryClass = {astro-ph.HE},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2024ApJ...962..131Y},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
"""
