Getting Started
===============

Installation
~~~~~~~~~~~~

Using uv (recommended):

.. code-block:: bash

    uv pip install tauclean

Using pip:

.. code-block:: bash

    pip install tauclean

Basic Usage
~~~~~~~~~~~

The main deconvolution function is :func:`tauclean.clean_api.clean`.
Here's a simple example:

.. code-block:: python

    import numpy as np
    from tauclean import clean

    # Create or load a pulsar profile
    profile = np.array([...])  # your profile data

    # Run CLEAN deconvolution
    result = clean(
        data=profile,
        tau=1.0,  # scattering timescale in ms
        period=100.0,  # pulsar period in ms
        pbftype='thin',  # pulse broadening function type
        threshold=3.0,  # noise threshold for termination
    )

    # Access results
    clean_components = result.cc
    reconstructed = result.recon

Command-Line Interface
~~~~~~~~~~~~~~~~~~~~~~

The package includes two command-line scripts:

**tauclean** - Perform deconvolution on pulsar data:

.. code-block:: bash

    tauclean --help

Observing details (``--dm``, ``--freq``, ``--bandwidth``, ``--nchan``,
``--native-dt``, ``--post-dt``, ``--coherent``) set the instrumental response
described below.

**simulate** - Generate simulated pulsar profiles, scattered by the PBF and
smoothed by the same boxcar instrumental response that ``tauclean`` assumes:

.. code-block:: bash

    simulate --help

Parameters
~~~~~~~~~~

Key parameters for the :func:`tauclean.clean_api.clean` function:

- **data** (np.ndarray): The observed pulse profile
- **tau** (float): Scattering timescale in milliseconds
- **period** (float): Pulsar spin period in milliseconds (default: 100.0)
- **pbftype** (str): Type of pulse broadening function to use:
  
  - ``'thin'`` - Thin screen scattering model
  - ``'thick'`` - Thick screen scattering model
  - ``'uniform'`` - Uniform scattering medium
  - ``'thick_exp'`` - Thick screen with exponential
  - ``'uniform_exp'`` - Uniform with exponential

- **kernel** (:class:`tauclean.kernels.Kernel`): A Kernel object may be used 
  to pass a customised instance instead of ``pbftype``. 
  (default: ``None``, ``pbftype`` used as a key to search for built-in kernels)
- **gain** (float): Loop gain for component scaling (default: 0.01)
- **threshold** (float): Noise threshold for termination (default: 3.0)
- **iter_limit** (int): Maximum iterations (default: 1000)
- **periodic_kernel** (bool): Wrap the PBF around the pulse period, since the
  profile is cyclic (default: ``True``). 
- **component_window** (str): Where CLEAN components may be placed:
  ``'onpulse'``, ``'offpulse'``, ``'all'`` or comma-separated ``'START-END'``
  bin ranges (default: ``None``, no restriction).
- **component_scaling** (str): ``'gain'`` (default) subtracts ``gain`` times
  the residual peak at each iteration (classic CLEAN); ``'rms'`` subtracts a
  fixed amount scaled to the off-pulse rms.
- **rest_func**, **inst_resp_func**: restoring and instrumental response
  functions (see below). Without ``inst_resp_func`` a delta function is
  assumed, and without ``rest_func`` a Gaussian with sigma of two profile
  bins.
- **onpulse_estimator** (str): On-pulse region definition:

  - ``'auto'`` - Automatically determine on/off-pulse regions
    (quietest sliding window)
  - ``'spline'`` - Determine on/off-pulse regions from a periodic spline
    whose smoothness is chosen so that the residuals are as white as
    possible (see :class:`tauclean.noise.SplineWhitenessNoiseEstimator`)
  - A string of the form ``"START END"`` for an explicit on-pulse range.
    Profiles are cyclic, so ``START`` may exceed ``END`` to wrap through the
    end of the profile (e.g. ``"900 100"``). Multiple ranges may be given as a
    comma-separated list (e.g. ``"100 200,400 450"``); the on-pulse region is
    their union.

Returns
~~~~~~~

The :func:`tauclean.clean_api.clean` function returns a
:class:`tauclean.cleaner.CleanResult` object. Its commonly used
attributes include:

- ``cc`` - Clean component amplitudes
- ``recon`` - Reconstructed intrinsic profile
- ``figures_of_merit`` - A
    :class:`tauclean.fom.FigureOfMeritSet` for the run
- ``niter`` - Number of iterations performed
- ``profile``, ``off_rms``, and ``on_rms`` - Final residual and noise metrics
- ``snr`` - A :class:`tauclean.snr.SnrEstimate`: the peak S/N of the profile
  (peak over off-pulse rms), its approximate uncertainty, and a trust level
  (``'reliable'``, ``'marginal'`` or ``'unreliable'``)

Signal-to-noise and how far to trust tau
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Recovery of the scattering time depends strongly on the profile S/N. In
simulation it is reliable at a peak S/N of about 50 or higher, marginal near
20 (the estimate is biased low and the quoted uncertainty is too small), and
fails below that (see :doc:`validation`). tauclean therefore estimates the
S/N from every profile and reports it with the result:

- ``result.snr`` on each :class:`~tauclean.cleaner.CleanResult`;
- ``estimate.snr`` and ``estimate.reliability`` (a plain-language note) on the
  :class:`~tauclean.fom.TauEstimate` returned by
  :meth:`~tauclean.fom.TauSearchAnalyzer.estimate_best_tau`;
- a log line from the ``tauclean`` command, at warning level when the S/N is
  not in the reliable band, for example
  ``Peak S/N = 41 +/- 4 (marginal). Marginal S/N: tau is typically biased low
  by 10-20% ...``;
- an annotation on the figures-of-merit and reconstruction plots, coloured
  green, orange or red by trust level.

The note also warns if the best tau is narrower than 16 profile bins or wider
than 20% of the period, outside the range covered by the validation. The
estimate itself is uncertain by roughly 10-15%, and slightly high at low S/N.

Instrumental response and restoring function
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The instrumental response is the convolution of four boxcars (Bhat et al.
2003, eq. 9): DM smearing across the lowest channel, the profile bin width,
backend time averaging and post-detection averaging. The restoring function
is a Gaussian whose FWHM equals the FWHM of that response (and is never
narrower than one profile bin). Each CLEAN component is placed at the arrival
time of the emission (the zero lag of the PBF convolved with the response),
and the reconstruction is the components convolved with the restoring
function, normalised to unit peak.

:func:`tauclean.response.response_widths` derives the four widths from the
observing set-up so they need not be set by hand:

.. code-block:: python

    from tauclean import (
        clean,
        get_instrumental_response,
        get_restoring_function,
        instrumental_response_fwhm,
        response_widths,
    )

    period, nbins = 100.0, len(profile)
    widths = response_widths(
        period,
        nbins,
        dm=20.0,            # pc cm^-3
        freq=0.15424,       # GHz
        bw=0.03072,         # GHz
        nchan=3072,
        native_dt_us=100.0,  # backend averaging (0: not modelled)
        post_dt_us=0.0,      # post-detection averaging (0: none)
        coherent=False,      # True: no intra-channel DM smearing
    )

    inst_resp, _ = get_instrumental_response(profile, period, **widths)
    rest_func = get_restoring_function(
        profile,
        period,
        instrumental_response_fwhm(period, **widths),
    )

    result = clean(
        data=profile,
        tau=1.0,
        period=period,
        rest_func=rest_func,
        inst_resp_func=inst_resp,
    )

Searching for tau
~~~~~~~~~~~~~~~~~

:class:`tauclean.fom.TauSearchAnalyzer` combines the figures of merit from a
set of trial taus into a best-tau estimate. Trial values smaller than
:data:`tauclean.fom.MIN_SEARCH_TAU_BINS` (two) profile bins
(:func:`tauclean.fom.min_search_tau`) cannot be resolved and can throw the
estimate far off, so the ``tauclean`` command raises the search minimum to that
limit and the analyzer warns about any trial below it.
