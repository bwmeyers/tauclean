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

**simulate** - Generate simulated pulsar profiles:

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

- **gain** (float): Loop gain for component scaling (default: 0.01)
- **threshold** (float): Noise threshold for termination (default: 3.0)
- **iter_limit** (int): Maximum iterations (default: 1000)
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

Advanced Usage
~~~~~~~~~~~~~~

For more control, you can provide pre-computed restoring and instrumental 
response functions:

.. code-block:: python

    from tauclean import (
        clean,
        get_instrumental_response,
        get_restoring_function,
    )

    # Pre-compute functions
    inst_resp, inst_width = get_instrumental_response(
        profile=profile,
        pulse_period=100.0,
        r_dm_width=0.1,
        r_pb_width=0.05,
        r_av_width=0.0,
        r_pd_width=0.0,
    )

    rest_func = get_restoring_function(
        profile=profile,
        pulse_period=100.0,
        inst_resp_width=inst_width,
    )

    # Run with custom functions
    result = clean(
        data=profile,
        tau=1.0,
        period=100.0,
        rest_func=rest_func,
        inst_resp_func=inst_resp,
    )
