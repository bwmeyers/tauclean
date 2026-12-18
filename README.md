# tauclean: pulse broadening deconvolution and profile reconstruction

An implementation of the pulsar profile deconvolution method described by
[Bhat et al. (2003)](https://ui.adsabs.harvard.edu/abs/2003ApJ...584..782B/abstract "Original description paper")
for the recovery of intrisic profile shapes and ISM broadening functions.
The technique is based on the extensively used CLEAN algorithms used for synthesis image reconstruction.

Included in package are two scripts:

- `simulate` - A simulation tool to artificially create scattered pulse profiles

- `tauclean` - The deconvolution program which will attempt to reconstruct the intrinsic, unscattered pulse profile.
    It can:

  - search the pulse broadening time scale (tau) parameter space and provide metrics to judge the best model; or

  - deconvolve a specified PBF model (with a known tau) from the data

## Usage

### `simulate`

Primarily for testing purposes, the `simulate` script will go through the nominal steps taken in the CLEAN code itself
to produce a scattered pulsar profile by convolving the user-described intrinsic pulse profile with a specified
scattering kernel and with the instrumental response that `tauclean` assumes (see below): the DM smearing across the
lowest channel, backend time averaging (`--native-dt`) and post-detection averaging (`--post-dt`), each a boxcar,
followed by integration over each profile bin.

An example use case would be:

```bash
simulate -N 1024 -p 500 -m 500 -a 12 -w 10 -k thin -t 20.0
```

which will create a 1024-bin profile (500 ms period) with a single Gaussian component profile centered at bin 500 with
an amplitude of 12 and a width of 10 bins. This "intrinsic" profile is then convolved with a thin screen scattering
kernel with a pulse broadening time scale (tau) of 20 ms to produce the final scattered profile. There are also options
to specify the desired signal-to-noise ratio of the output profile (`--snr`), as well as describe residual dispersion
smearing incurred when using incoherent dedispersion (`-d/--dm`, `-f/--freq`, `-b/--bandwidth`, `-n/--nchan`; in the
above case the default DM is zero, i.e. coherently dedispersed data, so there is no residual smearing). These options
are spelled the same as in `tauclean`, and `-O/--outdir` sets where the plot (`--save-plot`) and data (`--write`)
files go. The profile is treated as cyclic, so the scattering tail wraps from the end of the profile back to its start.

### `tauclean`

The `tauclean` script is the user interface to the deconvolution code. The primary output of this script is the
reconstructed ("intrinsic") pulse profile. It follows the method laid out in Bhat et al. (2003). `tauclean` can operate
in two modes:

- search (`-s`) - where the used does not _a priori_ know what the pulse broadening time scale is, but can estimate
    the range of possibilty.

- deconvolve (`-t`) - where the user does know the pulse broadening time scale and just wants to deconvolve the
    profile to reconstruct the intrinsic pulse profile.

An example, where the user knows that the pulse broadening time scale is 20 ms, and has good evidence that the thin
scattering screen is suitable, would be something like:

```bash
tauclean -t 20.0 -k thin -p 500 -o 440 900 --coherent [file]
```

where the period (`-p`) is 500 ms, the "on-pulse" region ( `-o`, defining the bounds of where the scattered power
extends) is between bins 440-900, and the data have been coherently dedispersed (`--coherent`).

If the user did not know the pulse broadening time scale, then the above command would change to:

```bash
tauclean -s 15.0 25.0 1.0 -k thin -p 500 -o 440 900 --coherent [file]
```

where now the code will trial tau values from 15 ms to 25 ms in steps of 1 ms, producing a reconstruction
(plus other diagnostics) for each trial. Only in this case are the "figures of merit" produced, which can be used
determine which of the trial values are a better representation of the data. `tauclean` will invoke multiple processes
(with the `multiprocessing` module) when searching.

By default `tauclean` writes its plots and text files to the current directory. Use `-O DIR` / `--outdir DIR` to
write them to another directory (created if needed), and `--plots` to choose which plots to make: any of `fom`
(search mode only), `response`, `residuals`, `components` and `reconstruction`, or `all` (the default) or `none`.
`--nowrite` skips the text files (reconstruction and CLEAN components). For example, to keep only the reconstruction
plot, in a directory of its own:

```bash
tauclean -s 15.0 25.0 1.0 -k thin -p 500 --coherent -O results --plots reconstruction [file]
```

Trial values smaller than two profile bins (`period / nbins`) cannot be resolved and can throw the best-tau estimate
far off, so `tauclean` warns and raises the search minimum to that limit (and refuses a search that lies entirely below
it). A single `-t` below the limit only produces a warning.

#### Instrumental response and the reconstruction

`tauclean` models the instrumental response r(t) as the convolution of four boxcars (Bhat et al. 2003, eq. 9):
DM smearing across the lowest frequency channel (zero with `--coherent`; set by `--dm`, `--freq`, `--bandwidth`, `--nchan`),
the profile bin width (`--period / nbins`), backend time averaging before folding (`--native-dt`, in microseconds) and any
extra post-detection averaging (`--post-dt`, in microseconds). Both `--native-dt` and `--post-dt` default to zero, i.e.
not modelled. Each trial CLEAN subtracts the response convolved with the PBF at the residual maximum, and records a
CLEAN component at the _arrival time_ of that emission (the zero lag of the response, which precedes the peak of the
scattered response by the PBF onset and the boxcar widths).

The reconstructed profile is the CLEAN components convolved with a Gaussian restoring function whose full width at half
maximum equals the FWHM of r(t) (never narrower than one profile bin), as in classic CLEAN. It is normalised to unit
peak. Other useful options are `--cc-window` (restrict where components may be placed, e.g. to the on-pulse region),
`--component-scaling` (how each subtraction is scaled; the default is classic loop-gain scaling) and `--fom-weights`
(override the figure-of-merit weighting used to pick the best tau).

## Credit

If you made use of `tauclean` for your research, please give credit by

- Citing the original technique description paper: [Bhat et al. 2003, ApJ, 584, 2](https://ui.adsabs.harvard.edu/abs/2003ApJ...584..782B/abstract "Original description paper")

- Citing a recent update, which improves the uncertainty estimation and selection of optimal deconvolved profiles: [Young & Lam 2024, ApJ, 96, 2](https://ui.adsabs.harvard.edu/abs/2024ApJ...962..131Y/abstract "Python/notebook implementation and update paper")

- Linking [this](https://github.com/bwmeyers/tauclean) GitHub page as a footnote or in the acknowledgments (and
    you could consider adding me as a co-author)
