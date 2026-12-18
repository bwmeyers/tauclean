"""The standing tau-recovery benchmark.

One definition of the benchmark used to validate the FOM weights and the
onset tuning, parametrised by the on/off-pulse estimator and the S/N:

* **main grid** - six intrinsic shapes x tau/dt = 4-128 at N = 512 bins, on a
  fixed 0.4-50 ms trial grid (tau is not known a priori);
* **stress test** - N = 1024 and 2048 bins with tau = 10 ms, the large-N /
  long-tau case that exposed over-subtraction at fixed 1-sigma steps.

Records carry a dev/val ``split`` by seed. Results are cached under ``data/``
keyed on the configuration and the tauclean code hash (see
:func:`experiments.runner.run_cached`).

Run from ``notebooks/``::

    python -m experiments.benchmark --estimator spline --snr 50
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

from .runner import run_cached
from .sim import PULSE_SHAPES, SimConfig


@dataclass(frozen=True)
class Benchmark:
    estimator: str = "auto"  # on-pulse estimator: 'auto', 'spline' or 'START END'
    snr: float = 100.0
    nbins: int = 512
    period: float = 100.0  # ms
    gain: float = 0.01
    iter_limit: int = 20000
    grid: tuple = (0.4, 50.0, 125)  # trial taus: lo, hi (ms), n
    shapes: tuple = ("narrow", "medium", "wide", "double (equal)", "triple", "asymmetric")
    ratios: tuple = (4, 8, 16, 32, 64, 128)  # tau / bin width
    n_real: int = 8
    seed0: int = 1000
    stress_nbins: tuple = (1024, 2048)
    stress_tau_ms: float = 10.0
    stress_n_real: int = 8
    stress_seed0: int = 8000
    cache_dir: str = "data"

    def sim_config(self, nbins: int | None = None) -> SimConfig:
        lo, hi, n = self.grid
        return SimConfig(
            period=self.period, nbins=nbins or self.nbins, snr=float(self.snr),
            kernel="thin", periodic_kernel=True, iter_limit=self.iter_limit,
            gain=self.gain, onpulse=self.estimator, grid_lo=lo, grid_hi=hi, grid_n=n,
        )

    @property
    def shape_dict(self) -> dict:
        return {k: PULSE_SHAPES[k] for k in self.shapes}

    def _path(self, part: str) -> str:
        return f"{self.cache_dir}/bench_{self.estimator.replace(' ', '_')}_snr{self.snr:g}_{part}.pkl"

    def run_main(self, ncpus=None, rerun=False, log=print) -> list[dict]:
        return run_cached(self._path("main"), self.sim_config(), self.shape_dict, self.ratios, "dt",
                          self.n_real, self.seed0, ncpus, rerun, log)

    def run_stress(self, ncpus=None, rerun=False, log=print) -> list[dict]:
        recs = []
        for nb in self.stress_nbins:
            recs += run_cached(self._path(f"largeN_{nb}"), self.sim_config(nb), self.shape_dict,
                               [self.stress_tau_ms], "ms", self.stress_n_real, self.stress_seed0,
                               ncpus, rerun, log)
        return recs

    def run(self, **kw) -> tuple[list[dict], list[dict]]:
        """(main records, stress records)."""
        return self.run_main(**kw), self.run_stress(**kw)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--estimator", default="auto")
    p.add_argument("--snr", type=float, default=100.0)
    p.add_argument("--nbins", type=int, default=512)
    p.add_argument("--n-real", type=int, default=8)
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--ncpus", type=int, default=None, help="at most 4 are ever used")
    a = p.parse_args(argv)
    b = replace(Benchmark(), estimator=a.estimator, snr=a.snr, nbins=a.nbins, n_real=a.n_real)
    b.run(ncpus=a.ncpus, rerun=a.rerun)


if __name__ == "__main__":
    main()
