"""Regenerate data/fr_curves.npz: f_r(tau) curves (x = 1.5) for blind searches,
used by oversubtraction_onset.ipynb (section 12) to compare onset detectors.

Sets: "dev" (three-component pulse, seed 20000), "val_multi" (same pulse, independent
noise, seed 30000) and "val_single" (single Gaussian, seed 20000); blind grids 0.5-30 and
0.5-15 ms (59 points); N = 2048...32; tau = 2, 5, 10 ms; 10 realisations (1260 searches).

    uv run python fr_curve_runs.py
"""
import numpy as np

import tau_bins_helpers as h

if __name__ == "__main__":
    multi = ((0.80, 0.5, 1.0), (0.84, 0.4, 0.6), (0.88, 0.6, 0.35))
    cfgs = {"dev": (h.SimConfig(components=multi, iter_limit=20000), 20000),
            "val_multi": (h.SimConfig(components=multi, iter_limit=20000), 30000),
            "val_single": (h.SimConfig(iter_limit=20000), 20000)}
    grids = {"0.5-30": np.linspace(0.5, 30, 59), "0.5-15": np.linspace(0.5, 15, 59)}
    nbins, taus_true = [2048, 1024, 512, 256, 128, 64, 32], [2.0, 5.0, 10.0]
    meta, taus, fr, dl = [], [], [], []
    for name, (cfg, seed0) in cfgs.items():
        for gname, grid in grids.items():
            for (n, tt, seed, t, f, st) in h.run_fr_curves(cfg, nbins, taus_true, 10, xs=(1.5,), grid=grid, seed0=seed0):
                meta.append((name, gname, n, tt, seed)); taus.append(t); fr.append(f[:, 0]); dl.append(st[:, 1])
            print(name, gname, flush=True)
    np.savez_compressed(
        "data/fr_curves.npz", pulse_set=np.array([m[0] for m in meta]), grid=np.array([m[1] for m in meta]),
        nbins=np.array([m[2] for m in meta]), tau_true=np.array([m[3] for m in meta]),
        seed=np.array([m[4] for m in meta]), taus=np.array(taus),
        f_r=np.array(fr, dtype=np.float32), resid_mean=np.array(dl, dtype=np.float32))
