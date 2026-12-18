"""Regenerate data/weight_selection_runs.csv: per-FOM tau estimates from blind
searches, used by oversubtraction_onset.ipynb (section 11) to compare weights.

Three data sets (two independent noise-realisation sets of the three-component
pulse, and a single Gaussian), two blind grids (0.5-30 and 0.5-15 ms, 59 points),
N = 2048...32, true tau = 2, 5, 10 ms, 10 realisations each, CLEAN iteration
limit 20000 (1260 searches; roughly 15 minutes).

    uv run python weight_selection_runs.py
"""
import numpy as np
import pandas as pd

import tau_bins_helpers as h

if __name__ == "__main__":
    multi = ((0.80, 0.5, 1.0), (0.84, 0.4, 0.6), (0.88, 0.6, 0.35))
    cfgs = {
        "multi_A": (h.SimConfig(components=multi, iter_limit=20000), 5000),
        "single": (h.SimConfig(iter_limit=20000), 5000),
        "multi_B": (h.SimConfig(components=multi, iter_limit=20000), 9000),
    }
    grids = {"0.5-30": np.linspace(0.5, 30, 59), "0.5-15": np.linspace(0.5, 15, 59)}
    nbins, taus = [2048, 1024, 512, 256, 128, 64, 32], [2.0, 5.0, 10.0]
    cols = ["nbins", "tau_true", "seed"] + h.ESTIMATORS
    parts = []
    for name, (cfg, seed0) in cfgs.items():
        for gname, grid in grids.items():
            arr = h.run_trials_detailed(cfg, nbins, taus, 10, grid=grid, seed0=seed0)
            d = pd.DataFrame(arr, columns=cols)
            d.insert(0, "grid", gname)
            d.insert(0, "pulse_set", name)
            parts.append(d)
            print(name, gname, len(d), flush=True)
    pd.concat(parts).round(5).to_csv("data/weight_selection_runs.csv", index=False)
