# Archive

Exploratory notebooks and helper modules from the development of the current defaults. They are
superseded by the report notebooks one level up (`report_1_clean_behaviour` to
`report_5_negative_results`), `benchmark_check.ipynb` and the `experiments` package, and are kept for
provenance. Most pre-date the freezing of the CLEAN stopping noise (2026-12-12) and the `rms`-to-`gain`
default change, so their numbers should not be quoted without re-running.

Run them from this directory: `data` links to `../data` (cached results, not tracked) and the helper
modules (`fom_scheme_helpers`, `cpu_limit`, `fom_candidate_helpers`, `clean_diag_helpers`,
`tau_bins_helpers`) sit alongside. The first two are thin shims over `experiments`.

| Notebook | Superseded by |
|---|---|
| `clean_scaling_comparison.ipynb` | `report_1_clean_behaviour.ipynb` |
| `clean_settings_diagnosis.ipynb` | `report_1_clean_behaviour.ipynb and report_5_negative_results.ipynb` |
| `fom_candidate_metrics.ipynb` | `report_5_negative_results.ipynb (section 1)` |
| `fom_revalidation_gain.ipynb` | `report_3_benchmark.ipynb` |
| `fom_revalidation_spline.ipynb` | `report_3_benchmark.ipynb (both estimators)` |
| `fom_snr_scaling.ipynb` | `report_4_noise_and_snr.ipynb` |
| `fom_weighting_scheme.ipynb` | `report_3_benchmark.ipynb` |
| `oversubtraction_onset.ipynb` | `report_2_onset_metric.ipynb` |
| `tau_selection_diagnostics.ipynb` | `report_5_negative_results.ipynb (section 6)` |
| `tau_vs_nbins.ipynb` | `report_5_negative_results.ipynb (section 6)` |
