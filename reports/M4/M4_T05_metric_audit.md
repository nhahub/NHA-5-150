# M4-T05 Metric Audit Report

**Checks Run:** `34` | **Mismatches:** `0`

| Statement | In Report | Present? | Source | Source Value | Abs Diff | Tol | Tolerance Reason | Match |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| MLflow 3A run count | `27` | True | `MLflow 3A store` | `27` | `0.00e+00` | `1e-04` | exact integer | **Yes** |
| MLflow 3B run count | `17` | True | `MLflow 3B store` | `17` | `0.00e+00` | `1e-04` | exact integer | **Yes** |
| MLflow 3C run count | `11` | True | `MLflow 3C store` | `11` | `0.00e+00` | `1e-04` | exact integer | **Yes** |
| 3A Repro Brier | `0.1564074261` | True | `m4_t05_registry_manifest.json` | `0.156407` | `2.32e-11` | `1e-09` | 10-dec display | **Yes** |
| 3A Repro Log Loss | `0.4898756746` | True | `m4_t05_registry_manifest.json` | `0.489876` | `2.24e-11` | `1e-09` | 10-dec display | **Yes** |
| 3A Repro ROC-AUC | `0.5899190510` | True | `m4_t05_registry_manifest.json` | `0.589919` | `3.44e-11` | `1e-09` | 10-dec display | **Yes** |
| 3A Repro Max Proba Diff | `1.110e-16` | True | `m4_t05_registry_manifest.json` | `1.11022e-16` | `2.23e-20` | `1e-18` | machine eps | **Yes** |
| 3B Repro s RMSE | `0.127812` | True | `m4_t05_registry_manifest.json` | `0.127812` | `1.59e-07` | `1e-05` | 6-dec display | **Yes** |
| 3B Repro s MAE | `0.108097` | True | `m4_t05_registry_manifest.json` | `0.108097` | `2.67e-07` | `1e-05` | 6-dec display | **Yes** |
| 3B Repro s R2 | `0.741931` | True | `m4_t05_registry_manifest.json` | `0.741931` | `4.99e-07` | `1e-05` | 6-dec display | **Yes** |
| 3B Repro PU MAE | `$1.7340` | True | `m4_t05_registry_manifest.json` | `1.73401` | `6.43e-06` | `1e-04` | 4-dec display | **Yes** |
| 3B Repro Max Diff vs T07 | `0.000e+00` | True | `m4_t05_registry_manifest.json` | `0` | `0.00e+00` | `1e-12` | exact | **Yes** |
| Risk Band P50 | `0.18836` | True | `track_3_risk_band_edges.json` | `0.188362` | `2.44e-06` | `1e-05` | 5-dec display | **Yes** |
| Risk Band P80 | `0.23486` | True | `track_3_risk_band_edges.json` | `0.234855` | `4.82e-06` | `1e-05` | 5-dec display | **Yes** |
| Risk Band P95 | `0.28236` | True | `track_3_risk_band_edges.json` | `0.282361` | `9.74e-07` | `1e-05` | 5-dec display | **Yes** |
| Snapshot Rows | `145` | True | `m3_t14_results_summary.json` | `145` | `0.00e+00` | `1e-04` | exact integer | **Yes** |
| Snapshot Parity Max Diff | `2.94e-07` | True | `m3_t14_results_summary.json` | `2.93603e-07` | `3.97e-10` | `1e-08` | 3-sig-fig sci | **Yes** |
| Monitoring 3A Brier Warn | `0.16041` | True | `m4_t04_thresholds.json` | `0.16041` | `0.00e+00` | `1e-05` | exact | **Yes** |
| Monitoring 3A Brier Crit | `0.16641` | True | `m4_t04_thresholds.json` | `0.16641` | `0.00e+00` | `1e-05` | exact | **Yes** |
| Monitoring 3A LogLoss Crit | `0.51488` | True | `m4_t04_thresholds.json` | `0.51488` | `0.00e+00` | `1e-05` | exact | **Yes** |
| Monitoring 3A AUC Crit | `0.560` | True | `m4_t04_thresholds.json` | `0.56` | `0.00e+00` | `1e-04` | exact | **Yes** |
| Monitoring 3B s-RMSE Crit | `0.149123` | True | `m4_t04_thresholds.json` | `0.149123` | `4.26e-07` | `1e-06` | 6-dec display | **Yes** |
| Monitoring 3B s-R2 Crit | `0.659374` | True | `m4_t04_thresholds.json` | `0.659374` | `2.81e-07` | `1e-06` | 6-dec display | **Yes** |
| Monitoring 3B PU MAE Crit | `$2.20` | True | `m4_t04_thresholds.json` | `2.2` | `0.00e+00` | `1e-04` | exact | **Yes** |
| Monitoring PSI Crit | `0.25` | True | `m4_t04_thresholds.json` | `0.25` | `0.00e+00` | `1e-04` | exact | **Yes** |
| Monitoring Low Conf Crit % | `95.0%` | True | `m4_t04_thresholds.json` | `95` | `0.00e+00` | `1e-04` | exact | **Yes** |
| Retraining Rule E SD | `6.10` | True | `m3_t05_addendum_summary.json` | `6.10078` | `7.83e-04` | `1e-02` | 2-dec display | **Yes** |
| Retraining Rule E Resid R2 | `-0.0704` | True | `m3_t05_addendum_summary.json` | `-0.0704204` | `2.04e-05` | `1e-04` | 4-dec display | **Yes** |
| Lane 1 Profit/Unit | `-$1.4421` | True | `m3_t11_results_summary.json` | `-1.44207` | `2.57e-05` | `1e-04` | 4-dec display | **Yes** |
| Lane 2 Mean Sim Gain/Unit | `+$1.7838` | True | `m3_t11_results_summary.json` | `1.78384` | `3.80e-05` | `1e-04` | 4-dec display | **Yes** |
| Lane 2 Below CV MAE % | `70.09%` | True | `m3_t11_results_summary.json` | `70.0889` | `1.14e-03` | `1e-02` | 2-dec % rounding | **Yes** |
| Test R0 Share % | `69.06%` | True | `m3_t11_results_summary.json` | `69.055` | `4.98e-03` | `1e-02` | 2-dec % rounding | **Yes** |
| Test R1 Low Conf % | `84.12%` | True | `m3_t12_results_summary.json` | `84.1159` | `4.07e-03` | `1e-02` | 2-dec % rounding | **Yes** |
| Deploy Bundle MB | `69.54 MB` | True | `deploy_bundle/manifest.json` | `69.54` | `0.00e+00` | `1e-01` | exact 2-dec MB | **Yes** |

## Prose-Only Numbers (10-Item Hand Spot-Check)

- `80,042` train / `19,958` test rows (`2024-08-07` cutoff) — matches `M3_T13_Model_Evaluation_Report.md` L13.
- `121,575.51` snapshot simulated VaR, `4` Highest-band batches, `38` R1, `107` R0 — matches `AppTest` & `m3_t14_results_summary.json` L238-242.
- `0` `.github/workflows/` CI files — matches directory check (`ls .github/workflows/`).
- `14` runtime files (`69.54 MB` total: `10` core `1.48 MB` + `2` precomputed refs `0.11 MB` + `2` processed CSVs `67.95 MB`, `cleaned_dataset.csv` `32.52 MB` + `model_ready_3b_dataset.csv` `35.43 MB`; `model_ready_m2_dataset.csv` `72.09 MB` removed) — matches `deploy_bundle/manifest.json`.
- `90` COMPACT 3A features, `44` 3B features (`43` + `oof_proba`), `C=0.005` — matches `track_3a_classifier.json` & `track_3b_regressor.json`.
- `0.15 / 0.25 / 0.35` tier edges — matches `track_3c_tier_edges.json`.
- `21/21` synthetic monitoring checks & `26/26` real-data checks — matches `m4_t04_verification.json` & `m4_t04_real_data_check.json`.
- `26` dry-run Test alerts (`0` WARN/CRIT) & `20` dry-run Snapshot alerts (`0` WARN/CRIT) — matches `m4_t05_mon_dry.py` output.
- `500` min overall rows / `200` min labelled rows — matches `m4_t04_thresholds.json` `sample` section.
- `4` open README known issues — matches `README.md` Section 8.
