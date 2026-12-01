# M4-T05 MLOps Report: Smart Shelf

**Task:** M4-T05 — Consolidated MLOps, Deployment & Monitoring Report  
**Branch:** `M4-T05-mlops-deployment-report`

> Advisory estimate. The observed-data backtest was inconclusive; see the validation report. All business-impact figures in this project are simulated estimates derived from synthetic data.

---

## 1. Architecture Overview

Smart Shelf connects a three-track ML pipeline to an interactive two-tab Streamlit dashboard (`app.py`):
1. **Data & Preprocessors:** Chronological split at `2024-08-07` (`80,042` train / `19,958` test) via `notebooks/M1-T04.ipynb` (`models/preprocessor.joblib`) and `scripts/M2_T11_build_m2_dataset.py` (`models/preprocessor_m2.joblib`).
2. **Frozen Models:** Track 3A uncalibrated L2 Logistic Regression (`C=0.005`, `90` COMPACT features) -> Track 3B `R1`-only monotone LightGBM (`44` features = `43` + `oof_proba` `v2`) -> Track 3C discrete optimizer (`{0.10..0.75}` supported `R1` depths; `R0` excluded) -> Tier mapper (`0.15 / 0.25 / 0.35`) -> Weakest-link confidence (`No recommendation`, `Low`, `Moderate`).
3. **Inference & Dashboard (`src/m3_t14_pipeline.py`, `app.py`, `src/m4_t03_simulator.py`):** Serves Manager View (`2024-12-31` snapshot, `145` rows) and Simulator Mode (`mode="hypothetical"` with training-only defaults).
4. **Post-M3 Prerequisite Changes (Documented):** After M3 closed, `src/m3_t14_pipeline.py` was updated (labels only, numeric output hash `4ad0e8193e234d9d` unchanged `[RAN]`) to use **relative risk bands** (`Lower`/`Typical`/`Elevated`/`Highest` from [models/track_3_risk_band_edges.json](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/models/track_3_risk_band_edges.json): `P50=0.18836`, `P80=0.23486`, `P95=0.28236` on `track_3a_oof_train_v2.csv`), `"Recommended discount level"` wording, and `"cost units"` VaR caption; `app.py` confidence icons/legend were aligned to `Moderate`/`Low`/`No recommendation`.

---

## 2. Experiment Tracking & Model Registry (`M4-T01` Completed)

- **MLflow Store (`models/mlruns/`, local & gitignored):** Holds `3` experiments (`smart-shelf-3a-spoilage-classifier`: `27` runs; `smart-shelf-3b-revenue-response`: `17` runs; `smart-shelf-3c-discount-optimizer`: `11` runs) `[RAN]`. Author attribution uses `SMART_SHELF_AUTHOR` / git author (`src/mlflow_utils.py`).
- **Model Registry (`scripts/M4_T01_register_models.py --register`):** Both final models are registered as **Version 1** with alias **`@champion`** (no deprecated stages) `[RAN]`, documented in [reports/M4/m4_t05_registry_manifest.json](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/reports/M4/m4_t05_registry_manifest.json):
  - `smart-shelf-track3a-spoilage-classifier` (run `1c6393d91cbd4396b3baee6c91045aa2`, `joblib_sha256`: `0a8c2d7dc92a4e5ddbc449d4f80883ba9f96af88087d078124e9e3c8869a08e4`)
  - `smart-shelf-track3b-revenue-response` (run `ce191bffab874806ad34bfe1485cd6c5`, `joblib_sha256`: `d0d00a620c544b5665763af8871d0f71c605ebd80c74e9010972d6391c5cfa1f`, `oof_version=v2`, `region_domain=R1_only`)
  - *Note:* `M4-T01` originally left `"model_version": "pending_binary_upload"` because `live_register()` had a stub; fixed in `M4-T05` and verified idempotent across two consecutive `--register` runs `[RAN]`. Because `models/mlruns/` is gitignored, teammates recreate the registry locally by regenerating/obtaining `.joblib`s and running `python scripts/M4_T01_register_models.py --register`.

---

## 3. Reproducibility & Parity

- **Seeds & Determinism:** `RANDOM_STATE = 42` (`src/config.py`); `requirements.txt` pins `mlflow==3.17.1`, `lightgbm==4.7.0`, `xgboost==3.2.0`, `shap==0.51.0`, `optuna==5.0.0`, `streamlit>=1.40.0` (`1.67.0` in env).
- **Read-Only Reproducibility Check (`M4-T05`, `[RAN]`):**
  - **Track 3A (`score_batches` on `19,958` test rows):** Brier `0.1564074261` (diff vs. `0.15640743` = `3.9e-9`), Log Loss `0.4898756746`, ROC-AUC `0.5899190510`, max diff vs. `track_3a_proba_test.csv` = **`1.110e-16`**.
  - **Track 3B (`lgbm_ce_monotone` on `6,176` test `R1` rows):** `s` RMSE `0.127812`, `s` MAE `0.108097`, `s` $R^2$ `0.741931`, profit/unit MAE `$1.7340`, RMSE `$6.3733`, max diff vs. `m3_t07_results_summary.json` = **`0.000e+00`**.
  - **`models/*.joblib` SHA-256:** Bit-for-bit unchanged before and after registration `[RAN]`.
- **M3-T14 Parity & Metric Audits:** Snapshot parity (`145` rows): `spoil_proba` max diff `2.94e-07` (documented 6-sig-fig CSV serialization in `model_ready_m2_dataset.csv`; `1.11e-16` in-memory), R1 `recommended_depth` match `100.0%`; `M3_T13_metric_audit.py` (`92/92`, `0` mismatches) and `M4_T05_metric_audit.py` (`0` mismatches).

---

## 4. CI & Governance

- **GitHub Actions (`.github/workflows/`):** **Does not exist** in the repository `[RAN]`; there is no automated CI runner on PRs.
- **Branching & Review Governance:** Feature branches per task (`M3-T01`..`M4-T05`), PR merges into `main` (`PR #31`–`#52`), `.gitignore` blocks raw/processed CSVs, `.joblib`s, and `models/mlruns/`, and AI-agent assistance is used within repo documentation/verification rules.

---

## 5. Deployment, Monitoring & Retraining Summary

- **Deployment (`M4_T05_Deployment_Guide.md`):** `app.py` runtime set is `14` files (**`69.54 MB`** assembled in `deploy_bundle/` via `scripts/M4_T05_build_deploy_bundle.py`). Precomputed reference files `models/track_3a_explain_ref.json` (`0.10 MB`) and `data/processed/inventory_snapshot_m2_history.csv` (`0.007 MB`) remove the former `model_ready_m2_dataset.csv` (`72.09 MB`) runtime dependency, while `cleaned_dataset.csv` (`32.52 MB`) and `model_ready_3b_dataset.csv` (`35.43 MB`) are still required at runtime (by `m3_t12_confidence.py` and `m4_t03_simulator.py`, and can be removed in a next step using the same precompute pattern). Clean-clone `AppTest` on the working tree + `14`-file bundle passed with `0` exceptions and `0` errors on both Manager View and Simulator without `model_ready_m2_dataset.csv` `[RAN]`. Cloud deployment was **not** performed; any deployment from this branch needs both remaining CSVs in the deployment branch.
- **Monitoring (`M4_T05_Monitoring_Setup.md`):** Pre-registered PSI/KS/TVD/performance alerts in `src/m4_t04_monitoring.py`; dry-run on Test (`19,958`) and Snapshot (`145`) fired **`0` WARN / `0` CRITICAL** `[RAN]`.
- **Retraining (`M4_T05_Retraining_Strategy.md`):** Triggered by 2 consecutive CRITICAL windows or quarterly review; requires re-verifying the `R0`/`R1` rule and Rule E before retraining Track 3B.

---

## 6. Dashboard & Screenshots (`reports/figures/m4/`)

- **`manager_view_table_top.png`**: Manager View table (145 batches, 2024-12-31), KPI strip (4 Highest, VaR 121,575.51, 38 R1). ⚠️ Note: one row shows "High" confidence label — this is a pre-fix screenshot taken before the M4-T05 confidence label correction; the deployed app uses "Moderate"/"Low"/"No recommendation" only.
- **`manager_view_how_to_read.png`**: Manager View with "How to read this table" expanded, showing P50/P80/P95 relative risk-band legend, confidence icon legend, simulated-estimates caveat.
- **`simulator_r1_form.png`**: Simulator Mode form (Bakery/Bread/STORE_034, 3 days, qty 50, grade C).
- **`simulator_r1_whatif_table.png`**: Simulator R1 result — 14-depth what-if table, 15% starred as recommended (Low tier, spoilage 17.5%), greyed unsupported depths.
- **`simulator_r1_profit_curve.png`**: Simulator R1 — expected batch profit chart by supported depths, compare-own-discount (15%, profit 55.31).
- **`simulator_r1_confidence_reasons.png`**: Simulator R1 — "Why this confidence level?" section, Low reasons (16/19 defaults, boundary depth, key inputs on default), top spoilage drivers.
- **`simulator_r0_form.png`**: Simulator R0 form (Bakery/Bread/STORE_034, 8 days, grade A, shelf life extra input shown).
- **`simulator_r0_no_recommendation.png`**: Simulator R0 result — "No discount recommended" (16.7% spoilage, Lower band, No recommendation, R0 explanation).
- *(No unknown-entity screenshot needed: dropdowns restrict to valid training products/stores; handling verified in M3-T14 case H5. Cosmetic: sidebar "Manager View filters" visible on Simulator tab.)*

---

## 7. Implementation Status Table

| Item | Status |
| :--- | :--- |
| Streamlit Manager View & Simulator Mode (`app.py`, `src/m4_t03_simulator.py`) | **Implemented** (`AppTest` `0` exceptions) |
| MLflow experiments & `@champion` v1 registry (`M4_T01_register_models.py`) | **Implemented** (local `models/mlruns/`) |
| Monitoring & alerting module + thresholds (`src/m4_t04_monitoring.py`) | **Implemented** (`0` dry-run alerts) |
| Deploy bundle builder (`scripts/M4_T05_build_deploy_bundle.py`) | **Implemented** (`deploy_bundle/`, `14` files, `69.54 MB`) |
| Retraining gates, challenger promotion, Streamlit Cloud deploy | **Documented Only** (manual gates) |
| Automated CI (`.github/workflows/`), monitoring scheduler, live POS stream, randomized `R1` pilot | **Not Done** |

---

## 8. Limits & Open Known Issues

- **Limits (From M3):** (1) Discount assignment is 100% rule-based (`R0` = `69.06%` of test has zero discount evidence); (2) optimizer is strictly advisory; (3) Lane 1 observed backtest was **inconclusive** (`-$1.4421/unit`, CI `[-$3.2437, +$0.3666]`) and Lane 2 (`+$1.7838/unit`, `70.09%` below CV MAE `$1.8337/unit`) is **simulated**; (4) confidence levels measure **data support**, not accuracy; (5) risk bands (`Lower`/`Typical`/`Elevated`/`Highest`) are **relative**, not absolute; (6) all data are **synthetic** (`~0.59–0.60` AUC ceiling).
- **Open Known Issues (`README.md`):** Hardcoded relative paths in 5 earlier M2 notebooks; `.gitignore` `*.csv` scope; 4 unexported M2-T10 auxiliary tables; earlier notebooks not re-executed end-to-end since M1; cosmetic `"Manager View filters"` sidebar on Simulator tab.

