# M4-T05 Deployment Guide: Smart Shelf Streamlit Dashboard

**Task:** M4-T05 — Deployment Readiness & Guide  
**App Entry Point:** [app.py](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/app.py) (`render_manager_view` + `src/m4_t03_simulator.py` `render_simulator`)  
**Deployment Status:** **Cloud deployment was NOT performed.** This guide documents local verification, the assembled `deploy_bundle/` (`69.54 MB`), and optional manual cloud deployment steps for the project owner.

---

## 1. Local Execution

1. Ensure the Python 3.11 `smart-shelf` Conda environment is active (`pip install -r requirements.txt`).
2. **Windows Application Control / AppLocker unblock** (if `shap` / C-extensions trigger `WinError 4551`, per `README.md`):
   ```powershell
   Get-ChildItem -Path $env:CONDA_PREFIX -Recurse -Include *.dll,*.pyd | Unblock-File
   ```
3. Launch the dashboard from the repository root using `python -m streamlit` (never `streamlit.exe`):
   ```bash
   python -m streamlit run app.py
   ```

---

## 2. Runtime Files & Minimal Sets

`app.py` requires **14 runtime files** (**`69.54 MB`** realistic bundle total, plus `manifest.json`). After the M4-T05 precomputed reference change, `model_ready_m2_dataset.csv` (`72.09 MB`) is **no longer needed at runtime** — it is replaced by `models/track_3a_explain_ref.json` (`0.10 MB`, aggregates only) and `data/processed/inventory_snapshot_m2_history.csv` (`0.007 MB`, 145-row M2 history slice), with fallback to the full file if the precomputed refs are absent. However, **`cleaned_dataset.csv` (`32.52 MB`) and `model_ready_3b_dataset.csv` (`35.43 MB`) are still required at runtime** (verified by strict clean-clone `AppTest`: `0` exceptions and `0` errors on both Manager View and Simulator when all `14` files are present and `model_ready_m2_dataset.csv` is absent; `st.error` on `cleaned_dataset.csv` when omitted):

- **Core model + metadata + snapshot set (`1.48 MB`, 10 files):** `models/preprocessor.joblib` (`0.009 MB`), `models/track_3a_classifier.joblib` (`0.004 MB`), `models/track_3b_regressor.joblib` (`0.861 MB`), 6 tracked `models/*.json` files (`0.57 MB`), `data/processed/inventory_snapshot.csv` (`0.04 MB`).
- **Precomputed runtime refs (`0.11 MB`, 2 files):** `models/track_3a_explain_ref.json` (`0.10 MB`, 90 training feature means + 3,150 product×store support counts, aggregates only), `data/processed/inventory_snapshot_m2_history.csv` (`0.007 MB`, 145 rows × 7 M2 columns, gitignored).
- **Large processed CSVs still required (`67.95 MB`, 2 files, gitignored):** `data/processed/cleaned_dataset.csv` (`32.52 MB`) and `data/processed/model_ready_3b_dataset.csv` (`35.43 MB`).
- **Next Step to Eliminate Remaining Large CSVs (`69.54 MB` -> `< 2 MB`):** Removing `cleaned_dataset.csv` and `model_ready_3b_dataset.csv` is possible with the same precompute pattern:
  - `cleaned_dataset.csv` is read by `src/m3_t12_confidence.py` (`_get_3a_support_table()` for training `product_name × store_id` counts — already stored in `track_3a_explain_ref.json` — and `_get_record_meta_lookup()` for `record_id -> (product_name, store_id)` fallback) and `src/m4_t03_simulator.py` (`load_options()` for `category -> product_name` dropdowns, which already falls back to `valid_products` in `track_3_inference_defaults.json`).
  - `model_ready_3b_dataset.csv` is read by `src/m3_t12_confidence.py` (`_get_limited_depth_categories()` for the `Set[str]` of categories with `< 8` of the 13 depth bands having `>= 30` training `R1` rows).
  - Precomputing those small aggregates into a JSON file (e.g., `models/track_3_confidence_ref.json`) would remove both CSVs from runtime.
- **Deployment Requirements Note:** `app.py`'s transitive import closure loads `streamlit==1.67.0`, `pandas==2.3.3`, `numpy==2.3.5`, `scikit-learn==1.7.2`, `lightgbm==4.7.0`, `scipy==1.16.3`, `joblib==1.5.2` at runtime, plus top-level imports of `mlflow==3.17.1`, `xgboost==3.2.0`, `optuna==5.0.0`, `shap==0.51.0`, `matplotlib==3.10.6` in `src/m3_t01_track3a.py`, `src/m3_t06_regressor.py`, and `src/mlflow_utils.py`. All are pure-wheel Linux-compatible (no Windows-only packages).

Assemble the bundle locally into `deploy_bundle/` (gitignored):
```bash
python scripts/M4_T05_build_deploy_bundle.py
```

---

## 3. Artifacts Strategy Options (For Cloud / Teammates)

| Option | Description | Tradeoff |
| :--- | :--- | :--- |
| **A. Deploy branch (`deploy/streamlit-cloud`) [Recommended]** | Create a dedicated deploy branch committing the `69.54 MB` bundle (as a documented exception to `README.md` rule 3). Any deployment from this branch **must include both `data/processed/cleaned_dataset.csv` (`32.52 MB`) and `data/processed/model_ready_3b_dataset.csv` (`35.43 MB`)** in the deployment branch (all files are under GitHub's 50 MB warning / 100 MB limit). | Simplest one-click Streamlit Community Cloud setup; keeps `main` 100% clean. |
| **B. GitHub Release asset + download-at-start script** | Upload `deploy_bundle.zip` to a GitHub Release and fetch it on startup if `models/*.joblib` are missing. | Keeps all branches free of binaries; requires startup network fetch & release maintenance. |
| **C. Local-only (no cloud deployment)** | Teammates place raw Kaggle CSV in `data/raw/` and run the M1–M3 pipeline locally. | Zero hosting setup; no public URL. |

---

## 4. Streamlit Community Cloud Steps (Recommended Option A)

1. **Branch & Files:** Branch `deploy/streamlit-cloud` from `main`; add the `14` runtime files from `deploy_bundle/` (`69.54 MB` total; force-adding `.joblib`/`.csv` only on `deploy/streamlit-cloud`, including both `cleaned_dataset.csv` and `model_ready_3b_dataset.csv`). *(Cloud deployment was NOT performed in M4-T05.)*
2. **Organization-Admin Authorization:** Connecting Streamlit Community Cloud to the `nhahub` GitHub organization requires an org admin to authorize the Streamlit GitHub App.
3. **Cloud App Settings:**
   - **Repository:** `nhahub/NHA-5-150`
   - **Branch:** `deploy/streamlit-cloud`
   - **Main file path:** `app.py`
   - **Python version:** `3.11`
   - **Secrets:** None required (no API keys or credentials).

---

## 5. Rollback Plan & Smoke-Test Checklist

- **Rollback:** In Streamlit Community Cloud, switch the deployed branch back to the previous working commit on `deploy/streamlit-cloud` or pause/delete the app; `main` is never modified.
- **Smoke-Test Checklist (Verified with `AppTest`, `0` exceptions):**
  - [ ] Manager View loads `2024-12-31` snapshot (`145` batches, `4` Highest-band, `38` R1, `107` R0).
  - [ ] Confidence icons render `🟡 Moderate`, `⚠️ Low`, `➖ No recommendation` (no `High` level).
  - [ ] Global caveat and simulated Value-at-Risk (`cost units`) caption are visible.
  - [ ] Simulator Mode runs `Seafood` (`1` day left) -> `R1` recommendation with starred row; `Dairy` (`10` days left) -> `R0` no-discount explanation.
  - [ ] Known cosmetic item: sidebar header `"Manager View filters"` remains visible when switching to the Simulator Mode tab.

---

## 6. Dashboard Screenshots (`reports/figures/m4/`)

- **`manager_view_table_top.png`**: Manager View table (145 batches, 2024-12-31), KPI strip (4 Highest, VaR 121,575.51, 38 R1). ⚠️ Note: one row shows "High" confidence label — this is a pre-fix screenshot taken before the M4-T05 confidence label correction; the deployed app uses "Moderate"/"Low"/"No recommendation" only.
- **`manager_view_how_to_read.png`**: Manager View with "How to read this table" expanded, showing P50/P80/P95 relative risk-band legend, confidence icon legend, simulated-estimates caveat.
- **`simulator_r1_form.png`**: Simulator Mode form (Bakery/Bread/STORE_034, 3 days, qty 50, grade C).
- **`simulator_r1_whatif_table.png`**: Simulator R1 result — 14-depth what-if table, 15% starred as recommended (Low tier, spoilage 17.5%), greyed unsupported depths.
- **`simulator_r1_profit_curve.png`**: Simulator R1 — expected batch profit chart by supported depths, compare-own-discount (15%, profit 55.31).
- **`simulator_r1_confidence_reasons.png`**: Simulator R1 — "Why this confidence level?" section, Low reasons (16/19 defaults, boundary depth, key inputs on default), top spoilage drivers.
- **`simulator_r0_form.png`**: Simulator R0 form (Bakery/Bread/STORE_034, 8 days, grade A, shelf life extra input shown).
- **`simulator_r0_no_recommendation.png`**: Simulator R0 result — "No discount recommended" (16.7% spoilage, Lower band, No recommendation, R0 explanation).
- *(Note: No unknown-entity screenshot is needed because the form uses dropdowns for product and store; unknown-entity handling was verified in M3-T14 case H5.)*
