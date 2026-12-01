# M4-T05 Monitoring Setup Deliverable

**Task:** M4-T05 — Consolidated Monitoring Setup  
**Source Module:** [src/m4_t04_monitoring.py](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/src/m4_t04_monitoring.py)  
**Thresholds Artifact:** [reports/M4/m4_t04_thresholds.json](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/reports/M4/m4_t04_thresholds.json)  
**Reference Report:** [reports/M4/M4_T04_Monitoring_and_Alerting_Report.md](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/reports/M4/M4_T04_Monitoring_and_Alerting_Report.md)

> Advisory estimate. The observed-data backtest was inconclusive; see the validation report. All business-impact figures are simulated estimates derived from synthetic data.

---

## 1. Monitored Metrics & Pre-Registered Thresholds

All reference baselines are fixed from Milestone 3 (`split == 'train' <= 2024-08-07` for drift; Milestone 3 test evaluation for performance). Threshold provenance is tagged `[RULE]` (pre-registered M3 Rule T1), `[BAND]` (fixed band around frozen test baseline), or `[STD]` (standard PSI bands).

### 1.1 Track 3A Performance (Delayed Labels: `was_spoiled`, Min `200` Labelled Rows)
Frozen test baselines (`reports/M3/m3_t01_results_summary.json`): Brier `0.15641`, Log Loss `0.48988`, ROC-AUC `0.5899` (structural ceiling `0.5967`), ECE `0.00579`, train base rate `0.19350`.

| Metric | WARN | CRITICAL | Provenance |
| :--- | :---: | :---: | :--- |
| Brier Score | `> 0.16041` | `> 0.16641` | `[BAND]` test `+0.004 / +0.010` |
| Log Loss | `> 0.49988` | `> 0.51488` | `[BAND]` test `+0.010 / +0.025` |
| ROC-AUC | `< 0.580` | `< 0.560` | `[BAND]` below test `0.5899` |
| ECE (10-bin) | `> 0.010` | `> 0.020` | `[BAND]` `~2x / ~3.5x` test `0.00579` |
| Observed spoilage-rate shift | `> 3.0 pts` | `> 6.0 pts` | `[BAND]` vs. train base rate `0.19350` |

### 1.2 Track 3B (`R1` Only, Delayed Labels: `units_sold`, Min `200` Labelled `R1` Rows)
Frozen test `R1` baselines (`reports/M3/m3_t07_results_summary.json`): `s` RMSE `0.12781`, `s` MAE `0.10810`, `s` $R^2$ `0.7419`, profit/unit MAE `$1.7340` (`$1.73`), CV profit/unit MAE `$1.8337`.

| Metric | WARN | CRITICAL | Provenance |
| :--- | :---: | :---: | :--- |
| Sell-through `s` RMSE | `> 0.138` | **`> 0.149123`** | `[RULE]` M3-T07 Rule T1 limit (`1.15 * CV RMSE`) |
| Sell-through `s` $R^2$ | `< 0.700` | **`< 0.659374`** | `[RULE]` M3-T07 Rule T1 floor (`CV R2 - 0.05`) |
| Profit/unit MAE | `> $1.95` | `> $2.20` | `[BAND]` above test (`$1.734`) & CV (`$1.8337`) MAE |

### 1.3 Data Quality, Input Drift & Coverage (No Labels Needed, Min `500` Rows Overall)

| Check | WARN | CRITICAL | Provenance |
| :--- | :---: | :---: | :--- |
| PSI (10 numeric 3A features; 8 numeric 3B features) | `> 0.10` | `> 0.25` | `[STD]` standard PSI bands |
| KS $D$ (gated on `p < 0.01`) | `> 0.05` | `> 0.10` | `[BAND]` effect-size bands |
| Categorical TVD (`category`, `quality_grade`, `region`) | `> 0.10` | `> 0.20` | `[BAND]` share-distance bands |
| Mean `spoil_proba` shift (`R1` rows vs. `0.22806`) | `> 0.02` | `> 0.04` | `[BAND]` vs. `m3_t07` train `R1` mean |
| `R0` share shift (vs. test `69.06%`) | `> 5.0 pts` | `> 10.0 pts` | `[BAND]` vs. `m3_t11` test `R0` share |
| Low-confidence share on `R1` (vs. test `84.12%`) | `> 90.0%` | `> 95.0%` | `[BAND]` vs. `m3_t12` test `R1` share |
| Unseen category/product/store/region/grade | Any row (`> 0%`) | `> 1.0%` of window | `[BAND]` vs. `track_3_inference_defaults.json` |

---

## 2. Business-Impact Labelling Rule (Enforced in Code)

`label_business_estimates()` in `src/m4_t04_monitoring.py` enforces strict lane separation (`combined_total = None`):
- **Lane 1 (`"observed / backtested (matched batches only)"`):** `-$1.4421/unit`, 95% CI `[-$3.2437, +$0.3666]` — **inconclusive** (`m3_t11_results_summary.json`).
- **Lane 2 (`"simulated / model-estimated, not observed"`):** `+$1.7838/unit` simulated (`70.09%` below CV MAE `$1.8337/unit`).

---

## 3. Run Command & Read-Only Dry-Run Results

```bash
python scripts/M4_T04_run_monitoring.py --current <current.csv> --reference <train_ref.csv>
```
*(Without CSVs, writes an honest `BASELINE_ONLY` result to `reports/M4/m4_t04_monitoring_results.json`.)*

- **Dry Run 1 (Train `80,042` vs. Test `19,958`, read-only):** `26` checks evaluated — **`0` WARN, `0` CRITICAL** (`[RAN]`).
- **Dry Run 2 (Train `80,042` vs. Snapshot `2024-12-31`, `N = 145`, read-only):** `20` checks evaluated — **`0` WARN, `0` CRITICAL**; noted `Window has 145 rows (< 500): too small to judge; alerts below are indicative only` (`[RAN]`).

---

## 4. Alert Runbook & Implementation Status

| Alert Type | Severity | Operational Runbook |
| :--- | :--- | :--- |
| `data_quality` (unseen values) | WARN / CRITICAL | Inspect upstream feed vs. `models/track_3_inference_defaults.json`. Confirm whether new SKUs/stores are genuine (covered by `unknown_entity` Low confidence) or feed corruption. |
| `input_drift` (PSI / KS / TVD) | WARN / CRITICAL | Check assortment, seasonal, or supplier changes. If a top-5 3A driver (`packaging_score`, `handling_score`, `days_since_receipt`, `days_until_expiry`, `temp_deviation`) stays CRITICAL for 2 windows, open retraining review. |
| `prediction_drift` / `coverage` | WARN / CRITICAL | Correlate `spoil_proba` shift with input drift. Rising `R0` share (`>74%`–`79%`) or `Low` confidence (`>90%`) indicates batches moving outside supported ranges; surface reasons in dashboard. |
| `performance` (3A / 3B) | WARN / CRITICAL | On CRITICAL (`s` RMSE `> 0.149123` or $R^2 < 0.659374$ or 3A Brier `> 0.16641`), notify team lead same day, pause reliance on affected track for new decisions, and investigate before retraining. |

- **Implemented:** Drift/quality/coverage/performance computation, threshold export, synthetic + real-data verification (`21/21` and `26/26`), CLI runner (`BASELINE_ONLY` fallback).
- **Not Implemented (Documented Only):** Automated weekly cron/scheduler, live POS/inventory ingestion stream, email/Slack alert delivery, dashboard monitoring panel.

---

## 8. Known Gaps — Features Not in Drift-Detection Lists

The following features are **not** in `TRACK_3A_DRIFT_FEATURES` or `TRACK_3B_DRIFT_FEATURES` in `src/m4_t04_monitoring.py` and would **not** raise an input-drift alert if they shift:

- `expiry_remaining_ratio` (remaining shelf-life fraction)
- `quality_grade` (categorical)

**Negative-control evidence (run 2026-11-30, `[RAN]`):**
- **Perturbation A** — shift `spoil_proba` +0.05 on 19,958 test rows: 2 CRITICAL fired (`prediction_drift/3A mean_spoil_proba_shift obs=0.0484 limit=0.02`; `performance/3A ece obs=0.04495 limit=0.02`). System detects probability-level shifts correctly.
- **Perturbation B** — set `expiry_remaining_ratio` to 0.8× on 19,958 test rows: **NO WARN OR CRITICAL ALERTS FIRED**. The perturbation was not detected because `expiry_remaining_ratio` is absent from the drift-feature lists and no outcome labels were shifted, so prediction, R0-share, and performance checks also remained within limits.
- **Perturbation C** — flip 20% of R0 batches to R1 label on 19,958 test rows: 2 CRITICAL fired (`coverage/3C r0_share_shift_pts obs=13.81 limit=5.0`; `performance/3B profit_unit_mae obs=2.35148 limit=2.2`).

**Recommended future change:** Add `expiry_remaining_ratio` to `TRACK_3A_DRIFT_FEATURES` and `quality_grade` to `CATEGORICAL_DRIFT_FEATURES`. This change requires revalidating existing dry-run baselines and is logged here as a governance item, not implemented in M4 (do not change any threshold or feature list in this task).
