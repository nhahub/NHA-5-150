# M4-T05 Retraining Strategy

**Task:** M4-T05 — Model Retraining & Policy-Verification Strategy  
**Threshold & Baseline Sources:** [reports/M4/m4_t04_thresholds.json](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/reports/M4/m4_t04_thresholds.json), [reports/M3/M3_T13_Model_Evaluation_Report.md](file:///d:/DEPI/Project/Github%20Repo/NHA-5-150/reports/M3/M3_T13_Model_Evaluation_Report.md)

---

## 1. Implementation Status Summary

| Component | Status |
| :--- | :--- |
| Monitoring triggers & pre-registered thresholds (`M4-T04`) | **Implemented** (`src/m4_t04_monitoring.py`, `m4_t04_thresholds.json`) |
| Deterministic retraining script sequence (`M2_T11`–`M3_T14`) | **Implemented** (`scripts/M2_*.py`, `scripts/M3_*.py`) |
| Automated scheduler, challenger-vs-champion auto-promotion, live A/B pilot | **Documented Only / Future Work** (all retraining & promotion decisions are manual team gates) |

---

## 2. Retraining Triggers (Evidence-Based, From `m4_t04_thresholds.json`)

Retraining is **never** triggered automatically on a single anomaly. A retraining investigation is opened when **any** of the following holds:
1. **Consecutive Performance CRITICAL (2 windows):**
   - **Track 3A:** Brier `> 0.16641`, Log Loss `> 0.51488`, ROC-AUC `< 0.560`, ECE `> 0.020`, or observed spoilage-rate shift `> 6.0 pts` vs. `0.19350`.
   - **Track 3B (`R1`):** `s` RMSE `> 0.149123` (Rule T1), `s` $R^2 < 0.659374$ (Rule T1), or profit/unit MAE `> $2.20`.
2. **Sustained Top-Driver Input Drift (2 consecutive windows):** PSI `> 0.25` or KS `D > 0.10` (`p < 0.01`) on top Track 3A drivers (`packaging_score`, `handling_score`, `days_since_receipt`, `days_until_expiry`, `temp_deviation`) or Track 3B drivers (`discount_pct`, `sales_velocity`), confirmed as a real population shift rather than a feed bug.
3. **Coverage / Support Erosion:** `R0` share shifts `> 10.0 pts` from `69.06%`, or `R1` `Low`-confidence share exceeds `95.0%` (vs. test `84.12%`).
4. **Fixed Calendar Review:** Quarterly review regardless of alerts to audit calibration, support cell counts, and thresholds against accumulated labelled windows.

---

## 3. Mandatory Pre-Retrain Check: Discount-Assignment Rule Verification

**Before any Track 3B retrain**, the team must re-run the `M3-T05` diagnostics (`scripts/M3_T05_diagnose_confounding.py`, `scripts/M3_T05_addendum_r1.py`) on the new training window:
- **Why:** Track 3B's validity depends on the deterministic `R0`/`R1` rule (`raw_expiry_remaining_ratio <= 0.40 OR quality_grade == 'C'`, `0` violations in M3), the `100%` propensity separation (`AUC = 1.0000`, ruling out DML), and **Rule E** inside `R1` (residual depth `SD >= 3.0` pts and `residual R^2 < 0.05`; M3 achieved `6.10` pts and `-0.0704`).
- **If store policy changes:** If `R0` batches begin receiving discounts or discounts become randomized across `R0`/`R1`, the domain of Track 3B changes (`R1`-only training is no longer required/sufficient, and positivity for causal/DML estimation must be re-evaluated).

---

## 4. Exact Retraining Sequence, Data Windows & CV

1. **Chronological Window & Leakage Boundary:** Select a new cutoff date `T_new`; fit all scalers, imputers, and support tables strictly on `transaction_date <= T_new` (never use `spoilage_risk` or post-sale outcome columns in Track 3A). Use `random_state = 42`.
2. **Exact Artifact Regeneration Order:**
   - **Preprocessors & M2 dataset:** `notebooks/M1-T04.ipynb` -> `scripts/M2_T11_build_m2_dataset.py` (`preprocessor.joblib`, `preprocessor_m2.joblib`, `model_ready_m2_dataset.csv`).
   - **Track 3A Classifier & OOF:** `scripts/M3_T01_train_track3a.py` (5-fold time-blocked CV) -> `scripts/M3_T02_closeout_track3a.py` (`track_3a_oof_train_v2.csv`, `track_3a_proba_test.csv`) -> `scripts/M3_T03_explain_demo.py`.
   - **Track 3B Scenario, Support & `R1` Regressor:** `scripts/M3_T04_build_and_diagnose.py` -> `scripts/M3_T05_addendum_r1.py` (`track_3b_region_support_ref.json`) -> `scripts/M3_T06_train_track3b.py` (5-fold time-blocked CV on `R1` only -> `track_3b_regressor.joblib`).
   - **Downstream Policy & Inference Metadata:** `scripts/M3_T07_evaluate_track3b.py` (single test evaluation!) -> `scripts/M3_T08_elasticity_view.py` -> `scripts/M3_T09_run_optimizer.py` -> `scripts/M3_T10_tier_mapping.py` (`track_3c_tier_edges.json`) -> `scripts/M3_T11_validate_optimizer.py` -> `scripts/M3_T12_confidence_propagation.py` -> `scripts/M3_T14_build_and_verify.py` (`track_3_inference_defaults.json`, `inventory_snapshot.csv`) -> `track_3_risk_band_edges.json` (`P50/P80/P95` of new training OOF) -> `scripts/M4_T01_register_models.py --register`.

---

## 5. Pre-Registered Challenger vs. Champion Promotion & Rollback

Every challenger is tuned in 5-fold time-blocked CV inside `<= T_new`, evaluated **once** on the held-out `> T_new` test window, and promoted **only if all pre-registered gates pass**:
1. **Track 3A Gate:** Challenger test Brier `<=` Champion test Brier (or within `0.0002` with lower ECE) AND test ECE `<= 0.010` AND leakage guard passed.
2. **Track 3B Gate (Rule T1 + Rule T2):** Test `R1` `s` RMSE `<= 1.15 * CV_RMSE` AND test `R1` $R^2 >= \text{CV } R^2 - 0.05$ AND unconstrained shape check passes (`>= 80%` positive partial slopes, `0` sig. negative cells).
3. **Reproducibility & Audit Gate:** `M3_T14` parity check (`spoil_proba` max diff `< 1e-5`, R1 depth match `100%`) and `M4_T05`-style metric audit (`0` mismatches) pass before promotion.
4. **Registry Promotion & Rollback:** Register challenger as version `v(k+1)` in MLflow and move alias `@champion` to `v(k+1)` while assigning `@previous_champion` to `v(k)`. Rollback = reassign `@champion` back to `v(k)` in MLflow (no retraining needed).

---

## 6. Future Work: Obtaining Real Causal Evidence

- **Limitation Today:** Observed Lane 1 backtesting was **inconclusive** (`-$1.4421/unit`, 95% CI `[-$3.2437, +$0.3666]`), and `R0` (`69.06%` of test) has zero discount history.
- **Future Randomized Markdown Pilot (Not Yet Done):** Run a store-stratified randomized experiment *within `R1`* assigning batches randomly between the optimizer's recommended depth and store standard practice (or neighbouring supported depths), measuring realized `units_sold`, `waste_pct`, and `profit` over a pre-powered sample size before claiming any causal profit lift.

---

## 7. Known Gaps — Monitoring Blind Spots Relevant to Retraining Decisions

Retraining triggers rely on monitoring alerts. Two input features are **not monitored for drift** and a shift in them would not raise an input-drift alert:

- `expiry_remaining_ratio` (not in `TRACK_3A_DRIFT_FEATURES`)
- `quality_grade` (not in `CATEGORICAL_DRIFT_FEATURES`)

**Negative-control evidence (run 2026-11-30, `[RAN]`):** Setting `expiry_remaining_ratio` to 0.8× across 19,958 test rows fired **NO WARN OR CRITICAL ALERTS** (Perturbation B). By contrast, shifting `spoil_proba` by +0.05 fired 2 CRITICAL (Perturbation A), and flipping 20% of R0→R1 labels fired 2 CRITICAL (Perturbation C).

**Implication for retraining governance:** A silent shift in batch quality mix or remaining shelf-life distribution would not trigger the automatic retraining review process. The recommended remediation is adding `expiry_remaining_ratio` to `TRACK_3A_DRIFT_FEATURES` and `quality_grade` to `CATEGORICAL_DRIFT_FEATURES` in a future monitoring update (outside M4 scope).

