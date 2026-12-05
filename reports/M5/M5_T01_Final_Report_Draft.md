# M5-T01: Smart Shelf Final Report (Draft)

**Project:** Smart Shelf: Perishable Food Waste Reduction and Dynamic Markdown Optimizer
**Task:** M5-T01, Final Report draft
**Branch:** `M5-T01-final-report-draft`
**Prepared by:** Amira
**Status:** Draft for peer review

> **Evidence labels used throughout.** Every result is tagged so that measured and estimated evidence are never mixed:
> **[Observed]** measured on historical (synthetic) data without a model grading itself;
> **[Simulated]** estimated by a trained model, including a model scoring its own recommendation;
> **[Design]** a decision or rule fixed by the team, not a result.

---

## 1. Executive summary

Food retailers lose revenue when perishable goods spoil before they sell. Markdown decisions are usually made by staff observation, which means discounting too early (lost margin) or too late (lost product). Smart Shelf is an end-to-end decision-support system that (1) estimates the probability that an inventory batch will spoil, (2) learns how sell-through responds to discount depth, and (3) recommends the discount expected to maximise profit, shown to a store manager in a Streamlit dashboard with a confidence flag and a what-if simulator.

**What was built.** Three connected components, plus tracking and deployment:

| Component | Purpose | Final choice |
|---|---|---|
| Track 3A: spoilage classifier | Probability that a batch spoils | L2 logistic regression (C = 0.005) on a 90-feature compact set |
| Track 3B: revenue-response model | Sell-through as a function of discount depth | Monotone LightGBM (cross-entropy) trained on discounted rows (region R1) |
| Track 3C: discount optimizer | Picks the profit-maximising supported discount and maps it to a tier | Discrete search over 10% to 75% in 5-point steps; tiers Low / Medium / High / Critical |
| Streamlit dashboard | Manager View and Simulator Mode | Built on the M3-T14 inference pipeline |
| MLflow and monitoring | Experiment tracking, model registry, drift and alert plan | Local store, `@champion` registry, pre-registered alerts |

**Headline results.**

- **[Observed]** Spoilage is only weakly predictable from pre-sale data. Track 3A reaches a test ROC-AUC of 0.5899 against 0.5967 for the dataset's own `spoilage_risk` benchmark (98.9% of the benchmark's discrimination), with a test Brier score of 0.15641 and an expected calibration error of 0.00579. Calibration, not accuracy, is the headline metric.
- **[Observed]** Track 3B explains held-out sell-through inside the discounted region well (test RMSE 0.12781, R² 0.7419), and the learned direction is supported by three independent slope estimates (+0.22 to +0.29 sell-through per unit of discount depth).
- **[Observed]** Discounting in the data follows an exact rule (discount if expiry-remaining ratio is at most 0.40 or quality grade is C). So 69.06% of test batches (region R0) have no discount evidence at all, and the optimizer makes no recommendation for them.
- **[Observed]** The observed-data validation (Lane 1) is **inconclusive**: following the recommendation was associated with -$1.44 profit per unit, with a 95% interval of [-$3.24, +$0.37] that contains zero.
- **[Simulated]** The counterfactual validation (Lane 2) shows +$1.78 per unit, but 70.1% of these simulated gains are smaller than the regressor's own cross-validated error ($1.83 per unit). This is a model scoring its own recommendation and is **not** evidence of impact.

**Bottom line.** The system is an advisory decision-support tool whose design, leakage controls and uncertainty reporting are sound, but whose profit benefit is **not proven**. The dataset is synthetic, so no waste-reduction or revenue-recovery figure in this project is a measured real-world outcome.

---

## 2. Problem definition and objectives

**Problem.** Clearance decisions in food retail are often made by inspection or fixed rules. Two costly failure modes follow: *premature markdowns* (margin sacrificed on products that would have sold at full price) and *late markdowns* (the product expires unsold and is written off).

**Objectives.**

1. Build a calibrated spoilage-risk model and a revenue-response model, and combine them into a discount recommendation.
2. Keep every claim honest: calibration is the headline for Track 3A, and evidence measured on historical data is kept separate from model-estimated results.
3. Deliver a working dashboard, reproducible code, experiment tracking, documentation and a final presentation.

**Scope boundary.** The system recommends a single, one-time discount decision at the moment a batch is inspected. A multi-stage markdown trajectory (a small discount early, a deeper one later) is out of scope.

---

## 3. Dataset description

### 3.1 Source and size

The project uses the public Kaggle dataset **"Perishable Goods Management"** (`data/raw/perishable_goods_management.csv`).

| Property | Value |
|---|---|
| Rows (batch transactions) | 100,000 |
| Columns | 42 |
| Date range | January 2023 to December 2024 |
| Product categories | 10 (Dairy, Meat, Seafood, Produce, Bakery, Deli, Frozen Meals, Beverages, Pharmaceuticals, Ready-to-Eat) |
| Products / stores / regions / suppliers | 63 / 50 / 5 / 20 |
| Missing values | None |
| Spoiled batches (`was_spoiled = 1`) | 19,442 (baseline rate 19.44%) |

The file is a flat, denormalised table with one row per batch transaction (primary key `record_id`). Category, product, region, store and supplier appear as columns; `spoilage_sensitivity` is constant within each category, and every store belongs to exactly one region.

### 3.2 Column groups

| Group | Columns |
|---|---|
| Identifiers and dates | `record_id`, `transaction_date`, `expiration_date` |
| Product and quality | `product_name`, `category`, `shelf_life_days`, `spoilage_sensitivity`, `quality_grade` |
| Store and supply | `store_id`, `region`, `supplier_id`, `supplier_score` |
| Pricing and discount | `base_price`, `cost_price`, `selling_price`, `discount_pct`, `markdown_applied`, `is_promoted` |
| Quantities and outcomes | `initial_quantity`, `units_sold`, `units_wasted`, `waste_pct`, `revenue`, `waste_cost`, `profit`, `profit_margin_pct` |
| Expiry timing | `days_remaining_at_purchase`, `days_until_expiry` |
| Storage and handling | `storage_temp`, `temp_deviation`, `temp_abuse_events`, `distribution_hours`, `handling_score`, `packaging_score` |
| Demand | `daily_demand`, `demand_variability` |
| Label and benchmark | `was_spoiled` (target of Track 3A), `spoilage_risk` (benchmark only, never a feature) |

### 3.3 Integrity checks **[Observed]**

- `initial_quantity = units_sold + units_wasted` in 100% of rows (0 violations).
- `markdown_applied` equals `(discount_pct > 0)` in all rows; 30,651 rows (30.7%) carry a markdown. Discounts are either 0 or between 10% and 75% (66 distinct values); nothing exists between 0% and 10%.
- `revenue = units_sold x selling_price` and `waste_cost = units_wasted x cost_price` exactly, so profit can be rebuilt from sell-through, price and cost: `profit = initial_quantity x [s x selling_price - cost_price]`, where `s` is sell-through.
- Discount tiers in the data: none 69.3%, light (10% to 30%) 18.4%, medium (30% to 50%) 5.8%, deep (above 50%) 6.4%.

### 3.4 Train / test split **[Design]**

A time-ordered split is used so that no future information reaches the models: training rows are batches up to **2024-08-07** (80,042 rows, spoilage rate 19.35%); test rows are later batches (19,958 rows, spoilage rate 19.81%). Every transformer, scaler and support table is fitted on training rows only.

### 3.5 What the data shows about spoilage **[Observed]**

- **Quality grade is the clearest driver.** Spoilage is 15.25% for grade A, 20.59% for grade B and 25.89% for grade C (Cramer's V = 0.091).
- **Handling and packaging matter, modestly.** Higher `packaging_score` (Cohen's d = -0.224) and `handling_score` (d = -0.143) go with less spoilage; no numeric factor reaches a medium effect size.
- **Category has a statistically significant but negligible effect** (V = 0.039); **region, store and supplier show no signal** after multiple-testing correction.
- **Sell-through logic is not a spoilage predictor.** 58.9% of batches are flagged as unlikely to sell out before expiry, yet they spoil at 19.5% against 19.3% for the rest.
- **Stores already mark down slow stock** (37.2% of flagged batches are discounted against 21.2%), which creates reverse causality between discounts and outcomes and motivates the confounding work in Track 3B.

---

## 4. Synthetic-data limitation statement

**The dataset is synthetic.** The Kaggle data was generated, not exported from a real point-of-sale system. Consequently **every waste-reduction, revenue-recovery and profit figure in this project is a simulated estimate under stated assumptions, not a measured real-world outcome**, and results should not be assumed to transfer directly to real stores.

**Evidence that the data is synthetic and signal-limited [Observed]:**

1. 100,000 rows with 0% missing values and a pre-computed risk score are typical of rule-based or generative synthesis.
2. `was_spoiled` behaves like a random draw from the pre-computed `spoilage_risk` score: observed spoilage rises smoothly from 11.1% to 28.9% across risk deciles, and the benchmark's own test ROC-AUC is only 0.5967. This sets a structural ceiling of about 0.59 to 0.60 on what any model can achieve.
3. Discounting follows an exact deterministic rule. A propensity model for "discounted or not" reaches an AUC of 1.0000 with 100% extreme propensities, so there is no overlap between discounted and undiscounted batches. As a result the effect of "discount versus no discount" cannot be estimated from this data; only depth variation inside the discounted region (10% to 75%) is identifiable.
4. Several columns (`demand_variability`, `distribution_hours`, `supplier_score`) carry no measurable spoilage signal.

**Implications for how the results should be read.**

- Track 3A is judged on calibration, and the report states the discrimination ceiling openly.
- Discount-response estimates are valid only inside the supported range (10% to 75%) and only for region R1.
- Business figures are always labelled simulated, and observed and simulated evidence are never blended.
- A real deployment would require re-validation on noisier point-of-sale data, ideally with randomised price tests (see the Future Improvements section, M5-T04).

---

## 5. Data-leakage exclusion note

Several columns would let a model "see the answer" and were excluded or restricted. The rules below are enforced in code (feature-list checks raise an error if a forbidden column is passed) and in the inference snapshot.

| Column(s) | Treatment | Reason |
|---|---|---|
| `spoilage_risk` | **Excluded from all model features.** Used only as a benchmark. | Generated by the same process as the spoilage outcome; it also does not exist for a new batch in Simulator Mode. |
| `was_spoiled`, `units_sold`, `units_wasted`, `waste_pct`, `revenue`, `waste_cost`, `profit`, `profit_margin_pct` | Excluded from all features (outcomes). | Post-sale information. |
| `discount_pct`, `markdown_applied`, `selling_price` | **Excluded from Track 3A.** For Track 3B and the optimizer, `discount_pct` is the **only** discount input. | Track 3A predicts risk before any markdown decision; `selling_price` and `markdown_applied` are exact functions of `discount_pct`, so including them would give what-if scoring inconsistent rows. |
| Track 3B risk input | Track 3A's **out-of-fold** predicted probability, not `spoilage_risk`. | Leak-free, and computable for a hypothetical batch. Out-of-fold folds are time-blocked inside the training period. |
| Sales velocity, sell-through risk, store markdown frequency | Built from **strictly earlier** transactions only; no history stays empty (never 0). | A batch's own outcome never enters its own feature. |
| `spoilage_sensitivity` | Allowed as a pre-sale attribute, but only one of it and `category` is kept in linear models. | Verified: constant within each category, adds about +0.0013 test AUC beyond category. |
| `daily_demand`, `demand_variability`, `initial_quantity`, `temp_abuse_events`, `distribution_hours` | Allowed. | A pre-sale check found no information from sale outcomes in them (`initial_quantity` is the batch size, not a leak). |
| Inventory snapshot | 12 post-decision and outcome columns removed (`was_spoiled`, `spoilage_risk`, `units_sold`, `units_wasted`, `waste_pct`, `revenue`, `waste_cost`, `profit`, `profit_margin_pct`, `markdown_applied`, `discount_pct`, `selling_price`). | The dashboard input must contain only information available at decision time. |

**Verification [Observed].** Slow-loop recalculation and leakage tests were run for each engineered feature: changing a batch's own outcome never changes its own feature value, while later batches do change (so the tests are sensitive). All scalers and support tables are fitted on training rows only.

---

## 6. Methodology and results

### 6.1 Milestone 1: data audit, preprocessing and EDA

- Verified the dataset against the actual file and corrected assumed column names.
- Built a scikit-learn `ColumnTransformer` (178 features: log-scaled, standardised, one-hot and binary/cyclical) with a strict chronological split.
- Confirmed discount integrity (see 3.3), cleared `spoilage_sensitivity` as a legitimate feature, and produced static and interactive EDA figures and the Milestone 1 EDA report.

### 6.2 Milestone 2: statistical analysis and feature engineering

- Tested 24 spoilage drivers with Holm and Bonferroni correction (see 3.5).
- Engineered features: remaining shelf-life ratio, past-only sales velocity, sell-through risk, discount and markdown history flags, quality and handling signals, and store-level historical markdown frequency.
- **Sales velocity coverage [Observed]:** 25.42% of rows use the product's own 7-day window, 74.01% use the category-by-store fallback, and 0.58% (576 rows) have no history and are left empty.
- Consolidated all features into one reproducible dataset with named feature lists (Track 3A full: 180, compact: 90; Track 3B: 43), and built a time-blocked out-of-fold generator and a shared low-confidence support function.
- Set up MLflow experiment tracking early (three experiment namespaces, per-author run summaries committed to the repository).

### 6.3 Track 3A: spoilage classifier

**Selection.** Candidates (logistic regression, random forest, XGBoost, LightGBM, on full and compact feature sets) were compared by 5-fold time-blocked cross-validation on Brier score and log loss. An uncalibrated L2 logistic regression (C = 0.005) on the 90-feature compact set was chosen by a pre-registered parsimony rule: its cross-validated Brier score (0.15374) and log loss (0.48374) are within 0.00002 of tuned XGBoost, with no missing values to impute and exact, simple explanations. Calibration methods (Platt, isotonic) did not materially improve its Brier score or log loss.

**Test performance [Observed], N = 19,958:**

| Evaluator | Brier | Log loss | ROC-AUC | ECE |
|---|---|---|---|---|
| Track 3A (frozen) | 0.15641 | 0.48988 | 0.5899 | 0.00579 |
| Constant base rate | 0.15889 | 0.49785 | 0.5000 | 0.00462 |
| `spoilage_risk` benchmark | 0.15601 | 0.48853 | 0.5967 | 0.00392 |

**Reading the result.** Discrimination is capped near 0.59 to 0.60 by the data itself (see section 4). Recall is a threshold choice on the calibrated probability, not a measure of model quality: for example at a 0.20 threshold the model flags 41.15% of batches with recall 0.5076 and precision 0.2444.

**Explanations.** Because the model is linear, per-batch explanations are exact (log-odds contributions relative to the training mean, with floating-point error around 1e-16). The largest grouped drivers are `packaging_score`, `handling_score`, `days_since_receipt`, `days_until_expiry` and `temp_deviation`.

**Limited-history flag [Design].** A batch is flagged "limited history for this product at this store" when its product-by-store cell has fewer than 20 training rows (14.36% of test rows). This replaces the proposal's category-by-region-by-store key, which never triggered because all 500 cells had at least 129 training rows. Flagged and unflagged test rows show no measurable calibration difference, so the wording describes sparse data, not low model accuracy.

### 6.4 Track 3B: revenue-response model

**The key finding about discounts [Observed].** Across all training rows (and with 0 violations in the test rows), a batch is discounted if and only if its expiry-remaining ratio is at most 0.40 **or** its quality grade is C. This splits the data into two disjoint regions:

| Region | Rule | Train rows | Test rows | Discount evidence |
|---|---|---|---|---|
| R0 | ratio above 0.40 and grade not C | 55,567 (69.42%) | 13,782 (69.06%) | None (never discounted) |
| R1 | ratio at most 0.40 or grade C | 24,475 (30.58%) | 6,176 (30.94%) | Discounts 10% to 75% only (never 0%) |

**Consequences.** No batch can be compared at 0% versus a discount, so any such comparison is model extrapolation. Double Machine Learning was therefore **not pursued** (propensity AUC 1.0, 100% extreme propensities). The model is trained on R1 only, where depth variation is nearly random once controls are included (a pre-registered check passed: residual depth spread of 6.10 discount points, residual R² of -0.0704).

**Modelling choices [Design].** The model predicts bounded sell-through `s` (cross-entropy objective) with a monotone constraint in `discount_pct`, and derives profit with the exact accounting identity. Modelling sell-through instead of dollar profit removes the heavy profit tails (54.04% of R1 training batches lose money, with profit per unit ranging from -$316.80 to +$200.56). The risk input is Track 3A's out-of-fold probability; controls include expiry, quality grade, sales velocity, store markdown frequency and promotion.

**Performance [Observed].**

| Evaluation | Sell-through RMSE | R² | Profit per unit MAE |
|---|---|---|---|
| 5-fold time-blocked CV on R1 training rows (N = 24,475) | 0.12967 | 0.7094 | $1.8337 |
| Test R1 rows (N = 6,176, evaluated once) | 0.12781 | 0.7419 | $1.73 |
| Group-mean baseline (test) | 0.23502 | 0.1274 | n/a |

Both pre-registered test rules passed: the accuracy rule (RMSE and R² thresholds) and the shape rule (all 15 populated cells show a positive unconstrained partial slope, none significantly negative).

**Demand response [Observed].** Three independent estimates of the change in sell-through per unit of discount depth agree in direction: +0.2614 (cross-fitted, training R1), +0.2231 (model-implied) and +0.2911 (test R1 residual slope). The response is steepest at shallow depths (+0.51 for 10% to 30%) and flattens at deep discounts (+0.07 for 50% to 75%). A category elasticity table (10 categories by 14 depths) is provided; four categories (Dairy, Beverages, Pharmaceuticals, Frozen Meals) have limited depth coverage and are flagged.

### 6.5 Track 3C: discount optimizer and tiers

- For each R1 batch, the optimizer scores every supported depth (10% to 75% in 5-point steps) with Track 3B and recommends the depth with the highest predicted profit. It never extrapolates beyond the supported range, and R0 batches receive **no recommendation**.
- **Tiers [Design].** Recommended depths are grouped into Low / Medium / High / Critical using edges derived from the optimizer's own output distribution on training R1 data (edges at 15%, 25% and 35%, set at the 50th, 80th and 95th percentile of the depth distribution). Achieved shares on training R1: Low 55.64%, Medium 38.93%, High 5.39%, Critical 0.04%.
- **Flat curves [Observed].** About 97% of test R1 recommendations lie on flat profit curves, so for most batches the chosen depth matters little in predicted profit.

### 6.6 Two-lane validation of the optimizer

The two lanes are reported separately and **never added, averaged or blended**.

**Lane 1: observed evidence (no model grades itself) [Observed].** Test R1 batches whose actual discount was within 2.5 points of the recommendation ("followed") are compared with those that were not, within strata of expiry ratio, grade group and risk tercile. Eight of 15 strata have enough batches (4,841 batches: 849 followed, 3,992 not followed).

| Outcome (followed minus not followed) | Estimate | 95% week-grouped bootstrap CI |
|---|---|---|
| Profit per initial unit | -$1.4421 | [-$3.2437, +$0.3666] |
| Sell-through | -0.1169 | [-0.1353, -0.0976] |
| Waste share | +0.1169 | [+0.0976, +0.1353] |

**Verdict: inconclusive.** The interval for profit contains zero, and the point estimate is negative. A looser matching tolerance (5 points) gives the same picture (-$1.2846, CI [-$2.4503, +$0.2602]). The sell-through and waste differences are precisely estimated and consistent with the positive demand slope: shallower discounts sell fewer units and leave more waste.

**Lane 2: simulated counterfactual (model-estimated, not observed) [Simulated].** On 5,289 test R1 batches where the actual depth differed from the recommendation, the frozen regressor predicts +$1.7838 per unit (95% CI [+$1.6850, +$1.8705]) at the recommended depth versus the actual depth. This is positive by construction of the search. **70.1% of these gains are smaller than the regressor's cross-validated profit MAE ($1.8337 per unit)**, and on the same batches the regressor's own error at the actual depth is MAE $1.60 and RMSE $5.97 per unit.

**What can and cannot be claimed.**

| Can claim | Cannot claim |
|---|---|
| The optimizer is an advisory tool for R1 batches (30.94% of test). | Proven profit lift (Lane 1 is inconclusive with a negative point estimate). |
| The positive demand response to discount depth inside R1 is supported by observed data. | Any combined percentage that merges Lane 1 and Lane 2. |
| R0 (69.06% of test) is outside the optimizer's scope. | Any evidence on whether to discount at all (0% versus above 0%). |

### 6.7 Confidence propagation

Each recommendation carries a confidence level using a weakest-link rule across the Track 3A support flag, the Track 3B support checks and the depth-support edge. Levels are **Moderate**, **Low**, and **No recommendation** (R0); there is deliberately **no High level**, because Lane 1 was inconclusive and most simulated gains sit below the regressor's error. Among R1 recommendations in the test data, 84.12% are Low and 15.88% are Moderate. Every output also carries a global caveat: *"Advisory estimate. The observed-data backtest was inconclusive; see the validation report."*

### 6.8 Inference pipeline (M3-T14)

`src/m3_t14_pipeline.py` provides an end-to-end pipeline that takes raw batch rows and returns risk, tier, recommended depth and confidence.

- **Input contract [Design].** Five required fields (category, days until expiry, initial quantity, base price, cost price); 19 optional fields default to training-only category medians or modes. Impossible values raise an error; unknown products or stores get category defaults and Low confidence; if more than half the optional fields (or any of five key fields) are defaulted, confidence is forced to Low.
- **Parity [Observed].** On 1,000 random test rows and on the dashboard snapshot, region, tier, confidence and recommended depth match the stored results 100%; the largest spoilage-probability difference is 3.61e-07 (caused by 6-significant-digit rounding in the stored model-ready file, documented as a deviation).
- **Inventory snapshot.** The latest test date with at least 100 batches is **2024-12-31 (145 batches: 38 in R1 and 107 in R0)**. Among the 38 R1 batches, tiers are Low 24, Medium 12, High 2; confidence is Low 29 and Moderate 9.

### 6.9 Milestone 4: dashboard, MLOps and monitoring

- **Model registry (M4-T01).** The frozen Track 3A and Track 3B models are registered as Version 1 with the `@champion` alias in the local MLflow registry, with SHA-256 hashes, feature-list hashes and the M3 metrics.
- **Dashboard (M4-T02, M4-T03).** See section 7.
- **Monitoring and alerting (M4-T04).** Pre-registered drift checks (PSI, KS, TVD), coverage checks and delayed-performance alerts, with business estimates strictly labelled as Lane 1 (observed) or Lane 2 (simulated).
- **MLOps, deployment and retraining (M4-T05).** MLOps report, deployment guide (a 14-file runtime bundle of 69.54 MB, with a clean-clone verification), monitoring setup and retraining strategy with gates, plus a claims check and a metric audit.

---

## 7. Dashboard

The Streamlit dashboard (`python -m streamlit run app.py`) is built on the M3-T14 pipeline and has two views.

**Manager View.** For the 2024-12-31 inventory snapshot (145 batches) it shows, per batch, current inventory, a relative spoilage-risk band (Lower / Typical / Elevated / Highest), the optimizer's recommended discount level, and a confidence flag (Moderate / Low / No recommendation) that is visibly distinguished from the other columns. Batches in region R0 are shown as "No recommendation" rather than being given a discount. The global caveat and a note that all value figures are simulated estimates are always visible.

![Manager View: top of the inventory table](../figures/m4/manager_view_table_top.png)

![Manager View: how to read the table](../figures/m4/manager_view_how_to_read.png)

**Simulator Mode.** The user enters a hypothetical batch and sees the spoilage probability, the predicted outcome at each of the 14 candidate depths (10% to 75%), the optimizer's recommendation with its tier, and the confidence message, including reasons when inputs were defaulted. Every result is labelled as a simulated estimate.

![Simulator Mode: what-if profit curve for a batch with a recommendation (R1)](../figures/m4/simulator_r1_profit_curve.png)

![Simulator Mode: a batch with no recommendation (R0)](../figures/m4/simulator_r0_no_recommendation.png)

**Design principles [Design].** Decision first, detail on demand; every recommendation explained by its top factors; uncertainty always visible; plain language; tier colours always paired with text or icons.

---

## 8. Business and environmental implications

### 8.1 Business implications

**What the evidence supports.**

| Statement | Evidence label | Source |
|---|---|---|
| Discounting is already common (30.7% of batches), and discounted regions are loss-making: 54.04% of R1 training batches lose money, against a 16.8% loss share in R0. | [Observed] | M1-T02, M3-T05 |
| Inside R1, deeper discounts sell more units (positive slope in three independent estimates). | [Observed] | M3-T05, T06, T07 |
| Following the optimizer's recommendation was **not** shown to raise observed profit (-$1.44 per unit, interval includes zero). | [Observed] | M3-T11 |
| Model-estimated gain of +$1.78 per unit on batches where the optimizer disagrees with history, but 70.1% of that gain is below the model's own error. | [Simulated] | M3-T11 |
| The optimizer addresses only R1 batches: 30.94% of test batches and 38 of 145 (26.2%) snapshot batches. | [Observed] | M3-T05, T14 |

**What this means for a retailer.**

- The most credible value today is **better visibility**: a ranked, explained view of which batches are at risk, with a confidence flag that tells the manager when to trust the system less. Most recommendations (84.12% of R1) are Low confidence, so the manager stays firmly in the loop.
- Because about 97% of recommendations sit on flat profit curves, the chosen depth often changes predicted profit very little. The practical benefit lies in identifying the few batches where depth matters, not in fine-tuning every discount.
- The system should be introduced as an advisory tool and validated with a real pilot (point-of-sale data, ideally with randomised price tests) before any financial claim is made.
- Stakeholder needs: store managers need a clear decision with a reason and a warning when data is limited; finance and operations leaders need credible, honestly separated evidence; sustainability teams need waste reporting that is transparent about assumptions.
- **Safety guardrail.** Markdown recommendations must never be read as a reason to sell products past their safe life; the optimizer only chooses a price, not a sell-by date.

**No spoilage-reduction percentage or revenue-recovery figure is claimed in this draft.** The project did not produce one that survives its own validation: Lane 1 is inconclusive and Lane 2 is self-evaluated. The before/after business case (M5-T02) will present any such estimate with the two lanes kept separate.

### 8.2 Environmental implications

- **Why spoilage matters.** Food that spoils before it is sold wastes the water, energy, land and labour used to produce, store and transport it, and creates disposal burden. Reducing in-store spoilage is therefore environmentally relevant, and perishables with short shelf lives (fresh produce, dairy, meat, seafood, ready-to-eat) are where the effect would concentrate.
- **What the project measured.** Waste is measured as units wasted out of units received (`waste_pct`; mean 21.3% in batches flagged as unlikely to sell out and 24.4% in the rest, on this synthetic data). The project did **not** build an environmental model: no emissions, water or energy figures are estimated, and none are claimed.
- **Direction of the evidence [Observed].** Inside R1, deeper discounts sell more units, which means fewer units wasted. This supports the *direction* of the environmental benefit of timely markdowns.
- **An important tension.** The optimizer maximises predicted **profit**, not waste reduction. In Lane 1, batches that followed the recommendation sold fewer units and had a higher waste share (+0.117); the validation report reads this as shallower discounts selling fewer units and leaving more waste. This suggests the profit-optimal discount is not necessarily the waste-minimising one. If environmental impact is a goal, the objective would need a waste-aware term (for example an explicit cost for wasted units), which is listed as a possible future improvement.
- **Transferability.** Because the data is synthetic, any environmental benefit is **potential, not demonstrated**, and must be verified in a real deployment.

---

## 9. Limitations and deviations from the proposal

**Limitations.**

1. Synthetic data: results are simulated, discrimination is capped near AUC 0.59 to 0.60, and findings may not transfer to real stores.
2. No 0% versus discounted overlap: 69.06% of test batches (R0) have no discount evidence, so the system cannot advise on them.
3. Observational depth variation in R1: unobserved confounding cannot be fully excluded; causal estimates (Double Machine Learning) were not possible.
4. Heavy right-censoring at full sell-through (more than 54% at discounts of 50% or more), and four of ten categories have only shallow discount coverage.
5. Lane 1 covers a non-random subset (8 of 15 strata); Lane 2 is self-evaluated; Lane 1 is inconclusive.
6. A single one-time markdown decision is modelled; sequential markdown policies are out of scope.

**Main deviations from the original proposal (kept in the project documentation).**

| Proposal | What was done | Why |
|---|---|---|
| Tree-based Track 3A with TreeExplainer | Logistic regression with exact linear explanations | Matched tuned XGBoost within noise, simpler and fully explainable. |
| Low-confidence flag on category x region x store | Product x store, fewer than 20 training rows | The proposal's key never triggered. |
| Track 3B on the full dataset with DML | Trained on R1 only, sell-through target, DML not pursued | Discounting is rule-based with no overlap. |
| Candidate grid 0% to 50% | R1 only, 10% to 75% in 5-point steps; no recommendation for R0 | R0 has no discount evidence; support thins above 70%. |
| Lane 1 as a matched comparison | Followed versus not followed within strata | Matched batches have identical depth by construction. |
| Confidence levels including High | Moderate, Low, No recommendation only | No evidence supports a High level. |
| MLflow set up in Milestone 4 | Set up in Milestone 2 | Every Milestone 3 run is tracked from the start. |

---

## 10. Team contributions

Task ownership and per-member contributions are tracked on the team's Notion Project Task Board.

---
## 11. Related deliverables

This draft covers dataset description, the synthetic-data limitation, the leakage exclusion note and the business and environmental implications. The following are separate M5 tasks and are only referenced here: before/after business case (M5-T02), worked example walkthrough (M5-T03), future improvements section (M5-T04), final presentation and live demo (M5-T05).

**Reproducibility.** Setup and regeneration steps are in `README.md`; the full model and code manifest is in `reports/M3/M3_T13_Model_and_Code_Manifest.md`; the deployment guide is in `reports/M4/M4_T05_Deployment_Guide.md`. Data files and model binaries are not committed and are regenerated from the raw Kaggle file.

---

## Appendix A: figure-to-source map (for the "figures match logged runs" check)

| Figure in this report | Where to verify |
|---|---|
| 100,000 x 42; 10 / 63 / 50 / 5 / 20; baseline 19.44% | `reports/M1/`, `README.md` |
| Split: 80,042 train / 19,958 test; cutoff 2024-08-07 | `reports/M1/m1_t04_report_text.md` |
| Quality-grade spoilage 15.25 / 20.59 / 25.89%; V = 0.091 | `reports/M2/M2_T01_Spoilage_Drivers_Report.md`, `M2_T05_...md` |
| Velocity coverage 25.42 / 74.01 / 0.58% | `reports/M2/M2-T02_Feature_Summary.md` |
| Track 3A test Brier 0.15641, log loss 0.48988, AUC 0.5899, ECE 0.00579; benchmark AUC 0.5967 | `reports/M3/m3_t01_results_summary.json`, `M3_T13_Model_Evaluation_Report.md` |
| Track 3A CV Brier 0.15374, log loss 0.48374 | `reports/M3/m3_t01_results_summary.json` |
| R0 / R1 shares 69.06% / 30.94% (test); 69.42% / 30.58% (train) | `reports/M3/m3_t05_diagnostics_summary.json` |
| Track 3B CV RMSE 0.12967, test RMSE 0.12781, R² 0.7419 | `reports/M3/m3_t06_results_summary.json`, `m3_t07_results_summary.json` |
| Slopes +0.2614 / +0.2231 / +0.2911 | `reports/M3/` T05, T06, T07 summaries |
| Tier edges 0.15 / 0.25 / 0.35; training shares 55.64 / 38.93 / 5.39 / 0.04% | `models/track_3c_tier_edges.json` |
| Lane 1: -$1.4421, CI [-$3.2437, +$0.3666], 849 / 3,992, 8 of 15 strata | `reports/M3/m3_t11_results_summary.json` |
| Lane 2: +$1.7838, 5,289 batches, 70.1% below $1.8337 | `reports/M3/m3_t11_results_summary.json` |
| Confidence 84.12% Low / 15.88% Moderate | `reports/M3/m3_t12_results_summary.json` |
| Snapshot 145 = 38 R1 + 107 R0; tiers 24 / 12 / 2; confidence 29 / 9; parity 3.61e-07 | `reports/M3/m3_t14_results_summary.json` |
| 14-file, 69.54 MB bundle; `@champion` registry | `reports/M4/M4_T05_Deployment_Guide.md`, `m4_t05_registry_manifest.json` |

