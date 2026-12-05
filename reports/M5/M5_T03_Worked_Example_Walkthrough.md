# M5-T03 Report: Worked Example Walkthrough

**Task:** M5-T03 — Worked example walkthrough (depends on M4-T03)
**Assignee:** Salma
**Branch:** `M5-T03-worked-example-walkthrough` (to be created from updated `main`)
**Status:** Done-when criteria met — see §1
**Batch walked through:** record **61556** — Crab, Seafood, STORE_036, Northeast, test split

> Advisory estimate. The observed-data backtest was inconclusive; see the validation report. All business-impact figures in this project are simulated estimates derived from synthetic data.

---

## 1. "Done when" — and how this task meets it

From the Project Task Board, M5-T03 is done when:

> *One representative batch is walked end-to-end — features → classifier prediction + confidence → SHAP → what-if scoring → optimizer recommendation → backtested outcome.*

| Criterion | Where it is met |
| :--- | :--- |
| One representative batch, end to end | §2 — record 61556, chosen because it is a test-set R1 batch with a frozen SHAP explanation (M3-T03), a frozen optimizer recommendation (M3-T09/M3-T10/M3-T12) and a known actual outcome |
| Features | §3 — raw features as recorded in `cleaned_dataset.csv` |
| Classifier prediction + confidence | §4 — Track 3A probability 42.35% (base rate 19.36%), confidence **Low** (`support_edge`) |
| SHAP | §5 — frozen M3-T03 SHAP values, re-verified: contributions sum to the logit difference exactly |
| What-if scoring | §6 — verified through the frozen optimizer outputs (recommended depth, second-best depth, margin, flat-curve flag, supported-depth count). The full per-depth curve was **not** recomputed here — see the honest limit in §8 |
| Optimizer recommendation & tier | §6 — 35% discount, tier **High**, from the frozen tier edges |
| Backtested outcome | §7 — actual discount 64% (recommendation **not** followed), all 256 units sold, 0 wasted, actual profit **−$494.08**, with the Lane 1 / Lane 2 labelling kept separate |

**No new modelling was done.** Nothing is re-fitted or re-thresholded. Every number below is either read from a frozen Milestone 3 artefact or re-derived from the real CSVs by `scripts/M5_T03_verify_walkthrough.py` (**31/31 checks passed**).

---

## 2. Why this batch is representative

Record 61556 is a **Crab** batch (Seafood) at **STORE_036** (Northeast), received and sold on **2024-12-28**, expiring **2024-12-30**. It is in the **test** split (after the 2024-08-07 cutoff), so no model was trained on it.

It is representative in four ways:

1. **High risk, but not extreme.** Predicted spoilage risk 42.35% — about double the typical batch (19.36%) — the kind of batch a store manager actually has to decide on.
2. **It is an R1 batch.** It sits in the region where markdowns have historical support, so the optimizer is allowed to recommend a discount. 69.06% of test batches are R0 and get no recommendation at all; this one is in the 30.94% that do.
3. **Its confidence is Low — the common case.** 84.12% of test recommendations are Low confidence. This batch is Low because of `support_edge`, not because of missing history (22 training rows for this product at this store — enough).
4. **Its recommendation was not followed — also the common case.** In the Lane 1 validation, 3,992 of 4,841 included test R1 batches did not follow their recommendation, against 849 that did. This batch shows what happens in that majority case.

It is also the **high-risk example already explained in M3-T03** (Example 1), so its SHAP explanation is a frozen, validated artefact — not something computed fresh for this task.

---

## 3. Step 1 — Features (what the system saw)

Raw values from `cleaned_dataset.csv`, record 61556:

| Feature | Value | Why it matters here |
| :--- | :--- | :--- |
| Product / category / store | Crab / Seafood / STORE_036, Northeast | Seafood, 2-day shelf life |
| Shelf life | 2 days; received 2024-12-28, expires 2024-12-30 | Very short window |
| Days until expiry | 0 | At inspection, expiry is today |
| Days since receipt | 0 | Just received |
| Expiry remaining ratio | 0.00 | No shelf life left |
| Storage temp / temp deviation | 5.6 °C / +5.6 | Warm storage |
| Temp abuse events | 2 | Repeated warm exposure |
| Distribution hours | 66.1 | Long transit |
| Handling score | 4 (of 10) | Poor handling |
| Packaging score | 5 (of 10) | Poor packaging |
| Base price / cost price | $16.07 / $7.72 | High margin if sold at full price |
| Initial quantity | 256 units | Large batch |
| Daily demand | 240 units/day | High demand for this product |
| Quality grade | C (ord 1) | Lowest grade |
| Spoilage sensitivity | 0.95 | Very sensitive to spoilage |
| Weekend / promoted | Yes / No | Saturday arrival, no promotion |
| Supplier score | 6 | Average supplier |

The picture before any model runs: a large, high-demand, very perishable batch, already at expiry, stored warm, handled and packaged poorly. That is exactly what the classifier picks up next.

---

## 4. Step 2 — Classifier prediction + confidence (Track 3A)

| Item | Value |
| :--- | :--- |
| Predicted spoilage probability | **42.35%** |
| Typical batch (base rate) | 19.36% |
| Difference | **+22.99 points** above typical |
| Model logit / base logit | −0.308 / −1.458 |
| Operating threshold 0.20 | Probability is above it → the classifier **predicts spoiled** |
| Actual outcome | `was_spoiled = 0` — the batch did **not** spoil |

**Read this honestly:** at the 0.20 threshold this batch is a **false positive** — flagged as spoiling, but it did not spoil. That is not a mistake in this task; it is what a 0.59-AUC classifier looks like on synthetic data, and the M3-T01 report says the same. The prediction is a risk signal, not a fact.

**Confidence: Low.** The recommendation carries confidence level **Low**, reason `support_edge`, with the global caveat: *"Advisory estimate. The observed-data backtest was inconclusive; see the validation report."* History is sufficient for this product at this store (22 training rows), so the Low rating comes from the support edge — the recommendation sits near the boundary of the depths with historical evidence — not from missing history.

---

## 5. Step 3 — SHAP explanation (why 42.35% and not 19.36%)

SHAP values are the frozen M3-T03 explanation for this exact record, re-verified here: the 17 grouped contributions sum to the logit difference **1.14964** (error < 10⁻⁹), and their probability points sum to **+23.00 pts**, exactly the gap between 42.35% and 19.36%.

**What pushed the risk up** (top 5):

| Driver | Effect |
| :--- | :--- |
| Packaging quality | **+6.48 pts** |
| Storage temperature deviation | **+5.92 pts** |
| Handling quality | **+4.22 pts** |
| Days until expiry | **+2.96 pts** |
| Distribution transit time | **+2.11 pts** |

**What pushed the risk down:**

| Driver | Effect |
| :--- | :--- |
| Days since receipt (just received) | −2.11 pts |
| Product category (Seafood) | −0.37 pts |
| Remaining shelf-life ratio | −0.26 pts |
| Initial quantity | −0.01 pts |

Plain reading, as in M3-T03: *"Predicted spoilage risk 42.4% (typical batch: 19.4%). Main drivers: packaging quality raises risk (+6.5 pts), storage temperature deviation raises risk (+5.9 pts), handling quality raises risk (+4.2 pts)."*

Note what the explanation says about the business: the three biggest drivers — packaging, temperature, handling — are all things the store and supplier control, not the product itself. The model is not saying "Crab spoils"; it is saying "this batch was stored warm, handled badly and packaged badly, on its last day."

---

## 6. Steps 4–5 — What-if scoring, optimizer recommendation & tier (Tracks 3B/3C)

| Item | Value |
| :--- | :--- |
| Region | **R1** (markdowns have historical support) |
| Recommended discount | **35%** |
| Tier | **High** (tier edges 0.15 / 0.25 / 0.35 — 35% is exactly edge 3) |
| Second-best depth | 40% |
| Predicted profit at recommendation | **+$389.15** per batch (**$1.52** per unit) |
| Margin over second-best | **$0.68** per unit (second-best: $0.84 per unit) |
| Supported depths | 9 of the grid |
| Flat curve? | **Yes** — margin $0.68 is below the frozen CV profit-per-unit MAE of $1.83, so the 35% vs 40% choice is within model error |
| Near tie? | Yes |
| Confidence | Low (`support_edge`) |

**How the recommendation was chosen (M3-T09):** each supported depth on the R1 grid {10%, 15%, …, 75%} is scored by predicted profit (Track 3B sell-through prediction × price, minus cost), and the depth with the highest predicted profit wins; exact ties go to the shallower depth. Here 35% beat 40% by $0.68 per unit — a real win, but a small one: the flat-curve flag says the model itself cannot confidently tell 35% from 40% apart.

**Price check:** at 35% off, the selling price would be $16.07 × (1 − 0.35) = **$10.45**, comfortably above the $7.72 cost. At the recommended depth, every unit sold makes money; the only question is how many units sell — and that is a simulated estimate, not an observed fact.

**What-if scoring, stated precisely:** the *result* of the what-if scoring (recommended depth, second-best, margin, flat-curve flag, supported count) is verified above from the frozen optimizer output. The full per-depth curve — predicted sell-through `s_hat` at each of the 14 depths — was **not** recomputed in this task, because that needs the Track 3B model file (`track_3b_regressor.joblib`) loaded, and loading model binaries needs the author's explicit yes (see §8). The Simulator Mode from M4-T03 (`src/m3_t14_pipeline.py: simulate()`) can replay this exact batch and show that curve live once that decision is made.

---

## 7. Step 6 — Backtested outcome (what actually happened)

The store did **not** follow the recommendation.

| Item | Actual | Recommended |
| :--- | :--- | :--- |
| Discount applied | **64%** | 35% |
| Difference | \|0.64 − 0.35\| = 0.29 — far above the 0.025 "followed" tolerance | — |
| Selling price | **$5.79** | $10.45 |
| Units sold / wasted | **256 / 0** (everything sold, nothing wasted) | — |
| Was spoiled | 0 | predicted spoiled at 0.20 |
| Revenue | **$1,482.24** | — |
| Profit | **−$494.08** (−33.3% margin) | +$389.15 predicted (simulated) |

Every figure is re-derived in the verification script: selling price = $16.07 × (1 − 0.64) = $5.79; revenue = $5.79 × 256 = $1,482.24; profit = $1,482.24 − $7.72 × 256 = −$494.08; sold + wasted = 256 = initial quantity.

**The lesson of this batch, in one sentence:** the store solved the waste problem by discounting so deeply that it sold the batch below cost — zero waste, but a $494 loss.

The recommendation would have priced the batch at $10.45, above cost. But — and this matters — **we cannot claim the batch would have sold all 256 units at 35% off.** Sell-through at 35% is a simulated model estimate, not an observed fact, and the Lane 1 observed backtest for the whole project is **inconclusive** (−$1.44 per unit, 95% CI [−$3.24, +$0.37], covering zero). The Lane 2 simulated estimate is +$1.78 per unit over 5,289 batches. The two lanes are reported separately and never blended, exactly as M3-T11 requires.

What the batch *does* prove, on observed data alone: deep discounting clears stock but can destroy margin, and a 64% discount on a $16.07 item with a $7.72 cost guarantees a loss on every unit sold, whatever the sell-through. That is arithmetic, not modelling.

---

## 8. Limitations — stated, not hidden

1. **The full per-depth what-if curve was not recomputed.** It needs `track_3b_regressor.joblib` loaded. That file can run code when opened, so loading it needs the author's explicit yes. Everything else in this task is complete without it.
2. **The classifier was wrong about this batch** (false positive at the 0.20 threshold). The walkthrough keeps that visible instead of picking a batch the model got right.
3. **The counterfactual is simulated, not observed.** We know what happened at 64% off; what would have happened at 35% off is a model estimate. Lane 1 is inconclusive, so no causal claim is made.
4. **Flat curve / near tie.** The 35% vs 40% choice is within model error (margin $0.68 < CV MAE $1.83). A manager should treat the tier (High) as more solid than the exact depth.
5. **Confidence is Low** (`support_edge`). The recommendation is advisory, and the global caveat applies.
6. **Synthetic-data limits apply** (the ~0.59 AUC ceiling, the deterministic R0/R1 rule), as in every Milestone 3 report.

---

## 9. Files delivered

| File | Purpose |
| :--- | :--- |
| `notebooks/M5-T03.ipynb` | Executed notebook companion: every step of the walkthrough, run end-to-end with outputs saved and no errors |
| `scripts/M5_T03_verify_walkthrough.py` | Re-derives every number in this report from the frozen M3 artefacts + the real CSVs; **31/31 checks passed** |
| `reports/M5/m5_t03_walkthrough.json` | Machine-readable walkthrough (batch, features, prediction, SHAP, optimizer, outcome) |
| `reports/M5/m5_t03_verification.json` | Verification output: 31/31 checks passed |
| `reports/M5/M5_T03_Worked_Example_Walkthrough.md` | This report |

Run the checker from the repository root: `python scripts/M5_T03_verify_walkthrough.py` (expects **31/31**). It needs the gitignored real-data CSVs in `data/processed/` (supplied locally by the author — never committed); without them it fails loudly instead of inventing numbers.

### Sources

- `reports/M3/M3_T03_Explainability_Report.md`, `reports/M3/m3_t03_examples.json` — SHAP
- `reports/M3/M3_T09_Optimizer_Report.md`, `reports/M3/m3_t09_results_summary.json` — optimizer
- `reports/M3/M3_T10_Tier_Mapping_Report.md`, `models/track_3c_tier_edges.json` — tiers
- `reports/M3/M3_T11_Optimizer_Validation_Report.md`, `reports/M3/m3_t11_results_summary.json` — Lane 1 / Lane 2
- `reports/M3/M3_T12_Confidence_Propagation_Report.md` — confidence
- `reports/M4_T03_Simulator_Mode_Report.md`, `src/m3_t14_pipeline.py` (`simulate()`) — Simulator replay
- `data/processed/cleaned_dataset.csv`, `track_3a_proba_test.csv`, `optimizer_recs_with_confidence_test.csv` — real test artefacts (gitignored, local only)
