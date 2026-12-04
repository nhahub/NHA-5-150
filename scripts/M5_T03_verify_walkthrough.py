"""
M5-T03: Verify the worked-example walkthrough for one representative batch.

The batch is record 61556 (Crab, Seafood, STORE_036, Northeast, test split) --
the high-risk example already explained with SHAP in M3-T03. This script
re-derives every number in the walkthrough from the frozen Milestone 3
artefacts that ARE in the repo plus the gitignored real-data CSVs the author
supplied locally (never committed):

  * data/processed/cleaned_dataset.csv        -- raw features + actual outcome
  * data/processed/track_3a_proba_test.csv    -- Track 3A test probabilities
  * data/processed/optimizer_recs_with_confidence_test.csv -- Track 3C recs
  * reports/M3/m3_t03_examples.json           -- frozen SHAP explanation
  * models/track_3c_tier_edges.json           -- frozen tier edges
  * models/track_3b_regressor.json            -- frozen flat-curve threshold
  * reports/M3/m3_t11_results_summary.json    -- Lane 1 / Lane 2 verdicts

It does NOT load any .joblib model file, so it cannot recompute the full
per-depth what-if profit curve (that needs track_3b_regressor.joblib). The
what-if step is therefore verified through the frozen optimizer outputs
(recommended depth, second-best depth, margin, flat-curve flag, supported
depth count) and the limitation is stated in the report, not hidden.

Run from the repository root:

    python scripts/M5_T03_verify_walkthrough.py

Writes reports/M5/m5_t03_walkthrough.json and
reports/M5/m5_t03_verification.json. Exits non-zero on any failure.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "M5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WALK_PATH = OUT_DIR / "m5_t03_walkthrough.json"
VERIFY_PATH = OUT_DIR / "m5_t03_verification.json"

RECORD_ID = 61556
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, tol):
    return a is not None and abs(float(a) - float(b)) <= tol


def logit(p):
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------- load inputs
clean = pd.read_csv(ROOT / "data" / "processed" / "cleaned_dataset.csv")
proba = pd.read_csv(ROOT / "data" / "processed" / "track_3a_proba_test.csv")
opt = pd.read_csv(
    ROOT / "data" / "processed" / "optimizer_recs_with_confidence_test.csv"
)
examples = json.loads((ROOT / "reports" / "M3" / "m3_t03_examples.json").read_text())
tier_meta = json.loads((ROOT / "models" / "track_3c_tier_edges.json").read_text())
reg3b = json.loads((ROOT / "models" / "track_3b_regressor.json").read_text())
lane = json.loads((ROOT / "reports" / "M3" / "m3_t11_results_summary.json").read_text())

row = clean[clean["record_id"] == RECORD_ID]
check("batch exists in cleaned_dataset.csv", len(row) == 1, f"rows={len(row)}")
row = row.iloc[0]
check("batch is in the test split", str(row["split"]) == "test", str(row["split"]))

ex = next(
    e for e in examples["examples"] if e["explanation"]["record_id"] == RECORD_ID
)
shap = ex["explanation"]
prow = proba[proba["record_id"] == RECORD_ID]
check("batch has a Track 3A test probability", len(prow) == 1)
proba_val = float(prow.iloc[0]["proba"])
check(
    "test proba matches frozen M3-T03 proba",
    close(proba_val, shap["predicted_proba"], 1e-12),
    f"{proba_val:.6f} vs {shap['predicted_proba']:.6f}",
)

# ------------------------------------------------------- step 2: prediction
check(
    "logit(proba) matches M3-T03 model logit",
    close(logit(proba_val), shap["model_logit"], 1e-9),
    f"{logit(proba_val):.6f} vs {shap['model_logit']:.6f}",
)
check(
    "proba is above the 0.20 operating threshold",
    proba_val > 0.20,
    f"proba={proba_val:.4f}",
)
pred_spoiled_020 = proba_val >= 0.20
check(
    "at 0.20 the classifier predicts spoiled but the batch did not spoil",
    pred_spoiled_020 and int(row["was_spoiled"]) == 0,
    "false positive at 0.20 -- stated, not hidden",
)

# ------------------------------------------------------------ step 3: SHAP
grouped = shap["grouped_contributions"]
sum_logit = float(sum(g["log_odds_contrib"] for g in grouped))
check(
    "SHAP contributions sum to the logit difference",
    close(sum_logit, shap["logit_diff"], 1e-9),
    f"sum={sum_logit:.12f} diff={shap['logit_diff']:.12f}",
)
check(
    "logit difference equals model logit minus base logit",
    close(shap["logit_diff"], shap["model_logit"] - shap["base_logit"], 1e-9),
)
sum_pts = float(sum(g["prob_pts_contrib"] for g in grouped))
expected_pts = (proba_val - shap["base_rate"]) * 100.0
check(
    "SHAP probability points sum to proba minus base rate",
    close(sum_pts, expected_pts, 0.05),
    f"sum={sum_pts:.2f} pts, expected={expected_pts:.2f} pts",
)
top = max(grouped, key=lambda g: g["log_odds_contrib"])
check(
    "top SHAP driver is packaging quality (+6.48 pts)",
    top["driver"] == "packaging_score" and close(top["prob_pts_contrib"], 6.48, 0.01),
    f"{top['driver']} {top['prob_pts_contrib']:.2f} pts",
)
check(
    "M3-T03 history flag is sufficient (22 rows)",
    shap["low_history_flag"] is False and shap["history_rows"] == 22,
    f"history_rows={shap['history_rows']}",
)

# ------------------------------------------------- step 4/5: what-if + optimizer
orec = opt[opt["record_id"] == RECORD_ID]
check("batch has a Track 3C optimizer recommendation", len(orec) == 1)
orec = orec.iloc[0]
check("optimizer region is R1", str(orec["region"]) == "R1")
check("optimizer status is recommended", str(orec["status"]) == "recommended")
rec_depth = float(orec["recommended_depth"])
check(
    "recommended depth 0.35 is on the R1 grid",
    rec_depth in {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.75},
    f"depth={rec_depth}",
)
edges = tier_meta["edges"]
tier = (
    "Low"
    if rec_depth <= edges["edge1"]
    else "Medium"
    if rec_depth <= edges["edge2"]
    else "High"
    if rec_depth <= edges["edge3"]
    else "Critical"
)
check(
    "tier from frozen edges matches the optimizer tier",
    tier == str(orec["tier"]),
    f"edges {edges['edge1']}/{edges['edge2']}/{edges['edge3']} -> {tier}",
)
flat_thr = float(reg3b["cv_scores"]["profit_unit_mae"])
margin = float(orec["margin_per_unit"])
check(
    "flat-curve flag matches margin vs frozen CV MAE",
    bool(orec["flat_curve"]) == (margin < flat_thr),
    f"margin={margin:.4f} < thr={flat_thr:.4f} -> flat={orec['flat_curve']}",
)
check(
    "confidence is Low with support_edge reason",
    str(orec["confidence_level"]) == "Low"
    and "support_edge" in str(orec["confidence_reasons"]),
    str(orec["confidence_reasons"]),
)
check(
    "global caveat is present on the recommendation",
    isinstance(orec["global_caveat"], str) and len(orec["global_caveat"]) > 0,
)
pred_profit = float(orec["predicted_profit_at_rec"])
pred_profit_u = float(orec["predicted_profit_per_unit_at_rec"])
check(
    "predicted batch profit equals per-unit profit x quantity",
    close(pred_profit, pred_profit_u * float(row["initial_quantity"]), 0.01),
    f"{pred_profit:.2f} vs {pred_profit_u:.4f} x {int(row['initial_quantity'])}",
)

# --------------------------------------------------- step 6: backtested outcome
check(
    "accounting identity holds: sold + wasted = initial quantity",
    int(row["units_sold"]) + int(row["units_wasted"]) == int(row["initial_quantity"]),
    f"{int(row['units_sold'])} + {int(row['units_wasted'])} = {int(row['initial_quantity'])}",
)
check(
    "selling price equals base price x (1 - actual discount)",
    close(float(row["selling_price"]), float(row["base_price"]) * (1 - float(row["discount_pct"])), 0.01),
    f"{row['selling_price']} vs {float(row['base_price']) * (1 - float(row['discount_pct'])):.4f}",
)
check(
    "revenue equals selling price x units sold",
    close(float(row["revenue"]), float(row["selling_price"]) * float(row["units_sold"]), 0.01),
    f"revenue={row['revenue']}",
)
check(
    "profit equals revenue minus cost x initial quantity",
    close(float(row["profit"]), float(row["revenue"]) - float(row["cost_price"]) * float(row["initial_quantity"]), 0.01),
    f"profit={row['profit']}",
)
followed = abs(float(row["discount_pct"]) - rec_depth) <= 0.025
check(
    "recommendation was NOT followed (|0.64 - 0.35| = 0.29 > 0.025)",
    followed is False,
    f"actual discount={float(row['discount_pct']):.2f}, recommended={rec_depth:.2f}",
)
check(
    "actual discount 64% is deeper than recommended 35%",
    float(row["discount_pct"]) > rec_depth,
)
check(
    "selling price is below cost price, so the batch lost money",
    float(row["selling_price"]) < float(row["cost_price"])
    and float(row["profit"]) < 0,
    f"price={row['selling_price']} < cost={row['cost_price']}, profit={row['profit']}",
)

# ------------------------------------------------------------- Lane 1 / Lane 2
check(
    "Lane 1 (observed) verdict is inconclusive in M3-T11",
    lane["lane1"]["primary_tol_025"]["verdict"] == "inconclusive",
    f"profit/unit={lane['lane1']['primary_tol_025']['estimates']['profit_per_unit']:.4f}",
)
check(
    "Lane 2 (simulated) mean gain/unit is +1.7838 in M3-T11",
    close(lane["lane2"]["mean_gain_unit"], 1.7838, 0.001),
    f"{lane['lane2']['mean_gain_unit']:.4f} over {lane['lane2']['n_batches']} batches",
)
check(
    "Lane 2: 70.1% of gains are below the CV MAE (flat-curve context)",
    close(lane["lane2"]["share_below_cv_mae_pct"], 70.09, 0.05),
    f"{lane['lane2']['share_below_cv_mae_pct']:.2f}%",
)

# ------------------------------------------------------------------- write out
walkthrough = {
    "task": "M5-T03",
    "record_id": RECORD_ID,
    "batch": {
        "product_id": str(row["product_id"]),
        "product_name": str(row["product_name"]),
        "category": str(row["category"]),
        "store_id": str(row["store_id"]),
        "region": str(row["region"]),
        "supplier_id": str(row["supplier_id"]),
        "transaction_date": str(row["transaction_date"]),
        "expiration_date": str(row["expiration_date"]),
        "receipt_date": str(row["receipt_date"]),
        "shelf_life_days": int(row["shelf_life_days"]),
        "split": str(row["split"]),
    },
    "features": {
        "days_until_expiry": int(row["days_until_expiry"]),
        "days_since_receipt": int(row["days_since_receipt"]),
        "temp_deviation": float(row["temp_deviation"]),
        "storage_temp": float(row["storage_temp"]),
        "temp_abuse_events": int(row["temp_abuse_events"]),
        "distribution_hours": float(row["distribution_hours"]),
        "handling_score": int(row["handling_score"]),
        "packaging_score": int(row["packaging_score"]),
        "base_price": float(row["base_price"]),
        "cost_price": float(row["cost_price"]),
        "initial_quantity": int(row["initial_quantity"]),
        "daily_demand": float(row["daily_demand"]),
        "demand_variability": float(row["demand_variability"]),
        "quality_grade": str(row["quality_grade"]),
        "quality_grade_ord": int(row["quality_grade_ord"]),
        "spoilage_sensitivity": float(row["spoilage_sensitivity"]),
        "is_weekend": int(row["is_weekend"]),
        "is_promoted": int(row["is_promoted"]),
        "supplier_score": int(row["supplier_score"]),
        "expiry_remaining_ratio": float(row["expiry_remaining_ratio"]),
    },
    "prediction": {
        "predicted_proba": proba_val,
        "base_rate": float(shap["base_rate"]),
        "model_logit": float(shap["model_logit"]),
        "base_logit": float(shap["base_logit"]),
        "threshold_020_predicted_spoiled": True,
        "was_spoiled": int(row["was_spoiled"]),
    },
    "shap": {
        "sum_logit_contrib": sum_logit,
        "logit_diff": float(shap["logit_diff"]),
        "sum_prob_pts": sum_pts,
        "top_push_up": [
            {"driver": g["driver"], "label": g["label"], "prob_pts": float(g["prob_pts_contrib"])}
            for g in shap["top_push_up"]
        ],
        "top_push_down": [
            {"driver": g["driver"], "label": g["label"], "prob_pts": float(g["prob_pts_contrib"])}
            for g in shap["top_push_down"]
        ],
        "history_rows": int(shap["history_rows"]),
        "low_history_flag": bool(shap["low_history_flag"]),
        "plain_text": ex["plain_text"],
    },
    "whatif_and_optimizer": {
        "region": str(orec["region"]),
        "status": str(orec["status"]),
        "recommended_depth": rec_depth,
        "second_best_depth": float(orec["second_best_depth"]),
        "margin_per_unit": margin,
        "flat_curve": bool(orec["flat_curve"]),
        "flat_curve_threshold_cv_profit_unit_mae": flat_thr,
        "n_supported_depths": int(orec["n_supported_depths"]),
        "tier": str(orec["tier"]),
        "tier_edges": edges,
        "predicted_profit_at_rec": pred_profit,
        "predicted_profit_per_unit_at_rec": pred_profit_u,
        "confidence_level": str(orec["confidence_level"]),
        "confidence_reasons": str(orec["confidence_reasons"]),
        "global_caveat": str(orec["global_caveat"]),
        "note": "Full per-depth what-if curve (s_hat at each of 0.10..0.75) was NOT recomputed here: it needs track_3b_regressor.joblib. Verified instead through the frozen optimizer outputs above.",
    },
    "backtested_outcome": {
        "markdown_applied": int(row["markdown_applied"]),
        "actual_discount_pct": float(row["discount_pct"]),
        "followed_recommendation_tol_025": False,
        "selling_price": float(row["selling_price"]),
        "units_sold": int(row["units_sold"]),
        "units_wasted": int(row["units_wasted"]),
        "waste_pct": float(row["waste_pct"]),
        "revenue": float(row["revenue"]),
        "profit": float(row["profit"]),
        "profit_margin_pct": float(row["profit_margin_pct"]),
        "was_spoiled": int(row["was_spoiled"]),
        "lane1_verdict": lane["lane1"]["primary_tol_025"]["verdict"],
        "lane1_profit_per_unit": float(lane["lane1"]["primary_tol_025"]["estimates"]["profit_per_unit"]),
        "lane2_profit_per_unit_simulated": float(lane["lane2"]["mean_gain_unit"]),
        "lane2_n_batches": int(lane["lane2"]["n_batches"]),
        "lane2_share_below_cv_mae_pct": float(lane["lane2"]["share_below_cv_mae_pct"]),
    },
}

WALK_PATH.write_text(json.dumps(walkthrough, indent=2), encoding="utf-8")
n_pass = sum(1 for c in checks if c["pass"])
result = {
    "task": "M5-T03",
    "record_id": RECORD_ID,
    "checks_passed": n_pass,
    "checks_total": len(checks),
    "all_passed": n_pass == len(checks),
    "checks": checks,
}
VERIFY_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(f"\n{n_pass}/{len(checks)} checks passed")
print(f"Wrote {WALK_PATH.relative_to(ROOT)}")
print(f"Wrote {VERIFY_PATH.relative_to(ROOT)}")
sys.exit(0 if n_pass == len(checks) else 1)
