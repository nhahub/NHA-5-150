"""
M5-T02: Before/After business case (two-lane).

Builds the business-case tables and report ONLY from the frozen M3 result files
(no model is run, no data is read, nothing is re-estimated):

    reports/M3/m3_t11_results_summary.json   (Lane 1 observed, Lane 2 simulated)
    reports/M3/m3_t09_results_summary.json   (how recommendations differ from practice)

Outputs:
    reports/tables/M5_T02_lane1_observed.csv
    reports/tables/M5_T02_lane2_simulated.csv
    reports/M5/M5_T02_Before_After_Business_Case.md

Hard rule (M3-T11): Lane 1 and Lane 2 are never summed, averaged or blended, and
no single combined headline percentage is produced anywhere.

Run from the repository root:  python scripts/M5_T02_build_business_case.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR, TABLES_DIR  # noqa: E402

T11 = json.loads((REPORTS_DIR / "M3" / "m3_t11_results_summary.json").read_text(encoding="utf-8"))
T09 = json.loads((REPORTS_DIR / "M3" / "m3_t09_results_summary.json").read_text(encoding="utf-8"))
OUT_MD = REPORTS_DIR / "M5" / "M5_T02_Before_After_Business_Case.md"
OUT_L1 = TABLES_DIR / "M5_T02_lane1_observed.csv"
OUT_L2 = TABLES_DIR / "M5_T02_lane2_simulated.csv"

LANE1_LABEL = "observed (historical data, followed vs not followed)"
LANE2_LABEL = "simulated / model-estimated, not observed"
OUTCOMES = [
    ("profit_per_unit", "Profit per initial unit ($)"),
    ("s", "Sell-through (share of units sold)"),
    ("waste_share", "Waste share (units wasted / initial units)"),
    ("profit", "Profit per batch ($)"),
]


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def lane1_table() -> pd.DataFrame:
    rows = []
    for key, tol_name in (("primary_tol_025", "primary (|actual-rec| <= 0.025)"), ("sensitivity_tol_050", "sensitivity (|actual-rec| <= 0.05)")):
        blk = T11["lane1"][key]
        for out_key, out_label in OUTCOMES:
            lo, hi = blk["ci95"][out_key]
            rows.append({
                "lane": "Lane 1", "evidence": LANE1_LABEL, "definition": tol_name,
                "outcome": out_label,
                "difference_followed_minus_not_followed": blk["estimates"][out_key],
                "ci95_low": lo, "ci95_high": hi,
                "verdict_on_profit_per_unit": blk["verdict"],
                "n_followed": blk["n_followed_included"], "n_not_followed": blk["n_not_followed_included"],
                "strata_included": f"{blk['n_included_strata']}/{blk['n_total_strata']}",
                "coverage_of_test_R1_pct": round(blk["coverage_share_pct"], 1),
            })
    return pd.DataFrame(rows)


def lane2_table() -> pd.DataFrame:
    l2 = T11["lane2"]
    rows = [{
        "lane": "Lane 2", "evidence": LANE2_LABEL, "group_type": "overall", "group": "all test R1 batches not already at the recommended depth",
        "n": l2["n_batches"], "mean_gain_per_unit": l2["mean_gain_unit"], "median_gain_per_unit": l2["median_gain_unit"],
        "mean_gain_per_batch": l2["mean_gain_batch"], "median_gain_per_batch": l2["median_gain_batch"],
    }]
    for r in sorted(l2["by_tier"], key=lambda r: ["Low", "Medium", "High", "Critical"].index(r["tier"])):
        rows.append({"lane": "Lane 2", "evidence": LANE2_LABEL, "group_type": "recommended tier", "group": r["tier"], "n": r["n"],
                     "mean_gain_per_unit": r["mean_gain_unit"], "median_gain_per_unit": r["median_gain_unit"],
                     "mean_gain_per_batch": r["mean_gain_batch"], "median_gain_per_batch": None})
    for r in l2["by_flat_curve"]:
        rows.append({"lane": "Lane 2", "evidence": LANE2_LABEL, "group_type": "profit-curve shape",
                     "group": "flat curve (neighbouring depths nearly equal)" if r["flat_curve"] else "clear peak", "n": r["n"],
                     "mean_gain_per_unit": r["mean_gain_unit"], "median_gain_per_unit": r["median_gain_unit"],
                     "mean_gain_per_batch": r["mean_gain_batch"], "median_gain_per_batch": None})
    terc = {1: "shortest remaining life", 2: "middle", 3: "longest remaining life"}
    for r in l2["by_exp_terc_and_grade"]:
        rows.append({"lane": "Lane 2", "evidence": LANE2_LABEL, "group_type": "remaining-life tercile x grade",
                     "group": f"{terc[r['exp_terc']]}, grade {r['grade_grp']}", "n": r["n"],
                     "mean_gain_per_unit": r["mean_gain_unit"], "median_gain_per_unit": r["median_gain_unit"],
                     "mean_gain_per_batch": r["mean_gain_batch"], "median_gain_per_batch": None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def usd(x: float, d: int = 2) -> str:
    return f"{'-' if x < 0 else '+'}${abs(x):,.{d}f}"


def num(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}"


def build_report(l1: pd.DataFrame, l2: pd.DataFrame) -> str:
    integ = T11["integrity"]
    p = T11["lane1"]["primary_tol_025"]
    s = T11["lane1"]["sensitivity_tol_050"]
    l2d = T11["lane2"]
    err = l2d["model_error_at_actual_depth"]
    td = T09["test_r1_descriptive"]
    r1_share = 100.0 - integ["test_r0_share_pct"]

    def row(blk, key, label, money=True):
        lo, hi = blk["ci95"][key]
        f = (lambda v: usd(v, 2)) if money else (lambda v: num(v, 3))
        return f"| {label} | {f(blk['estimates'][key])} | [{f(lo)}, {f(hi)}] |"

    lane1_rows = "\n".join([
        row(p, "profit_per_unit", "Profit per initial unit"),
        row(p, "profit", "Profit per batch"),
        row(p, "s", "Sell-through (share of units sold)", money=False),
        row(p, "waste_share", "Waste share (units wasted / initial units)", money=False),
    ])
    sens_line = row(s, "profit_per_unit", "Profit per initial unit (looser 5-point definition)")

    tier_rows = "\n".join(
        f"| {r['tier']} | {r['n']:,} | {usd(r['mean_gain_unit'])} | {usd(r['median_gain_unit'])} | {usd(r['mean_gain_batch'])} |"
        for r in sorted(l2d["by_tier"], key=lambda r: ["Low", "Medium", "High", "Critical"].index(r["tier"]))
    )

    return f"""# M5-T02 Report: Before/After Business Case (Two-Lane)

**Task:** M5-T02 - Before/After business case
**Depends on:** M3-T13 (frozen models and the M3-T11 two-lane validation)
**Generated by:** `scripts/M5_T02_build_business_case.py` from `reports/M3/m3_t11_results_summary.json` and `m3_t09_results_summary.json`. No model was run and nothing was re-estimated, so every number below is traceable to an M3 file.
**Data:** synthetic. Every business figure is a simulated or historical-data estimate, not a real-store result.

> **Hard rule:** Lane 1 (observed evidence) and Lane 2 (simulated counterfactual) are shown separately, are never summed, averaged or blended, and this report contains **no single combined improvement percentage**.

---

## 1. Headline (two separate statements)

1. **Lane 1 - observed (primary): inconclusive, with a negative point estimate.** In the historical test data, the difference in profit (batches priced close to the recommendation minus comparable batches that were not) was **{usd(p['estimates']['profit_per_unit'])} per initial unit** (95% interval {usd(p['ci95']['profit_per_unit'][0])} to {usd(p['ci95']['profit_per_unit'][1])}, which includes $0). The data **do not support** the claim that following the recommendation raised observed profit.
2. **Lane 2 - simulated, not observed: the model predicts a gain, but cautiously.** The frozen profit model estimates the recommended depth would earn **{usd(l2d['mean_gain_unit'])} per unit** (**{usd(l2d['mean_gain_batch'], 0)} per batch**) more than the depth actually used. **{l2d['share_below_cv_mae_pct']:.1f}%** of these predicted gains are smaller than the model's own typical error (${l2d['cv_profit_unit_mae']:.2f} per unit), and the optimizer is grading its own predictions.

The two lanes cover different batches and answer different questions; the observed evidence does **not** corroborate the simulated gain.

## 2. Scope: what the optimizer addresses

| Group | Test batches | Share |
|---|---:|---:|
| Region R1 (recommendation available) | {integ['test_r1']:,} | {r1_share:.2f}% |
| Region R0 (more than 40% of shelf life left and grade A/B: no markdown, historical practice) | {integ['test_r0_excluded']:,} | {integ['test_r0_share_pct']:.2f}% |
| Total | {integ['test_total']:,} | 100% |

R0 is **outside the optimizer's scope** and is excluded from both lanes. The business case below therefore applies to about **{r1_share:.0f}%** of batches only.

## 3. Lane 1 - Observed evidence (primary)

**Before** = R1 batches that were *not* priced near the recommendation (historical practice). **After** = R1 batches priced within 2.5 percentage points of the recommendation. The comparison is made inside matched strata (remaining shelf life x grade group x spoilage-risk tercile); strata with fewer than 20 followed or 20 not-followed batches are excluded. Coverage: **{p['n_included_strata']}/{p['n_total_strata']} strata, {p['n_batches_included']:,} of {p['n_test_r1_total']:,} test R1 batches ({p['coverage_share_pct']:.1f}%)**; {p['n_followed_included']:,} followed and {p['n_not_followed_included']:,} not followed. Evidence type: **observed**.

| Outcome (followed minus not followed) | Difference | 95% interval (week-grouped bootstrap) |
|---|---:|---:|
{lane1_rows}

- **Verdict on profit: `{p['verdict']}`.** The interval for profit per unit contains $0. Looser definition (within 5 points, {s['n_followed_included']:,} followed): {sens_line.split('|')[2].strip()} with interval {sens_line.split('|')[3].strip()}, also `{s['verdict']}`.
- **Sell-through and waste are precisely estimated.** Followed batches sold about {abs(p['estimates']['s'])*100:.1f} percentage points fewer units and wasted {p['estimates']['waste_share']*100:.1f} points more. This is consistent with the recommendation being **shallower than historical practice** (mean recommended minus actual depth = {td['mean_signed_diff_rec_minus_act']:.3f}; only {td['within_025_of_actual_pct']:.1f}% of test R1 batches were already within 2.5 points): shallower discounts sell less and waste more.
- **Negative control:** {T11['lane1']['primary_tol_025']['negative_control']['n_permutations']} within-stratum permutations give a null centred near $0 (mean {usd(T11['lane1']['primary_tol_025']['negative_control']['null_mean'], 3)}, 95% range {usd(T11['lane1']['primary_tol_025']['negative_control']['null_p025'])} to {usd(T11['lane1']['primary_tol_025']['negative_control']['null_p975'])}). The real estimate falls outside it, but this check ignores week clustering and heavy profit tails, so it is a warning about residual selection, not a second verdict.

## 4. Lane 2 - Simulated / model-estimated, **not observed**

**Before** = the frozen profit model's prediction at the depth actually used (snapped to the nearest supported depth). **After** = its prediction at the optimizer's recommended depth. Batches: the {l2d['n_batches']:,} test R1 batches not already within 2.5 points of the recommendation. **Every figure here is a model estimate.**

| Quantity (simulated) | Value |
|---|---:|
| Mean gain per unit | {usd(l2d['mean_gain_unit'])} (95% interval {usd(l2d['ci95_mean_gain_unit'][0])} to {usd(l2d['ci95_mean_gain_unit'][1])}) |
| Median gain per unit | {usd(l2d['median_gain_unit'])} |
| Mean gain per batch | {usd(l2d['mean_gain_batch'])} (95% interval {usd(l2d['ci95_mean_gain_batch'][0])} to {usd(l2d['ci95_mean_gain_batch'][1])}) |
| Median gain per batch | {usd(l2d['median_gain_batch'])} |
| Share of gains smaller than the model's typical error (${l2d['cv_profit_unit_mae']:.2f}/unit) | {l2d['share_below_cv_mae_pct']:.1f}% |
| Model error at the depth actually used on these batches | MAE ${err['mae_profit_per_unit']:.2f}/unit, RMSE ${err['rmse_profit_per_unit']:.2f}/unit |

| Recommended tier | Batches | Mean gain/unit | Median gain/unit | Mean gain/batch |
|---|---:|---:|---:|---:|
{tier_rows}

**Why this is not proof:** (1) the gain is positive for 100% of batches *by construction*, since the optimizer picks the best predicted depth; (2) the optimizer is graded by the model that chose the depth, which tends to look favourable; (3) {td['flat_curve_pct']:.1f}% of test R1 recommendations sit on flat profit curves where neighbouring depths predict almost the same profit; (4) most gains are below the model's own error. The breakdown by remaining shelf life and grade is in `reports/tables/M5_T02_lane2_simulated.csv`.

## 5. What can and cannot be claimed

- **Can claim:** the optimizer is an advisory decision-support tool for R1 batches (about {r1_share:.0f}% of batches); the observed data support the direction that deeper discounts sell more units and waste less; R0 batches are out of scope; all profit figures are simulated or observational estimates on synthetic data.
- **Cannot claim:** a proven profit lift (Lane 1 is inconclusive with a negative point estimate); any single combined improvement percentage across lanes; any evidence about whether to discount at all (0% vs more than 0%); that Lane 2 confirms Lane 1.

## 6. Deviations from plan

- The plan described Lane 1 as "matched" evidence. In M3-T11 matched batches turned out to have identical depth by construction, so Lane 1 was reframed as **followed vs not followed within strata**. The business case uses that definition.
- Lane 2 reports **profit** gains only. Simulated revenue and waste effects are not stored in the M3-T11 summary and would need a fresh model run; they are not estimated here (listed as follow-up).
- No relative (percentage) improvement is given for either lane: the M3 summaries do not store the baseline group means needed for it, and a percentage would invite blending the lanes.

## 7. Limitations and future work

Observational data (hidden confounders cannot be excluded); Lane 1 covers {p['coverage_share_pct']:.1f}% of test R1 through {p['n_included_strata']}/{p['n_total_strata']} strata; heavy censoring at full sell-through; synthetic data, so results do not transfer directly to real stores. Future work: re-validate on real store data; a prospective A/B test of followed vs not-followed recommendations; simulated waste and revenue effects for Lane 2.

## 8. Sources

`reports/M3/M3_T11_Optimizer_Validation_Report.md`, `reports/M3/M3_T13_Optimizer_Validation_Report.md`, `reports/M3/m3_t11_results_summary.json`, `reports/M3/m3_t09_results_summary.json`, `Smart_Shelf_Project_Documentation.md` (risk register: keep the two lanes separate). Tables: `reports/tables/M5_T02_lane1_observed.csv`, `reports/tables/M5_T02_lane2_simulated.csv`.

*Advisory estimate. The observed-data backtest was inconclusive; see the validation report.*
"""


def main() -> None:
    l1, l2 = lane1_table(), lane2_table()
    for path in (OUT_L1, OUT_L2, OUT_MD):
        path.parent.mkdir(parents=True, exist_ok=True)
    l1.to_csv(OUT_L1, index=False)
    l2.to_csv(OUT_L2, index=False)
    OUT_MD.write_text(build_report(l1, l2), encoding="utf-8")
    print(f"Wrote {OUT_L1.name} ({len(l1)} rows), {OUT_L2.name} ({len(l2)} rows), {OUT_MD.name}")


if __name__ == "__main__":
    main()
