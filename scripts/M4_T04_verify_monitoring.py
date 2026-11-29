"""
M4-T04: Verify the model monitoring & alerting module (src/m4_t04_monitoring.py).

The monitoring layer must be testable on any team machine, including one
without the gitignored data CSVs and model .joblib files. This script
therefore verifies, on synthetic windows with known properties plus the
frozen Milestone 3 summary JSONs that ARE in the repo:

  1. The frozen baselines load from reports/M3/*.json and match the values
     published in the M3-T13 Model Evaluation Report.
  2. The CRITICAL limits for Track 3B are exactly the pre-registered
     Rule T1 limits from M3-T07 (not re-invented numbers).
  3. PSI / KS / TVD behave correctly: ~0 for identical distributions and
     large for shifted ones.
  4. The hand-rolled ROC-AUC and the Track 3A / 3B metric functions give
     the known-correct answers on constructed examples.
  5. The alert rules fire at the intended severity (e.g. an R1 RMSE of
     0.16 breaches Rule T1 -> CRITICAL; 0.14 -> WARN; 0.128 -> OK).
  6. Business estimates are labelled per lane and are never blended
     (combined_total is None).
  7. End-to-end: a clean synthetic window reports OK, a shifted window
     reports CRITICAL, and re-running gives identical results.

Run from the repository root:

    python scripts/M4_T04_verify_monitoring.py

Writes reports/M4/m4_t04_verification.json and the machine-readable
threshold file reports/M4/m4_t04_thresholds.json (via export_thresholds).
Exits non-zero on any failure.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR  # noqa: E402
from src import m4_t04_monitoring as mon  # noqa: E402

OUT_PATH = REPORTS_DIR / "M4" / "m4_t04_verification.json"
checks = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, tol) -> bool:
    return a is not None and abs(float(a) - float(b)) <= tol


def make_window(rng, n=2000, shift=0.0, proba_mean=0.228, low_conf_share=0.84, r0_share=0.69):
    """Synthetic monitoring window with the module's column contract."""
    df = pd.DataFrame({
        "days_until_expiry": rng.normal(5, 2, n) + shift,
        "days_since_receipt": rng.normal(3, 1.5, n),
        "temp_abuse_events": rng.poisson(1.0, n).astype(float),
        "base_price": rng.normal(8, 3, n),
        "daily_demand": rng.normal(20, 5, n),
        "temp_deviation": rng.normal(1.5, 0.7, n),
        "distribution_hours": rng.normal(12, 4, n),
        "handling_score": rng.normal(0.7, 0.15, n),
        "packaging_score": rng.normal(0.7, 0.15, n),
        "initial_quantity": rng.normal(50, 15, n),
        "discount_pct": rng.uniform(0.1, 0.75, n),
        "sales_velocity": rng.normal(60, 15, n),
        "store_md_freq_hist": rng.normal(0.31, 0.02, n),
        "cost_price": rng.normal(4, 1.5, n),
        "demand_variability": rng.normal(0.3, 0.1, n),
        "spoilage_sensitivity": rng.normal(0.5, 0.15, n),
        "sell_through_risk": rng.normal(1.2, 0.4, n),
        "category": rng.choice(["Bakery", "Dairy", "Meat"], n),
        "quality_grade": rng.choice(["A", "B", "C"], n),
        "region": rng.choice(["Midwest", "West"], n),
        "product_name": rng.choice(["Fresh Milk", "Cheddar"], n),
        "store_id": rng.choice(["STORE_001", "STORE_002"], n),
        "spoil_proba": np.clip(rng.normal(proba_mean, 0.05, n), 0.01, 0.99),
        "is_r1": rng.random(n) > r0_share,
        "confidence_level": np.where(rng.random(n) < low_conf_share, "Low", "Moderate"),
    })
    return df


VALID = {
    "valid_categories": ["Bakery", "Dairy", "Meat"],
    "valid_products": ["Fresh Milk", "Cheddar"],
    "valid_stores": ["STORE_001", "STORE_002"],
    "valid_regions": ["Midwest", "West"],
    "valid_quality_grades": ["A", "B", "C"],
}


def main() -> int:
    rng = np.random.default_rng(42)

    # 1) frozen baselines come from the repo JSONs and match M3-T13
    base = mon.load_baselines()
    check("Baselines loaded from repo JSONs (not fallbacks)",
          base["_origin"]["track_3a"].startswith("reports/M3") and base["_origin"]["track_3b_r1"].startswith("reports/M3"),
          str(base["_origin"]))
    check("Track 3A test baselines match M3-T13",
          close(base["track_3a"]["brier"], 0.15641, 1e-4) and close(base["track_3a"]["log_loss"], 0.48988, 1e-4)
          and close(base["track_3a"]["roc_auc"], 0.5899, 1e-3) and close(base["track_3a"]["ece"], 0.00579, 1e-4),
          str(base["track_3a"]))
    check("Track 3B test R1 baselines match M3-T13",
          close(base["track_3b_r1"]["s_rmse"], 0.12781, 1e-4) and close(base["track_3b_r1"]["s_r2"], 0.7419, 1e-3)
          and close(base["track_3b_r1"]["profit_unit_mae"], 1.73, 0.01),
          str(base["track_3b_r1"]))

    # 2) Rule T1 limits reused as CRITICAL limits, unchanged
    t = mon.THRESHOLDS["track_3b_r1"]
    check("Track 3B CRITICAL limits == pre-registered Rule T1 limits",
          t["s_rmse_critical_above"] == base["track_3b_r1"]["rule_t1_rmse_limit"]
          and t["s_r2_critical_below"] == base["track_3b_r1"]["rule_t1_r2_limit"]
          and close(t["s_rmse_critical_above"], 0.14912, 1e-4)
          and close(t["s_r2_critical_below"], 0.6594, 1e-4),
          f"rmse_limit={t['s_rmse_critical_above']}, r2_limit={t['s_r2_critical_below']}")

    # 3) drift statistics on known distributions
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    c = rng.normal(1.5, 1, 5000)
    psi_same, psi_shift = mon.population_stability_index(a, b), mon.population_stability_index(a, c)
    check("PSI ~ 0 for identical distributions", psi_same < 0.02, f"PSI={psi_same:.4f}")
    check("PSI > 0.25 (CRITICAL band) for a 1.5-sigma shift", psi_shift > 0.25, f"PSI={psi_shift:.4f}")
    d_same, _ = mon.ks_statistic(a, b)
    d_shift, p_shift = mon.ks_statistic(a, c)
    check("KS D small for identical, large + significant for shifted",
          d_same < 0.03 and d_shift > 0.10 and p_shift < 0.01, f"D_same={d_same:.3f}, D_shift={d_shift:.3f}")
    check("TVD = 0 for identical shares, = 1 for disjoint shares",
          mon.total_variation_distance({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}) == 0.0
          and mon.total_variation_distance({"A": 1.0}, {"B": 1.0}) == 1.0)

    # 4) metric functions on constructed examples with known answers
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    check("ROC-AUC: perfect ranking = 1.0, reversed = 0.0",
          mon.roc_auc_rank(y, [0.1, 0.2, 0.8, 0.9, 0.15, 0.7, 0.05, 0.6]) == 1.0
          and mon.roc_auc_rank(y, [0.9, 0.8, 0.2, 0.1, 0.85, 0.3, 0.95, 0.4]) == 0.0)
    perfect = mon.track_3a_metrics([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
    check("Track 3A metrics: perfect probabilities give Brier ~0 and log loss ~0",
          perfect["brier"] < 1e-9 and perfect["log_loss"] < 1e-9 and perfect["roc_auc"] == 1.0,
          str({k: round(v, 4) if isinstance(v, float) else v for k, v in perfect.items()}))
    m3b = mon.track_3b_metrics([0.2, 0.5, 0.9], [0.2, 0.5, 0.9])
    check("Track 3B metrics: perfect predictions give RMSE 0 and R^2 1",
          m3b["s_rmse"] == 0.0 and m3b["s_r2"] == 1.0, str(m3b))

    # 5) alert severities fire where intended
    for rmse, r2, expected in [(0.128, 0.74, "OK"), (0.14, 0.72, "WARN"), (0.16, 0.60, "CRITICAL")]:
        rep = mon.MonitoringReport(window_label="unit", n_rows=0)
        mon.evaluate_track_3b_performance(rep, {"s_rmse": rmse, "s_r2": r2, "profit_unit_mae": 1.7})
        got = [a.severity for a in rep.alerts if a.metric == "s_rmse"][0]
        check(f"Track 3B alert: RMSE {rmse} -> {expected}", got == expected, f"got {got}")
    rep = mon.MonitoringReport(window_label="unit", n_rows=0)
    mon.evaluate_track_3a_performance(
        rep, {"brier": 0.17, "log_loss": 0.49, "roc_auc": 0.59, "ece": 0.006,
              "observed_rate": 0.20}, base)
    got = [a.severity for a in rep.alerts if a.metric == "brier"][0]
    check("Track 3A alert: Brier 0.17 (test 0.15641) -> CRITICAL", got == "CRITICAL", f"got {got}")

    # 6) business estimates: labelled per lane, never blended
    biz = mon.label_business_estimates(lane1_profit_per_unit=-1.4421,
                                       lane2_profit_per_unit_simulated=1.7838)
    check("Business estimates keep Lane 1 / Lane 2 separate and unblended",
          biz["combined_total"] is None
          and "observed" in biz["lane1_observed_backtested"]["label"]
          and "simulated" in biz["lane2_simulated"]["label"]
          and biz["lane1_observed_backtested"]["profit_per_unit"] == -1.4421
          and biz["lane2_simulated"]["profit_per_unit"] == 1.7838)

    # 7) end-to-end windows
    reference = make_window(np.random.default_rng(7))
    clean = make_window(np.random.default_rng(7))  # same seed = same distribution, exactly
    rep_clean = mon.evaluate_window(clean, reference, window_label="clean",
                                    baselines=base, valid_values=VALID)
    check("Clean window (same distribution) reports OK",
          rep_clean.overall_status == "OK", f"status={rep_clean.overall_status}, "
          f"alerts={[(a.metric, a.severity) for a in rep_clean.alerts if a.severity != 'OK']}")

    shifted = make_window(np.random.default_rng(9), shift=4.0, proba_mean=0.32, low_conf_share=0.97)
    rep_shift = mon.evaluate_window(shifted, reference, window_label="shifted",
                                    baselines=base, valid_values=VALID)
    check("Shifted window reports CRITICAL",
          rep_shift.overall_status == "CRITICAL",
          f"status={rep_shift.overall_status}, critical={[a.metric for a in rep_shift.alerts if a.severity == 'CRITICAL']}")

    rep_again = mon.evaluate_window(shifted, reference, window_label="shifted",
                                    baselines=base, valid_values=VALID)
    check("Monitoring is deterministic on re-run",
          rep_again.overall_status == rep_shift.overall_status
          and len(rep_again.alerts) == len(rep_shift.alerts))

    unseen = clean.copy()
    unseen.loc[unseen.index[:30], "category"] = "Brand_New_Category"
    rep_unseen = mon.evaluate_window(unseen, reference, window_label="unseen",
                                     baselines=base, valid_values=VALID)
    un = [a for a in rep_unseen.alerts if a.metric == "unseen_values:category"]
    check("Unseen category is flagged (30/2000 rows = 1.5% -> CRITICAL)",
          len(un) == 1 and un[0].severity == "CRITICAL", str(un))

    # thresholds file export (deliverable of this task)
    out = mon.export_thresholds()
    payload = json.loads(Path(out).read_text(encoding="utf-8"))
    from src.mlflow_utils import to_repo_relative_path
    check("Thresholds JSON exported with baselines, thresholds and labelling rule",
          payload["task"] == "M4-T04" and "track_3b_r1" in payload["thresholds"]
          and payload["business_labelling"]["combined_total"] is None, to_repo_relative_path(out))

    n_fail = sum(1 for c in checks if not c["pass"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(
        {"task": "M4-T04", "n_checks": len(checks), "n_failed": n_fail, "checks": checks},
        indent=2), encoding="utf-8")
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed -> {OUT_PATH}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
