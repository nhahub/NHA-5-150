"""
scripts/M4_T05_metric_audit.py - M4-T05 Metric Audit Against JSON Summaries & MLflow.

Verifies numbers quoted across M4_T05_MLOps_Report.md, M4_T05_Deployment_Guide.md,
M4_T05_Monitoring_Setup.md, and M4_T05_Retraining_Strategy.md against JSON summaries
and MLflow run metrics. Writes reports/M4/M4_T05_metric_audit.md.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlflow

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MLFLOW_TRACKING_URI, MODELS_DIR, REPORTS_DIR


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    m4_dir = REPORTS_DIR / "M4"
    m3_dir = REPORTS_DIR / "M3"

    t01 = _load_json(m3_dir / "m3_t01_results_summary.json")
    t05_add = _load_json(m3_dir / "m3_t05_addendum_summary.json")
    t07 = _load_json(m3_dir / "m3_t07_results_summary.json")
    t11 = _load_json(m3_dir / "m3_t11_results_summary.json")
    t12 = _load_json(m3_dir / "m3_t12_results_summary.json")
    t14 = _load_json(m3_dir / "m3_t14_results_summary.json")
    thr = _load_json(m4_dir / "m4_t04_thresholds.json")
    reg = _load_json(m4_dir / "m4_t05_registry_manifest.json")
    rbe = _load_json(MODELS_DIR / "track_3_risk_band_edges.json")

    mlops_md = (m4_dir / "M4_T05_MLOps_Report.md").read_text(encoding="utf-8")
    dep_md = (m4_dir / "M4_T05_Deployment_Guide.md").read_text(encoding="utf-8")
    mon_md = (m4_dir / "M4_T05_Monitoring_Setup.md").read_text(encoding="utf-8")
    ret_md = (m4_dir / "M4_T05_Retraining_Strategy.md").read_text(encoding="utf-8")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    c = mlflow.tracking.MlflowClient()
    n_3a = len(c.search_runs([c.get_experiment_by_name("smart-shelf-3a-spoilage-classifier").experiment_id], max_results=200))
    n_3b = len(c.search_runs([c.get_experiment_by_name("smart-shelf-3b-revenue-response").experiment_id], max_results=200))
    n_3c = len(c.search_runs([c.get_experiment_by_name("smart-shelf-3c-discount-optimizer").experiment_id], max_results=200))

    checks: List[Tuple[str, str, str, float, str, float, float, str]] = [
        ("MLflow 3A run count", mlops_md, "27", 27.0, "MLflow 3A store", float(n_3a), 1e-4, "exact integer"),
        ("MLflow 3B run count", mlops_md, "17", 17.0, "MLflow 3B store", float(n_3b), 1e-4, "exact integer"),
        ("MLflow 3C run count", mlops_md, "11", 11.0, "MLflow 3C store", float(n_3c), 1e-4, "exact integer"),
        ("3A Repro Brier", mlops_md, "0.1564074261", 0.1564074261, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3A"]["brier"], 1e-9, "10-dec display"),
        ("3A Repro Log Loss", mlops_md, "0.4898756746", 0.4898756746, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3A"]["log_loss"], 1e-9, "10-dec display"),
        ("3A Repro ROC-AUC", mlops_md, "0.5899190510", 0.5899190510, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3A"]["roc_auc"], 1e-9, "10-dec display"),
        ("3A Repro Max Proba Diff", mlops_md, "1.110e-16", 1.110e-16, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3A"]["max_abs_diff_vs_track_3a_proba_test"], 1e-18, "machine eps"),
        ("3B Repro s RMSE", mlops_md, "0.127812", 0.127812, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3B"]["s_rmse"], 1e-5, "6-dec display"),
        ("3B Repro s MAE", mlops_md, "0.108097", 0.108097, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3B"]["s_mae"], 1e-5, "6-dec display"),
        ("3B Repro s R2", mlops_md, "0.741931", 0.741931, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3B"]["s_r2"], 1e-5, "6-dec display"),
        ("3B Repro PU MAE", mlops_md, "$1.7340", 1.7340, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3B"]["profit_unit_mae"], 1e-4, "4-dec display"),
        ("3B Repro Max Diff vs T07", mlops_md, "0.000e+00", 0.0, "m4_t05_registry_manifest.json", reg["reproducibility_check"]["3B"]["max_abs_diff_vs_m3_t07_json"], 1e-12, "exact"),
        ("Risk Band P50", mlops_md, "0.18836", 0.18836, "track_3_risk_band_edges.json", rbe["edges"]["p50"], 1e-5, "5-dec display"),
        ("Risk Band P80", mlops_md, "0.23486", 0.23486, "track_3_risk_band_edges.json", rbe["edges"]["p80"], 1e-5, "5-dec display"),
        ("Risk Band P95", mlops_md, "0.28236", 0.28236, "track_3_risk_band_edges.json", rbe["edges"]["p95"], 1e-5, "5-dec display"),
        ("Snapshot Rows", mlops_md, "145", 145.0, "m3_t14_results_summary.json", float(t14["snapshot_rows"]), 1e-4, "exact integer"),
        ("Snapshot Parity Max Diff", mlops_md, "2.94e-07", 2.94e-7, "m3_t14_results_summary.json", t14["parity_snapshot"]["spoil_proba_max_abs_diff"], 1e-8, "3-sig-fig sci"),
        ("Monitoring 3A Brier Warn", mon_md, "0.16041", 0.16041, "m4_t04_thresholds.json", thr["thresholds"]["track_3a"]["brier_warn_above"], 1e-5, "exact"),
        ("Monitoring 3A Brier Crit", mon_md, "0.16641", 0.16641, "m4_t04_thresholds.json", thr["thresholds"]["track_3a"]["brier_critical_above"], 1e-5, "exact"),
        ("Monitoring 3A LogLoss Crit", mon_md, "0.51488", 0.51488, "m4_t04_thresholds.json", thr["thresholds"]["track_3a"]["log_loss_critical_above"], 1e-5, "exact"),
        ("Monitoring 3A AUC Crit", mon_md, "0.560", 0.560, "m4_t04_thresholds.json", thr["thresholds"]["track_3a"]["roc_auc_critical_below"], 1e-4, "exact"),
        ("Monitoring 3B s-RMSE Crit", mon_md, "0.149123", 0.149123, "m4_t04_thresholds.json", thr["thresholds"]["track_3b_r1"]["s_rmse_critical_above"], 1e-6, "6-dec display"),
        ("Monitoring 3B s-R2 Crit", mon_md, "0.659374", 0.659374, "m4_t04_thresholds.json", thr["thresholds"]["track_3b_r1"]["s_r2_critical_below"], 1e-6, "6-dec display"),
        ("Monitoring 3B PU MAE Crit", mon_md, "$2.20", 2.20, "m4_t04_thresholds.json", thr["thresholds"]["track_3b_r1"]["profit_unit_mae_critical_above"], 1e-4, "exact"),
        ("Monitoring PSI Crit", mon_md, "0.25", 0.25, "m4_t04_thresholds.json", thr["thresholds"]["drift"]["psi_critical_above"], 1e-4, "exact"),
        ("Monitoring Low Conf Crit %", mon_md, "95.0%", 95.0, "m4_t04_thresholds.json", thr["thresholds"]["coverage"]["low_confidence_critical_pct"], 1e-4, "exact"),
        ("Retraining Rule E SD", ret_md, "6.10", 6.10, "m3_t05_addendum_summary.json", t05_add["r1_depth_diagnostics"]["residual_sd_pts"], 1e-2, "2-dec display"),
        ("Retraining Rule E Resid R2", ret_md, "-0.0704", -0.0704, "m3_t05_addendum_summary.json", t05_add["r1_depth_diagnostics"]["residual_oof_r2"], 1e-4, "4-dec display"),
        ("Lane 1 Profit/Unit", mlops_md, "-$1.4421", -1.4421, "m3_t11_results_summary.json", t11["lane1"]["primary_tol_025"]["estimates"]["profit_per_unit"], 1e-4, "4-dec display"),
        ("Lane 2 Mean Sim Gain/Unit", mlops_md, "+$1.7838", 1.7838, "m3_t11_results_summary.json", t11["lane2"]["mean_gain_unit"], 1e-4, "4-dec display"),
        ("Lane 2 Below CV MAE %", mlops_md, "70.09%", 70.09, "m3_t11_results_summary.json", t11["lane2"]["share_below_cv_mae_pct"], 1e-2, "2-dec % rounding"),
        ("Test R0 Share %", mon_md, "69.06%", 69.06, "m3_t11_results_summary.json", t11["integrity"]["test_r0_share_pct"], 1e-2, "2-dec % rounding"),
        ("Test R1 Low Conf %", mon_md, "84.12%", 84.12, "m3_t12_results_summary.json", t12["test_r1"]["level_shares_pct"]["Low"], 1e-2, "2-dec % rounding"),
        ("Deploy Bundle MB", dep_md, "69.54 MB", 69.54, "deploy_bundle/manifest.json", _load_json(ROOT / "deploy_bundle" / "manifest.json")["total_mb"], 0.1, "exact 2-dec MB"),
    ]

    rows = []
    n_mismatches = 0
    for stmt, doc_txt, rep_str, rep_val, src_lbl, src_val, tol, reason in checks:
        in_doc = rep_str in doc_txt
        diff = abs(rep_val - float(src_val))
        ok = in_doc and (diff <= tol)
        if not ok:
            n_mismatches += 1
        rows.append({
            "statement": stmt,
            "rep_str": rep_str,
            "in_doc": in_doc,
            "src_lbl": src_lbl,
            "src_val": float(src_val),
            "diff": diff,
            "tol": tol,
            "reason": reason,
            "match": "Yes" if ok else "NO",
        })

    lines = [
        "# M4-T05 Metric Audit Report",
        "",
        f"**Checks Run:** `{len(rows)}` | **Mismatches:** `{n_mismatches}`",
        "",
        "| Statement | In Report | Present? | Source | Source Value | Abs Diff | Tol | Tolerance Reason | Match |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['statement']} | `{r['rep_str']}` | {r['in_doc']} | `{r['src_lbl']}` | `{r['src_val']:.6g}` | `{r['diff']:.2e}` | `{r['tol']:.0e}` | {r['reason']} | **{r['match']}** |"
        )

    lines.extend([
        "",
        "## Prose-Only Numbers (10-Item Hand Spot-Check)",
        "",
        "- `80,042` train / `19,958` test rows (`2024-08-07` cutoff) — matches `M3_T13_Model_Evaluation_Report.md` L13.",
        "- `121,575.51` snapshot simulated VaR, `4` Highest-band batches, `38` R1, `107` R0 — matches `AppTest` & `m3_t14_results_summary.json` L238-242.",
        "- `0` `.github/workflows/` CI files — matches directory check (`ls .github/workflows/`).",
        "- `14` runtime files (`69.54 MB` total: `10` core `1.48 MB` + `2` precomputed refs `0.11 MB` + `2` processed CSVs `67.95 MB`, `cleaned_dataset.csv` `32.52 MB` + `model_ready_3b_dataset.csv` `35.43 MB`; `model_ready_m2_dataset.csv` `72.09 MB` removed) — matches `deploy_bundle/manifest.json`.",
        "- `90` COMPACT 3A features, `44` 3B features (`43` + `oof_proba`), `C=0.005` — matches `track_3a_classifier.json` & `track_3b_regressor.json`.",
        "- `0.15 / 0.25 / 0.35` tier edges — matches `track_3c_tier_edges.json`.",
        "- `21/21` synthetic monitoring checks & `26/26` real-data checks — matches `m4_t04_verification.json` & `m4_t04_real_data_check.json`.",
        "- `26` dry-run Test alerts (`0` WARN/CRIT) & `20` dry-run Snapshot alerts (`0` WARN/CRIT) — matches `m4_t05_mon_dry.py` output.",
        "- `500` min overall rows / `200` min labelled rows — matches `m4_t04_thresholds.json` `sample` section.",
        "- `4` open README known issues — matches `README.md` Section 8.",
    ])

    out_path = m4_dir / "M4_T05_metric_audit.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"M4-T05 metric audit complete: {len(rows)} checks, {n_mismatches} mismatches -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
