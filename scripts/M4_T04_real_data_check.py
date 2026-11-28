"""
M4-T04: Real-data check of the monitoring baselines (added after delivery
of the main task, when the author supplied the two small gitignored CSVs).

The main verification (M4_T04_verify_monitoring.py) is synthetic by design,
so it runs on any clone. This script checks the frozen baselines and the
confidence rules against the REAL Milestone 3 test artefacts:

    data/processed/track_3a_proba_test.csv
        record_id, split, proba                       (19,958 test rows)
    data/processed/optimizer_recs_with_confidence_test.csv
        the M3-T12 output for the 6,176 test R1 rows

Checks: row counts and split; no missing probabilities; the predicted-
positive rates at the M3-T01 thresholds (0.20 / 0.30 / 0.50) reproduce the
published confusion-matrix rates exactly; the mean probability on R1 rows
reproduces the M3-T07 distribution-shift value; the confidence mix and all
five M3-T12 flag shares reproduce the published test-R1 values; the
weakest-link rule holds on every row; no "High" confidence exists; the
global caveat is present on every row; and the M4-T04 evaluate_window()
orchestrator, run on the joined real test window, reports OK.

Part 2 runs only when the labelled dataset is also present
(data/processed/cleaned_dataset.csv, supplied separately by the author
as a compressed file): it joins the labels to the probabilities and
recomputes Brier / log loss / ROC-AUC / ECE and the M3-T01 confusion
matrices from scratch, then runs the full evaluate_window() with the
training split as the drift reference. Without that file, Part 2 is
skipped and noted in the output - it is not treated as a failure.

Run from the repository root (needs the two CSVs in data/processed/):

    python scripts/M4_T04_real_data_check.py

Writes reports/M4/m4_t04_real_data_check.json; exits non-zero on failure.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, REPORTS_DIR  # noqa: E402
from src import m4_t04_monitoring as mon  # noqa: E402

PROBA_PATH = DATA_PROCESSED / "track_3a_proba_test.csv"
CONF_PATH = DATA_PROCESSED / "optimizer_recs_with_confidence_test.csv"
CLEANED_PATH = DATA_PROCESSED / "cleaned_dataset.csv"
OUT_PATH = REPORTS_DIR / "M4" / "m4_t04_real_data_check.json"

checks = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, tol) -> bool:
    return a is not None and abs(float(a) - float(b)) <= tol


def main() -> int:
    if not PROBA_PATH.exists() or not CONF_PATH.exists():
        print(f"Missing input(s): {PROBA_PATH} / {CONF_PATH} "
              "(gitignored data - supply them locally, never commit them)")
        return 2

    proba = pd.read_csv(PROBA_PATH)
    conf = pd.read_csv(CONF_PATH)

    # --- Track 3A probabilities ------------------------------------------- #
    check("proba file has the 19,958 test rows, all split=test",
          len(proba) == 19958 and set(proba["split"].unique()) == {"test"},
          f"n={len(proba)}")
    check("no missing probabilities; all in [0, 1]",
          proba["proba"].isna().sum() == 0
          and proba["proba"].min() >= 0 and proba["proba"].max() <= 1,
          f"range=[{proba['proba'].min():.4f}, {proba['proba'].max():.4f}]")
    # M3-T01 confusion matrices (m3_t01_results_summary.json -> test.thresholds)
    for t, expected_pct in [(0.20, 41.15), (0.30, 2.46), (0.50, 0.00)]:
        got = 100.0 * float((proba["proba"] >= t).mean())
        check(f"predicted-positive rate @ {t:.2f} reproduces M3-T01 ({expected_pct}%)",
              close(got, expected_pct, 0.01), f"got {got:.2f}%")

    joined = conf.merge(proba, on="record_id", how="left")
    check("every confidence row joins to a probability",
          joined["proba"].notna().sum() == len(conf), f"{len(conf)} rows")
    # m3_t07_results_summary.json -> integrity.distribution_shift.oof_proba.test_r1.mean
    check("mean probability on R1 rows reproduces M3-T07 test_r1 value (0.22642)",
          close(joined["proba"].mean(), 0.22642, 1e-4),
          f"got {joined['proba'].mean():.5f}")

    # --- Optimizer recommendations + confidence (test R1) ------------------ #
    check("confidence file has the 6,176 test R1 rows, all recommended",
          len(conf) == 6176 and set(conf["region"].unique()) == {"R1"},
          f"n={len(conf)}")
    mix = conf["confidence_level"].value_counts(normalize=True) * 100
    check("confidence mix reproduces M3-T12 test R1 (Low 84.12% / Moderate 15.88%)",
          close(mix.get("Low", 0), 84.12, 0.01) and close(mix.get("Moderate", 0), 15.88, 0.01),
          f"Low={mix.get('Low', 0):.2f}%, Moderate={mix.get('Moderate', 0):.2f}%")
    for col, expected in [("low_history_3a", 16.35), ("limited_depth_category", 19.28),
                          ("support_edge", 77.75), ("critical_tier", 0.10), ("near_tie", 96.97)]:
        got = 100.0 * float(conf[col].astype(bool).mean())
        check(f"flag share {col} reproduces M3-T12 ({expected}%)",
              close(got, expected, 0.01), f"got {got:.2f}%")
    flags = conf[["low_history_3a", "limited_depth_category",
                  "support_edge", "critical_tier"]].astype(bool)
    check("weakest-link rule holds on every row (Low iff any flag)",
          bool((flags.any(axis=1) == (conf["confidence_level"] == "Low")).all()))
    check("no 'High' confidence level exists (by M3-T12 design)",
          not bool((conf["confidence_level"] == "High").any()))
    check("global caveat present on every row",
          bool((conf["global_caveat"] == mon.GLOBAL_CAVEAT).all()))

    # --- The M4-T04 orchestrator on the real joined test window ------------ #
    window = proba.rename(columns={"proba": "spoil_proba"}).copy()
    window["is_r1"] = window["record_id"].isin(set(conf["record_id"]))
    window = window.merge(
        conf[["record_id", "confidence_level"]], on="record_id", how="left")
    rep = mon.evaluate_window(window, None, window_label="real_test_window")
    fired = [(a.metric, a.severity) for a in rep.alerts if a.severity != "OK"]
    check("evaluate_window on the real test window reports OK (no false alerts)",
          rep.overall_status == "OK", f"status={rep.overall_status}, fired={fired}")
    check("R0 share reproduces M3-T11 test value (69.06%)",
          close(rep.metrics.get("r0_share_pct", -1), 69.06, 0.01),
          f"got {rep.metrics.get('r0_share_pct')}%")

    # --- Part 2 (optional): labelled recomputation from cleaned_dataset --- #
    scope_note = ("Part 2 (labelled recomputation) skipped: cleaned_dataset.csv not present.")
    if CLEANED_PATH.exists():
        cleaned = pd.read_csv(CLEANED_PATH)
        check("cleaned dataset has 100,000 rows with the 80,042 / 19,958 split",
              len(cleaned) == 100000
              and int((cleaned["split"] == "train").sum()) == 80042
              and int((cleaned["split"] == "test").sum()) == 19958,
              f"n={len(cleaned)}")
        check("accounting identity initial_quantity = units_sold + units_wasted holds on all rows",
              bool((cleaned["initial_quantity"]
                    == cleaned["units_sold"] + cleaned["units_wasted"]).all()))
        test = cleaned[cleaned["split"] == "test"].merge(
            proba[["record_id", "proba"]], on="record_id", how="left")
        check("every test row joins to a Track 3A probability",
              test["proba"].notna().sum() == len(test), f"{len(test)} rows")
        m = mon.track_3a_metrics(test["was_spoiled"], test["proba"])
        check("recomputed Track 3A metrics reproduce M3-T01 test values",
              close(m["brier"], 0.15641, 1e-4) and close(m["log_loss"], 0.48988, 1e-4)
              and close(m["roc_auc"], 0.5899, 5e-4) and close(m["ece"], 0.00579, 1e-4),
              f"brier={m['brier']:.5f}, log_loss={m['log_loss']:.5f}, "
              f"roc_auc={m['roc_auc']:.5f}, ece={m['ece']:.5f}")
        for t, exp in [(0.20, (2007, 6205, 1947)), (0.30, (156, 334, 3798))]:
            pred = test["proba"] >= t
            y = test["was_spoiled"] == 1
            got = (int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()))
            check(f"confusion counts @ {t:.2f} reproduce M3-T01 (TP/FP/FN {exp})",
                  got == exp, f"got {got}")
        window2 = test.rename(columns={"proba": "spoil_proba"}).copy()
        window2["is_r1"] = window2["record_id"].isin(set(conf["record_id"]))
        window2 = window2.merge(conf[["record_id", "confidence_level"]],
                                on="record_id", how="left")
        rep2 = mon.evaluate_window(
            window2, cleaned[cleaned["split"] == "train"].copy(),
            window_label="real_test_vs_train_labelled")
        check("full monitoring run (train reference vs labelled test window) reports OK",
              rep2.overall_status == "OK" and "track_3a_performance" in rep2.metrics,
              f"status={rep2.overall_status}, alerts={len(rep2.alerts)}, "
              f"non-OK={[(a.metric, a.severity) for a in rep2.alerts if a.severity != 'OK']}")
        scope_note = ("Part 2 ran: Brier / log loss / ROC-AUC / ECE and the confusion "
                      "matrices were recomputed from cleaned_dataset.csv labels. "
                      "Track 3B performance is still not recomputed: no file supplied "
                      "contains predicted sell-through (s_pred); that needs the 3B model "
                      "binary run over model_ready_3b_dataset.csv.")

    n_fail = sum(1 for c in checks if not c["pass"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(
        {"task": "M4-T04", "kind": "real_data_check", "n_checks": len(checks),
         "n_failed": n_fail, "checks": checks,
         "scope_note": scope_note},
        indent=2), encoding="utf-8")
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed -> {OUT_PATH}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
