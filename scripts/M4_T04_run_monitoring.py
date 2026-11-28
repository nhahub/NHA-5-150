"""
M4-T04: Run model monitoring & alerting on one window of new data.

Usage (from the repository root):

    # Monitor a new window against the training-period reference.
    # Both CSVs use the column contract documented in
    # src/m4_t04_monitoring.evaluate_window().
    python scripts/M4_T04_run_monitoring.py \
        --current data/processed/new_window.csv \
        --reference data/processed/model_ready_dataset.csv \
        --label "2025-W01"

    # No CSVs available (e.g. a fresh clone, where data/ is gitignored):
    # writes a baseline-only report stating exactly that, in the same
    # spirit as M4-T01's registration manifest.
    python scripts/M4_T04_run_monitoring.py

Writes reports/M4/m4_t04_monitoring_results.json and
reports/M4/m4_t04_thresholds.json. Prints every WARN / CRITICAL alert.
This script never retrains a model and never writes to data/ or models/.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import REPORTS_DIR  # noqa: E402
from src import m4_t04_monitoring as mon  # noqa: E402

OUT_PATH = REPORTS_DIR / "M4" / "m4_t04_monitoring_results.json"


def main() -> int:
    ap = argparse.ArgumentParser(description="M4-T04 monitoring run")
    ap.add_argument("--current", type=Path, default=None, help="CSV of the new monitoring window")
    ap.add_argument("--reference", type=Path, default=None,
                    help="CSV of the reference window (training period, <= 2024-08-07)")
    ap.add_argument("--label", default="window", help="Label for this monitoring window")
    args = ap.parse_args()

    mon.export_thresholds()

    if args.current is None or not args.current.exists():
        payload = {
            "task": "M4-T04",
            "status": "BASELINE_ONLY",
            "reason": "No current-window CSV supplied/found. Data files are gitignored in "
                      "this repo, so a fresh clone cannot run a live window. Baselines and "
                      "pre-registered thresholds were exported to m4_t04_thresholds.json; "
                      "re-run with --current/--reference on a machine that has the data.",
            "baselines": {k: v for k, v in mon.load_baselines().items() if not k.startswith("_")},
            "global_caveat": mon.GLOBAL_CAVEAT,
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"BASELINE_ONLY -> {OUT_PATH}")
        return 0

    current = pd.read_csv(args.current)
    reference = pd.read_csv(args.reference) if args.reference and args.reference.exists() else None
    report = mon.evaluate_window(current, reference, window_label=args.label)
    payload = report.to_dict()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Window '{args.label}': {report.n_rows} rows, overall status = {report.overall_status}")
    for a in report.alerts:
        if a.severity in ("WARN", "CRITICAL"):
            print(f"[{a.severity}] ({a.track}) {a.metric}: {a.message}\n         Action: {a.action}")
    for note in report.notes:
        print(f"note: {note}")
    print(f"-> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
