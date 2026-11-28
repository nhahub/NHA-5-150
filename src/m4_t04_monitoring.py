"""
src/m4_t04_monitoring.py - M4-T04: Model Monitoring & Alerting (Tracks 3A & 3B).

Task:     M4-T04 - Model monitoring & alerting
Assignee: Salma (per Project Task Board)
Depends:  M4-T01 (final Track 3A / 3B models registered in MLflow)

"Done when" (Project Task Board):
    Drift monitoring defined for both models; spoilage-reduction and
    revenue-recovered estimates labeled as backtested/simulated;
    alert thresholds established.

What this module does
---------------------
It is the monitoring layer that sits *after* the frozen Milestone 3 models.
It never retrains, re-fits or re-scores a model. Given a new monitoring
window (a batch of recent transactions, optionally with the outcomes that
have since been observed), it checks four things and turns each check into
an OK / WARN / CRITICAL alert:

  1. Data quality & schema   - required columns present, no unseen
                               categories / products / stores vs. the frozen
                               M3-T14 inference defaults, sane value ranges.
  2. Input (data) drift      - Population Stability Index (PSI) and a
                               two-sample Kolmogorov-Smirnov test on the key
                               numeric inputs of each track, plus total
                               variation distance on categorical shares.
  3. Prediction drift        - shift in the Track 3A spoilage-probability
                               distribution, in the R0 / R1 mix, and in the
                               M3-T12 confidence mix (Low / Moderate /
                               No recommendation).
  4. Performance (delayed)   - only when outcomes are available:
                               Track 3A Brier / log loss / ROC-AUC / ECE and
                               Track 3B (R1 only) sell-through RMSE / MAE /
                               R^2 and profit-per-unit MAE, each compared
                               with the frozen Milestone 3 test baselines.

Every baseline and every threshold in this file is taken from, or derived
by a stated rule from, an artefact already in this repository - see
BASELINE_SOURCES and the M4-T04 report. Nothing is tuned on new data:
the thresholds are pre-registered here, before any live window is seen.

Business-impact labelling rule (inherited from M3-T11 / M3-T12)
----------------------------------------------------------------
Spoilage-reduction and revenue-recovered figures are NEVER reported as one
blended number. Lane 1 (matched, observed) and Lane 2 (counterfactual,
model-estimated) are always returned separately, each with its evidence
label, and `combined_total` is deliberately None. See
``label_business_estimates()``.

Dependencies: numpy, pandas and (optionally) scipy only. ROC-AUC is
computed with the rank (Mann-Whitney) formula so the monitoring layer does
not need scikit-learn, LightGBM or the model binaries to run.

Paths come from src.config, as everywhere else in this repository.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    INFERENCE_DEFAULTS_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)

# --------------------------------------------------------------------------- #
# Frozen baselines (Milestone 3 test set, evaluated once) and their sources
# --------------------------------------------------------------------------- #

BASELINE_SOURCES = {
    "track_3a_test": "reports/M3/m3_t01_results_summary.json -> test.model_metrics",
    "track_3a_benchmark": "reports/M3/m3_t01_results_summary.json -> test.benchmark_metrics "
    "(latent spoilage_risk; structural AUC ceiling ~0.59-0.60)",
    "track_3a_train_base_rate": "reports/M3/m3_t01_results_summary.json -> references "
    "(constant base-rate CV predictor, base rate 0.19350)",
    "track_3b_test_r1": "reports/M3/m3_t07_results_summary.json -> test_r1_metrics",
    "track_3b_rule_t1": "reports/M3/m3_t07_results_summary.json -> rule_t1 "
    "(pre-registered pass limits, reused here as CRITICAL limits)",
    "track_3b_cv": "models/track_3b_regressor.json -> cv_scores",
    "optimizer_lane1_lane2": "reports/M3/m3_t11_results_summary.json -> lane1 / lane2",
    "confidence_mix_test_r1": "reports/M3/m3_t12_results_summary.json -> test_r1.level_shares_pct",
    "r0_share_test": "reports/M3/m3_t11_results_summary.json -> integrity.test_r0_share_pct",
    "oof_proba_train_r1": "reports/M3/m3_t07_results_summary.json -> integrity.distribution_shift.oof_proba.train_r1",
    "valid_values": "models/track_3_inference_defaults.json (M3-T14 frozen inference defaults)",
    "registered_models": "reports/M4/m4_t01_registration_manifest.json (M4-T01)",
}

# Fallback values = the frozen test baselines, used only if a summary JSON is
# missing on the machine running this module. They are the same numbers the
# loader reads from the JSONs, so behaviour is identical either way.
_FALLBACK_BASELINES: Dict[str, Any] = {
    "track_3a": {
        "brier": 0.15641,
        "log_loss": 0.48988,
        "roc_auc": 0.5899,
        "ece": 0.00579,
        "benchmark_roc_auc": 0.5967,
        "train_base_rate": 0.19350,
        "test_n": 19958,
    },
    "track_3b_r1": {
        "s_rmse": 0.12781,
        "s_mae": 0.10810,
        "s_r2": 0.7419,
        "profit_unit_mae": 1.73,
        "profit_unit_rmse": 6.37,
        "cv_s_rmse": 0.12967,
        "cv_profit_unit_mae": 1.8337,
        "rule_t1_rmse_limit": 0.14912,
        "rule_t1_r2_limit": 0.6594,
        "test_n_r1": 6176,
    },
    "optimizer": {
        "lane1_profit_per_unit": -1.4421,
        "lane1_ci95": [-3.2437, 0.3666],
        "lane1_verdict": "inconclusive",
        "lane2_profit_per_unit_simulated": 1.7838,
        "lane2_share_below_cv_mae_pct": 70.09,
        "r0_share_pct": 69.06,
        "confidence_low_share_r1_pct": 84.12,
        "confidence_moderate_share_r1_pct": 15.88,
    },
    "prediction": {
        "oof_proba_train_r1_mean": 0.22806,
        "oof_proba_train_r1_std": 0.05097,
    },
}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def load_baselines(reports_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load the frozen M3 baselines from the report JSONs in this repo.

    Falls back, field by field, to the identical frozen values in
    _FALLBACK_BASELINES when a file is absent, and records which source
    each track came from so a monitoring report is always auditable.
    """
    reports = Path(reports_dir) if reports_dir else REPORTS_DIR
    base: Dict[str, Any] = json.loads(json.dumps(_FALLBACK_BASELINES))
    origin: Dict[str, str] = {k: "fallback_constants" for k in base}

    t01 = _read_json(reports / "M3" / "m3_t01_results_summary.json")
    if t01 and "test" in t01:
        m = t01["test"]["model_metrics"]
        base["track_3a"].update(
            brier=round(float(m["brier"]), 5),
            log_loss=round(float(m["log_loss"]), 5),
            roc_auc=round(float(m["roc_auc"]), 4),
            ece=round(float(m["ece"]), 5),
            benchmark_roc_auc=round(float(t01["test"]["benchmark_metrics"]["roc_auc"]), 4),
        )
        origin["track_3a"] = BASELINE_SOURCES["track_3a_test"]

    t07 = _read_json(reports / "M3" / "m3_t07_results_summary.json")
    if t07 and "test_r1_metrics" in t07:
        m = t07["test_r1_metrics"]
        base["track_3b_r1"].update(
            s_rmse=round(float(m["s_rmse"]), 5),
            s_mae=round(float(m["s_mae"]), 5),
            s_r2=round(float(m["s_r2"]), 4),
            profit_unit_mae=round(float(m["profit_unit_mae"]), 4),
            profit_unit_rmse=round(float(m["profit_unit_rmse"]), 4),
            test_n_r1=int(m["n_rows"]),
        )
        if "rule_t1" in t07:
            base["track_3b_r1"].update(
                rule_t1_rmse_limit=float(t07["rule_t1"]["rmse_limit"]),
                rule_t1_r2_limit=float(t07["rule_t1"]["r2_limit"]),
            )
        ds = t07.get("integrity", {}).get("distribution_shift", {}).get("oof_proba", {})
        if "train_r1" in ds:
            base["prediction"].update(
                oof_proba_train_r1_mean=float(ds["train_r1"]["mean"]),
                oof_proba_train_r1_std=float(ds["train_r1"]["std"]),
            )
        origin["track_3b_r1"] = BASELINE_SOURCES["track_3b_test_r1"]

    t11 = _read_json(reports / "M3" / "m3_t11_results_summary.json")
    if t11:
        if "integrity" in t11:
            base["optimizer"]["r0_share_pct"] = round(
                float(t11["integrity"]["test_r0_share_pct"]), 2
            )
        if "lane1" in t11:
            l1 = t11["lane1"]["primary_tol_025"]
            base["optimizer"].update(
                lane1_profit_per_unit=round(float(l1["estimates"]["profit_per_unit"]), 4),
                lane1_ci95=[round(float(x), 4) for x in l1["ci95"]["profit_per_unit"]],
                lane1_verdict=str(l1["verdict"]),
            )
        if "lane2" in t11:
            base["optimizer"].update(
                lane2_profit_per_unit_simulated=round(
                    float(t11["lane2"]["mean_gain_unit"]), 4
                ),
                lane2_share_below_cv_mae_pct=round(
                    float(t11["lane2"]["share_below_cv_mae_pct"]), 2
                ),
            )
        origin["optimizer"] = BASELINE_SOURCES["optimizer_lane1_lane2"]

    base["_origin"] = origin
    return base


# --------------------------------------------------------------------------- #
# Alert thresholds (pre-registered in M4-T04, before any live window is seen)
# --------------------------------------------------------------------------- #
# How each limit was set is stated next to it. Three kinds of justification
# are used, and no other kind:
#   [RULE]  a pre-registered Milestone 3 rule limit, reused unchanged;
#   [BAND]  a fixed relative/absolute band around the frozen test baseline;
#   [STD]   the standard PSI interpretation bands used for drift monitoring.

THRESHOLDS: Dict[str, Any] = {
    # --- Track 3A performance (delayed labels: was_spoiled) --- #
    "track_3a": {
        # test Brier 0.15641: WARN at +0.004, CRITICAL at +0.010        [BAND]
        "brier_warn_above": 0.16041,
        "brier_critical_above": 0.16641,
        # test log loss 0.48988: WARN at +0.010, CRITICAL at +0.025     [BAND]
        "log_loss_warn_above": 0.49988,
        "log_loss_critical_above": 0.51488,
        # test AUC 0.5899, structural ceiling 0.5967 (benchmark):
        # WARN below 0.580, CRITICAL below 0.560                        [BAND]
        "roc_auc_warn_below": 0.580,
        "roc_auc_critical_below": 0.560,
        # test ECE 0.00579: WARN above ~2x, CRITICAL above ~3.5x        [BAND]
        "ece_warn_above": 0.010,
        "ece_critical_above": 0.020,
        # observed spoilage rate vs train base rate 0.19350:
        # WARN at +/- 3 pts, CRITICAL at +/- 6 pts                      [BAND]
        "base_rate_warn_pts": 3.0,
        "base_rate_critical_pts": 6.0,
    },
    # --- Track 3B performance (R1 only, delayed labels: units_sold) --- #
    "track_3b_r1": {
        # Rule T1 limits are the CRITICAL limits, reused unchanged     [RULE]
        # (exact values from m3_t07_results_summary.json -> rule_t1;
        #  the M3-T07 report rounds them to 0.14912 / 0.6594)
        "s_rmse_critical_above": 0.14912342598019734,
        "s_r2_critical_below": 0.6593742810367285,
        # test RMSE 0.12781 / R^2 0.7419: WARN halfway to the T1 limit  [BAND]
        "s_rmse_warn_above": 0.138,
        "s_r2_warn_below": 0.700,
        # test profit/unit MAE $1.73, CV MAE $1.8337:
        # WARN above $1.95, CRITICAL above $2.20                        [BAND]
        "profit_unit_mae_warn_above": 1.95,
        "profit_unit_mae_critical_above": 2.20,
    },
    # --- Drift (inputs and predictions) --- #
    "drift": {
        # PSI standard bands: <0.10 none, 0.10-0.25 moderate, >0.25 major [STD]
        "psi_warn_above": 0.10,
        "psi_critical_above": 0.25,
        # KS: require BOTH significance and effect size, so a very large
        # window cannot alert on a trivially small shift.
        "ks_warn_d_above": 0.05,
        "ks_critical_d_above": 0.10,
        "ks_alpha": 0.01,
        # categorical share drift (total variation distance, 0..1)
        "tvd_warn_above": 0.10,
        "tvd_critical_above": 0.20,
        # mean predicted spoilage probability vs train R1 mean 0.22806
        # (reference std 0.05097): WARN at 0.02, CRITICAL at 0.04       [BAND]
        "proba_mean_warn_pts": 0.02,
        "proba_mean_critical_pts": 0.04,
    },
    # --- Coverage / mix (predictions, no labels needed) --- #
    "coverage": {
        # R0 share on test = 69.06%: WARN at +/- 5 pts, CRITICAL +/- 10 [BAND]
        "r0_share_warn_pts": 5.0,
        "r0_share_critical_pts": 10.0,
        # Low-confidence share on test R1 = 84.12% (there is no "High"):
        # WARN above 90%, CRITICAL above 95%                           [BAND]
        "low_confidence_warn_pct": 90.0,
        "low_confidence_critical_pct": 95.0,
        # any unseen category/product/store is a WARN; if such rows are
        # more than 1% of the window it becomes a CRITICAL.
        "unseen_rows_critical_pct": 1.0,
    },
    # --- Minimum sample sizes for a window to be judged at all --- #
    # 500 rows overall mirrors the smallest M3 support cells; 200 R1 rows
    # mirrors the M3-T07 shape-check minimum cell size (>= 200 train rows).
    "sample": {"min_rows_overall": 500, "min_rows_r1": 200, "min_rows_labelled": 200},
}

# Numeric inputs monitored for drift, per track. Lists are the pre-sale /
# scenario inputs named in the frozen model metadata
# (models/track_3a_classifier.json, models/track_3b_regressor.json),
# restricted to raw (pre-encoding) columns a monitoring window can supply.
TRACK_3A_DRIFT_FEATURES: List[str] = [
    "days_until_expiry",
    "days_since_receipt",
    "temp_abuse_events",
    "base_price",
    "daily_demand",
    "temp_deviation",
    "distribution_hours",
    "handling_score",
    "packaging_score",
    "initial_quantity",
]
TRACK_3B_DRIFT_FEATURES: List[str] = [
    "discount_pct",
    "sales_velocity",
    "store_md_freq_hist",
    "base_price",
    "cost_price",
    "demand_variability",
    "spoilage_sensitivity",
    "sell_through_risk",
]
CATEGORICAL_DRIFT_FEATURES: List[str] = ["category", "quality_grade", "region"]

SEVERITY_ORDER = {"OK": 0, "WARN": 1, "CRITICAL": 2, "UNKNOWN": -1}

GLOBAL_CAVEAT = (
    "Advisory estimate. The observed-data backtest was inconclusive; "
    "see the validation report."
)


@dataclass
class Alert:
    """One monitoring alert: what was checked, what was seen, what to do."""

    check: str
    track: str  # "3A", "3B", "3C", "data" or "coverage"
    severity: str  # "OK", "WARN" or "CRITICAL"
    metric: str
    observed: Optional[float]
    limit: Optional[float]
    message: str
    action: str


@dataclass
class MonitoringReport:
    window_label: str
    n_rows: int
    overall_status: str = "OK"
    alerts: List[Alert] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def add(self, alert: Alert) -> None:
        self.alerts.append(alert)
        if SEVERITY_ORDER.get(alert.severity, 0) > SEVERITY_ORDER.get(self.overall_status, 0):
            self.overall_status = alert.severity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": "M4-T04",
            "window_label": self.window_label,
            "n_rows": self.n_rows,
            "overall_status": self.overall_status,
            "alerts": [asdict(a) for a in self.alerts],
            "metrics": self.metrics,
            "notes": self.notes,
            "global_caveat": GLOBAL_CAVEAT,
        }


# --------------------------------------------------------------------------- #
# Drift statistics
# --------------------------------------------------------------------------- #

def population_stability_index(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float:
    """PSI of `current` against quantile bins of `reference`.

    Bins are the reference deciles (so each reference bin holds ~10%).
    Shares are floored at 1e-4 to keep the log term finite. Returns 0.0
    when the two samples are identical in distribution.
    """
    ref = np.asarray(pd.Series(reference).dropna(), dtype=float)
    cur = np.asarray(pd.Series(current).dropna(), dtype=float)
    if len(ref) < 20 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0 if np.allclose(ref.mean(), cur.mean()) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_share = np.maximum(ref_counts / max(len(ref), 1), 1e-4)
    cur_share = np.maximum(cur_counts / max(len(cur), 1), 1e-4)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> Tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov (D, p-value).

    Uses scipy when available; otherwise falls back to the empirical-CDF
    definition of D with p = nan (the alert rule then uses D alone).
    """
    ref = np.asarray(pd.Series(reference).dropna(), dtype=float)
    cur = np.asarray(pd.Series(current).dropna(), dtype=float)
    if len(ref) < 20 or len(cur) < 20:
        return float("nan"), float("nan")
    try:
        from scipy import stats

        res = stats.ks_2samp(ref, cur)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        xs = np.sort(np.concatenate([ref, cur]))
        d = 0.0
        for x in xs:
            d = max(d, abs((ref <= x).mean() - (cur <= x).mean()))
        return float(d), float("nan")


def total_variation_distance(ref_shares: Dict[str, float], cur_shares: Dict[str, float]) -> float:
    """TVD between two categorical share dictionaries (0 = identical)."""
    keys = set(ref_shares) | set(cur_shares)
    return float(0.5 * sum(abs(ref_shares.get(k, 0.0) - cur_shares.get(k, 0.0)) for k in keys))


def shares(series: pd.Series) -> Dict[str, float]:
    vc = series.dropna().value_counts(normalize=True)
    return {str(k): float(v) for k, v in vc.items()}


# --------------------------------------------------------------------------- #
# Performance metrics (delayed-label monitoring)
# --------------------------------------------------------------------------- #

def roc_auc_rank(y_true: Sequence[int], proba: Sequence[float]) -> float:
    """ROC-AUC via the Mann-Whitney rank formula (no sklearn needed)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    mask = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[mask], p[mask]
    n_pos, n_neg = float((y == 1).sum()), float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    rank_sums = np.zeros(len(counts))
    np.add.at(rank_sums, inv, ranks)
    avg_ranks = rank_sums / counts
    ranks = avg_ranks[inv]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def expected_calibration_error(y_true: Sequence[int], proba: Sequence[float], bins: int = 10) -> float:
    """ECE with equal-width bins on [0, 1], as in M3-T01 (10-bin ECE)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    mask = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return float("nan")
    ece, edges = 0.0, np.linspace(0, 1, bins + 1)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p > lo) & (p <= hi) if i > 0 else (p >= lo) & (p <= hi)
        if in_bin.sum() > 0:
            ece += (in_bin.sum() / len(y)) * abs(y[in_bin].mean() - p[in_bin].mean())
    return float(ece)


def track_3a_metrics(y_true: Sequence[int], proba: Sequence[float]) -> Dict[str, float]:
    """Brier, log loss, ROC-AUC and ECE for one labelled window."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 1e-15, 1 - 1e-15)
    mask = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"n": 0, "brier": math.nan, "log_loss": math.nan, "roc_auc": math.nan, "ece": math.nan}
    return {
        "n": int(len(y)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "roc_auc": roc_auc_rank(y, p),
        "ece": expected_calibration_error(y, p),
        "observed_rate": float(np.mean(y)),
        "mean_proba": float(np.mean(p)),
    }


def track_3b_metrics(
    s_true: Sequence[float],
    s_pred: Sequence[float],
    profit_unit_true: Optional[Sequence[float]] = None,
    profit_unit_pred: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Sell-through RMSE / MAE / R^2 (and profit/unit MAE) for R1 rows."""
    yt = np.asarray(s_true, dtype=float)
    yp = np.asarray(s_pred, dtype=float)
    mask = ~np.isnan(yt) & ~np.isnan(yp)
    yt, yp = yt[mask], yp[mask]
    out: Dict[str, float] = {"n": int(len(yt))}
    if len(yt) == 0:
        out.update(s_rmse=math.nan, s_mae=math.nan, s_r2=math.nan)
        return out
    resid = yp - yt
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    out.update(
        s_rmse=float(np.sqrt(np.mean(resid**2))),
        s_mae=float(np.mean(np.abs(resid))),
        s_r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else math.nan,
    )
    if profit_unit_true is not None and profit_unit_pred is not None:
        pt = np.asarray(profit_unit_true, dtype=float)
        pp = np.asarray(profit_unit_pred, dtype=float)
        m2 = ~np.isnan(pt) & ~np.isnan(pp)
        if m2.sum() > 0:
            out["profit_unit_mae"] = float(np.mean(np.abs(pp[m2] - pt[m2])))
    return out


# --------------------------------------------------------------------------- #
# Alert evaluation
# --------------------------------------------------------------------------- #

def _band_alert(
    report: MonitoringReport,
    *,
    check: str,
    track: str,
    metric: str,
    observed: Optional[float],
    warn_above: Optional[float] = None,
    critical_above: Optional[float] = None,
    warn_below: Optional[float] = None,
    critical_below: Optional[float] = None,
    action_warn: str,
    action_critical: str,
) -> None:
    """Turn one metric into an OK / WARN / CRITICAL alert against its limits."""
    if observed is None or (isinstance(observed, float) and math.isnan(observed)):
        return
    severity, limit = "OK", None
    if critical_above is not None and observed > critical_above:
        severity, limit = "CRITICAL", critical_above
    elif critical_below is not None and observed < critical_below:
        severity, limit = "CRITICAL", critical_below
    elif warn_above is not None and observed > warn_above:
        severity, limit = "WARN", warn_above
    elif warn_below is not None and observed < warn_below:
        severity, limit = "WARN", warn_below
    action = {"OK": "No action; keep monitoring on the normal cadence.",
              "WARN": action_warn, "CRITICAL": action_critical}[severity]
    direction = "limit" if limit is not None else "baseline"
    report.add(
        Alert(
            check=check, track=track, severity=severity, metric=metric,
            observed=round(float(observed), 5),
            limit=None if limit is None else round(float(limit), 5),
            message=f"{metric} = {observed:.5g} ({severity}; {direction} = {limit})"
            if limit is not None else f"{metric} = {observed:.5g} (within limits)",
            action=action,
        )
    )


def evaluate_track_3a_performance(report: MonitoringReport, m: Dict[str, float],
                                  baselines: Dict[str, Any]) -> None:
    t = THRESHOLDS["track_3a"]
    _band_alert(report, check="performance", track="3A", metric="brier",
                observed=m.get("brier"), warn_above=t["brier_warn_above"],
                critical_above=t["brier_critical_above"],
                action_warn="Inspect calibration curve and the largest drifted inputs; "
                            "schedule a calibration review at the next weekly check.",
                action_critical="Freeze new reliance on 3A probabilities, notify the team lead, "
                                "and open a retraining investigation (see report section 6).")
    _band_alert(report, check="performance", track="3A", metric="log_loss",
                observed=m.get("log_loss"), warn_above=t["log_loss_warn_above"],
                critical_above=t["log_loss_critical_above"],
                action_warn="Check for over-confident errors on high-risk batches; review at weekly check.",
                action_critical="Notify the team lead and open a retraining investigation.")
    _band_alert(report, check="performance", track="3A", metric="roc_auc",
                observed=m.get("roc_auc"), warn_below=t["roc_auc_warn_below"],
                critical_below=t["roc_auc_critical_below"],
                action_warn="Discrimination is slipping toward the ~0.59 structural ceiling's floor; "
                            "review feature drift before the next window.",
                action_critical="Model discrimination is materially degraded; open a retraining investigation.")
    _band_alert(report, check="performance", track="3A", metric="ece",
                observed=m.get("ece"), warn_above=t["ece_warn_above"],
                critical_above=t["ece_critical_above"],
                action_warn="Calibration is drifting; compare the reliability curve with M3-T01 before acting on probabilities.",
                action_critical="Probabilities are mis-calibrated; do not use raw probabilities for tiering until reviewed.")
    if "observed_rate" in m and not math.isnan(m["observed_rate"]):
        shift_pts = abs(m["observed_rate"] - baselines["track_3a"]["train_base_rate"]) * 100
        sev = ("CRITICAL" if shift_pts > t["base_rate_critical_pts"]
               else "WARN" if shift_pts > t["base_rate_warn_pts"] else "OK")
        report.add(Alert(
            check="performance", track="3A", severity=sev, metric="observed_spoilage_rate_shift_pts",
            observed=round(float(shift_pts), 3), limit=t["base_rate_warn_pts"],
            message=f"Observed spoilage rate shifted {shift_pts:.2f} pts from the train base rate "
                    f"({baselines['track_3a']['train_base_rate']:.3f}).",
            action="Check for a real operational change (supplier, season, handling) before "
                   "treating this as model failure." if sev != "OK" else "No action."))


def evaluate_track_3b_performance(report: MonitoringReport, m: Dict[str, float]) -> None:
    t = THRESHOLDS["track_3b_r1"]
    _band_alert(report, check="performance", track="3B", metric="s_rmse",
                observed=m.get("s_rmse"), warn_above=t["s_rmse_warn_above"],
                critical_above=t["s_rmse_critical_above"],
                action_warn="Revenue-response accuracy is degrading toward the Rule T1 limit; "
                            "review drifted 3B inputs (discount depth mix, velocity) at the weekly check.",
                action_critical="Rule T1 limit breached (the M3 acceptance limit for this model); "
                                "notify the team lead and open a retraining investigation.")
    _band_alert(report, check="performance", track="3B", metric="s_r2",
                observed=m.get("s_r2"), warn_below=t["s_r2_warn_below"],
                critical_below=t["s_r2_critical_below"],
                action_warn="Explained variance is falling toward the Rule T1 floor; review at the weekly check.",
                action_critical="Rule T1 floor breached; open a retraining investigation.")
    if m.get("profit_unit_mae") is not None:
        _band_alert(report, check="performance", track="3B", metric="profit_unit_mae",
                    observed=m.get("profit_unit_mae"), warn_above=t["profit_unit_mae_warn_above"],
                    critical_above=t["profit_unit_mae_critical_above"],
                    action_warn="Profit estimates are getting noisier; widen the caution wording shown with recommendations.",
                    action_critical="Profit-per-unit error is well above the CV MAE the optimizer was "
                                    "validated against; treat Lane 2 figures as unreliable until reviewed.")


def evaluate_drift(report: MonitoringReport, reference: pd.DataFrame, current: pd.DataFrame,
                   features: Sequence[str], track: str) -> Dict[str, Any]:
    """PSI + KS per numeric feature; one alert per feature."""
    t = THRESHOLDS["drift"]
    results: Dict[str, Any] = {}
    for feat in features:
        if feat not in reference.columns or feat not in current.columns:
            continue
        psi = population_stability_index(reference[feat], current[feat])
        d_stat, p_val = ks_statistic(reference[feat], current[feat])
        results[feat] = {"psi": None if math.isnan(psi) else round(psi, 4),
                         "ks_d": None if math.isnan(d_stat) else round(d_stat, 4),
                         "ks_p": None if math.isnan(p_val) else float(p_val)}
        if math.isnan(psi) and math.isnan(d_stat):
            continue
        severity = "OK"
        if (not math.isnan(psi) and psi > t["psi_critical_above"]) or (
            not math.isnan(d_stat) and d_stat > t["ks_critical_d_above"]
            and (math.isnan(p_val) or p_val < t["ks_alpha"])
        ):
            severity = "CRITICAL"
        elif (not math.isnan(psi) and psi > t["psi_warn_above"]) or (
            not math.isnan(d_stat) and d_stat > t["ks_warn_d_above"]
            and (math.isnan(p_val) or p_val < t["ks_alpha"])
        ):
            severity = "WARN"
        report.add(Alert(
            check="input_drift", track=track, severity=severity, metric=f"drift:{feat}",
            observed=None if math.isnan(psi) else round(float(psi), 4),
            limit=t["psi_warn_above"],
            message=f"{feat}: PSI = {psi:.3f}, KS D = {d_stat:.3f} (p = {p_val:.3g}).",
            action=("Identify why this input changed (new supplier, season, data pipeline) "
                    "and check the matching performance metric before retraining."
                    if severity != "OK" else "No action.")))
    return results


def evaluate_categorical_drift(report: MonitoringReport, reference: pd.DataFrame,
                               current: pd.DataFrame, features: Sequence[str]) -> Dict[str, Any]:
    t = THRESHOLDS["drift"]
    results: Dict[str, Any] = {}
    for feat in features:
        if feat not in reference.columns or feat not in current.columns:
            continue
        tvd = total_variation_distance(shares(reference[feat]), shares(current[feat]))
        results[feat] = {"tvd": round(tvd, 4)}
        _band_alert(report, check="input_drift", track="data", metric=f"cat_drift:{feat}",
                    observed=tvd, warn_above=t["tvd_warn_above"],
                    critical_above=t["tvd_critical_above"],
                    action_warn="Category/grade/region mix is shifting; check whether this is a real assortment change.",
                    action_critical="Mix has changed materially; performance figures are not comparable with the M3 test window until reviewed.")
    return results


# --------------------------------------------------------------------------- #
# Business-impact labelling (never blended)
# --------------------------------------------------------------------------- #

def label_business_estimates(
    lane1_profit_per_unit: Optional[float] = None,
    lane2_profit_per_unit_simulated: Optional[float] = None,
    spoilage_reduction_lane1: Optional[float] = None,
    spoilage_reduction_lane2_simulated: Optional[float] = None,
) -> Dict[str, Any]:
    """Package business estimates with their evidence labels, kept separate.

    Lane 1 = matched batches where the recommended discount was (nearly)
    the one actually applied: observed evidence, and in M3-T11 it was
    *inconclusive* (95% CI includes 0). Lane 2 = the model scoring its own
    recommendations: simulated / model-estimated, never observed. The two
    lanes answer different questions, so this function refuses to add
    them together: ``combined_total`` is always None.
    """
    return {
        "lane1_observed_backtested": {
            "label": "observed / backtested (matched batches only)",
            "verdict": "inconclusive in M3-T11: 95% CI [-$3.24, +$0.37] per unit includes 0",
            "profit_per_unit": lane1_profit_per_unit,
            "spoilage_reduction": spoilage_reduction_lane1,
        },
        "lane2_simulated": {
            "label": "simulated / model-estimated, not observed",
            "verdict": "model scoring its own recommendations; expected to look "
                       "favourable by construction (M3-T11)",
            "profit_per_unit": lane2_profit_per_unit_simulated,
            "spoilage_reduction": spoilage_reduction_lane2_simulated,
        },
        "combined_total": None,
        "combined_total_reason": "Lane 1 (observed) and Lane 2 (simulated) must never be "
                                 "blended into a single business figure (M3-T11 / M3-T12 rule).",
        "global_caveat": GLOBAL_CAVEAT,
    }


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #

def evaluate_window(
    current: pd.DataFrame,
    reference: Optional[pd.DataFrame] = None,
    *,
    window_label: str = "window",
    baselines: Optional[Dict[str, Any]] = None,
    valid_values: Optional[Dict[str, Any]] = None,
) -> MonitoringReport:
    """Run every applicable monitoring check on one window of new data.

    Column contract (all optional except where a check needs them):
      inputs     : the drift features in TRACK_3A_/TRACK_3B_DRIFT_FEATURES,
                   plus category / quality_grade / region
      predictions: spoil_proba (3A), s_pred (3B, R1 rows), region_flag or
                   is_r1, confidence_level
      outcomes   : was_spoiled (3A labels), s_true or units_sold +
                   initial_quantity (3B labels, R1 rows only)
    Checks whose inputs are absent are skipped and noted, never guessed.
    """
    base = baselines or load_baselines()
    report = MonitoringReport(window_label=window_label, n_rows=int(len(current)))
    report.metrics["baselines"] = {k: v for k, v in base.items() if not k.startswith("_")}
    report.metrics["baseline_origin"] = base.get("_origin", {})

    if len(current) < THRESHOLDS["sample"]["min_rows_overall"]:
        report.notes.append(
            f"Window has {len(current)} rows (< {THRESHOLDS['sample']['min_rows_overall']}): "
            "too small to judge; alerts below are indicative only."
        )

    # ---- 1. data quality: unseen values vs frozen M3-T14 defaults -------- #
    defaults = valid_values
    if defaults is None and INFERENCE_DEFAULTS_PATH.exists():
        defaults = _read_json(INFERENCE_DEFAULTS_PATH)
    if defaults:
        checks = [
            ("category", "valid_categories"),
            ("product_name", "valid_products"),
            ("store_id", "valid_stores"),
            ("region", "valid_regions"),
            ("quality_grade", "valid_quality_grades"),
        ]
        n_unseen_total = 0
        for col, key in checks:
            if col in current.columns and key in defaults:
                unseen = ~current[col].isin(list(defaults[key]))
                n_unseen = int(unseen.sum())
                n_unseen_total += n_unseen
                if n_unseen > 0:
                    pct = 100.0 * n_unseen / max(len(current), 1)
                    sev = ("CRITICAL" if pct > THRESHOLDS["coverage"]["unseen_rows_critical_pct"]
                           else "WARN")
                    report.add(Alert(
                        check="data_quality", track="data", severity=sev,
                        metric=f"unseen_values:{col}", observed=round(pct, 3),
                        limit=THRESHOLDS["coverage"]["unseen_rows_critical_pct"],
                        message=f"{n_unseen} rows ({pct:.2f}%) have a {col} value never seen in training.",
                        action="Confirm the value is genuine (new product/store) and that the "
                               "pipeline defaulting rules in M3-T14 cover it; otherwise fix the feed."))
        report.metrics["unseen_rows_total"] = n_unseen_total
    else:
        report.notes.append("Inference defaults file not found; unseen-value check skipped.")

    # ---- 2. input drift (needs a reference window) ----------------------- #
    if reference is not None and len(reference) > 0:
        report.metrics["drift_3a"] = evaluate_drift(
            report, reference, current, TRACK_3A_DRIFT_FEATURES, track="3A")
        report.metrics["drift_3b"] = evaluate_drift(
            report, reference, current, TRACK_3B_DRIFT_FEATURES, track="3B")
        report.metrics["drift_categorical"] = evaluate_categorical_drift(
            report, reference, current, CATEGORICAL_DRIFT_FEATURES)
    else:
        report.notes.append("No reference window supplied; input-drift checks skipped. "
                            "Use the training-period data (<= 2024-08-07) as the reference.")

    # ---- 3. prediction drift & coverage ---------------------------------- #
    # The reference mean (0.22806) is the *R1* training mean (M3-T07), so the
    # proba-drift check is computed on R1 rows whenever the window carries a
    # region flag; on an all-rows window the mean is legitimately lower
    # (test all-rows mean = 0.19307) and comparing it with the R1 reference
    # would raise a false WARN. Found by the M4-T04 real-data check.
    _is_r1_early = None
    if "is_r1" in current.columns:
        _is_r1_early = current["is_r1"].astype(bool)
    elif "region_flag" in current.columns:
        _is_r1_early = current["region_flag"].astype(str).str.upper() == "R1"
    if "spoil_proba" in current.columns:
        proba_rows = current[_is_r1_early] if _is_r1_early is not None else current
        mean_proba = float(proba_rows["spoil_proba"].mean())
        ref_mean = base["prediction"]["oof_proba_train_r1_mean"]
        shift = abs(mean_proba - ref_mean)
        t = THRESHOLDS["drift"]
        sev = ("CRITICAL" if shift > t["proba_mean_critical_pts"]
               else "WARN" if shift > t["proba_mean_warn_pts"] else "OK")
        report.add(Alert(
            check="prediction_drift", track="3A", severity=sev, metric="mean_spoil_proba_shift",
            observed=round(shift, 4), limit=t["proba_mean_warn_pts"],
            message=f"Mean predicted spoilage probability = {mean_proba:.4f} vs train R1 "
                    f"reference {ref_mean:.4f} (shift {shift:.4f}).",
            action="Correlate with input drift: a proba shift with no input shift suggests "
                   "a pipeline change, not a data change." if sev != "OK" else "No action."))
        report.metrics["mean_spoil_proba"] = round(mean_proba, 5)

    is_r1 = None
    if "is_r1" in current.columns:
        is_r1 = current["is_r1"].astype(bool)
    elif "region_flag" in current.columns:
        is_r1 = current["region_flag"].astype(str).str.upper() == "R1"
    if is_r1 is not None and len(current) > 0:
        r0_share = 100.0 * float((~is_r1).mean())
        ref_r0 = base["optimizer"]["r0_share_pct"]
        shift_pts = abs(r0_share - ref_r0)
        t = THRESHOLDS["coverage"]
        sev = ("CRITICAL" if shift_pts > t["r0_share_critical_pts"]
               else "WARN" if shift_pts > t["r0_share_warn_pts"] else "OK")
        report.add(Alert(
            check="coverage", track="3C", severity=sev, metric="r0_share_shift_pts",
            observed=round(shift_pts, 2), limit=t["r0_share_warn_pts"],
            message=f"R0 (no-recommendation) share = {r0_share:.2f}% vs test {ref_r0:.2f}%.",
            action="A rising R0 share means fewer batches get a recommendation at all; "
                   "check expiry/grade mix first." if sev != "OK" else "No action."))
        report.metrics["r0_share_pct"] = round(r0_share, 2)

    if "confidence_level" in current.columns:
        r1_rows = current[is_r1] if is_r1 is not None else current
        if len(r1_rows) > 0:
            low_share = 100.0 * float((r1_rows["confidence_level"] == "Low").mean())
            t = THRESHOLDS["coverage"]
            sev = ("CRITICAL" if low_share > t["low_confidence_critical_pct"]
                   else "WARN" if low_share > t["low_confidence_warn_pct"] else "OK")
            report.add(Alert(
                check="coverage", track="3C", severity=sev, metric="low_confidence_share_r1_pct",
                observed=round(low_share, 2), limit=t["low_confidence_warn_pct"],
                message=f"Low-confidence share on R1 = {low_share:.2f}% vs test "
                        f"{base['optimizer']['confidence_low_share_r1_pct']:.2f}% (no 'High' level exists by design).",
                action="Recommendations are resting on thinner data support; surface the "
                       "confidence reasons in the dashboard before acting."
                       if sev != "OK" else "No action."))
            report.metrics["low_confidence_share_r1_pct"] = round(low_share, 2)

    # ---- 4. delayed-label performance ------------------------------------ #
    if "was_spoiled" in current.columns and "spoil_proba" in current.columns:
        labelled = current.dropna(subset=["was_spoiled", "spoil_proba"])
        if len(labelled) >= THRESHOLDS["sample"]["min_rows_labelled"]:
            m3a = track_3a_metrics(labelled["was_spoiled"], labelled["spoil_proba"])
            report.metrics["track_3a_performance"] = m3a
            evaluate_track_3a_performance(report, m3a, base)
        else:
            report.notes.append(
                f"Only {len(labelled)} labelled rows for Track 3A "
                f"(< {THRESHOLDS['sample']['min_rows_labelled']}); performance check skipped.")

    if is_r1 is not None and "s_pred" in current.columns:
        r1 = current[is_r1].copy()
        if "s_true" not in r1.columns and {"units_sold", "initial_quantity"} <= set(r1.columns):
            r1["s_true"] = r1["units_sold"] / r1["initial_quantity"].replace(0, np.nan)
        if "s_true" in r1.columns:
            labelled = r1.dropna(subset=["s_true", "s_pred"])
            if len(labelled) >= THRESHOLDS["sample"]["min_rows_r1"]:
                pu_true = pu_pred = None
                if {"base_price", "cost_price", "discount_pct", "initial_quantity"} <= set(labelled.columns):
                    sell = (labelled["base_price"] * (1 - labelled["discount_pct"])).round(2)
                    pu_true = labelled["s_true"] * sell - labelled["cost_price"]
                    pu_pred = labelled["s_pred"] * sell - labelled["cost_price"]
                m3b = track_3b_metrics(labelled["s_true"], labelled["s_pred"], pu_true, pu_pred)
                report.metrics["track_3b_performance_r1"] = m3b
                evaluate_track_3b_performance(report, m3b)
            else:
                report.notes.append(
                    f"Only {len(labelled)} labelled R1 rows for Track 3B "
                    f"(< {THRESHOLDS['sample']['min_rows_r1']}); performance check skipped.")

    return report


def export_thresholds(path: Optional[Path] = None) -> Path:
    """Write the pre-registered thresholds + frozen baselines as one JSON."""
    out = Path(path) if path else REPORTS_DIR / "M4" / "m4_t04_thresholds.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "M4-T04",
        "baselines": {k: v for k, v in load_baselines().items() if not k.startswith("_")},
        "baseline_sources": BASELINE_SOURCES,
        "thresholds": THRESHOLDS,
        "drift_features": {
            "track_3a": TRACK_3A_DRIFT_FEATURES,
            "track_3b": TRACK_3B_DRIFT_FEATURES,
            "categorical": CATEGORICAL_DRIFT_FEATURES,
        },
        "business_labelling": label_business_estimates(),
        "global_caveat": GLOBAL_CAVEAT,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover - manual smoke entry point
    print(export_thresholds())
