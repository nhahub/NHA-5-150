"""
Official M4-T05 parity & clean-clone AppTest check:
1. manager_view_table(snapshot, mode="real") with precomputed refs vs. 72 MB CSV fallback
   (spoil_proba, recommended_discount_pct, predicted_profit_at_rec, all string columns, 145 rows).
2. Simulator hypothetical R1 and R0 cases both ways (recommendation + 14-depth whatif_curve + chosen_depth_eval).
3. Clean-clone AppTest on the WORKING TREE + deploy_bundle/ (no model_ready_m2_dataset.csv),
   asserting exceptions == [] and errors == [] on Manager View and Simulator.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.m3_t03_explain as _exp_mod
import src.m3_t14_pipeline as _pipe_mod
import src.m3_t12_confidence as _conf_mod
from src.config import DATA_PROCESSED, MODELS_DIR, INVENTORY_SNAPSHOT_PATH

M2_HIST_PATH = DATA_PROCESSED / "inventory_snapshot_m2_history.csv"
EXPLAIN_REF_PATH = MODELS_DIR / "track_3a_explain_ref.json"
M2_HIST_BAK = DATA_PROCESSED / "_bak_inventory_snapshot_m2_history.csv"
EXPLAIN_REF_BAK = MODELS_DIR / "_bak_track_3a_explain_ref.json"


def _clear_caches() -> None:
    _exp_mod._load_reference_context.cache_clear()
    _pipe_mod._load_m2_history_lookup.cache_clear()
    _conf_mod._get_3a_support_table.cache_clear()
    _conf_mod._get_limited_depth_categories.cache_clear()
    _conf_mod._get_record_meta_lookup.cache_clear()


def _compare_numeric(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    nan_mismatch = int(np.sum(a_nan != b_nan))
    valid = ~a_nan & ~b_nan
    max_diff = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else 0.0
    return max_diff, nan_mismatch


def main() -> int:
    snap = pd.read_csv(INVENTORY_SNAPSHOT_PATH)
    assert len(snap) == 145, f"Expected 145 snapshot rows, got {len(snap)}"

    print("=== 1. Manager View Parity (145 rows, precomputed vs 72 MB fallback) ===")
    assert M2_HIST_PATH.exists(), f"Missing: {M2_HIST_PATH}"
    assert EXPLAIN_REF_PATH.exists(), f"Missing: {EXPLAIN_REF_PATH}"

    _clear_caches()
    mv_a = _pipe_mod.manager_view_table(snap, mode="real")

    M2_HIST_PATH.rename(M2_HIST_BAK)
    EXPLAIN_REF_PATH.rename(EXPLAIN_REF_BAK)
    try:
        _clear_caches()
        mv_b = _pipe_mod.manager_view_table(snap, mode="real")
    finally:
        M2_HIST_BAK.rename(M2_HIST_PATH)
        EXPLAIN_REF_BAK.rename(EXPLAIN_REF_PATH)

    tbl_a = mv_a["table"].set_index("record_id").sort_index()
    tbl_b = mv_b["table"].set_index("record_id").sort_index()
    raw_a = mv_a["raw_results"].set_index("record_id").sort_index()
    raw_b = mv_b["raw_results"].set_index("record_id").sort_index()

    n_diffs = 0
    num_checks = [
        ("raw_results.spoil_proba", raw_a["spoil_proba"].to_numpy(float), raw_b["spoil_proba"].to_numpy(float)),
        ("table.spoil_chance_pct", tbl_a["spoil_chance_pct"].to_numpy(float), tbl_b["spoil_chance_pct"].to_numpy(float)),
        ("table.recommended_discount_pct", tbl_a["recommended_discount_pct"].to_numpy(float), tbl_b["recommended_discount_pct"].to_numpy(float)),
        ("raw_results.predicted_profit_at_rec", raw_a["predicted_profit_at_rec"].to_numpy(float), raw_b["predicted_profit_at_rec"].to_numpy(float)),
        ("table.simulated_profit_at_rec", tbl_a["simulated_profit_at_rec"].to_numpy(float), tbl_b["simulated_profit_at_rec"].to_numpy(float)),
    ]
    for name, va, vb in num_checks:
        md, nm = _compare_numeric(va, vb)
        ok = (md == 0.0 and nm == 0)
        if not ok:
            n_diffs += 1
        print(f"  {name}: max_abs_diff={md:.2e}, nan_mismatch={nm} [{'OK' if ok else 'DIFF'}]")

    for col in ["risk_band", "recommended_tier", "confidence_level", "confidence_reasons", "top_factors"]:
        sa = tbl_a[col].fillna("").astype(str).to_numpy()
        sb = tbl_b[col].fillna("").astype(str).to_numpy()
        eq = int(np.sum(sa == sb))
        ok = (eq == len(tbl_a))
        if not ok:
            n_diffs += 1
        print(f"  table.{col}: exact_equal={eq}/{len(tbl_a)} [{'OK' if ok else 'DIFF'}]")

    strip_ok = (mv_a["summary_strip"] == mv_b["summary_strip"])
    if not strip_ok:
        n_diffs += 1
    print(f"  summary_strip equal: {strip_ok}")
    assert n_diffs == 0, f"Manager View parity failed ({n_diffs} column(s) differ)."

    print("\n=== 2. Simulator Hypothetical R1 & R0 Parity (incl. 14-depth curve) ===")
    inp_r1 = {
        "category": "Bakery", "product_name": "Bread", "store_id": "STORE_034",
        "days_until_expiry": 3, "initial_quantity": 50, "base_price": 5.0,
        "cost_price": 3.0, "quality_grade": "C", "discount_pct": 0.15,
    }
    inp_r0 = {
        "category": "Bakery", "product_name": "Bread", "store_id": "STORE_034",
        "days_until_expiry": 8, "initial_quantity": 50, "base_price": 5.0,
        "cost_price": 3.0, "quality_grade": "A", "discount_pct": 0.0,
    }

    _clear_caches()
    sim_r1_a = _pipe_mod.simulate(inp_r1)
    _clear_caches()
    sim_r0_a = _pipe_mod.simulate(inp_r0)

    M2_HIST_PATH.rename(M2_HIST_BAK)
    EXPLAIN_REF_PATH.rename(EXPLAIN_REF_BAK)
    try:
        _clear_caches()
        sim_r1_b = _pipe_mod.simulate(inp_r1)
        _clear_caches()
        sim_r0_b = _pipe_mod.simulate(inp_r0)
    finally:
        M2_HIST_BAK.rename(M2_HIST_PATH)
        EXPLAIN_REF_BAK.rename(EXPLAIN_REF_PATH)

    for tag, ra, rb in [("R1", sim_r1_a, sim_r1_b), ("R0", sim_r0_a, sim_r0_b)]:
        rec_a, rec_b = ra["recommendation"], rb["recommendation"]
        rec_diffs = []
        for k in sorted(rec_a.keys()):
            va, vb = rec_a[k], rec_b[k]
            if isinstance(va, (float, np.floating)) and isinstance(vb, (float, np.floating)):
                if np.isnan(va) and np.isnan(vb):
                    continue
                if abs(float(va) - float(vb)) > 0.0:
                    rec_diffs.append((k, va, vb))
            elif va != vb:
                rec_diffs.append((k, va, vb))
        curve_a, curve_b = ra["whatif_curve"], rb["whatif_curve"]
        curve_diffs = []
        for col in curve_a.columns:
            sa, sb = curve_a[col], curve_b[col]
            if pd.api.types.is_numeric_dtype(sa):
                md, nm = _compare_numeric(sa.to_numpy(float), sb.to_numpy(float))
                if md > 0.0 or nm > 0:
                    curve_diffs.append((col, md, nm))
            else:
                mm = int(np.sum(sa.fillna("").astype(str).to_numpy() != sb.fillna("").astype(str).to_numpy()))
                if mm > 0:
                    curve_diffs.append((col, mm))
        chosen_eq = (ra["chosen_depth_eval"] == rb["chosen_depth_eval"])
        print(f"  [{tag}] recommendation keys={len(rec_a)}, diffs={rec_diffs}; whatif_curve={curve_a.shape}, diffs={curve_diffs}; chosen_depth_eval={chosen_eq}")
        print(f"  [{tag}] spoil_proba={rec_a.get('spoil_proba'):.8f}, tier={rec_a.get('tier')}, rec_depth={rec_a.get('recommended_depth')}, pred_profit_at_rec={rec_a.get('predicted_profit_at_rec')}, conf={rec_a.get('confidence_level')}")
        assert not rec_diffs and not curve_diffs and chosen_eq, f"Simulator {tag} parity failed"

    print("\n=== 3. Clean-Clone AppTest (Working Tree + deploy_bundle/, no model_ready_m2_dataset.csv) ===")
    bundle_dir = ROOT / "deploy_bundle"
    bundle_files = sorted([p for p in bundle_dir.rglob("*") if p.is_file() and p.name != "manifest.json"])
    assert bundle_files, "deploy_bundle/ is empty; run scripts/M4_T05_build_deploy_bundle.py first."

    with tempfile.TemporaryDirectory(prefix="smart_shelf_parity_apptest_") as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "repo.zip"
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "-o", str(zip_path), "HEAD"], check=True)
        clone = tmp_path / "repo"
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(clone)

        modified = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--name-only", "HEAD"], text=True).splitlines()
        for rel in modified:
            rel = rel.strip()
            if rel and (ROOT / rel).exists():
                dst = clone / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dst)

        for p in bundle_files:
            rel = p.relative_to(bundle_dir)
            dst = clone / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

        assert not (clone / "data/processed/model_ready_m2_dataset.csv").exists()
        apptest_code = (
            "import sys\n"
            "sys.path.insert(0, '.')\n"
            "from streamlit.testing.v1 import AppTest\n"
            "at = AppTest.from_file('app.py', default_timeout=120)\n"
            "at.run()\n"
            "print('  Initial exceptions:', list(at.exception))\n"
            "print('  Initial errors:', [e.value for e in at.error])\n"
            "assert len(at.exception) == 0 and len(at.error) == 0\n"
            "submits = [b for b in at.button if 'Run simulation' in (b.label or '')]\n"
            "assert len(submits) == 1\n"
            "submits[0].click().run()\n"
            "print('  After Run simulation exceptions:', list(at.exception))\n"
            "print('  After Run simulation errors:', [e.value for e in at.error])\n"
            "assert len(at.exception) == 0 and len(at.error) == 0\n"
        )
        test_file = clone / "_apptest_parity.py"
        test_file.write_text(apptest_code, encoding="utf-8")
        res = subprocess.run([sys.executable, str(test_file)], capture_output=True, text=True, cwd=str(clone))
        print(res.stdout.rstrip())
        if res.returncode != 0:
            print(res.stderr.rstrip())
            return res.returncode

    print("\n=== All official parity & clean-clone AppTest checks passed. ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
