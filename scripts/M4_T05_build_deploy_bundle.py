"""
scripts/M4_T05_build_deploy_bundle.py - Assemble minimal runtime bundle into deploy_bundle/.

Copies the runtime files required by app.py (models/*.joblib, models/*.json,
data/processed/*.csv) into the gitignored deploy_bundle/ directory, writes
deploy_bundle/manifest.json with sizes and SHA-256 hashes, warns if any file
exceeds 50 MB or total size exceeds 200 MB, and verifies no bundled JSON
contains machine paths or usernames.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUNDLE_DIR = ROOT / "deploy_bundle"

RUNTIME_FILES: List[str] = [
    "models/preprocessor.joblib",
    "models/track_3a_classifier.joblib",
    "models/track_3a_classifier.json",
    "models/track_3b_regressor.joblib",
    "models/track_3b_regressor.json",
    "models/track_3b_region_support_ref.json",
    "models/track_3c_tier_edges.json",
    "models/track_3_inference_defaults.json",
    "models/track_3_risk_band_edges.json",
    "models/track_3a_explain_ref.json",            # precomputed 3A explanation reference (0.10 MB)
    "data/processed/inventory_snapshot.csv",
    "data/processed/inventory_snapshot_m2_history.csv",  # precomputed M2 history slice (0.007 MB)
    "data/processed/cleaned_dataset.csv",                # still required at runtime by m3_t12_confidence & m4_t03_simulator
    "data/processed/model_ready_3b_dataset.csv",         # still required at runtime by m3_t12_confidence
    # Removed: data/processed/model_ready_m2_dataset.csv (72.09 MB – replaced by inventory_snapshot_m2_history.csv & track_3a_explain_ref.json)
]

SENSITIVE_PATTERNS = ("Users", "Boshra", "EL3ATTY", "hatch", "D:\\", "C:\\", "/home/")


def main() -> int:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    warnings: List[str] = []
    total_bytes = 0

    for rel in RUNTIME_FILES:
        src = ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Required runtime file missing: {rel}")
        dst = BUNDLE_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

        raw = dst.read_bytes()
        sz = len(raw)
        total_bytes += sz
        sha = hashlib.sha256(raw).hexdigest()
        mb = sz / (1024 * 1024)
        if mb > 50.0:
            w = f"WARNING: {rel} is {mb:.2f} MB (> 50 MB limit)"
            warnings.append(w)
            print(w)

        if dst.suffix.lower() == ".json":
            txt = dst.read_text(encoding="utf-8")
            hits = [p for p in SENSITIVE_PATTERNS if p in txt]
            if hits:
                raise ValueError(f"Sensitive pattern(s) {hits} found in bundled JSON: {rel}")

        entries.append({
            "path": rel,
            "bytes": sz,
            "mb": round(mb, 4),
            "sha256": sha,
        })

    total_mb = total_bytes / (1024 * 1024)
    if total_mb > 200.0:
        w = f"WARNING: Total bundle size is {total_mb:.2f} MB (> 200 MB)"
        warnings.append(w)
        print(w)

    manifest = {
        "task": "M4-T05",
        "bundle_dir": "deploy_bundle",
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_mb, 2),
        "warnings": warnings,
        "json_hygiene_passed": True,
        "files": entries,
    }
    manifest_path = BUNDLE_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Bundle assembled: {len(entries)} files, {total_mb:.2f} MB -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
