#!/usr/bin/env python3
"""Kaggle CPU runner for Track 2 Deliverable 2 (Build V4 Dataset, FG-SSIM Rice verification, and LOSO folds)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def _find_single(pattern: str, desc: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 {desc} ({pattern}) under /kaggle/input, got {matches}")
    return matches[0]


def main() -> None:
    code_root = _find_single("scripts/build_v4_dataset.py", "build_v4_dataset.py").parent.parent.resolve()
    v3_root = _find_single("splits_v3/train.csv", "splits_v3/train.csv").parent.parent.resolve()
    t2_inv = _find_single("t2_folder_inventory.csv", "t2_folder_inventory.csv").resolve()
    t2_root = t2_inv.parent.resolve()

    v3_packaged_csv = code_root / "splits_v3_packaged" / "all_images.csv"
    v3_dedup_clusters_csv = code_root / "artifacts" / "audit" / "loso" / "dedup_clusters.csv"
    t2_confirmed_csv = t2_root / "t2_confirmed_duplicates.csv"
    raw_tars_dir = t2_root / "raw_tars"
    if not raw_tars_dir.is_dir():
        raw_tars_dir = _find_single("sugarcane_7class.tar", "sugarcane_7class.tar").parent.resolve()

    for p in (v3_packaged_csv, v3_dedup_clusters_csv, t2_inv, t2_confirmed_csv):
        if not p.exists():
            raise FileNotFoundError(f"Required input file missing: {p}")

    out_dir = Path("/kaggle/working")
    log_path = out_dir / "v4_build.log"
    v4_tar_path = out_dir / "v4_additions.tar"
    extract_dir = Path("/tmp/track2_v4_extract")

    print(f"[run_build_v4] code_root             = {code_root}", flush=True)
    print(f"[run_build_v4] v3_root               = {v3_root}", flush=True)
    print(f"[run_build_v4] t2_root               = {t2_root}", flush=True)
    print(f"[run_build_v4] raw_tars_dir          = {raw_tars_dir}", flush=True)
    print(f"[run_build_v4] v3_packaged_csv       = {v3_packaged_csv}", flush=True)
    print(f"[run_build_v4] v3_dedup_clusters_csv = {v3_dedup_clusters_csv}", flush=True)

    cmd = [
        sys.executable,
        "-u",
        str(code_root / "scripts" / "build_v4_dataset.py"),
        "--v3_packaged_csv", str(v3_packaged_csv),
        "--v3_dedup_clusters_csv", str(v3_dedup_clusters_csv),
        "--v3_root", str(v3_root),
        "--t2_inventory_csv", str(t2_inv),
        "--t2_confirmed_csv", str(t2_confirmed_csv),
        "--raw_tars_dir", str(raw_tars_dir),
        "--output_dir", str(out_dir),
        "--v4_tar_path", str(v4_tar_path),
        "--extract_dir", str(extract_dir),
        "--workers", "4",
    ]

    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(code_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"build_v4_dataset.py failed with exit code {rc}")

    summary_path = out_dir / "v4_build_summary.json"
    print("\n=== FINAL v4_build_summary.json ===", flush=True)
    print(summary_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
