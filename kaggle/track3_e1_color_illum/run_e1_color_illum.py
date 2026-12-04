#!/usr/bin/env python3
"""Staged Kaggle GPU runner for Track 3 E1 (Color/Illumination Invariance LOSO)."""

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
    code_root = _find_single("scripts/run_track3_loso_experiment.py", "run_track3_loso_experiment.py").parent.parent.resolve()
    v3_root = _find_single("splits_v3/train.csv", "splits_v3/train.csv").parent.parent.resolve()
    v4_tar = _find_single("v4_additions.tar", "v4_additions.tar").resolve()
    v4_folds_dir = _find_single("folds_manifest.json", "v4_folds/folds_manifest.json").parent.resolve()

    out_dir = Path("/kaggle/working")
    log_path = out_dir / "e1_color_illum.log"

    cmd = [
        sys.executable,
        "-u",
        str(code_root / "scripts" / "run_track3_loso_experiment.py"),
        "--exp_id", "e1_color_illum",
        "--transform_preset", "e1_color_illum",
        "--seed", "42",
        "--epochs", "50",
        "--batch_size", "64",
        "--num_workers", "4",
        "--v3_root", str(v3_root),
        "--v4_tar", str(v4_tar),
        "--v4_folds_dir", str(v4_folds_dir),
        "--output_dir", str(out_dir),
        "--extract_dir", "/tmp/track3_v4_root",
        "--pretrained",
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
            raise RuntimeError(f"E1 color/illum runner failed with exit code {rc}")

    summary_path = out_dir / "e1_color_illum_loso_summary.json"
    print("\n=== FINAL e1_color_illum_loso_summary.json ===", flush=True)
    print(summary_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
