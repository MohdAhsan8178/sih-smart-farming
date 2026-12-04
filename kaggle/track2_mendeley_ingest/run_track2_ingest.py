#!/usr/bin/env python3
"""Kaggle CPU runner for Track 2 Deliverable 1 (Mendeley ingest, audit, and dedup)."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def _ensure_package(pkg: str, import_name: str = "") -> None:
    mod = import_name or pkg
    if importlib.util.find_spec(mod) is None:
        print(f"[kaggle_runner] Installing missing package: {pkg}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def main() -> None:
    _ensure_package("imagehash")
    _ensure_package("scikit-image", "skimage")

    code_matches = list(Path("/kaggle/input").rglob("scripts/track2_mendeley_audit.py"))
    if len(code_matches) != 1:
        raise RuntimeError(f"Expected 1 scripts/track2_mendeley_audit.py under /kaggle/input, got {code_matches}")
    code_root = code_matches[0].parent.parent.resolve()

    v3_matches = list(Path("/kaggle/input").rglob("splits_v3/train.csv"))
    if len(v3_matches) != 1:
        raise RuntimeError(f"Expected 1 splits_v3/train.csv under /kaggle/input, got {v3_matches}")
    v3_root = v3_matches[0].parent.parent.resolve()

    v3_csv = code_root / "splits_v3_packaged" / "all_images.csv"
    if not v3_csv.exists():
        raise FileNotFoundError(f"Missing V3 manifest: {v3_csv}")

    print(f"[kaggle_runner] code_root = {code_root}", flush=True)
    print(f"[kaggle_runner] v3_root   = {v3_root}", flush=True)
    print(f"[kaggle_runner] v3_csv    = {v3_csv}", flush=True)

    out_dir = Path("/kaggle/working")
    log_path = out_dir / "t2_audit.log"

    cmd = [
        sys.executable,
        "-u",
        str(code_root / "scripts" / "track2_mendeley_audit.py"),
        "--v3_csv", str(v3_csv),
        "--v3_root", str(v3_root),
        "--tmp_dl_dir", "/tmp/track2_downloads",
        "--raw_dir", "/tmp/track2_raw",
        "--output_dir", str(out_dir),
        "--tar_dir", str(out_dir / "raw_tars"),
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
            raise RuntimeError(f"track2_mendeley_audit.py failed with exit code {rc}")

    summary_path = out_dir / "t2_summary.json"
    print("\n=== FINAL t2_summary.json ===", flush=True)
    print(summary_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
