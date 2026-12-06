#!/usr/bin/env python3
"""Staged Kaggle GPU runner for Track 3 E5 (Frozen DINOv2 + CLIP Ceiling)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def _configure_wandb_auth() -> None:
    if os.environ.get("WANDB_API_KEY"):
        print("[kaggle_runner] WANDB_API_KEY already set in environment (live logging enabled).", flush=True)
        return
    try:
        from kaggle_secrets import UserSecretsClient
        key = UserSecretsClient().get_secret("WANDB_API_KEY")
        if key and str(key).strip():
            os.environ["WANDB_API_KEY"] = str(key).strip()
            print("[kaggle_runner] W&B API key loaded from Kaggle Secrets (live logging enabled).", flush=True)
            return
    except Exception:
        pass
    os.environ["WANDB_MODE"] = "offline"
    print(
        "[kaggle_runner] WANDB_API_KEY Kaggle Secret not attached; falling back to WANDB_MODE=offline "
        "(E5 will continue and save local W&B logs).",
        flush=True,
    )


def _find_single(pattern: str, desc: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 {desc} ({pattern}) under /kaggle/input, got {matches}")
    return matches[0]


def main() -> None:
    _configure_wandb_auth()

    code_root = _find_single("train/run_e5_frozen_ceiling.py", "run_e5_frozen_ceiling.py").parent.parent.resolve()
    v3_root = _find_single("splits_v3/train.csv", "splits_v3/train.csv").parent.parent.resolve()
    v4_tar = _find_single("v4_additions.tar", "v4_additions.tar").resolve()
    v4_folds_dir = _find_single("folds_manifest.json", "v4_folds/folds_manifest.json").parent.resolve()

    v4_all_matches = sorted(Path("/kaggle/input").rglob("v4_all_images.csv"))
    out_dir = Path("/kaggle/working")
    log_path = out_dir / "e5_frozen_ceiling.log"

    cmd = [
        sys.executable,
        "-u",
        str(code_root / "train" / "run_e5_frozen_ceiling.py"),
        "--v3_root", str(v3_root),
        "--v4_tar", str(v4_tar),
        "--v4_folds_dir", str(v4_folds_dir),
        "--output_dir", str(out_dir),
        "--extract_dir", "/kaggle/working/v4_additions",
        "--cache_dir", "/kaggle/working/cache",
        "--extract_batch_size", "64",
        "--num_workers", "4",
        "--linear_epochs", "50",
        "--seed", "42",
        "--wandb_entity", "prism-team",
        "--wandb_project", "SIH",
        "--wandb_prefix", "V4_Track3",
        "--pretrained",
    ]
    if len(v4_all_matches) == 1:
        cmd.extend(["--v4_all_csv", str(v4_all_matches[0].resolve())])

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
            raise RuntimeError(f"E5 frozen ceiling runner failed with exit code {rc}")

    summary_path = out_dir / "e5_frozen_ceiling_summary.json"
    if summary_path.exists():
        print("\n=== FINAL e5_frozen_ceiling_summary.json ===", flush=True)
        print(summary_path.read_text(encoding="utf-8"), flush=True)
    else:
        state_path = out_dir / "e5_frozen_ceiling_run_state.json"
        print("\n=== FINAL e5_frozen_ceiling_run_state.json ===", flush=True)
        print(state_path.read_text(encoding="utf-8") if state_path.exists() else "{}", flush=True)


if __name__ == "__main__":
    main()
