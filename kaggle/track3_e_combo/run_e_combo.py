#!/usr/bin/env python3
"""Staged Kaggle GPU runner for Track 3 E_combo (E1 + E2 + E4a LOSO)."""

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
        "(training will continue and save local W&B logs).",
        flush=True,
    )


def _find_single(pattern: str, desc: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 {desc} ({pattern}) under /kaggle/input, got {matches}")
    return matches[0]


def main() -> None:
    _configure_wandb_auth()

    code_root = _find_single("scripts/run_track3_loso_experiment.py", "run_track3_loso_experiment.py").parent.parent.resolve()
    v3_root = _find_single("splits_v3/train.csv", "splits_v3/train.csv").parent.parent.resolve()
    v4_tar = _find_single("v4_additions.tar", "v4_additions.tar").resolve()
    v4_folds_dir = _find_single("folds_manifest.json", "v4_folds/folds_manifest.json").parent.resolve()

    out_dir = Path("/kaggle/working")
    log_path = out_dir / "e_combo_e1_e2_e4a.log"

    cmd = [
        sys.executable,
        "-u",
        str(code_root / "scripts" / "run_track3_loso_experiment.py"),
        "--exp_id", "e_combo_e1_e2_e4a",
        "--transform_preset", "e1_color_illum",
        "--e2_bg_rand",
        "--e2_bg_prob", "0.5",
        "--e4_source_balanced",
        "--seed", "42",
        "--epochs", "50",
        "--batch_size", "64",
        "--num_workers", "4",
        "--v3_root", str(v3_root),
        "--v4_tar", str(v4_tar),
        "--v4_folds_dir", str(v4_folds_dir),
        "--output_dir", str(out_dir),
        "--extract_dir", "/tmp/track3_v4_root",
        "--wandb_entity", "prism-team",
        "--wandb_project", "SIH",
        "--wandb_prefix", "V4_Track3",
        "--max_runtime_hours", "10.5",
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
            raise RuntimeError(f"E_combo runner failed with exit code {rc}")

    state_path = out_dir / "e_combo_e1_e2_e4a_run_state.json"
    summary_path = out_dir / "e_combo_e1_e2_e4a_loso_summary.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("status") == "COMPLETE" and summary_path.exists():
        print("\n=== FINAL e_combo_e1_e2_e4a_loso_summary.json ===", flush=True)
        print(summary_path.read_text(encoding="utf-8"), flush=True)
    else:
        print("\n=== FINAL e_combo_e1_e2_e4a_run_state.json ===", flush=True)
        print(state_path.read_text(encoding="utf-8") if state_path.exists() else "{}", flush=True)


if __name__ == "__main__":
    main()
