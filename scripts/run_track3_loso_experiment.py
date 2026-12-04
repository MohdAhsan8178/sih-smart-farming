#!/usr/bin/env python3
"""Reusable Track 3 LOSO Training + Evaluation Runner (local synthetic & Kaggle GPU).

Extracts v4_additions.tar to a temporary working directory (cleaned before exit),
verifies 100% of referenced v4_additions paths exist, trains all folds in v4_folds_dir
with fold-aware 0-count class weights and specified --transform_preset, evaluates
each fold's EMA checkpoint via scripts/eval_loso_fold.py, and aggregates into:
  - <output_dir>/<exp_id>_loso_summary.json
  - <output_dir>/<exp_id>_per_class_recall.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set

import albumentations as A
import pandas as pd
import timm
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_loso_fold import aggregate_loso_folds, evaluate_single_fold
from train import train_model_a


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_and_verify_v4_tar(
    v4_tar: Path,
    extract_root: Path,
    fold_dirs: Sequence[Path],
) -> None:
    """Safely extract v4_additions.tar into extract_root and verify all referenced v4_additions files exist."""
    if not v4_tar.exists():
        raise FileNotFoundError(f"v4_additions.tar not found: {v4_tar}")
    extract_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_files = 0
    print(f"[track3_runner] Extracting {v4_tar} -> {extract_root}...", flush=True)
    with tarfile.open(v4_tar, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = member.name.lstrip("./")
            if ".." in Path(rel).parts:
                raise RuntimeError(f"Unsafe path in tar archive: {member.name}")
            dest = extract_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is not None:
                with src_f, open(dest, "wb") as out_f:
                    shutil.copyfileobj(src_f, out_f)
            n_files += 1
    print(f"[track3_runner] Extracted {n_files:,} files in {time.time() - t0:.1f}s", flush=True)

    # Verify 100% of v4_additions files referenced in fold CSVs exist on disk
    referenced: Set[str] = set()
    for fdir in fold_dirs:
        for csv_name in ("train.csv", "val.csv", "test_loso.csv"):
            csv_p = fdir / csv_name
            if not csv_p.exists():
                raise FileNotFoundError(f"Missing fold CSV: {csv_p}")
            df = pd.read_csv(csv_p)
            if "storage_root" not in df.columns:
                raise ValueError(f"Fold CSV {csv_p} missing 'storage_root' column")
            v4_paths = df.loc[df["storage_root"].astype(str) == "v4_additions", "path"].astype(str)
            referenced.update(v4_paths.tolist())

    missing = [p for p in sorted(referenced) if not (extract_root / p).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(referenced)} v4_additions files after tar extraction! "
            f"First missing: {missing[:5]}"
        )
    print(f"[track3_runner] Verified {len(referenced):,}/{len(referenced):,} v4_additions paths exist.", flush=True)


def run_loso_experiment(
    exp_id: str,
    transform_preset: str,
    seed: int,
    epochs: int,
    batch_size: int,
    num_workers: int,
    v3_root: Path,
    v4_tar: Path,
    v4_folds_dir: Path,
    output_dir: Path,
    max_steps: Optional[int] = None,
    pretrained: bool = True,
    device: str = "auto",
    extract_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full LOSO training + EMA evaluation across all folds in v4_folds_dir."""
    t_start = time.time()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    v3_root = Path(v3_root).resolve()
    v4_tar = Path(v4_tar).resolve()
    v4_folds_dir = Path(v4_folds_dir).resolve()

    if device == "auto":
        dev = torch.device(
            "cuda" if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU/MPS"
    print(
        f"[track3_runner] Start UTC={_utc_now()} | exp_id={exp_id} | preset={transform_preset} | "
        f"seed={seed} | epochs={epochs} | batch_size={batch_size} | num_workers={num_workers} | "
        f"device={dev} ({gpu_name}) | pretrained={pretrained} | max_steps={max_steps}",
        flush=True,
    )
    print(
        f"[track3_runner] Versions: torch={torch.__version__} | timm={timm.__version__} | "
        f"albumentations={A.__version__}",
        flush=True,
    )

    fold_dirs = sorted(
        (p for p in v4_folds_dir.iterdir() if p.is_dir() and p.name.startswith("fold_")),
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_* directories found under {v4_folds_dir}")

    extract_root = (
        Path(extract_dir).resolve()
        if extract_dir is not None
        else (output_dir / f"_tmp_v4_root_{os.getpid()}")
    )
    try:
        _extract_and_verify_v4_tar(v4_tar=v4_tar, extract_root=extract_root, fold_dirs=fold_dirs)
        storage_root_map = {"v3": v3_root, "v4_additions": extract_root}
        storage_root_map_arg = f"v3={v3_root},v4_additions={extract_root}"

        fold_results: List[Dict[str, Any]] = []
        for fdir in fold_dirs:
            fold_idx = int(fdir.name.split("_")[1])
            fold_out_dir = output_dir / f"fold_{fold_idx}"
            fold_out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_out = fold_out_dir / "best.pt"
            metrics_out = fold_out_dir / "train_metrics.json"

            print(f"\n[track3_runner] === TRAINING FOLD {fold_idx} ({_utc_now()}) ===", flush=True)
            train_argv = [
                "--stage", "1",
                "--transform_preset", transform_preset,
                "--compute_weights_from_train",
                "--storage_root_map", storage_root_map_arg,
                "--train_csv", str(fdir / "train.csv"),
                "--val_csv", str(fdir / "val.csv"),
                "--data_dir", str(v3_root),
                "--epochs", str(epochs),
                "--batch_size", str(batch_size),
                "--num_workers", str(num_workers),
                "--seed", str(seed),
                "--device", str(dev),
                "--out", str(ckpt_out),
                "--metrics_out", str(metrics_out),
                "--no_wandb",
                "--no_eval_splits",
            ]
            if max_steps is not None:
                train_argv.extend(["--max_steps", str(max_steps)])
            if pretrained:
                train_argv.append("--pretrained")
            else:
                train_argv.append("--no_pretrained")

            train_model_a.main(train_argv)

            print(f"\n[track3_runner] === EVALUATING FOLD {fold_idx} EMA ({_utc_now()}) ===", flush=True)
            res = evaluate_single_fold(
                fold_idx=fold_idx,
                ckpt_path=ckpt_out,
                val_csv=fdir / "val.csv",
                test_csv=fdir / "test_loso.csv",
                output_dir=fold_out_dir,
                eval_weights="ema",
                root_dir=v3_root,
                storage_root_map=storage_root_map,
                batch_size=batch_size,
                num_workers=num_workers,
                device=dev,
                seed=seed,
                max_steps=max_steps,
            )
            fold_results.append(res)

        summary = aggregate_loso_folds(
            fold_results=fold_results,
            output_dir=output_dir,
            prefix=exp_id,
        )
        summary["exp_id"] = exp_id
        summary["transform_preset"] = transform_preset
        summary["seed"] = int(seed)
        summary["epochs"] = int(epochs)
        summary["batch_size"] = int(batch_size)
        summary["elapsed_seconds"] = round(time.time() - t_start, 2)
        summary["finished_utc"] = _utc_now()
        summary_path = output_dir / f"{exp_id}_loso_summary.json"
        import json
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(
            f"\n[track3_runner] DONE UTC={_utc_now()} | elapsed={summary['elapsed_seconds']}s | "
            f"loso_macro_f1_mean={summary['loso_macro_f1_mean']:.4f} | "
            f"loso_macro_f1_worst={summary['loso_macro_f1_worst']:.4f}",
            flush=True,
        )
        return summary
    finally:
        if extract_root.exists():
            shutil.rmtree(extract_root, ignore_errors=True)
            print(f"[track3_runner] Cleaned temporary directory {extract_root}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Track 3 LOSO experiment end-to-end.")
    parser.add_argument("--exp_id", type=str, required=True)
    parser.add_argument(
        "--transform_preset",
        type=str,
        default="baseline",
        choices=["auto", "baseline", "stage2", "e1_color_illum"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--v3_root", type=str, required=True)
    parser.add_argument("--v4_tar", type=str, required=True)
    parser.add_argument("--v4_folds_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no_pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--extract_dir", type=str, default="")
    args = parser.parse_args(argv)

    run_loso_experiment(
        exp_id=args.exp_id,
        transform_preset=args.transform_preset,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        v3_root=Path(args.v3_root),
        v4_tar=Path(args.v4_tar),
        v4_folds_dir=Path(args.v4_folds_dir),
        output_dir=Path(args.output_dir),
        max_steps=args.max_steps,
        pretrained=args.pretrained,
        device=args.device,
        extract_dir=Path(args.extract_dir) if args.extract_dir else None,
    )


if __name__ == "__main__":
    main()
