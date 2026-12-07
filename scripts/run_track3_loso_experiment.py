#!/usr/bin/env python3
"""Reusable Track 3 LOSO Training + Evaluation Runner (local synthetic & Kaggle GPU).

Extracts v4_additions.tar to a temporary working directory (cleaned before exit),
verifies 100% of referenced v4_additions paths exist, trains all folds in v4_folds_dir
with fold-aware 0-count class weights and specified --transform_preset, supports
10.5h wall-clock checkpoint-and-exit guard + clean resume, logs per-fold LOSO/L4/L5
metrics to W&B, evaluates each fold's EMA checkpoint via scripts/eval_loso_fold.py,
and aggregates into:
  - <output_dir>/<exp_id>_loso_summary.json
  - <output_dir>/<exp_id>_per_class_recall.csv
  - <output_dir>/<exp_id>_run_state.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    wandb = None  # type: ignore
    HAS_WANDB = False

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES
from scripts.eval_loso_fold import aggregate_loso_folds, evaluate_single_fold
from train import train_model_a
from train.leaf_mask import build_e2_mask_cache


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


def _seed_resume_dir(resume_from_dir: Optional[Path], output_dir: Path, exp_id: str) -> None:
    """Copy existing fold_* checkpoints/evals and run_state from resume_from_dir into output_dir."""
    if resume_from_dir is None:
        return
    src = Path(resume_from_dir).resolve()
    dst = Path(output_dir).resolve()
    if not src.exists():
        raise FileNotFoundError(f"--resume_from_dir not found: {src}")
    if src == dst:
        return

    copied = 0
    for item in sorted(src.iterdir()):
        if item.is_dir() and item.name.startswith("fold_"):
            dst_sub = dst / item.name
            dst_sub.mkdir(parents=True, exist_ok=True)
            for f in item.iterdir():
                if f.is_file():
                    target = dst_sub / f.name
                    if not target.exists():
                        shutil.copy2(f, target)
                        copied += 1
        elif item.is_file() and item.name == f"{exp_id}_run_state.json":
            target = dst / item.name
            if not target.exists():
                shutil.copy2(item, target)
                copied += 1
    print(f"[track3_runner] Seeded {copied} file(s) from resume_from_dir={src} -> {dst}", flush=True)


def _write_run_state(output_dir: Path, exp_id: str, payload: Dict[str, Any]) -> Path:
    state_path = output_dir / f"{exp_id}_run_state.json"
    with open(state_path, "w") as f:
        json.dump(payload, f, indent=2)
    return state_path


def _log_post_fold_wandb_summary(
    fold_idx: int,
    fold_res: Dict[str, Any],
    ckpt_best: Path,
    ckpt_last: Path,
    wandb_entity: str,
    wandb_project: str,
    wandb_name: str,
    wandb_group: str,
    wandb_tags: Sequence[str],
) -> None:
    """Resume the fold's W&B run briefly to attach LOSO/L4/L5 evaluation summary and recall table."""
    if not HAS_WANDB or wandb is None:
        return
    try:
        run_id: Optional[str] = None
        for ck_p in (ckpt_best, ckpt_last):
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu")
                if ck.get("wandb_run_id"):
                    run_id = str(ck["wandb_run_id"])
                    break

        init_kwargs: Dict[str, Any] = {
            "entity": wandb_entity,
            "project": wandb_project,
            "name": wandb_name,
            "group": wandb_group,
            "tags": list(wandb_tags),
            "resume": "allow",
        }
        if run_id is not None:
            init_kwargs["id"] = run_id

        run = wandb.init(**init_kwargs)
        val_m = fold_res["val_metrics"]
        test_m = fold_res["test_loso_metrics"]
        l5 = fold_res["l5_calibration"]
        l4 = fold_res["l4_probes"]

        summary_updates = {
            "loso/test_macro_f1": float(test_m["macro_f1"]),
            "loso/test_top1": float(test_m["top1"]),
            "loso/val_macro_f1": float(val_m["macro_f1"]),
            "loso/val_top1": float(val_m["top1"]),
            "loso/val_minus_test_f1_gap": float(val_m["macro_f1"] - test_m["macro_f1"]),
            "l5/T_cal_val": float(l5["T_cal_val"]),
            "l5/ood_ece_T_cal_val": float(l5["temperatures"]["T_cal_val"]["ece_15bin"]),
            "l5/ood_ece_T_1.0": float(l5["temperatures"]["T_1.0"]["ece_15bin"]),
            "l5/ood_ece_T_ood_diag": float(l5["temperatures"]["T_ood_diag"]["ece_15bin"]),
            "l5/sel_risk_80pct_msp_T_cal_val": float(l5["temperatures"]["T_cal_val"]["selective_risk_80pct_msp"]),
            "l5/sel_risk_80pct_neg_energy": float(l5["temperatures"]["T_1.0"]["selective_risk_80pct_neg_energy"]),
            "l4/bg_only_acc_val": float(l4["bg_only_val"]["bg_only_acc_overall"]),
            "l4/bg_only_acc_test_loso": float(l4["bg_only_test_loso"]["bg_only_acc_overall"]),
            "l4/source_probe_acc_seen_val": l4["source_probe_seen_val"].get("probe_top1_accuracy"),
            "l4/source_probe_acc_unseen_test_loso": l4["source_probe_unseen_test_loso"].get("probe_top1_accuracy"),
        }
        target_summary = getattr(run, "summary", None) if run is not None else getattr(getattr(wandb, "run", None), "summary", None)
        if target_summary is not None:
            for k, v in summary_updates.items():
                target_summary[k] = v

        per_class = test_m.get("per_class", {})
        table_rows = []
        for cls in CLASS_NAMES:
            info = per_class.get(cls, {})
            table_rows.append([
                cls,
                int(info.get("support", 0) or 0),
                float(info["recall"]) if info.get("recall") is not None else None,
                float(info["f1"]) if info.get("f1") is not None else None,
            ])
        table = wandb.Table(columns=["class_name", "support", "recall", "f1"], data=table_rows)
        wandb.log({"loso/per_class_recall_table": table})
        wandb.finish()
        print(f"[track3_runner] Updated W&B LOSO/L4/L5 summary for fold {fold_idx} (run_id={run_id})", flush=True)
    except Exception as exc:
        print(f"[track3_runner] WARNING: Post-fold W&B summary logging ignored for fold {fold_idx}: {exc}", flush=True)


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
    use_wandb: bool = True,
    wandb_entity: str = "prism-team",
    wandb_project: str = "SIH",
    wandb_prefix: str = "V4_Track3",
    max_runtime_hours: float = 0.0,
    resume_from_dir: Optional[Path] = None,
    e2_bg_rand: bool = False,
    e2_bg_prob: float = 0.5,
    slicing_factor: int = 0,
    e3_tile_view: bool = False,
    e3_min_veg_frac: float = 0.40,
    e4_source_balanced: bool = False,
    e4_groupdro: bool = False,
    groupdro_eta: float = 0.01,
) -> Dict[str, Any]:
    """Run full LOSO training + EMA evaluation across all folds in v4_folds_dir."""
    t_start = time.time()
    deadline_epoch_ts = (t_start + float(max_runtime_hours) * 3600.0) if max_runtime_hours > 0.0 else None

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    v3_root = Path(v3_root).resolve()
    v4_tar = Path(v4_tar).resolve()
    v4_folds_dir = Path(v4_folds_dir).resolve()

    _seed_resume_dir(resume_from_dir=resume_from_dir, output_dir=output_dir, exp_id=exp_id)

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
        f"device={dev} ({gpu_name}) | pretrained={pretrained} | max_steps={max_steps} | "
        f"use_wandb={use_wandb} | max_runtime_hours={max_runtime_hours}",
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
    e2_cache_dir = output_dir / "e2_mask_cache"
    e2_cache_path: Optional[Path] = None
    try:
        _extract_and_verify_v4_tar(v4_tar=v4_tar, extract_root=extract_root, fold_dirs=fold_dirs)
        storage_root_map = {"v3": v3_root, "v4_additions": extract_root}
        storage_root_map_arg = f"v3={v3_root},v4_additions={extract_root}"

        if e2_bg_rand:
            train_frames = [pd.read_csv(fdir / "train.csv") for fdir in fold_dirs]
            train_union = pd.concat(train_frames, ignore_index=True)
            e2_cache_dir.mkdir(parents=True, exist_ok=True)
            e2_cache_path = e2_cache_dir / "e2_masks.npz"
            e2_stats = build_e2_mask_cache(
                df_unique=train_union,
                root_dir=v3_root,
                storage_root_map=storage_root_map,
                cache_path=e2_cache_path,
                num_workers=max(1, int(num_workers)),
            )
            stats_out = output_dir / f"{exp_id}_e2_mask_cache_stats.json"
            with open(stats_out, "w") as f:
                json.dump(e2_stats, f, indent=2)
            print(
                f"[track3_runner] Built E2 mask cache: {e2_stats['n_usable']}/{e2_stats['n_total']} "
                f"usable ({e2_stats['usable_rate']*100:.1f}%) in {e2_stats['elapsed_seconds']}s -> {stats_out}",
                flush=True,
            )

        fold_results: List[Dict[str, Any]] = []
        completed_folds: List[int] = []

        for idx_pos, fdir in enumerate(fold_dirs):
            fold_idx = int(fdir.name.split("_")[1])
            fold_out_dir = output_dir / f"fold_{fold_idx}"
            fold_out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_out = fold_out_dir / "best.pt"
            last_ckpt = fold_out_dir / "last.pt"
            metrics_out = fold_out_dir / "train_metrics.json"
            eval_json = fold_out_dir / f"fold_{fold_idx}_eval.json"
            preds_npz = fold_out_dir / f"fold_{fold_idx}_test_preds.npz"

            wandb_name = f"{wandb_prefix}_{exp_id}_fold{fold_idx}_s{seed}"
            wandb_group = f"{wandb_prefix}_{exp_id}_s{seed}"
            wandb_tags_list = ["v4", "track3", "loso", exp_id, transform_preset, f"fold{fold_idx}"]
            if e2_bg_rand:
                wandb_tags_list.append("e2_bg_rand")
            if e3_tile_view:
                wandb_tags_list.append("e3_tile_view")
            if e4_source_balanced:
                wandb_tags_list.append("e4_source_balanced")
            if e4_groupdro:
                wandb_tags_list.append("e4_groupdro")
            wandb_tags_str = ",".join(wandb_tags_list)

            # 1. Skip already evaluated fold cleanly on resume
            if eval_json.exists() and preds_npz.exists() and ckpt_out.exists():
                print(f"\n[track3_runner] === FOLD {fold_idx} ALREADY COMPLETE (loading saved eval) ===", flush=True)
                with open(eval_json, "r") as f:
                    saved_res = json.load(f)
                fold_results.append(saved_res)
                completed_folds.append(fold_idx)
                continue

            # 2. Check whether partial checkpoint exists in last.pt
            skip_train = False
            resume_ckpt_arg: Optional[Path] = None
            if last_ckpt.exists():
                try:
                    ck_meta = torch.load(last_ckpt, map_location="cpu")
                    saved_ep = int(ck_meta.get("epoch", 0))
                    if saved_ep >= epochs and ckpt_out.exists():
                        skip_train = True
                        print(f"\n[track3_runner] === FOLD {fold_idx} TRAINING COMPLETE AT EPOCH {saved_ep}; RUNNING EVAL ===", flush=True)
                    elif saved_ep < epochs:
                        resume_ckpt_arg = last_ckpt
                        print(f"\n[track3_runner] === RESUMING FOLD {fold_idx} FROM EPOCH {saved_ep}/{epochs} ({last_ckpt}) ===", flush=True)
                except Exception as exc:
                    print(f"[track3_runner] WARNING: Could not inspect {last_ckpt} ({exc}); starting fold {fold_idx} fresh.", flush=True)

            if not skip_train:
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
                    "--no_eval_splits",
                ]
                if resume_ckpt_arg is not None:
                    train_argv.extend(["--resume", str(resume_ckpt_arg)])
                if deadline_epoch_ts is not None:
                    train_argv.extend(["--deadline_epoch_ts", str(deadline_epoch_ts)])
                if use_wandb:
                    train_argv.extend([
                        "--wandb_entity", wandb_entity,
                        "--wandb_project", wandb_project,
                        "--wandb_name", wandb_name,
                        "--wandb_group", wandb_group,
                        "--wandb_tags", wandb_tags_str,
                    ])
                else:
                    train_argv.append("--no_wandb")
                if max_steps is not None:
                    train_argv.extend(["--max_steps", str(max_steps)])
                if pretrained:
                    train_argv.append("--pretrained")
                else:
                    train_argv.append("--no_pretrained")
                if e2_bg_rand:
                    train_argv.extend(["--e2_bg_rand", "--e2_bg_prob", str(e2_bg_prob)])
                    if e2_cache_path is not None:
                        train_argv.extend(["--e2_mask_cache", str(e2_cache_path)])
                if slicing_factor > 0:
                    train_argv.extend(["--slicing_factor", str(slicing_factor)])
                if e3_tile_view:
                    train_argv.extend(["--e3_tile_view", "--e3_min_veg_frac", str(e3_min_veg_frac)])
                if e4_source_balanced:
                    train_argv.append("--e4_source_balanced")
                if e4_groupdro:
                    train_argv.extend(["--e4_groupdro", "--groupdro_eta", str(groupdro_eta)])

                train_model_a.main(train_argv)

                # Check if training paused early due to wall-clock time budget
                if metrics_out.exists():
                    tm = json.loads(metrics_out.read_text(encoding="utf-8"))
                    if bool(tm.get("stopped_early_time_budget", False)):
                        pause_state = {
                            "status": "PAUSED_TIME_BUDGET",
                            "exp_id": exp_id,
                            "transform_preset": transform_preset,
                            "completed_folds": completed_folds,
                            "paused_fold": fold_idx,
                            "last_completed_epoch": int(tm.get("last_completed_epoch", 0)),
                            "elapsed_seconds": round(time.time() - t_start, 2),
                            "paused_utc": _utc_now(),
                            "resume_hint": f"Attach previous kernel output via --resume_from_dir and re-run to resume fold {fold_idx} from epoch {int(tm.get('last_completed_epoch', 0)) + 1}.",
                        }
                        state_p = _write_run_state(output_dir, exp_id, pause_state)
                        print(f"\n[track3_runner] PAUSED_TIME_BUDGET saved -> {state_p}", flush=True)
                        return pause_state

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
            if use_wandb:
                _log_post_fold_wandb_summary(
                    fold_idx=fold_idx,
                    fold_res=res,
                    ckpt_best=ckpt_out,
                    ckpt_last=last_ckpt,
                    wandb_entity=wandb_entity,
                    wandb_project=wandb_project,
                    wandb_name=wandb_name,
                    wandb_group=wandb_group,
                    wandb_tags=wandb_tags_list,
                )

            fold_results.append(res)
            completed_folds.append(fold_idx)

            # Check deadline before starting next fold (if another fold remains)
            if (idx_pos + 1) < len(fold_dirs) and deadline_epoch_ts is not None and time.time() >= deadline_epoch_ts:
                next_fold_idx = int(fold_dirs[idx_pos + 1].name.split("_")[1])
                pause_state = {
                    "status": "PAUSED_TIME_BUDGET",
                    "exp_id": exp_id,
                    "transform_preset": transform_preset,
                    "completed_folds": completed_folds,
                    "paused_fold": next_fold_idx,
                    "last_completed_epoch": 0,
                    "elapsed_seconds": round(time.time() - t_start, 2),
                    "paused_utc": _utc_now(),
                    "resume_hint": f"Attach previous kernel output via --resume_from_dir and re-run to resume at fold {next_fold_idx}.",
                }
                state_p = _write_run_state(output_dir, exp_id, pause_state)
                print(f"\n[track3_runner] PAUSED_TIME_BUDGET between folds saved -> {state_p}", flush=True)
                return pause_state

        summary = aggregate_loso_folds(
            fold_results=fold_results,
            output_dir=output_dir,
            prefix=exp_id,
        )
        summary["exp_id"] = exp_id
        summary["transform_preset"] = transform_preset
        summary["e2_bg_rand"] = bool(e2_bg_rand)
        summary["e2_bg_prob"] = float(e2_bg_prob)
        summary["slicing_factor"] = int(slicing_factor)
        summary["e3_tile_view"] = bool(e3_tile_view)
        summary["e3_min_veg_frac"] = float(e3_min_veg_frac)
        summary["e4_source_balanced"] = bool(e4_source_balanced)
        summary["e4_groupdro"] = bool(e4_groupdro)
        summary["groupdro_eta"] = float(groupdro_eta)
        summary["seed"] = int(seed)
        summary["epochs"] = int(epochs)
        summary["batch_size"] = int(batch_size)
        summary["elapsed_seconds"] = round(time.time() - t_start, 2)
        summary["finished_utc"] = _utc_now()
        summary_path = output_dir / f"{exp_id}_loso_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        _write_run_state(
            output_dir,
            exp_id,
            {
                "status": "COMPLETE",
                "exp_id": exp_id,
                "transform_preset": transform_preset,
                "completed_folds": completed_folds,
                "elapsed_seconds": summary["elapsed_seconds"],
                "finished_utc": summary["finished_utc"],
            },
        )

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
        if e2_cache_dir.exists():
            shutil.rmtree(e2_cache_dir, ignore_errors=True)
            print(f"[track3_runner] Cleaned temporary E2 mask cache {e2_cache_dir}", flush=True)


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
    parser.add_argument("--wandb", dest="use_wandb", action="store_true", default=True)
    parser.add_argument("--no_wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb_entity", type=str, default="prism-team")
    parser.add_argument("--wandb_project", type=str, default="SIH")
    parser.add_argument("--wandb_prefix", type=str, default="V4_Track3")
    parser.add_argument("--max_runtime_hours", type=float, default=0.0)
    parser.add_argument("--resume_from_dir", type=str, default="")
    parser.add_argument("--e2_bg_rand", action="store_true", default=False)
    parser.add_argument("--e2_bg_prob", type=float, default=0.5)
    parser.add_argument("--slicing_factor", type=int, default=0)
    parser.add_argument("--e3_tile_view", action="store_true", default=False)
    parser.add_argument("--e3_min_veg_frac", type=float, default=0.40)
    parser.add_argument("--e4_source_balanced", action="store_true", default=False)
    parser.add_argument("--e4_groupdro", action="store_true", default=False)
    parser.add_argument("--groupdro_eta", type=float, default=0.01)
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
        use_wandb=args.use_wandb,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_prefix=args.wandb_prefix,
        max_runtime_hours=args.max_runtime_hours,
        resume_from_dir=Path(args.resume_from_dir) if args.resume_from_dir else None,
        e2_bg_rand=bool(args.e2_bg_rand),
        e2_bg_prob=float(args.e2_bg_prob),
        slicing_factor=int(args.slicing_factor),
        e3_tile_view=bool(args.e3_tile_view),
        e3_min_veg_frac=float(args.e3_min_veg_frac),
        e4_source_balanced=bool(args.e4_source_balanced),
        e4_groupdro=bool(args.e4_groupdro),
        groupdro_eta=float(args.groupdro_eta),
    )


if __name__ == "__main__":
    main()
