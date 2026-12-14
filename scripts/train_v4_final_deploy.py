#!/usr/bin/env python3
"""Final 100% V4 deployment training, calibration, and static-batch-9 ONNX export pipeline.

Builds a cluster-disjoint 90/10 stratified split from v4_all_images.csv, trains Model A
with the selected Track 3 recipe (supporting 10.5h pause/resume), evaluates seen-source
deploy_val (EMA weights), calibrates T_CAL and TAU_ENERGY, exports static-batch-9
opset-13 FusedModel ONNX, and verifies all 3 parity checks on CPUExecutionProvider.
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
from torch.utils.data import DataLoader

try:
    import onnxsim
    HAS_ONNXSIM = True
except ImportError:
    onnxsim = None  # type: ignore
    HAS_ONNXSIM = False

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, CROP_COLS, IDX, NUM_CLASSES
from configs.train_config import ENGINE_BATCH, IMAGE_SIZE, ONNX_OPSET
from core.rejection import fit_energy_threshold, open_set_energy
from scripts.extract_logits import UnlabelledImageFolderDataset, discover_images
from scripts.risk_coverage import compute_macro_f1_present, compute_nll_and_ece, fit_temperature_lbfgs
from train import train_model_a
from train.dataset import PlantDataset
from train.export_onnx import (
    FusedModel,
    check_1_red_flag,
    check_2_real_images,
    check_3_onnx_fidelity,
    export_onnx,
)
from train.leaf_mask import build_e2_mask_cache
from train.model import build_model
from train.train_model_a import load_checkpoint_for_eval
from train.transforms import eval_transform

GOVERNANCE_NOTE = (
    "deploy_val is seen-source in-distribution only; true unseen-source transfer "
    "is governed by Track 3 V4 2-fold LOSO (docs/EXPERIMENT_LOG.md)"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def _resolve_image_abs_path(
    rel_path: str,
    storage_root: Optional[str],
    v3_root: Path,
    storage_root_map: Dict[str, Path],
) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if storage_root is not None and str(storage_root) in storage_root_map:
        base_root = storage_root_map[str(storage_root)]
        cand = base_root / p
        if not cand.exists() and rel_path.startswith("data/packaged_min/"):
            stripped = base_root / rel_path[len("data/packaged_min/"):]
            if stripped.exists():
                return stripped
        return cand
    return v3_root / p


def _extract_and_verify_v4_tar(
    v4_tar: Path,
    extract_root: Path,
    v4_rel_paths: Sequence[str],
) -> None:
    if not v4_tar.exists():
        raise FileNotFoundError(f"v4_additions.tar not found: {v4_tar}")
    extract_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_files = 0
    print(f"[v4_deploy] Extracting {v4_tar} -> {extract_root}...", flush=True)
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
    print(f"[v4_deploy] Extracted {n_files:,} files in {time.time() - t0:.1f}s", flush=True)

    missing = [p for p in sorted(set(v4_rel_paths)) if not (extract_root / p).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)}/{len(set(v4_rel_paths))} v4_additions paths after extraction! "
            f"First missing: {missing[:5]}"
        )
    print(f"[v4_deploy] Verified {len(set(v4_rel_paths)):,} unique v4_additions paths exist.", flush=True)


def _seed_resume_dir(resume_from_dir: Optional[Path], output_dir: Path, exp_id: str) -> None:
    if resume_from_dir is None:
        return
    src = Path(resume_from_dir).resolve()
    dst = Path(output_dir).resolve()
    if not src.exists():
        raise FileNotFoundError(f"--resume_from_dir not found: {src}")
    if src == dst:
        return
    copied = 0
    ckpt_src = src / "ckpt"
    if ckpt_src.is_dir():
        ckpt_dst = dst / "ckpt"
        ckpt_dst.mkdir(parents=True, exist_ok=True)
        for item in ckpt_src.iterdir():
            if item.is_file():
                target = ckpt_dst / item.name
                if not target.exists():
                    shutil.copy2(item, target)
                    copied += 1
    state_src = src / f"{exp_id}_run_state.json"
    if state_src.is_file():
        target = dst / state_src.name
        if not target.exists():
            shutil.copy2(state_src, target)
            copied += 1
    print(f"[v4_deploy] Seeded {copied} file(s) from resume_from_dir={src} -> {dst}", flush=True)


def build_v4_deploy_split(
    v4_all_csv: Union[str, Path],
    out_splits_dir: Union[str, Path],
    val_frac: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a cluster-disjoint 90/10 deployment split stratified by (label, source_dataset)."""
    csv_path = Path(v4_all_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"v4_all_images.csv not found: {csv_path}")

    df = pd.read_csv(csv_path).reset_index(drop=True)
    required = {"path", "label", "source_dataset", "storage_root"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Manifest {csv_path} missing required columns: {sorted(missing_cols)}")

    if "dedup_cluster_id" in df.columns:
        cluster_col = "dedup_cluster_id"
    elif "cluster_id" in df.columns:
        cluster_col = "cluster_id"
        df["dedup_cluster_id"] = df["cluster_id"]
    else:
        raise ValueError(f"Manifest {csv_path} must contain 'dedup_cluster_id' or 'cluster_id'.")

    df["label"] = df["label"].astype(str)
    df["source_dataset"] = df["source_dataset"].astype(str)
    df[cluster_col] = df[cluster_col].astype(str)

    # Assert 0 cross-label clusters and map each cluster to a single stratum (label, source_dataset)
    cluster_labels = df.groupby(cluster_col)["label"].nunique()
    bad_clusters = cluster_labels[cluster_labels > 1]
    if len(bad_clusters) > 0:
        raise ValueError(
            f"Found {len(bad_clusters)} cross-label cluster(s) in {csv_path}: {list(bad_clusters.index[:5])}"
        )

    strata_clusters: Dict[Tuple[str, str], List[str]] = {}
    for cid, grp in df.groupby(cluster_col, sort=True):
        lbl = str(grp["label"].iloc[0])
        # Deterministic primary source if a cluster ever spans multiple sources
        src = str(grp["source_dataset"].value_counts().index[0])
        strata_clusters.setdefault((lbl, src), []).append(str(cid))

    rng = np.random.default_rng(int(seed))
    train_cids: Set[str] = set()
    val_cids: Set[str] = set()

    for stratum in sorted(strata_clusters.keys()):
        cids = sorted(strata_clusters[stratum])
        n_c = len(cids)
        if n_c >= 2:
            perm = rng.permutation(n_c)
            n_val = min(n_c - 1, max(1, int(round(float(val_frac) * n_c))))
            val_idx = set(int(i) for i in perm[:n_val])
            for idx_pos, cid in enumerate(cids):
                if idx_pos in val_idx:
                    val_cids.add(cid)
                else:
                    train_cids.add(cid)
        else:
            train_cids.add(cids[0])

    overlap = train_cids & val_cids
    if overlap:
        raise RuntimeError(f"Cluster overlap detected between deploy_train and deploy_val: {len(overlap)}")

    is_val = df[cluster_col].isin(val_cids)
    train_df = df.loc[~is_val].reset_index(drop=True)
    val_df = df.loc[is_val].reset_index(drop=True)

    if len(train_df) + len(val_df) != len(df):
        raise RuntimeError(f"Row conservation failed: {len(train_df)} + {len(val_df)} != {len(df)}")

    all_labels = set(df["label"].unique())
    train_labels = set(train_df["label"].unique())
    missing_train_labels = all_labels - train_labels
    if missing_train_labels:
        raise RuntimeError(f"Labels missing from deploy_train: {sorted(missing_train_labels)}")

    out_dir = Path(out_splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_csv = out_dir / "deploy_train.csv"
    val_csv = out_dir / "deploy_val.csv"
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    summary = {
        "source_csv": str(csv_path),
        "val_frac": float(val_frac),
        "seed": int(seed),
        "total_rows": int(len(df)),
        "total_clusters": int(df[cluster_col].nunique()),
        "train_rows": int(len(train_df)),
        "train_clusters": int(train_df[cluster_col].nunique()),
        "val_rows": int(len(val_df)),
        "val_clusters": int(val_df[cluster_col].nunique()),
        "train_classes_count": int(train_df["label"].nunique()),
        "val_classes_count": int(val_df["label"].nunique()),
        "per_class_train": {str(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()},
        "per_class_val": {str(k): int(v) for k, v in val_df["label"].value_counts().sort_index().items()},
        "per_source_train": {str(k): int(v) for k, v in train_df["source_dataset"].value_counts().sort_index().items()},
        "per_source_val": {str(k): int(v) for k, v in val_df["source_dataset"].value_counts().sort_index().items()},
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
    }
    _write_json(out_dir / "deploy_split_summary.json", summary)
    return summary


@torch.no_grad()
def _evaluate_deploy_val(
    model: torch.nn.Module,
    val_csv: Path,
    v3_root: Path,
    storage_root_map: Dict[str, Path],
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], pd.DataFrame]:
    ds = PlantDataset(
        data_source=val_csv,
        transform=eval_transform(size=IMAGE_SIZE),
        is_train=False,
        slicing_factor=0,
        enforce_manifest_agreement=False,
        root_dir=v3_root,
        storage_root_map=storage_root_map,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    model.eval()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.detach().cpu().to(torch.float32).numpy())
        all_targets.append(targets.numpy().astype(np.int64))

    logits_arr = np.concatenate(all_logits, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    preds_arr = np.argmax(logits_arr, axis=1)

    top1 = float(accuracy_score(targets_arr, preds_arr))
    macro_f1_present = compute_macro_f1_present(preds_arr, targets_arr)
    micro_f1 = float(f1_score(targets_arr, preds_arr, average="micro"))

    per_class_rows: List[Dict[str, Any]] = []
    for cid, cname in enumerate(CLASS_NAMES):
        mask = targets_arr == cid
        sup = int(np.sum(mask))
        rec = float(np.mean(preds_arr[mask] == cid)) if sup > 0 else None
        per_class_rows.append({"class_name": cname, "support": sup, "recall": rec})
    per_class_df = pd.DataFrame(per_class_rows)

    metrics = {
        "n_rows": int(len(targets_arr)),
        "top1": top1,
        "macro_f1_present": macro_f1_present,
        "micro_f1": micro_f1,
        "n_present_classes": int(len(np.unique(targets_arr))),
    }
    return logits_arr, targets_arr, metrics, per_class_df


def _discover_openset_images(openset_dir: Optional[Path], v3_root: Path) -> Tuple[Optional[Path], List[Path]]:
    candidates: List[Path] = []
    if openset_dir is not None:
        candidates.append(Path(openset_dir))
    else:
        candidates.append(v3_root / "data" / "packaged_min" / "openset")
        candidates.append(v3_root / "openset")

    for cand in candidates:
        if not cand.is_dir():
            continue
        imgs = [
            p for p in discover_images(cand)
            if "openset_holdout" not in p.parts
        ]
        if imgs:
            return cand, imgs
    return None, []


@torch.no_grad()
def _extract_openset_logits(
    model: torch.nn.Module,
    openset_dir: Path,
    image_paths: List[Path],
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> np.ndarray:
    ds = UnlabelledImageFolderDataset(
        image_paths=image_paths,
        transform=eval_transform(size=IMAGE_SIZE),
        input_dir=openset_dir,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    logits_list: List[np.ndarray] = []
    model.eval()
    for images, _, _, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        logits_list.append(logits.detach().cpu().to(torch.float32).numpy())
    return np.concatenate(logits_list, axis=0)


def _finalize_static_onnx_shapes(onnx_path: Path, expected_batch: int) -> bool:
    """Resolve symbolic ONNX output batch dimensions when onnxsim is unavailable or leaves dim_0 symbolic.

    Runs ONNX shape inference and, if any output tensor still has dim_value == 0 with a
    symbolic dim_param while input[0] batch dim matches expected_batch, pins the output
    batch dim to expected_batch, validates via onnx.checker.check_model, and overwrites
    onnx_path. Returns True if onnx_path was updated.
    """
    orig_proto = onnx.load(str(onnx_path))
    orig_out_dims = [
        [(int(d.dim_value), str(d.dim_param)) for d in out.type.tensor_type.shape.dim]
        for out in orig_proto.graph.output
    ]

    inferred_proto = onnx.shape_inference.infer_shapes(orig_proto)
    in_dims = (
        inferred_proto.graph.input[0].type.tensor_type.shape.dim
        if len(inferred_proto.graph.input) > 0
        else []
    )
    in_batch = int(in_dims[0].dim_value) if len(in_dims) > 0 else 0

    pinned = False
    if in_batch == int(expected_batch):
        for out_tensor in inferred_proto.graph.output:
            out_dims = out_tensor.type.tensor_type.shape.dim
            if len(out_dims) > 0 and int(out_dims[0].dim_value) == 0 and str(out_dims[0].dim_param):
                out_dims[0].dim_value = int(expected_batch)
                out_dims[0].ClearField("dim_param")
                pinned = True

    new_out_dims = [
        [(int(d.dim_value), str(d.dim_param)) for d in out.type.tensor_type.shape.dim]
        for out in inferred_proto.graph.output
    ]
    changed = pinned or (new_out_dims != orig_out_dims)
    onnx.checker.check_model(inferred_proto)
    if changed:
        onnx.save(inferred_proto, str(onnx_path))
        print(
            f"[train_v4_final_deploy] Finalized static ONNX output shapes on {onnx_path.name}: {new_out_dims}",
            flush=True,
        )
    return changed


def _verify_onnx_contract(
    onnx_path: Path,
    expected_batch: int,
    expected_opset: int,
) -> Dict[str, Any]:
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    default_opset = None
    for imp in model_proto.opset_import:
        if imp.domain in ("", "ai.onnx"):
            default_opset = int(imp.version)
            break
    if default_opset != int(expected_opset):
        raise AssertionError(f"ONNX opset mismatch: expected {expected_opset}, got {default_opset}")

    in_dims = [int(d.dim_value) for d in model_proto.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [int(d.dim_value) for d in model_proto.graph.output[0].type.tensor_type.shape.dim]
    expected_in = [int(expected_batch), IMAGE_SIZE, IMAGE_SIZE, 3]
    expected_out = [int(expected_batch), NUM_CLASSES]
    if in_dims != expected_in:
        raise AssertionError(f"ONNX input shape mismatch: expected {expected_in}, got {in_dims}")
    if out_dims != expected_out:
        raise AssertionError(f"ONNX output shape mismatch: expected {expected_out}, got {out_dims}")

    return {
        "opset": default_opset,
        "input_shape": in_dims,
        "output_shape": out_dims,
        "file_bytes": int(onnx_path.stat().st_size),
    }


def _cosine_sim_min(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.astype(np.float64)
    b_flat = b.astype(np.float64)
    num = np.sum(a_flat * b_flat, axis=1)
    den = np.linalg.norm(a_flat, axis=1) * np.linalg.norm(b_flat, axis=1)
    sims = num / np.maximum(den, 1e-12)
    return float(np.min(sims))


def run_v4_final_deploy(
    exp_id: str = "v4_final_deploy",
    transform_preset: str = "e1_color_illum",
    e2_bg_rand: bool = False,
    e2_bg_prob: float = 0.5,
    e4_source_balanced: bool = False,
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 64,
    num_workers: int = 4,
    max_steps: Optional[int] = None,
    pretrained: bool = False,
    device: str = "auto",
    v3_root: Optional[Path] = None,
    v4_tar: Optional[Path] = None,
    v4_all_csv: Optional[Path] = None,
    v4_additions_root: Optional[Path] = None,
    openset_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    extract_dir: Optional[Path] = None,
    val_frac: float = 0.10,
    max_val_onnx_samples: int = 500,
    onnx_batch: int = ENGINE_BATCH,
    onnx_opset: int = ONNX_OPSET,
    max_runtime_hours: float = 10.5,
    resume_from_dir: Optional[Path] = None,
    wandb_entity: str = "prism-team",
    wandb_project: str = "SIH",
    wandb_prefix: str = "V4_Deploy",
    use_wandb: bool = True,
) -> Dict[str, Any]:
    """Run full 100% V4 deployment training, calibration, and ONNX export verification."""
    if v3_root is None or v4_all_csv is None or output_dir is None:
        raise ValueError("v3_root, v4_all_csv, and output_dir are required.")

    t_start = time.time()
    deadline_epoch_ts = (t_start + float(max_runtime_hours) * 3600.0) if max_runtime_hours > 0.0 else None

    v3_root = Path(v3_root).resolve()
    v4_all_csv = Path(v4_all_csv).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    _seed_resume_dir(resume_from_dir=resume_from_dir, output_dir=output_dir, exp_id=exp_id)

    if device == "auto":
        dev = torch.device(
            "cuda" if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)

    all_df = pd.read_csv(v4_all_csv)
    v4_paths = all_df.loc[all_df["storage_root"].astype(str) == "v4_additions", "path"].astype(str).tolist()

    cleanup_extract_root = False
    resolved_extract_root: Optional[Path] = None
    if v4_additions_root is not None:
        resolved_v4_root = Path(v4_additions_root).resolve()
        missing = [p for p in sorted(set(v4_paths)) if not (resolved_v4_root / p).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} v4_additions paths under {resolved_v4_root}: {missing[:5]}"
            )
    elif v4_tar is not None:
        resolved_extract_root = (
            Path(extract_dir).resolve()
            if extract_dir is not None
            else (output_dir / f"_tmp_v4_deploy_root_{os.getpid()}")
        )
        cleanup_extract_root = True
        resolved_v4_root = resolved_extract_root
    elif v4_paths:
        raise ValueError("Manifest references 'v4_additions' rows, but neither --v4_tar nor --v4_additions_root was provided.")
    else:
        resolved_v4_root = v3_root

    e2_cache_dir = output_dir / "e2_mask_cache"
    e2_cache_path: Optional[Path] = None
    deploy_val_abs_csv: Optional[Path] = None

    try:
        if v4_tar is not None and v4_additions_root is None and resolved_extract_root is not None:
            _extract_and_verify_v4_tar(Path(v4_tar).resolve(), resolved_extract_root, v4_paths)

        storage_root_map: Dict[str, Path] = {"v3": v3_root}
        storage_root_map_arg = f"v3={v3_root}"
        if v4_paths or v4_tar is not None or v4_additions_root is not None:
            storage_root_map["v4_additions"] = resolved_v4_root
            storage_root_map_arg = f"v3={v3_root},v4_additions={resolved_v4_root}"

        splits_dir = output_dir / "splits"
        split_summary = build_v4_deploy_split(
            v4_all_csv=v4_all_csv,
            out_splits_dir=splits_dir,
            val_frac=val_frac,
            seed=seed,
        )
        train_csv = Path(split_summary["train_csv"])
        val_csv = Path(split_summary["val_csv"])

        if e2_bg_rand:
            train_df = pd.read_csv(train_csv)
            e2_cache_dir.mkdir(parents=True, exist_ok=True)
            e2_cache_path = e2_cache_dir / "e2_masks.npz"
            e2_stats = build_e2_mask_cache(
                df_unique=train_df,
                root_dir=v3_root,
                storage_root_map=storage_root_map,
                cache_path=e2_cache_path,
                num_workers=max(1, int(num_workers)),
            )
            _write_json(output_dir / f"{exp_id}_e2_mask_cache_stats.json", e2_stats)

        ckpt_dir = output_dir / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_pt = ckpt_dir / "best.pt"
        last_pt = ckpt_dir / "last.pt"
        metrics_out = ckpt_dir / "train_metrics.json"

        skip_train = False
        resume_ckpt_arg: Optional[Path] = None
        if last_pt.exists():
            try:
                ck_meta = torch.load(last_pt, map_location="cpu")
                saved_ep = int(ck_meta.get("epoch", 0))
                if saved_ep >= epochs and best_pt.exists():
                    skip_train = True
                    print(f"[v4_deploy] Training already complete at epoch {saved_ep}/{epochs}.", flush=True)
                elif saved_ep < epochs:
                    resume_ckpt_arg = last_pt
                    print(f"[v4_deploy] Resuming training from epoch {saved_ep}/{epochs} ({last_pt}).", flush=True)
            except Exception as exc:
                print(f"[v4_deploy] WARNING: Could not inspect {last_pt} ({exc}); starting fresh.", flush=True)

        if not skip_train:
            train_argv = [
                "--stage", "1",
                "--transform_preset", transform_preset,
                "--compute_weights_from_train",
                "--storage_root_map", storage_root_map_arg,
                "--train_csv", str(train_csv),
                "--val_csv", str(val_csv),
                "--data_dir", str(v3_root),
                "--epochs", str(epochs),
                "--batch_size", str(batch_size),
                "--num_workers", str(num_workers),
                "--seed", str(seed),
                "--device", str(dev),
                "--out", str(best_pt),
                "--metrics_out", str(metrics_out),
                "--no_eval_splits",
            ]
            if resume_ckpt_arg is not None:
                train_argv.extend(["--resume", str(resume_ckpt_arg)])
            if deadline_epoch_ts is not None:
                train_argv.extend(["--deadline_epoch_ts", str(deadline_epoch_ts)])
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
            if e4_source_balanced:
                train_argv.append("--e4_source_balanced")

            if use_wandb:
                tags = ["v4", "deploy", exp_id, transform_preset]
                if e2_bg_rand:
                    tags.append("e2_bg_rand")
                if e4_source_balanced:
                    tags.append("e4_source_balanced")
                train_argv.extend([
                    "--wandb_entity", wandb_entity,
                    "--wandb_project", wandb_project,
                    "--wandb_name", f"{wandb_prefix}_{exp_id}_s{seed}",
                    "--wandb_group", f"{wandb_prefix}_{exp_id}",
                    "--wandb_tags", ",".join(tags),
                ])
            else:
                train_argv.append("--no_wandb")

            train_model_a.main(train_argv)

            if metrics_out.exists():
                tm = json.loads(metrics_out.read_text(encoding="utf-8"))
                if bool(tm.get("stopped_early_time_budget", False)):
                    pause_state = {
                        "status": "PAUSED_TIME_BUDGET",
                        "exp_id": exp_id,
                        "last_completed_epoch": int(tm.get("last_completed_epoch", 0)),
                        "elapsed_seconds": round(time.time() - t_start, 2),
                        "paused_utc": _utc_now(),
                        "resume_hint": f"Re-run with --resume_from_dir to resume from epoch {int(tm.get('last_completed_epoch', 0)) + 1}.",
                    }
                    _write_json(output_dir / f"{exp_id}_run_state.json", pause_state)
                    return pause_state

        if not best_pt.exists():
            raise FileNotFoundError(f"Expected best checkpoint at {best_pt}")

        # 3. Post-training calibration on EMA weights
        eval_model = build_model(num_classes=NUM_CLASSES, pretrained=False)
        eval_model, weights_used = load_checkpoint_for_eval(best_pt, model=eval_model, eval_weights="auto", device=dev)
        eval_model.to(dev)
        eval_model.eval()

        val_logits, val_targets, val_metrics, per_class_df = _evaluate_deploy_val(
            model=eval_model,
            val_csv=val_csv,
            v3_root=v3_root,
            storage_root_map=storage_root_map,
            batch_size=batch_size,
            num_workers=num_workers,
            device=dev,
        )
        per_class_csv = output_dir / f"{exp_id}_deploy_val_per_class_recall.csv"
        per_class_df.to_csv(per_class_csv, index=False)

        t_cal = float(fit_temperature_lbfgs(val_logits, val_targets))
        nll_t1, ece_t1, _ = compute_nll_and_ece(val_logits, val_targets, temperature=1.0)
        nll_t_cal, ece_t_cal, _ = compute_nll_and_ece(val_logits, val_targets, temperature=t_cal)

        found_openset_dir, openset_imgs = _discover_openset_images(openset_dir, v3_root)
        if found_openset_dir is not None and openset_imgs:
            openset_logits = _extract_openset_logits(
                model=eval_model,
                openset_dir=found_openset_dir,
                image_paths=openset_imgs,
                batch_size=batch_size,
                num_workers=num_workers,
                device=dev,
            )
            crop_mask = val_targets != IDX["not_crop"]
            id_crop_logits = val_logits[crop_mask]
            if len(id_crop_logits) == 0:
                raise RuntimeError("No crop-only validation rows available for fit_energy_threshold.")
            tau_energy, fpr_95 = fit_energy_threshold(id_crop_logits, openset_logits, CROP_COLS, tpr=0.95)
            id_e = open_set_energy(id_crop_logits, CROP_COLS)
            ood_e = open_set_energy(openset_logits, CROP_COLS)
            auroc = float(
                roc_auc_score(
                    np.concatenate([np.zeros(len(id_e)), np.ones(len(ood_e))]),
                    np.concatenate([id_e, ood_e]),
                )
            )
            tau_energy_status = "FITTED"
            n_openset_rows = int(len(openset_imgs))
        else:
            tau_energy = None
            fpr_95 = None
            auroc = None
            tau_energy_status = "OPENSET_NOT_FOUND"
            n_openset_rows = 0

        calibration_payload = {
            "T_CAL": t_cal,
            "TAU_ENERGY": tau_energy,
            "tau_energy_status": tau_energy_status,
            "n_val_rows": int(len(val_targets)),
            "n_openset_rows": n_openset_rows,
            "openset_dir": str(found_openset_dir) if found_openset_dir is not None else None,
            "nll_t1": float(nll_t1),
            "ece_t1": float(ece_t1),
            "nll_t_cal": float(nll_t_cal),
            "ece_t_cal": float(ece_t_cal),
            "fpr_at_95tpr": float(fpr_95) if fpr_95 is not None else None,
            "auroc": auroc,
            "weights_used": weights_used,
            "governance_note": GOVERNANCE_NOTE,
        }
        cal_path = _write_json(output_dir / f"{exp_id}_calibration.json", calibration_payload)

        # 4. Static-batch-9 opset-13 ONNX export + 3-way parity verification
        onnx_dir = output_dir / "onnx"
        raw_onnx = onnx_dir / "model_a_v4_fused.onnx"
        sim_onnx = onnx_dir / "model_a_v4_sim.onnx"

        fused_model, raw_onnx_path = export_onnx(
            ckpt_path=best_pt,
            out_path=raw_onnx,
            batch_size=onnx_batch,
            opset_version=onnx_opset,
            eval_weights="auto",
            device=torch.device("cpu"),
        )
        backbone_cpu = fused_model.backbone
        backbone_cpu.eval()

        onnxsim_used = False
        verified_onnx_path = raw_onnx_path
        if HAS_ONNXSIM and onnxsim is not None:
            model_raw_proto = onnx.load(str(raw_onnx_path))
            model_simp, check_ok = onnxsim.simplify(model_raw_proto)
            if check_ok:
                onnx.save(model_simp, str(sim_onnx))
                verified_onnx_path = sim_onnx
                onnxsim_used = True

        _finalize_static_onnx_shapes(verified_onnx_path, expected_batch=onnx_batch)

        onnx_contract = _verify_onnx_contract(
            onnx_path=verified_onnx_path,
            expected_batch=onnx_batch,
            expected_opset=onnx_opset,
        )

        # Resolve absolute image paths for check_2_real_images without editing train/export_onnx.py
        val_df_raw = pd.read_csv(val_csv)
        abs_paths = [
            str(
                _resolve_image_abs_path(
                    str(row["path"]),
                    str(row["storage_root"]) if "storage_root" in val_df_raw.columns else None,
                    v3_root,
                    storage_root_map,
                )
            )
            for _, row in val_df_raw.iterrows()
        ]
        val_df_abs = val_df_raw.copy()
        val_df_abs["path"] = abs_paths
        deploy_val_abs_csv = output_dir / "splits" / "_tmp_deploy_val_abs.csv"
        val_df_abs.to_csv(deploy_val_abs_csv, index=False)

        sess = ort.InferenceSession(str(verified_onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        input_type = sess.get_inputs()[0].type

        def ort_callable(bgr_batch_np: np.ndarray) -> np.ndarray:
            feed = (
                bgr_batch_np.astype(np.float32)
                if ("float" in input_type and bgr_batch_np.dtype == np.uint8)
                else bgr_batch_np
            )
            return sess.run(None, {input_name: feed})[0]

        diff_1, diff_swapped_1 = check_1_red_flag(
            ort_callable,
            backbone=backbone_cpu,
            batch_size=onnx_batch,
            device=torch.device("cpu"),
        )
        if diff_1 >= 1e-4:
            raise AssertionError(f"ONNX check_1_red_flag failed: max_diff_bgr={diff_1}")
        if pretrained and diff_swapped_1 <= 0.01:
            raise AssertionError(f"ONNX check_1_red_flag sanity failed: max_diff_rgb_trap={diff_swapped_1}")

        f1_ref, f1_onnx, delta_f1, total_eval = check_2_real_images(
            ort_callable,
            backbone=backbone_cpu,
            val_csv=deploy_val_abs_csv,
            batch_size=onnx_batch,
            max_samples=max_val_onnx_samples,
            device=torch.device("cpu"),
        )
        if delta_f1 > 1e-3:
            raise AssertionError(f"ONNX check_2_real_images failed: delta_f1={delta_f1}")

        max_diff_3, mean_diff_3 = check_3_onnx_fidelity(
            verified_onnx_path,
            fused_model=fused_model,
            batch_size=onnx_batch,
            device=torch.device("cpu"),
        )
        np.random.seed(42)
        bgr_random = np.random.randint(0, 256, (onnx_batch, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        with torch.no_grad():
            out_pt = fused_model(torch.from_numpy(bgr_random)).cpu().numpy()
        out_ox = ort_callable(bgr_random)
        min_cos_sim = _cosine_sim_min(out_pt, out_ox)

        if max_diff_3 >= 1e-4:
            raise AssertionError(f"ONNX check_3_onnx_fidelity failed: max_abs_diff={max_diff_3}")
        if min_cos_sim <= 0.99999:
            raise AssertionError(f"ONNX check_3_onnx_fidelity failed: min_cosine_sim={min_cos_sim}")

        parity_checks = {
            "check_1_max_diff_bgr": float(diff_1),
            "check_1_max_diff_rgb_trap": float(diff_swapped_1),
            "check_2_f1_reference": float(f1_ref),
            "check_2_f1_onnx": float(f1_onnx),
            "check_2_delta_f1": float(delta_f1),
            "check_2_samples_evaluated": int(total_eval),
            "check_3_max_abs_diff": float(max_diff_3),
            "check_3_mean_abs_diff": float(mean_diff_3),
            "check_3_min_cosine_sim": float(min_cos_sim),
        }

        elapsed = round(time.time() - t_start, 2)
        summary = {
            "exp_id": exp_id,
            "status": "COMPLETE",
            "not_jetson_nano_evidence": True,
            "deploy_val_is_seen_source_only": True,
            "governance_note": GOVERNANCE_NOTE,
            "recipe": {
                "transform_preset": transform_preset,
                "e2_bg_rand": bool(e2_bg_rand),
                "e2_bg_prob": float(e2_bg_prob),
                "e4_source_balanced": bool(e4_source_balanced),
                "seed": int(seed),
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "pretrained": bool(pretrained),
            },
            "split_summary": split_summary,
            "val_metrics": val_metrics,
            "calibration": calibration_payload,
            "onnx": {
                "onnx_path": str(verified_onnx_path),
                "raw_onnx_path": str(raw_onnx_path),
                "onnxsim_used": onnxsim_used,
                **onnx_contract,
                "parity_checks": parity_checks,
            },
            "artifacts": {
                "best_pt": str(best_pt),
                "train_metrics_json": str(metrics_out),
                "calibration_json": str(cal_path),
                "per_class_recall_csv": str(per_class_csv),
                "verified_onnx": str(verified_onnx_path),
            },
            "elapsed_seconds": elapsed,
            "finished_utc": _utc_now(),
        }
        _write_json(output_dir / f"{exp_id}_deploy_summary.json", summary)
        _write_json(
            output_dir / f"{exp_id}_run_state.json",
            {
                "status": "COMPLETE",
                "exp_id": exp_id,
                "elapsed_seconds": elapsed,
                "finished_utc": summary["finished_utc"],
            },
        )
        return summary
    finally:
        if deploy_val_abs_csv is not None and deploy_val_abs_csv.exists():
            deploy_val_abs_csv.unlink(missing_ok=True)
        if cleanup_extract_root and resolved_extract_root is not None and resolved_extract_root.exists():
            shutil.rmtree(resolved_extract_root, ignore_errors=True)
        if e2_cache_dir.exists():
            shutil.rmtree(e2_cache_dir, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Final 100% V4 deployment train, calibration, and ONNX export.")
    parser.add_argument("--exp_id", type=str, default="v4_final_deploy")
    parser.add_argument("--transform_preset", type=str, default="e1_color_illum", choices=["baseline", "e1_color_illum"])
    parser.add_argument("--e2_bg_rand", action="store_true", default=False)
    parser.add_argument("--e2_bg_prob", type=float, default=0.5)
    parser.add_argument("--e4_source_balanced", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--pretrained", dest="pretrained", action="store_true", default=False)
    parser.add_argument("--no_pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--v3_root", type=str, required=True)
    parser.add_argument("--v4_tar", type=str, default=None)
    parser.add_argument("--v4_all_csv", type=str, required=True)
    parser.add_argument("--v4_additions_root", type=str, default=None)
    parser.add_argument("--openset_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--extract_dir", type=str, default=None)
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--max_val_onnx_samples", type=int, default=500)
    parser.add_argument("--onnx_batch", type=int, default=ENGINE_BATCH)
    parser.add_argument("--onnx_opset", type=int, default=ONNX_OPSET)
    parser.add_argument("--max_runtime_hours", type=float, default=10.5)
    parser.add_argument("--resume_from_dir", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default="prism-team")
    parser.add_argument("--wandb_project", type=str, default="SIH")
    parser.add_argument("--wandb_prefix", type=str, default="V4_Deploy")
    parser.add_argument("--no_wandb", dest="use_wandb", action="store_false", default=True)
    args = parser.parse_args(argv)

    run_v4_final_deploy(
        exp_id=args.exp_id,
        transform_preset=args.transform_preset,
        e2_bg_rand=bool(args.e2_bg_rand),
        e2_bg_prob=float(args.e2_bg_prob),
        e4_source_balanced=bool(args.e4_source_balanced),
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        pretrained=args.pretrained,
        device=args.device,
        v3_root=Path(args.v3_root),
        v4_tar=Path(args.v4_tar) if args.v4_tar else None,
        v4_all_csv=Path(args.v4_all_csv),
        v4_additions_root=Path(args.v4_additions_root) if args.v4_additions_root else None,
        openset_dir=Path(args.openset_dir) if args.openset_dir else None,
        output_dir=Path(args.output_dir),
        extract_dir=Path(args.extract_dir) if args.extract_dir else None,
        val_frac=float(args.val_frac),
        max_val_onnx_samples=int(args.max_val_onnx_samples),
        onnx_batch=int(args.onnx_batch),
        onnx_opset=int(args.onnx_opset),
        max_runtime_hours=float(args.max_runtime_hours),
        resume_from_dir=Path(args.resume_from_dir) if args.resume_from_dir else None,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_prefix=args.wandb_prefix,
        use_wandb=bool(args.use_wandb),
    )


if __name__ == "__main__":
    main()
