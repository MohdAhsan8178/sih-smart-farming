#!/usr/bin/env python3
"""Track 3 E5 Frozen Foundation-Model Ceiling on V4 2-Fold L2 LOSO.

Extracts single-pass frozen embeddings from:
  - DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, img_size=224)
  - CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`)

Evaluates 3 linear-probe variants under the exact V4 2-fold L2 LOSO protocol:
  - Variant A: `e5_dinov2_vits14` (L2-normalized DINOv2 features)
  - Variant B: `e5_clip_vitb16` (L2-normalized CLIP features)
  - Variant C: `e5_concat_dinov2_clip` (concatenated L2-normalized DINOv2 + CLIP)

Strict fold isolation: StandardScaler + fold-aware sqrt inverse-frequency class
weights + linear head + weight_decay selection are fitted strictly on fold_k/train.csv
(selecting weight_decay strictly by fold_k/val.csv Macro-F1; never touching test_loso.csv).
Zero-count absent classes in a fold get weight=0.0 with natural linear logits verified finite.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    wandb = None  # type: ignore
    HAS_WANDB = False

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, IDX, NUM_CLASSES
from configs.train_config import IMAGE_SIZE
from scripts.eval_loso_fold import (
    _cluster_disjoint_50_50_source_probe,
    _compute_l5_calibration,
    _resolve_df_abs_path,
    aggregate_loso_folds,
)
from scripts.risk_coverage import compute_macro_f1_present
from scripts.run_shortcut_probes import apply_center_blackout_rgb
from scripts.run_track3_loso_experiment import _extract_and_verify_v4_tar
from train.dataset import DEFAULT_NUM_WORKERS
from train.train_model_a import compute_fold_class_weights, compute_split_metrics
from train.transforms import IMAGENET_MEAN, IMAGENET_STD

E0_V4_BASELINE_LOSO_MACRO_F1: float = 0.2058211873266054
E1_COLOR_ILLUM_LOSO_MACRO_F1: float = 0.22423891613167152

DEFAULT_WEIGHT_DECAYS: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
DEFAULT_BACKBONES: Tuple[str, ...] = ("dinov2_vits14", "clip_vitb16")

BACKBONE_SPECS: Dict[str, Dict[str, Any]] = {
    "dinov2_vits14": {
        "timm_name": "vit_small_patch14_dinov2.lvd142m",
        "create_kwargs": {"img_size": IMAGE_SIZE},
        "variant_id": "e5_dinov2_vits14",
    },
    "clip_vitb16": {
        "timm_name": "vit_base_patch16_clip_224.openai",
        "create_kwargs": {},
        "variant_id": "e5_clip_vitb16",
    },
}

BackboneFactory = Callable[[str, bool], Tuple[nn.Module, Dict[str, Any]]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_key(storage_root: Optional[str], path: str) -> str:
    sr = "" if storage_root is None else str(storage_root)
    return f"{sr}::{str(path)}"


def _extract_keys_from_df(df: pd.DataFrame) -> List[str]:
    paths = df["path"].astype(str).tolist()
    if "storage_root" in df.columns:
        srs = df["storage_root"].astype(str).tolist()
        return [_row_key(sr, p) for sr, p in zip(srs, paths)]
    return [_row_key(None, p) for p in paths]


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def _select_device(device_str: str = "auto") -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_backbone_eval_transforms(
    mean: Sequence[float],
    std: Sequence[float],
    size: int = IMAGE_SIZE,
) -> Tuple[A.Compose, A.Compose]:
    """Deterministic eval geometric resize/crop (matches train/transforms.py) + backbone norm."""
    resize_dim = int(size * 256 / 224)
    geo_tf = A.Compose([
        A.SmallestMaxSize(max_size=resize_dim),
        A.CenterCrop(height=size, width=size),
    ])
    norm_tf = A.Compose([
        A.Normalize(mean=tuple(float(v) for v in mean), std=tuple(float(v) for v in std)),
        ToTensorV2(),
    ])
    return geo_tf, norm_tf


class _UniqueImageDataset(Dataset):
    """Loads unique images once with deterministic 224x224 eval crop (+ optional blackout)."""

    def __init__(
        self,
        df_unique: pd.DataFrame,
        root_dir: Path,
        storage_root_map: Optional[Dict[str, Path]],
        mean: Sequence[float],
        std: Sequence[float],
        blackout_frac: Optional[float] = None,
        size: int = IMAGE_SIZE,
    ) -> None:
        self.paths = df_unique["path"].astype(str).tolist()
        self.storage_roots: Optional[List[str]] = (
            df_unique["storage_root"].astype(str).tolist()
            if "storage_root" in df_unique.columns
            else None
        )
        self.root_dir = Path(root_dir)
        self.storage_root_map = storage_root_map
        self.blackout_frac = blackout_frac
        self.geo_tf, self.norm_tf = _build_backbone_eval_transforms(mean=mean, std=std, size=size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sr = self.storage_roots[idx] if self.storage_roots is not None else None
        abs_p = _resolve_df_abs_path(self.paths[idx], sr, self.root_dir, self.storage_root_map)
        bgr = cv2.imread(str(abs_p))
        if bgr is None:
            raise RuntimeError(f"Unreadable image: {abs_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        geo_rgb = self.geo_tf(image=rgb)["image"]
        if self.blackout_frac is not None:
            geo_rgb, _ = apply_center_blackout_rgb(geo_rgb, frac=self.blackout_frac)
        tensor = self.norm_tf(image=geo_rgb)["image"]
        return tensor, idx


def load_frozen_backbone(
    backbone_key: str,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    backbone_factory: Optional[BackboneFactory] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load and strictly freeze a foundation model backbone (eval mode, zero grad)."""
    if backbone_key not in BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone '{backbone_key}'. Expected one of {sorted(BACKBONE_SPECS)}")

    spec = BACKBONE_SPECS[backbone_key]
    if backbone_factory is not None:
        model, custom_meta = backbone_factory(backbone_key, pretrained)
        mean = tuple(float(v) for v in custom_meta.get("mean", IMAGENET_MEAN))
        std = tuple(float(v) for v in custom_meta.get("std", IMAGENET_STD))
        num_features = int(custom_meta.get("num_features", getattr(model, "num_features", 0)))
        input_size = list(custom_meta.get("input_size", [3, IMAGE_SIZE, IMAGE_SIZE]))
        model_name = str(custom_meta.get("model_name", spec["timm_name"]))
        pretrained_tag = str(custom_meta.get("resolved_pretrained_tag", "mock"))
        hf_hub_id = str(custom_meta.get("hf_hub_id", model_name))
    else:
        model_name = spec["timm_name"]
        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            **spec["create_kwargs"],
        )
        data_cfg = timm.data.resolve_model_data_config(model)
        pt_cfg = getattr(model, "pretrained_cfg", {}) or {}
        mean = tuple(float(v) for v in data_cfg.get("mean", IMAGENET_MEAN))
        std = tuple(float(v) for v in data_cfg.get("std", IMAGENET_STD))
        num_features = int(getattr(model, "num_features"))
        input_size = [3, IMAGE_SIZE, IMAGE_SIZE]
        pretrained_tag = str(pt_cfg.get("tag", ""))
        hf_hub_id = str(pt_cfg.get("hf_hub_id", model_name))

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if device is not None:
        model = model.to(device)

    meta = {
        "backbone_key": backbone_key,
        "model_name": model_name,
        "resolved_pretrained_tag": pretrained_tag,
        "hf_hub_id": hf_hub_id,
        "pretrained": bool(pretrained),
        "num_features": num_features,
        "input_size": input_size,
        "mean": list(mean),
        "std": list(std),
    }
    print(
        f"[e5] Loaded frozen backbone={backbone_key} | model={model_name} | "
        f"tag={pretrained_tag} | dim={num_features} | input_size={input_size} | "
        f"mean={meta['mean']} | std={meta['std']}",
        flush=True,
    )
    return model, meta


@torch.no_grad()
def benchmark_backbone_latency(
    model: nn.Module,
    device: torch.device,
    input_size: Sequence[int] = (3, IMAGE_SIZE, IMAGE_SIZE),
    n_warmup: int = 5,
    n_iters: int = 20,
) -> Dict[str, Any]:
    """Benchmark pure forward-pass inference latency on current device at B=1 and B=9."""
    model.eval()
    use_amp = device.type == "cuda"
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"{device.type.upper()}"

    def _measure(batch_n: int) -> float:
        x = torch.randn((batch_n, *input_size), device=device, dtype=torch.float32)
        for _ in range(max(1, n_warmup)):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max(1, n_iters)):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return float(elapsed_ms / max(1, n_iters))

    ms_b1 = _measure(1)
    ms_b9 = _measure(9)
    return {
        "device_name": device_name,
        "ms_per_image_b1": round(ms_b1, 3),
        "ms_per_9tiles_b9": round(ms_b9, 3),
        "label": "KAGGLE_GPU_ONLY_NOT_JETSON_NANO",
    }


@torch.no_grad()
def extract_features_for_df(
    model: nn.Module,
    df_unique: pd.DataFrame,
    root_dir: Path,
    storage_root_map: Optional[Dict[str, Path]],
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = DEFAULT_NUM_WORKERS,
    blackout_frac: Optional[float] = None,
    cache_path: Optional[Path] = None,
) -> np.ndarray:
    """Single-pass frozen embedding extraction in float32, optionally saved to .npy cache."""
    ds = _UniqueImageDataset(
        df_unique=df_unique,
        root_dir=root_dir,
        storage_root_map=storage_root_map,
        mean=mean,
        std=std,
        blackout_frac=blackout_frac,
        size=IMAGE_SIZE,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    use_amp = device.type == "cuda"
    chunks: List[np.ndarray] = []
    model.eval()
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            feats = model(images)
        if feats.ndim > 2:
            feats = feats.flatten(start_dim=1)
        chunks.append(feats.detach().cpu().to(torch.float32).numpy())

    arr = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
    return arr


def _build_unique_manifests(
    fold_dirs: Sequence[Path],
    v4_all_csv: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build deduplicated clean manifest (from v4_all_images.csv or fold union) and bg manifest."""
    fold_frames: List[pd.DataFrame] = []
    bg_frames: List[pd.DataFrame] = []
    for fdir in fold_dirs:
        for csv_name in ("train.csv", "val.csv", "test_loso.csv"):
            df_part = pd.read_csv(fdir / csv_name)
            fold_frames.append(df_part)
            if csv_name in ("val.csv", "test_loso.csv"):
                bg_frames.append(df_part)

    if v4_all_csv is not None and v4_all_csv.exists():
        all_df = pd.read_csv(v4_all_csv)
    else:
        all_df = pd.concat(fold_frames, ignore_index=True)

    all_df = all_df.copy()
    all_df["_row_key"] = _extract_keys_from_df(all_df)
    df_unique_all = all_df.drop_duplicates(subset=["_row_key"]).reset_index(drop=True)

    bg_df = pd.concat(bg_frames, ignore_index=True)
    bg_df["_row_key"] = _extract_keys_from_df(bg_df)
    df_unique_bg = bg_df.drop_duplicates(subset=["_row_key"]).reset_index(drop=True)

    # Ensure every row in every fold CSV is covered in df_unique_all
    all_keys = set(df_unique_all["_row_key"].tolist())
    fold_union = pd.concat(fold_frames, ignore_index=True)
    fold_union["_row_key"] = _extract_keys_from_df(fold_union)
    missing_df = fold_union[~fold_union["_row_key"].isin(all_keys)].drop_duplicates(subset=["_row_key"])
    if not missing_df.empty:
        df_unique_all = pd.concat([df_unique_all, missing_df], ignore_index=True)

    return df_unique_all, df_unique_bg


def _lookup_features(
    df: pd.DataFrame,
    key_to_idx: Dict[str, int],
    feat_matrix: np.ndarray,
) -> np.ndarray:
    keys = _extract_keys_from_df(df)
    indices = [key_to_idx[k] for k in keys]
    return feat_matrix[indices]


def _assemble_variant_features(
    variant_id: str,
    df: pd.DataFrame,
    feat_store: Dict[str, Tuple[Dict[str, int], np.ndarray]],
) -> np.ndarray:
    """Return L2-normalized features for a variant (independent L2-norm before concat)."""
    if variant_id == "e5_dinov2_vits14":
        kmap, mat = feat_store["dinov2_vits14"]
        return _l2_normalize_rows(_lookup_features(df, kmap, mat))
    if variant_id == "e5_clip_vitb16":
        kmap, mat = feat_store["clip_vitb16"]
        return _l2_normalize_rows(_lookup_features(df, kmap, mat))
    if variant_id == "e5_concat_dinov2_clip":
        kmap_d, mat_d = feat_store["dinov2_vits14"]
        kmap_c, mat_c = feat_store["clip_vitb16"]
        xd = _l2_normalize_rows(_lookup_features(df, kmap_d, mat_d))
        xc = _l2_normalize_rows(_lookup_features(df, kmap_c, mat_c))
        return np.concatenate([xd, xc], axis=1)
    raise ValueError(f"Unknown variant_id: {variant_id}")


def _train_linear_probe(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    fold_weights: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Tuple[nn.Linear, np.ndarray, float]:
    """Train deterministic weighted linear head on frozen cached features."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    n_samples, feat_dim = X_train_scaled.shape
    head = nn.Linear(feat_dim, NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=fold_weights.to(device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    X_tr_t = torch.tensor(X_train_scaled, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_train, dtype=torch.long, device=device)

    gen = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
    gen.manual_seed(seed)

    head.train()
    eff_bs = max(1, min(int(batch_size), n_samples))
    for _ in range(max(1, epochs)):
        perm = torch.randperm(n_samples, generator=gen, device=device if device.type == "cuda" else None)
        if perm.device != device:
            perm = perm.to(device)
        for start in range(0, n_samples, eff_bs):
            idx = perm[start : start + eff_bs]
            optimizer.zero_grad()
            logits = head(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    head.eval()
    with torch.no_grad():
        val_logits = head(torch.tensor(X_val_scaled, dtype=torch.float32, device=device)).cpu().numpy()
    val_preds = np.argmax(val_logits, axis=1).astype(np.int64)
    _, val_macro_f1, _, _, _ = compute_split_metrics(y_val.tolist(), val_preds.tolist(), CLASS_NAMES)
    return head, val_logits, float(val_macro_f1)


@torch.no_grad()
def _predict_linear_logits(
    head: nn.Linear,
    X_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    head.eval()
    out: List[np.ndarray] = []
    n = X_scaled.shape[0]
    for start in range(0, n, batch_size):
        xb = torch.tensor(X_scaled[start : start + batch_size], dtype=torch.float32, device=device)
        out.append(head(xb).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, NUM_CLASSES), dtype=np.float32)


def _summarize_blackout_predictions(
    preds_arr: np.ndarray,
    targets_arr: np.ndarray,
    output_csv: Path,
) -> Dict[str, Any]:
    """Write per-class bg_only CSV and return exact L4 blackout summary dict."""
    overall_acc = float(np.mean(preds_arr == targets_arr)) if len(targets_arr) > 0 else 0.0
    chance = float(1.0 / NUM_CLASSES)
    per_class_rows: List[Dict[str, Any]] = []
    present_accs: Dict[str, float] = {}
    flagged_gt_10pct: List[str] = []

    for c_idx, cls_name in enumerate(CLASS_NAMES):
        mask = targets_arr == c_idx
        support = int(np.sum(mask))
        if support > 0:
            acc: Optional[float] = float(np.mean(preds_arr[mask] == c_idx))
            present_accs[cls_name] = acc
            exceeds_10 = acc > 0.10
            if exceeds_10:
                flagged_gt_10pct.append(cls_name)
        else:
            acc = None
            exceeds_10 = False
        per_class_rows.append({
            "class_name": cls_name,
            "support": support,
            "bg_only_accuracy": round(acc, 6) if acc is not None else None,
            "exceeds_10pct": exceeds_10,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_class_rows).to_csv(output_csv, index=False)

    if present_accs:
        max_cls_name, max_cls_acc = max(present_accs.items(), key=lambda x: (x[1], x[0]))
    else:
        max_cls_name, max_cls_acc = "", 0.0

    return {
        "n_samples": int(len(targets_arr)),
        "bg_only_acc_overall": overall_acc,
        "chance_accuracy": chance,
        "bg_only_max_class": {"name": max_cls_name, "accuracy": float(max_cls_acc)},
        "classes_gt_10pct": flagged_gt_10pct,
        "classes_gt_10pct_count": int(len(flagged_gt_10pct)),
        "per_class_csv": str(output_csv),
    }


def _evaluate_variant(
    variant_id: str,
    fold_dfs: List[Tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    clean_store: Dict[str, Tuple[Dict[str, int], np.ndarray]],
    bg_store: Dict[str, Tuple[Dict[str, int], np.ndarray]],
    output_dir: Path,
    device: torch.device,
    epochs: int,
    lr: float,
    linear_batch_size: int,
    weight_decays: Sequence[float],
    seed: int,
) -> Dict[str, Any]:
    """Run strict fold-isolated linear probe + weight_decay sweep + L4/L5 evaluation for one variant."""
    variant_dir = output_dir / variant_id
    variant_dir.mkdir(parents=True, exist_ok=True)

    fold_results: List[Dict[str, Any]] = []
    feature_dim: Optional[int] = None

    for fold_idx, tr_df, va_df, te_df in fold_dfs:
        fold_out_dir = variant_dir / f"fold_{fold_idx}"
        fold_out_dir.mkdir(parents=True, exist_ok=True)

        X_tr_raw = _assemble_variant_features(variant_id, tr_df, clean_store)
        X_va_raw = _assemble_variant_features(variant_id, va_df, clean_store)
        X_te_raw = _assemble_variant_features(variant_id, te_df, clean_store)
        X_bg_va_raw = _assemble_variant_features(variant_id, va_df, bg_store)
        X_bg_te_raw = _assemble_variant_features(variant_id, te_df, bg_store)
        feature_dim = int(X_tr_raw.shape[1])

        # Strict fold isolation: StandardScaler fitted ONLY on fold_k/train.csv
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_va_scaled = scaler.transform(X_va_raw).astype(np.float32)
        X_te_scaled = scaler.transform(X_te_raw).astype(np.float32)
        X_bg_va_scaled = scaler.transform(X_bg_va_raw).astype(np.float32)
        X_bg_te_scaled = scaler.transform(X_bg_te_raw).astype(np.float32)

        y_tr = np.asarray([IDX[lbl] for lbl in tr_df["label"].astype(str)], dtype=np.int64)
        y_va = np.asarray([IDX[lbl] for lbl in va_df["label"].astype(str)], dtype=np.int64)
        y_te = np.asarray([IDX[lbl] for lbl in te_df["label"].astype(str)], dtype=np.int64)

        fold_weights = compute_fold_class_weights(tr_df, CLASS_NAMES, device=device)
        absent_classes = [CLASS_NAMES[i] for i, w in enumerate(fold_weights.tolist()) if w == 0.0]

        sweep_records: List[Dict[str, Any]] = []
        best_head: Optional[nn.Linear] = None
        best_val_logits: Optional[np.ndarray] = None
        best_val_mf1 = -1.0
        best_wd = float(weight_decays[0])

        for wd in weight_decays:
            head, va_logits, va_mf1 = _train_linear_probe(
                X_train_scaled=X_tr_scaled,
                y_train=y_tr,
                X_val_scaled=X_va_scaled,
                y_val=y_va,
                fold_weights=fold_weights,
                epochs=epochs,
                lr=lr,
                weight_decay=float(wd),
                batch_size=linear_batch_size,
                seed=seed + fold_idx,
                device=device,
            )
            sweep_records.append({"weight_decay": float(wd), "val_macro_f1": float(va_mf1)})
            if va_mf1 > best_val_mf1:
                best_val_mf1 = float(va_mf1)
                best_head = head
                best_val_logits = va_logits
                best_wd = float(wd)

        assert best_head is not None and best_val_logits is not None
        val_logits = best_val_logits
        test_logits = _predict_linear_logits(best_head, X_te_scaled, device=device)
        bg_val_logits = _predict_linear_logits(best_head, X_bg_va_scaled, device=device)
        bg_test_logits = _predict_linear_logits(best_head, X_bg_te_scaled, device=device)

        if not (np.all(np.isfinite(val_logits)) and np.all(np.isfinite(test_logits))):
            raise RuntimeError(f"Non-finite logits detected for {variant_id} fold_{fold_idx}")

        val_preds = np.argmax(val_logits, axis=1).astype(np.int64)
        test_preds = np.argmax(test_logits, axis=1).astype(np.int64)
        bg_val_preds = np.argmax(bg_val_logits, axis=1).astype(np.int64)
        bg_test_preds = np.argmax(bg_test_logits, axis=1).astype(np.int64)

        val_top1, val_macro_f1, val_micro_f1, _, _ = compute_split_metrics(
            y_va.tolist(), val_preds.tolist(), CLASS_NAMES
        )
        test_top1, test_macro_f1, test_micro_f1, test_per_class, test_cm = compute_split_metrics(
            y_te.tolist(), test_preds.tolist(), CLASS_NAMES
        )

        per_source: Dict[str, Dict[str, Any]] = {}
        if "source_dataset" in te_df.columns and len(te_df) > 0:
            for src, grp in sorted(te_df.groupby("source_dataset"), key=lambda x: str(x[0])):
                idx_list = grp.index.to_numpy()
                s_t = y_te[idx_list]
                s_p = test_preds[idx_list]
                per_source[str(src)] = {
                    "n_rows": int(len(idx_list)),
                    "top1": float(np.mean(s_p == s_t)),
                    "macro_f1": float(compute_macro_f1_present(s_p, s_t)),
                }

        l5_cal = _compute_l5_calibration(
            val_logits=val_logits,
            val_targets=y_va,
            test_logits=test_logits,
            test_targets=y_te,
        )
        bg_val = _summarize_blackout_predictions(
            bg_val_preds, y_va, fold_out_dir / f"fold_{fold_idx}_bg_only_val.csv"
        )
        bg_test = _summarize_blackout_predictions(
            bg_test_preds, y_te, fold_out_dir / f"fold_{fold_idx}_bg_only_test_loso.csv"
        )
        src_probe_val = _cluster_disjoint_50_50_source_probe(va_df, X_va_raw, seed=seed + fold_idx)
        src_probe_test = _cluster_disjoint_50_50_source_probe(te_df, X_te_raw, seed=seed + fold_idx)

        np.save(fold_out_dir / f"fold_{fold_idx}_test_confusion_matrix.npy", test_cm)

        fold_res = {
            "fold": int(fold_idx),
            "variant_id": variant_id,
            "feature_dim": feature_dim,
            "selected_weight_decay": best_wd,
            "weight_decay_sweep": sweep_records,
            "absent_classes_weight_zero": absent_classes,
            "val_metrics": {
                "n_rows": int(len(y_va)),
                "top1": float(val_top1),
                "macro_f1": float(val_macro_f1),
                "micro_f1": float(val_micro_f1),
            },
            "test_loso_metrics": {
                "n_rows": int(len(y_te)),
                "top1": float(test_top1),
                "macro_f1": float(test_macro_f1),
                "micro_f1": float(test_micro_f1),
                "per_class": test_per_class,
                "per_source": per_source,
            },
            "l5_calibration": l5_cal,
            "l4_probes": {
                "bg_only_val": bg_val,
                "bg_only_test_loso": bg_test,
                "source_probe_seen_val": src_probe_val,
                "source_probe_unseen_test_loso": src_probe_test,
            },
            "_pooled_arrays": {
                "test_targets": y_te.tolist(),
                "test_preds": test_preds.tolist(),
            },
        }
        with open(fold_out_dir / f"fold_{fold_idx}_eval.json", "w") as f:
            json.dump({k: v for k, v in fold_res.items() if k != "_pooled_arrays"}, f, indent=2)
        fold_results.append(fold_res)

        print(
            f"[e5:{variant_id}] Fold {fold_idx} | best_wd={best_wd} | "
            f"val Macro-F1={val_macro_f1*100:.2f}% | "
            f"test_loso Macro-F1={test_macro_f1*100:.2f}% Top-1={test_top1*100:.2f}% | "
            f"ECE(T_cal_val)={l5_cal['temperatures']['T_cal_val']['ece_15bin']:.4f} | "
            f"bg_only(test)={bg_test['bg_only_acc_overall']*100:.2f}%",
            flush=True,
        )

    agg = aggregate_loso_folds(fold_results=fold_results, output_dir=output_dir, prefix=variant_id)
    agg["feature_dim"] = feature_dim
    agg["delta_vs_e0_loso_macro_f1_pts"] = round(
        (float(agg["loso_macro_f1_mean"]) - E0_V4_BASELINE_LOSO_MACRO_F1) * 100.0, 4
    )
    agg["delta_vs_e1_loso_macro_f1_pts"] = round(
        (float(agg["loso_macro_f1_mean"]) - E1_COLOR_ILLUM_LOSO_MACRO_F1) * 100.0, 4
    )
    return agg


def _log_e5_wandb_summary(
    summary: Dict[str, Any],
    wandb_entity: str,
    wandb_project: str,
    wandb_prefix: str,
    seed: int,
) -> None:
    if not HAS_WANDB or wandb is None:
        print("[e5] wandb not installed; skipping W&B logging.", flush=True)
        return
    try:
        name = f"{wandb_prefix}_e5_frozen_ceiling_s{seed}"
        run = wandb.init(
            entity=wandb_entity,
            project=wandb_project,
            name=name,
            group=name,
            tags=["v4", "track3", "loso", "e5_frozen_ceiling"],
            config={
                "exp_id": "e5_frozen_ceiling",
                "seed": seed,
                "backbones": list(summary["backbones"].keys()),
                "linear_epochs": summary["linear_epochs"],
                "weight_decays": summary["weight_decays"],
            },
            resume="allow",
        )
        table_rows: List[List[Any]] = []
        for vid, vres in summary["variants"].items():
            tcal = vres["l5_calibration_summary"]["T_cal_val"]
            l4s = vres["l4_probes_summary"]
            metrics = {
                f"{vid}/loso_macro_f1_mean": float(vres["loso_macro_f1_mean"]),
                f"{vid}/loso_macro_f1_worst": float(vres["loso_macro_f1_worst"]),
                f"{vid}/pooled_macro_f1": float(vres["pooled_test_loso"]["macro_f1"]),
                f"{vid}/pooled_top1": float(vres["pooled_test_loso"]["top1"]),
                f"{vid}/ood_ece_T_cal_val": float(tcal["ood_ece_mean"]),
                f"{vid}/sel_risk_80pct_msp": float(tcal["selective_risk_80pct_msp_mean"]),
                f"{vid}/bg_only_acc_val": float(l4s["bg_only_acc_overall_val_mean"]),
                f"{vid}/bg_only_acc_test_loso": float(l4s["bg_only_acc_overall_test_loso_mean"]),
                f"{vid}/delta_vs_e0_pts": float(vres["delta_vs_e0_loso_macro_f1_pts"]),
            }
            if run is not None and getattr(run, "summary", None) is not None:
                for k, v in metrics.items():
                    run.summary[k] = v
            wandb.log(metrics)
            table_rows.append([
                vid,
                int(vres["feature_dim"]),
                round(float(vres["loso_macro_f1_mean"]) * 100.0, 2),
                round(float(vres["loso_macro_f1_worst"]) * 100.0, 2),
                round(float(vres["delta_vs_e0_loso_macro_f1_pts"]), 2),
                round(float(l4s["bg_only_acc_overall_test_loso_mean"]) * 100.0, 2),
                l4s["source_probe_acc_unseen_test_loso_mean"],
            ])
        table = wandb.Table(
            columns=[
                "variant_id",
                "feature_dim",
                "loso_macro_f1_mean_pct",
                "loso_macro_f1_worst_pct",
                "delta_vs_e0_pts",
                "bg_only_test_loso_pct",
                "source_probe_unseen_test",
            ],
            data=table_rows,
        )
        wandb.log({"e5/variants_table": table})
        wandb.finish()
    except Exception as exc:
        print(f"[e5] WARNING: W&B logging ignored: {exc}", flush=True)


def run_e5_frozen_ceiling(
    v3_root: Path,
    v4_folds_dir: Path,
    output_dir: Path,
    v4_tar: Optional[Path] = None,
    v4_all_csv: Optional[Path] = None,
    extract_dir: Optional[Path] = None,
    v4_additions_root: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    keep_cache: bool = False,
    backbones: Sequence[str] = DEFAULT_BACKBONES,
    pretrained: bool = True,
    device: str = "auto",
    extract_batch_size: int = 64,
    num_workers: int = DEFAULT_NUM_WORKERS,
    linear_epochs: int = 50,
    linear_lr: float = 1e-2,
    linear_batch_size: int = 256,
    weight_decays: Sequence[float] = DEFAULT_WEIGHT_DECAYS,
    seed: int = 42,
    latency_warmup: int = 5,
    latency_iters: int = 20,
    use_wandb: bool = True,
    wandb_entity: str = "prism-team",
    wandb_project: str = "SIH",
    wandb_prefix: str = "V4_Track3",
    backbone_factory: Optional[BackboneFactory] = None,
) -> Dict[str, Any]:
    """Run full E5 frozen foundation-model ceiling extraction + 3-variant LOSO evaluation."""
    t_start = time.time()
    dev = _select_device(device)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    v3_root = Path(v3_root).resolve()
    v4_folds_dir = Path(v4_folds_dir).resolve()

    backbone_list = [b.strip() for b in backbones if b.strip()]
    for b in backbone_list:
        if b not in BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone '{b}'. Allowed: {list(BACKBONE_SPECS.keys())}")
    if not backbone_list:
        raise ValueError("At least one backbone must be specified.")

    fold_dirs = sorted(
        (p for p in v4_folds_dir.iterdir() if p.is_dir() and p.name.startswith("fold_")),
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_* directories found under {v4_folds_dir}")

    if v4_all_csv is None:
        candidate = v4_folds_dir.parent / "v4_all_images.csv"
        if candidate.exists():
            v4_all_csv = candidate

    resolved_cache_dir = (
        Path(cache_dir).resolve() if cache_dir is not None else (output_dir / "cache")
    )
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)

    extract_root: Optional[Path] = None
    cleanup_extract_root = False
    if v4_additions_root is not None:
        additions_root = Path(v4_additions_root).resolve()
    elif v4_tar is not None:
        extract_root = (
            Path(extract_dir).resolve()
            if extract_dir is not None
            else (output_dir / f"_tmp_v4_root_{os.getpid()}")
        )
        cleanup_extract_root = True
        additions_root = extract_root
    else:
        additions_root = v3_root

    try:
        if cleanup_extract_root and v4_tar is not None:
            _extract_and_verify_v4_tar(v4_tar=Path(v4_tar).resolve(), extract_root=additions_root, fold_dirs=fold_dirs)

        storage_root_map: Dict[str, Path] = {"v3": v3_root, "v4_additions": additions_root}
        df_unique_all, df_unique_bg = _build_unique_manifests(fold_dirs=fold_dirs, v4_all_csv=v4_all_csv)

        clean_key_to_idx = {k: i for i, k in enumerate(df_unique_all["_row_key"].tolist())}
        bg_key_to_idx = {k: i for i, k in enumerate(df_unique_bg["_row_key"].tolist())}

        print(
            f"[e5] Start UTC={_utc_now()} | device={dev} | unique_all={len(df_unique_all):,} | "
            f"unique_bg={len(df_unique_bg):,} | backbones={backbone_list} | cache_dir={resolved_cache_dir}",
            flush=True,
        )

        backbone_meta: Dict[str, Any] = {}
        latency_table: Dict[str, Any] = {}
        clean_store: Dict[str, Tuple[Dict[str, int], np.ndarray]] = {}
        bg_store: Dict[str, Tuple[Dict[str, int], np.ndarray]] = {}

        for bkey in backbone_list:
            model, meta = load_frozen_backbone(
                backbone_key=bkey,
                pretrained=pretrained,
                device=dev,
                backbone_factory=backbone_factory,
            )
            backbone_meta[bkey] = meta
            latency_table[bkey] = benchmark_backbone_latency(
                model=model,
                device=dev,
                input_size=meta["input_size"],
                n_warmup=latency_warmup,
                n_iters=latency_iters,
            )
            print(f"[e5] Latency ({bkey}): {latency_table[bkey]}", flush=True)

            clean_feats = extract_features_for_df(
                model=model,
                df_unique=df_unique_all,
                root_dir=v3_root,
                storage_root_map=storage_root_map,
                mean=meta["mean"],
                std=meta["std"],
                device=dev,
                batch_size=extract_batch_size,
                num_workers=num_workers,
                blackout_frac=None,
                cache_path=resolved_cache_dir / f"{bkey}_clean.npy",
            )
            bg_feats = extract_features_for_df(
                model=model,
                df_unique=df_unique_bg,
                root_dir=v3_root,
                storage_root_map=storage_root_map,
                mean=meta["mean"],
                std=meta["std"],
                device=dev,
                batch_size=extract_batch_size,
                num_workers=num_workers,
                blackout_frac=0.60,
                cache_path=resolved_cache_dir / f"{bkey}_bg_only.npy",
            )
            clean_store[bkey] = (clean_key_to_idx, clean_feats)
            bg_store[bkey] = (bg_key_to_idx, bg_feats)

            # Free GPU VRAM between backbones
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        fold_dfs: List[Tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
        for fdir in fold_dirs:
            fk = int(fdir.name.split("_")[1])
            fold_dfs.append((
                fk,
                pd.read_csv(fdir / "train.csv"),
                pd.read_csv(fdir / "val.csv"),
                pd.read_csv(fdir / "test_loso.csv"),
            ))

        variants_to_run: List[str] = []
        for bkey in backbone_list:
            variants_to_run.append(BACKBONE_SPECS[bkey]["variant_id"])
        if "dinov2_vits14" in backbone_list and "clip_vitb16" in backbone_list:
            variants_to_run.append("e5_concat_dinov2_clip")

        variants_out: Dict[str, Any] = {}
        for vid in variants_to_run:
            variants_out[vid] = _evaluate_variant(
                variant_id=vid,
                fold_dfs=fold_dfs,
                clean_store=clean_store,
                bg_store=bg_store,
                output_dir=output_dir,
                device=dev,
                epochs=linear_epochs,
                lr=linear_lr,
                linear_batch_size=linear_batch_size,
                weight_decays=weight_decays,
                seed=seed,
            )

        best_vid, best_res = max(
            variants_out.items(),
            key=lambda kv: float(kv[1]["loso_macro_f1_mean"]),
        )
        best_f1 = float(best_res["loso_macro_f1_mean"])
        best_delta_pts = float(best_res["delta_vs_e0_loso_macro_f1_pts"])
        e6_gate = {
            "e0_baseline_loso_macro_f1": round(E0_V4_BASELINE_LOSO_MACRO_F1, 6),
            "e1_color_illum_loso_macro_f1": round(E1_COLOR_ILLUM_LOSO_MACRO_F1, 6),
            "best_variant_id": best_vid,
            "best_variant_loso_macro_f1_mean": best_f1,
            "delta_vs_e0_loso_macro_f1_pts": best_delta_pts,
            "delta_vs_e1_loso_macro_f1_pts": float(best_res["delta_vs_e1_loso_macro_f1_pts"]),
        }

        elapsed = round(time.time() - t_start, 2)
        finished_utc = _utc_now()
        summary = {
            "exp_id": "e5_frozen_ceiling",
            "seed": int(seed),
            "linear_epochs": int(linear_epochs),
            "linear_lr": float(linear_lr),
            "weight_decays": [float(w) for w in weight_decays],
            "absent_class_policy": "fold_weights[absent]=0.0; natural_unmasked_logits_verified_finite",
            "n_unique_clean_images": int(len(df_unique_all)),
            "n_unique_bg_only_images": int(len(df_unique_bg)),
            "backbones": backbone_meta,
            "latency_benchmark": latency_table,
            "variants": variants_out,
            "e6_decision_gate": e6_gate,
            "elapsed_seconds": elapsed,
            "finished_utc": finished_utc,
        }

        summary_path = output_dir / "e5_frozen_ceiling_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        run_state = {
            "status": "COMPLETE",
            "exp_id": "e5_frozen_ceiling",
            "variants": variants_to_run,
            "best_variant_id": best_vid,
            "best_loso_macro_f1_mean": best_f1,
            "delta_vs_e0_loso_macro_f1_pts": best_delta_pts,
            "elapsed_seconds": elapsed,
            "finished_utc": finished_utc,
        }
        with open(output_dir / "e5_frozen_ceiling_run_state.json", "w") as f:
            json.dump(run_state, f, indent=2)

        if use_wandb:
            _log_e5_wandb_summary(
                summary=summary,
                wandb_entity=wandb_entity,
                wandb_project=wandb_project,
                wandb_prefix=wandb_prefix,
                seed=seed,
            )

        print(
            f"\n[e5] DONE UTC={finished_utc} | elapsed={elapsed}s | "
            f"best={best_vid} ({best_f1*100:.2f}%, {best_delta_pts:+.2f} pts vs E0)",
            flush=True,
        )
        return summary
    finally:
        if cleanup_extract_root and extract_root is not None and extract_root.exists():
            shutil.rmtree(extract_root, ignore_errors=True)
            print(f"[e5] Cleaned temporary extracted directory {extract_root}", flush=True)
        if not keep_cache and resolved_cache_dir.exists():
            shutil.rmtree(resolved_cache_dir, ignore_errors=True)
            print(f"[e5] Cleaned temporary feature cache {resolved_cache_dir}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Track 3 E5 Frozen Ceiling on V4 LOSO.")
    parser.add_argument("--v3_root", type=str, required=True)
    parser.add_argument("--v4_folds_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--v4_tar", type=str, default=None)
    parser.add_argument("--v4_all_csv", type=str, default=None)
    parser.add_argument("--extract_dir", type=str, default=None)
    parser.add_argument("--v4_additions_root", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--keep_cache", action="store_true", default=False)
    parser.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES))
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no_pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--extract_batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--linear_epochs", type=int, default=50)
    parser.add_argument("--linear_lr", type=float, default=1e-2)
    parser.add_argument("--linear_batch_size", type=int, default=256)
    parser.add_argument("--weight_decays", type=str, default="1e-4,1e-3,1e-2,1e-1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latency_warmup", type=int, default=5)
    parser.add_argument("--latency_iters", type=int, default=20)
    parser.add_argument("--wandb", dest="use_wandb", action="store_true", default=True)
    parser.add_argument("--no_wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb_entity", type=str, default="prism-team")
    parser.add_argument("--wandb_project", type=str, default="SIH")
    parser.add_argument("--wandb_prefix", type=str, default="V4_Track3")
    args = parser.parse_args(argv)

    wds = tuple(float(tok.strip()) for tok in args.weight_decays.split(",") if tok.strip())
    bks = tuple(tok.strip() for tok in args.backbones.split(",") if tok.strip())

    run_e5_frozen_ceiling(
        v3_root=Path(args.v3_root),
        v4_folds_dir=Path(args.v4_folds_dir),
        output_dir=Path(args.output_dir),
        v4_tar=Path(args.v4_tar) if args.v4_tar else None,
        v4_all_csv=Path(args.v4_all_csv) if args.v4_all_csv else None,
        extract_dir=Path(args.extract_dir) if args.extract_dir else None,
        v4_additions_root=Path(args.v4_additions_root) if args.v4_additions_root else None,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        keep_cache=bool(args.keep_cache),
        backbones=bks,
        pretrained=bool(args.pretrained),
        device=args.device,
        extract_batch_size=args.extract_batch_size,
        num_workers=args.num_workers,
        linear_epochs=args.linear_epochs,
        linear_lr=args.linear_lr,
        linear_batch_size=args.linear_batch_size,
        weight_decays=wds,
        seed=args.seed,
        latency_warmup=args.latency_warmup,
        latency_iters=args.latency_iters,
        use_wandb=bool(args.use_wandb),
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_prefix=args.wandb_prefix,
    )


if __name__ == "__main__":
    main()
