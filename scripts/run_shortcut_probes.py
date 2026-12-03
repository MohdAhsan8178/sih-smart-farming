#!/usr/bin/env python3
"""L4 Shortcut Probes & Gate Evaluation on baseline_v3 (or any checkpoint).

Runs 4 shortcut probes using canonical train/evaluate.py preprocessing
(cv2.imread RGB + eval_transform(IMAGE_SIZE)):
  1. Background-only probe (centre 60% slice [45:179, 45:179] blacked out before Normalize)
  2. 8-pixel border RandomForest audit (via fixed train/bias_audit.py)
  3. Source-prediction linear probe from penultimate features (cluster-disjoint val -> test_indist)
  4. Grad-CAM 4x5 contact sheet on 20 stratified held-out-source images

Outputs:
  - <output_dir>/l4_shortcuts.json
  - <output_dir>/l4_background_only.csv
  - <output_dir>/bias_audit.json
  - <output_dir>/gradcam_heldout_20.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, IDX, NUM_CLASSES
from configs.train_config import BATCH_SIZE, IMAGE_SIZE
from train.bias_audit import run_bias_audit
from train.evaluate import compute_gradcam
from train.model import build_model
from train.train_model_a import load_checkpoint_for_eval
from train.transforms import IMAGENET_MEAN, IMAGENET_STD, eval_transform


def apply_center_blackout_rgb(
    img_rgb: np.ndarray,
    frac: float = 0.60,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Zero out the central `frac` rectangle of an RGB HxWxC image.

    For 224x224 with frac=0.60, zeroes slice [45:179, 45:179].
    """
    h, w = img_rgb.shape[:2]
    margin_h = round(h * (1.0 - frac) / 2.0)
    margin_w = round(w * (1.0 - frac) / 2.0)
    y0, y1 = margin_h, h - margin_h
    x0, x1 = margin_w, w - margin_w
    out = img_rgb.copy()
    out[y0:y1, x0:x1, :] = 0
    return out, (y0, y1, x0, x1)


def build_eval_geo_and_norm_transforms(size: int = IMAGE_SIZE) -> Tuple[A.Compose, A.Compose]:
    """Split canonical eval_transform into geometric resize/crop and ImageNet normalize."""
    resize_dim = int(size * 256 / 224)
    geo_tf = A.Compose([
        A.SmallestMaxSize(max_size=resize_dim),
        A.CenterCrop(height=size, width=size),
    ])
    norm_tf = A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return geo_tf, norm_tf


class _CanonicalImageDataset(Dataset):
    """Dataset applying canonical cv2 RGB loading + eval_transform (with optional centre blackout)."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        blackout_frac: Optional[float] = None,
    ) -> None:
        self.paths = df["path"].astype(str).tolist()
        self.labels = df["label"].astype(str).tolist()
        self.root_dir = Path(root_dir)
        self.blackout_frac = blackout_frac
        self.eval_tf = eval_transform(size=IMAGE_SIZE)
        self.geo_tf, self.norm_tf = build_eval_geo_and_norm_transforms(size=IMAGE_SIZE)
        self.last_slice: Optional[Tuple[int, int, int, int]] = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p = Path(self.paths[idx])
        abs_p = p if p.is_absolute() else self.root_dir / p
        bgr = cv2.imread(str(abs_p))
        if bgr is None:
            raise RuntimeError(f"Unreadable image: {abs_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.blackout_frac is not None:
            geo_rgb = self.geo_tf(image=rgb)["image"]
            masked_rgb, sl = apply_center_blackout_rgb(geo_rgb, frac=self.blackout_frac)
            self.last_slice = sl
            tensor = self.norm_tf(image=masked_rgb)["image"]
        else:
            tensor = self.eval_tf(image=rgb)["image"]
        target = IDX[self.labels[idx]]
        return tensor, target


@torch.no_grad()
def run_background_only_probe(
    model: torch.nn.Module,
    test_csv: Path,
    device: torch.device,
    output_csv: Path,
    root_dir: Path = ROOT,
    batch_size: int = BATCH_SIZE,
    blackout_frac: float = 0.60,
) -> Dict[str, Any]:
    """Run centre-blacked-out background-only accuracy probe on test_indist.csv."""
    df = pd.read_csv(test_csv)
    ds = _CanonicalImageDataset(df=df, root_dir=root_dir, blackout_frac=blackout_frac)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds: List[int] = []
    all_targets: List[int] = []
    model.eval()
    for images, targets in loader:
        logits = model(images.to(device))
        preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.numpy().tolist())

    preds_arr = np.asarray(all_preds, dtype=np.int64)
    targets_arr = np.asarray(all_targets, dtype=np.int64)

    overall_acc = float(np.mean(preds_arr == targets_arr))
    chance = float(1.0 / NUM_CLASSES)
    two_x_chance = 2.0 * chance

    margin = round(IMAGE_SIZE * (1.0 - blackout_frac) / 2.0)
    pixel_slice = f"[{margin}:{IMAGE_SIZE - margin}, {margin}:{IMAGE_SIZE - margin}]"

    per_class_rows: List[Dict[str, Any]] = []
    per_class_acc: Dict[str, float] = {}
    flagged_gt_10pct: List[str] = []
    flagged_gt_2x_chance: List[str] = []

    for c_idx, cls_name in enumerate(CLASS_NAMES):
        mask = targets_arr == c_idx
        support = int(np.sum(mask))
        acc = float(np.mean(preds_arr[mask] == c_idx)) if support > 0 else 0.0
        per_class_acc[cls_name] = acc
        exceeds_10 = acc > 0.10
        exceeds_2x = acc > two_x_chance
        if exceeds_10:
            flagged_gt_10pct.append(cls_name)
        if exceeds_2x:
            flagged_gt_2x_chance.append(cls_name)
        per_class_rows.append({
            "class_name": cls_name,
            "support": support,
            "bg_only_accuracy": round(acc, 6),
            "exceeds_10pct": exceeds_10,
            "exceeds_2x_chance": exceeds_2x,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_class_rows).to_csv(output_csv, index=False)

    max_cls = max(per_class_acc.items(), key=lambda x: x[1])
    return {
        "n_samples": int(len(targets_arr)),
        "pixel_slice_blacked_out": pixel_slice,
        "overall_accuracy": overall_acc,
        "chance_accuracy": chance,
        "two_x_chance_threshold": two_x_chance,
        "max_per_class_name": max_cls[0],
        "max_per_class_accuracy": float(max_cls[1]),
        "flagged_gt_10pct": flagged_gt_10pct,
        "flagged_gt_2x_chance": flagged_gt_2x_chance,
        "per_class_accuracy": per_class_acc,
        "per_class_csv": str(output_csv),
    }


@torch.no_grad()
def extract_penultimate_embeddings(
    model: torch.nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    root_dir: Path = ROOT,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Extract pre-classifier pooled penultimate embeddings using canonical preprocessing."""
    ds = _CanonicalImageDataset(df=df, root_dir=root_dir, blackout_frac=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    embs: List[np.ndarray] = []
    model.eval()
    for images, _ in loader:
        feats = model.forward_features(images.to(device))
        pre = model.forward_head(feats, pre_logits=True)
        embs.append(pre.detach().cpu().to(torch.float32).numpy())
    return np.concatenate(embs, axis=0) if embs else np.zeros((0, 0), dtype=np.float32)


def fit_source_linear_probe(
    X_train: np.ndarray,
    y_train: Sequence[str],
    cids_train: Sequence[int],
    X_test: np.ndarray,
    y_test: Sequence[str],
    cids_test: Sequence[int],
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit StandardScaler + LogisticRegression(max_iter=1000, C=1.0) on cluster-disjoint features."""
    overlap = set(cids_train) & set(cids_test)
    if overlap:
        raise ValueError(
            f"Cluster leakage between source-probe train and test: {len(overlap)} shared dedup_cluster_ids"
        )

    y_tr = np.asarray(y_train)
    y_te = np.asarray(y_test)
    classes = sorted(set(y_tr.tolist()) & set(y_te.tolist()))
    if len(classes) < 2:
        raise ValueError(f"Need >= 2 shared sources for linear probe, got {classes}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(X_tr_s, y_tr)
    y_pred = clf.predict(X_te_s)

    top1 = float(accuracy_score(y_te, y_pred))
    macro_f1 = float(f1_score(y_te, y_pred, labels=classes, average="macro", zero_division=0))

    # Majority-class baseline: most frequent source in train evaluated on test
    vals, cnts = np.unique(y_tr, return_counts=True)
    majority_src = str(vals[int(np.argmax(cnts))])
    majority_baseline_acc = float(np.mean(y_te == majority_src))

    return {
        "num_sources": len(classes),
        "sources": classes,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "chance_accuracy": float(1.0 / len(classes)),
        "majority_train_source": majority_src,
        "majority_class_baseline_accuracy": majority_baseline_acc,
        "probe_top1_accuracy": top1,
        "probe_macro_f1": macro_f1,
    }


def run_source_probe_on_splits(
    model: torch.nn.Module,
    val_csv: Path,
    test_csv: Path,
    clusters_csv: Path,
    device: torch.device,
    root_dir: Path = ROOT,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run cluster-disjoint val -> test_indist linear probe predicting source_dataset."""
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)
    clu_df = pd.read_csv(clusters_csv)[["path", "dedup_cluster_id"]].drop_duplicates("path")

    val_df = val_df.merge(clu_df, on="path", how="left")
    test_df = test_df.merge(clu_df, on="path", how="left")
    if val_df["dedup_cluster_id"].isna().any() or test_df["dedup_cluster_id"].isna().any():
        raise ValueError("Missing dedup_cluster_id for rows in val.csv or test_indist.csv")

    shared_cids = set(val_df["dedup_cluster_id"].astype(int)) & set(test_df["dedup_cluster_id"].astype(int))
    val_clean = val_df[~val_df["dedup_cluster_id"].astype(int).isin(shared_cids)].reset_index(drop=True)
    test_clean = test_df[~test_df["dedup_cluster_id"].astype(int).isin(shared_cids)].reset_index(drop=True)

    shared_sources = sorted(
        set(val_clean["source_dataset"].astype(str)) & set(test_clean["source_dataset"].astype(str))
    )
    val_filt = val_clean[val_clean["source_dataset"].astype(str).isin(shared_sources)].reset_index(drop=True)
    test_filt = test_clean[test_clean["source_dataset"].astype(str).isin(shared_sources)].reset_index(drop=True)

    X_val = extract_penultimate_embeddings(model, val_filt, device=device, root_dir=root_dir, batch_size=batch_size)
    X_test = extract_penultimate_embeddings(model, test_filt, device=device, root_dir=root_dir, batch_size=batch_size)

    res = fit_source_linear_probe(
        X_train=X_val,
        y_train=val_filt["source_dataset"].astype(str).tolist(),
        cids_train=val_filt["dedup_cluster_id"].astype(int).tolist(),
        X_test=X_test,
        y_test=test_filt["source_dataset"].astype(str).tolist(),
        cids_test=test_filt["dedup_cluster_id"].astype(int).tolist(),
        seed=seed,
    )
    res["shared_clusters_removed"] = len(shared_cids)
    res["val_rows_dropped_for_overlap_or_source"] = int(len(val_df) - len(val_filt))
    res["test_rows_dropped_for_overlap_or_source"] = int(len(test_df) - len(test_filt))
    return res


def run_heldout_gradcam_spot_check(
    model: torch.nn.Module,
    heldout_csv: Path,
    output_png: Path,
    device: torch.device,
    root_dir: Path = ROOT,
    n_images: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Select 20 stratified held-out images (prioritizing confident wrongs) and render 4x5 Grad-CAM."""
    df = pd.read_csv(heldout_csv)
    eval_tf = eval_transform(size=IMAGE_SIZE)
    geo_tf, _ = build_eval_geo_and_norm_transforms(size=IMAGE_SIZE)

    records: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for row_idx, row in df.iterrows():
            abs_p = Path(row["path"]) if Path(row["path"]).is_absolute() else root_dir / row["path"]
            bgr = cv2.imread(str(abs_p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = eval_tf(image=rgb)["image"].unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1)[0]
            pred_idx = int(torch.argmax(probs))
            conf = float(probs[pred_idx])
            true_cls = str(row["label"])
            pred_cls = CLASS_NAMES[pred_idx]
            records.append({
                "row_idx": int(row_idx),
                "path": str(row["path"]),
                "abs_path": str(abs_p),
                "source": str(row["source_dataset"]),
                "true_cls": true_cls,
                "pred_cls": pred_cls,
                "pred_idx": pred_idx,
                "conf_t1": conf,
                "is_wrong": bool(pred_cls != true_cls),
            })

    rec_df = pd.DataFrame(records)
    classes = sorted(rec_df["true_cls"].unique().tolist())
    rng = random.Random(seed)
    base_k = n_images // len(classes)
    rem = n_images % len(classes)
    extra_classes = set(rng.sample(classes, rem)) if rem > 0 else set()

    chosen_rows: List[Dict[str, Any]] = []
    for cls in classes:
        quota = base_k + (1 if cls in extra_classes else 0)
        sub = rec_df[rec_df["true_cls"] == cls].copy()
        sub = sub.sort_values(by=["is_wrong", "conf_t1"], ascending=[False, False]).reset_index(drop=True)
        for _, r in sub.head(quota).iterrows():
            chosen_rows.append(r.to_dict())

    target_layer = getattr(model, "conv_head", None)
    if target_layer is None and hasattr(model, "blocks"):
        target_layer = model.blocks[-1]
    if target_layer is None:
        raise AttributeError("Could not locate target conv layer for Grad-CAM.")

    fig, axes = plt.subplots(4, 5, figsize=(22, 18))
    plt.subplots_adjust(hspace=0.36, wspace=0.12)
    flat_axes = axes.flatten()

    for ax, item in zip(flat_axes, chosen_rows):
        bgr = cv2.imread(item["abs_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        geo_rgb = geo_tf(image=rgb)["image"].astype(np.float32) / 255.0
        tensor = eval_tf(image=rgb)["image"].unsqueeze(0).to(device).requires_grad_(True)
        cam = compute_gradcam(
            model=model,
            input_tensor=tensor,
            target_class_idx=int(item["pred_idx"]),
            target_layer=target_layer,
        )
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        overlay = np.clip(0.55 * geo_rgb + 0.45 * heatmap, 0.0, 1.0)

        ax.imshow(overlay)
        ax.axis("off")
        color = "#c62828" if item["is_wrong"] else "#2e7d32"
        ax.set_title(
            f"true: {item['true_cls']}\n"
            f"pred: {item['pred_cls']} ({item['conf_t1']*100:.1f}%)\n"
            f"src: {item['source']}",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            pad=5,
        )

    for ax in flat_axes[len(chosen_rows):]:
        ax.axis("off")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close()

    return {
        "n_selected": len(chosen_rows),
        "n_wrong": int(sum(1 for x in chosen_rows if x["is_wrong"])),
        "n_classes_covered": len({x["true_cls"] for x in chosen_rows}),
        "output_png": str(output_png),
    }


def evaluate_shortcut_gates(
    bg_overall_acc: float,
    per_class_acc: Dict[str, float],
    border_acc_incl: float,
    border_acc_excl: Optional[float] = None,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Evaluate L4 shortcut gates strictly:
    (a) bg_overall < 2x chance AND max per-class <= 10.0%
    (b) border-pixel audit < 2x chance
    """
    two_x_chance_all = 2.0 / num_classes
    two_x_chance_crop = 2.0 / (num_classes - 1)
    failures: List[str] = []

    if bg_overall_acc >= two_x_chance_all:
        failures.append(
            f"bg_only_overall={bg_overall_acc*100:.2f}% >= 2x_chance ({two_x_chance_all*100:.2f}%)"
        )

    bad_classes = sorted([(c, v) for c, v in per_class_acc.items() if v > 0.10], key=lambda x: -x[1])
    if bad_classes:
        max_c, max_v = bad_classes[0]
        failures.append(
            f"bg_only_max_per_class={max_c}:{max_v*100:.2f}% > 10.00% ({len(bad_classes)} classes > 10%)"
        )

    if border_acc_incl >= two_x_chance_all:
        failures.append(
            f"border_audit_incl_not_crop={border_acc_incl*100:.2f}% >= 2x_chance ({two_x_chance_all*100:.2f}%)"
        )
    if border_acc_excl is not None and border_acc_excl >= two_x_chance_crop:
        failures.append(
            f"border_audit_excl_not_crop={border_acc_excl*100:.2f}% >= 2x_chance ({two_x_chance_crop*100:.2f}%)"
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "two_x_chance_29": two_x_chance_all,
            "two_x_chance_28": two_x_chance_crop,
            "max_per_class_cap": 0.10,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run L4 shortcut probes and optional gate enforcement.")
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "artifacts" / "checkpoints" / "v3" / "stage1.pt"))
    parser.add_argument("--eval_weights", type=str, default="ema", choices=["auto", "ema", "model"])
    parser.add_argument("--splits_dir", type=str, default=str(ROOT / "splits_v3"))
    parser.add_argument("--clusters_csv", type=str, default=str(ROOT / "artifacts" / "audit" / "loso" / "dedup_clusters.csv"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "artifacts" / "audit" / "loso" / "l4_shortcuts"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enforce_gates", action="store_true", default=False)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = Path(args.splits_dir)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print("=== L4 SHORTCUT PROBES ===", flush=True)
    print(f"Checkpoint: {args.ckpt} | Weights: {args.eval_weights} | Splits: {splits_dir} | Device: {device}", flush=True)

    raw_model = build_model(num_classes=NUM_CLASSES, pretrained=False)
    model, weights_used = load_checkpoint_for_eval(
        checkpoint_path=args.ckpt,
        model=raw_model,
        eval_weights=args.eval_weights,
        device=device,
    )
    model.to(device)
    model.eval()

    # Probe 1: Background-only (centre 60% blacked out)
    bg_res = run_background_only_probe(
        model=model,
        test_csv=splits_dir / "test_indist.csv",
        device=device,
        output_csv=output_dir / "l4_background_only.csv",
        root_dir=ROOT,
        batch_size=args.batch_size,
        blackout_frac=0.60,
    )
    print(
        f"\n[Probe 1] Background-Only (224x224 RGB slice {bg_res['pixel_slice_blacked_out']} = 0 before Normalize, N={bg_res['n_samples']}):",
        flush=True,
    )
    print(
        f"  Overall Accuracy : {bg_res['overall_accuracy']*100:.2f}% "
        f"(Chance={bg_res['chance_accuracy']*100:.2f}%, 2x Chance={bg_res['two_x_chance_threshold']*100:.2f}%)",
        flush=True,
    )
    print(
        f"  Max Per-Class    : {bg_res['max_per_class_name']} = {bg_res['max_per_class_accuracy']*100:.2f}%",
        flush=True,
    )
    print(f"  Flagged (>10.0%) : {len(bg_res['flagged_gt_10pct'])} -> {bg_res['flagged_gt_10pct']}", flush=True)
    print(f"  Flagged (>6.90%) : {len(bg_res['flagged_gt_2x_chance'])} -> {bg_res['flagged_gt_2x_chance']}", flush=True)
    print("  Per-class background-only accuracy (all 29 classes):", flush=True)
    bg_df = pd.read_csv(bg_res["per_class_csv"])
    for _, r in bg_df.iterrows():
        flags = []
        if bool(r["exceeds_10pct"]):
            flags.append(">10%")
        elif bool(r["exceeds_2x_chance"]):
            flags.append(">2x_chance")
        flag_str = f" [{' '.join(flags)}]" if flags else ""
        print(
            f"    {r['class_name']:<32}: {float(r['bg_only_accuracy'])*100:>6.2f}% (n={int(r['support']):>3}){flag_str}",
            flush=True,
        )

    # Probe 2: Border-pixel RandomForest audit
    print("\n[Probe 2] 8-Pixel Border Audit (train/bias_audit.py):", flush=True)
    border_res = run_bias_audit(
        splits_dir=splits_dir,
        output_json=output_dir / "bias_audit.json",
        root_dir=ROOT,
    )

    # Probe 3: Source-prediction linear probe
    print("\n[Probe 3] Source-Prediction Linear Probe (val -> test_indist, cluster-disjoint):", flush=True)
    probe_res = run_source_probe_on_splits(
        model=model,
        val_csv=splits_dir / "val.csv",
        test_csv=splits_dir / "test_indist.csv",
        clusters_csv=Path(args.clusters_csv),
        device=device,
        root_dir=ROOT,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(
        f"  Sources={probe_res['num_sources']} | Train={probe_res['n_train']} | Test={probe_res['n_test']} "
        f"(shared_clusters_removed={probe_res['shared_clusters_removed']})",
        flush=True,
    )
    print(
        f"  Chance={probe_res['chance_accuracy']*100:.2f}% | "
        f"Majority Baseline ({probe_res['majority_train_source']})={probe_res['majority_class_baseline_accuracy']*100:.2f}% | "
        f"Probe Top-1={probe_res['probe_top1_accuracy']*100:.2f}% | "
        f"Probe Macro-F1={probe_res['probe_macro_f1']*100:.2f}%",
        flush=True,
    )

    # Probe 4: Grad-CAM spot check on 20 held-out-source images
    print("\n[Probe 4] Grad-CAM Spot Check on 20 Stratified Held-Out-Source Images:", flush=True)
    gradcam_res = run_heldout_gradcam_spot_check(
        model=model,
        heldout_csv=splits_dir / "test_sourceheldout.csv",
        output_png=output_dir / "gradcam_heldout_20.png",
        device=device,
        root_dir=ROOT,
        n_images=20,
        seed=args.seed,
    )
    print(
        f"  Selected={gradcam_res['n_selected']} (wrong={gradcam_res['n_wrong']}, classes={gradcam_res['n_classes_covered']}) "
        f"-> {gradcam_res['output_png']}",
        flush=True,
    )

    # Gate Evaluation
    gate_res = evaluate_shortcut_gates(
        bg_overall_acc=bg_res["overall_accuracy"],
        per_class_acc=bg_res["per_class_accuracy"],
        border_acc_incl=border_res["background_only_accuracy_including_not_crop"],
        border_acc_excl=border_res["background_only_accuracy_excluding_not_crop"],
        num_classes=NUM_CLASSES,
    )
    print(f"\n[L4 Gates] passed={gate_res['passed']}", flush=True)
    for fail_msg in gate_res["failures"]:
        print(f"  FAIL: {fail_msg}", flush=True)

    payload = {
        "checkpoint": str(args.ckpt),
        "weights_used": weights_used,
        "splits_dir": str(splits_dir),
        "probe_1_background_only": bg_res,
        "probe_2_border_audit": border_res,
        "probe_3_source_linear_probe": probe_res,
        "probe_4_gradcam_heldout_20": gradcam_res,
        "gate_evaluation": gate_res,
    }
    json_path = output_dir / "l4_shortcuts.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[run_shortcut_probes] Saved JSON to: {json_path}", flush=True)

    if args.enforce_gates and not gate_res["passed"]:
        print("\n[run_shortcut_probes] --enforce_gates FAILED:", flush=True)
        for fail_msg in gate_res["failures"]:
            print(f"  - {fail_msg}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
