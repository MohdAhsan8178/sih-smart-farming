#!/usr/bin/env python3
"""Track 3 LOSO Fold Evaluator & Multi-Fold Aggregator.

Evaluates a single fold checkpoint (EMA weights) on val.csv and test_loso.csv,
computing:
  - Standard split metrics (Top-1, Macro-F1, Micro-F1, per-class recall/support, per-source)
  - L5 OOD temperature calibration (T_cal_val, T=1.0, T_ood_diag) & risk-coverage tables
  - L4 Background-only shortcut probe (centre 60% blacked out before Normalize) on val & test_loso
  - L4 Source linear probe on penultimate features (cluster-disjoint 50/50) on val & test_loso

Also aggregates multi-fold LOSO results into:
  - <output_dir>/<prefix>_loso_summary.json
  - <output_dir>/<prefix>_per_class_recall.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, CROP_COLS, IDX, NUM_CLASSES
from configs.train_config import BATCH_SIZE, IMAGE_SIZE
from core.rejection import open_set_energy, softmax
from scripts.risk_coverage import (
    COVERAGE_LEVELS,
    compute_macro_f1_present,
    compute_nll_and_ece,
    compute_risk_coverage_table,
    fit_temperature_lbfgs,
)
from scripts.run_shortcut_probes import (
    apply_center_blackout_rgb,
    build_eval_geo_and_norm_transforms,
    fit_source_linear_probe,
)
from train.dataset import DEFAULT_NUM_WORKERS, PlantDataset
from train.model import build_model
from train.train_model_a import (
    compute_split_metrics,
    load_checkpoint_for_eval,
    parse_storage_root_map,
)
from train.transforms import eval_transform


def _resolve_df_abs_path(
    rel_path: str,
    storage_root: Optional[str],
    root_dir: Path,
    storage_root_map: Optional[Dict[str, Path]],
) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if storage_root_map is not None and storage_root is not None:
        base_root = storage_root_map[str(storage_root)]
        cand = base_root / p
        if not cand.exists() and rel_path.startswith("data/packaged_min/"):
            stripped = base_root / rel_path[len("data/packaged_min/"):]
            if stripped.exists():
                return stripped
        return cand
    return root_dir / p


class _BlackoutEvalDataset(Dataset):
    """Canonical cv2 RGB + eval geometric resize/crop + optional centre blackout."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        storage_root_map: Optional[Dict[str, Union[str, Path]]] = None,
        blackout_frac: Optional[float] = 0.60,
    ) -> None:
        self.paths = df["path"].astype(str).tolist()
        self.labels = df["label"].astype(str).tolist()
        self.root_dir = Path(root_dir)
        self.storage_root_map = (
            {str(k): Path(v) for k, v in storage_root_map.items()}
            if storage_root_map is not None
            else None
        )
        if self.storage_root_map is not None:
            if "storage_root" not in df.columns:
                raise ValueError("Manifest missing 'storage_root' column required by storage_root_map.")
            self.storage_roots: Optional[List[str]] = df["storage_root"].astype(str).tolist()
        else:
            self.storage_roots = None
        self.blackout_frac = blackout_frac
        self.eval_tf = eval_transform(size=IMAGE_SIZE)
        self.geo_tf, self.norm_tf = build_eval_geo_and_norm_transforms(size=IMAGE_SIZE)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sr = self.storage_roots[idx] if self.storage_roots is not None else None
        abs_p = _resolve_df_abs_path(self.paths[idx], sr, self.root_dir, self.storage_root_map)
        bgr = cv2.imread(str(abs_p))
        if bgr is None:
            raise RuntimeError(f"Unreadable image: {abs_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.blackout_frac is not None:
            geo_rgb = self.geo_tf(image=rgb)["image"]
            masked_rgb, _ = apply_center_blackout_rgb(geo_rgb, frac=self.blackout_frac)
            tensor = self.norm_tf(image=masked_rgb)["image"]
        else:
            tensor = self.eval_tf(image=rgb)["image"]
        return tensor, IDX[self.labels[idx]]


@torch.no_grad()
def _extract_logits_targets_and_embeddings(
    model: torch.nn.Module,
    csv_path: Path,
    device: torch.device,
    root_dir: Path,
    storage_root_map: Optional[Dict[str, Union[str, Path]]],
    batch_size: int,
    num_workers: int,
    max_steps: Optional[int] = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Run one inference pass over csv_path to get logits, targets, and penultimate features."""
    ds = PlantDataset(
        data_source=csv_path,
        transform=eval_transform(size=IMAGE_SIZE),
        is_train=False,
        slicing_factor=0,
        enforce_manifest_agreement=False,
        root_dir=root_dir,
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
    all_embs: List[np.ndarray] = []
    model.eval()
    for step, (images, targets) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        images = images.to(device, non_blocking=True)
        feats = model.forward_features(images)
        pre = model.forward_head(feats, pre_logits=True)
        if hasattr(model, "get_classifier"):
            logits = model.get_classifier()(pre)
        else:
            logits = model(images)
        all_logits.append(logits.detach().cpu().to(torch.float32).numpy())
        all_embs.append(pre.detach().cpu().to(torch.float32).numpy())
        all_targets.append(targets.numpy().astype(np.int64))

    logits_arr = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    targets_arr = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
    embs_arr = np.concatenate(all_embs, axis=0) if all_embs else np.zeros((0, 0), dtype=np.float32)
    df_eval = ds.df.iloc[: len(targets_arr)].reset_index(drop=True)
    return df_eval, logits_arr, targets_arr, embs_arr


@torch.no_grad()
def _run_blackout_probe_df(
    model: torch.nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    output_csv: Path,
    root_dir: Path,
    storage_root_map: Optional[Dict[str, Union[str, Path]]],
    batch_size: int,
    num_workers: int,
    blackout_frac: float = 0.60,
) -> Dict[str, Any]:
    """Run centre-60% blacked-out background-only accuracy probe on a manifest DataFrame."""
    ds = _BlackoutEvalDataset(
        df=df,
        root_dir=root_dir,
        storage_root_map=storage_root_map,
        blackout_frac=blackout_frac,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    all_preds: List[int] = []
    all_targets: List[int] = []
    model.eval()
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
        all_targets.extend(targets.numpy().tolist())

    preds_arr = np.asarray(all_preds, dtype=np.int64)
    targets_arr = np.asarray(all_targets, dtype=np.int64)
    overall_acc = float(np.mean(preds_arr == targets_arr)) if len(targets_arr) > 0 else 0.0
    chance = float(1.0 / NUM_CLASSES)

    per_class_rows: List[Dict[str, Any]] = []
    per_class_acc: Dict[str, Optional[float]] = {}
    present_accs: Dict[str, float] = {}
    flagged_gt_10pct: List[str] = []

    for c_idx, cls_name in enumerate(CLASS_NAMES):
        mask = targets_arr == c_idx
        support = int(np.sum(mask))
        if support > 0:
            acc = float(np.mean(preds_arr[mask] == c_idx))
            present_accs[cls_name] = acc
            per_class_acc[cls_name] = acc
            exceeds_10 = acc > 0.10
            if exceeds_10:
                flagged_gt_10pct.append(cls_name)
        else:
            acc = None
            per_class_acc[cls_name] = None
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


def _cluster_disjoint_50_50_source_probe(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 50/50 cluster-disjoint source linear probe on a split DataFrame + embeddings."""
    if len(df) == 0 or embeddings.shape[0] != len(df):
        return {"status": "SKIPPED_EMPTY", "probe_top1_accuracy": None, "probe_macro_f1": None}
    if "source_dataset" not in df.columns or "dedup_cluster_id" not in df.columns:
        return {"status": "SKIPPED_MISSING_COLUMNS", "probe_top1_accuracy": None, "probe_macro_f1": None}

    work = df.copy()
    work["_row_i"] = np.arange(len(work))
    # Drop any cluster that spans >1 source within this split to preserve strict disjointness
    src_per_cid = work.groupby("dedup_cluster_id")["source_dataset"].nunique()
    pure_cids = set(src_per_cid[src_per_cid == 1].index.tolist())
    work = work[work["dedup_cluster_id"].isin(pure_cids)].reset_index(drop=True)

    rng = random.Random(seed)
    tr_idx: List[int] = []
    te_idx: List[int] = []

    for src, grp in sorted(work.groupby("source_dataset"), key=lambda x: str(x[0])):
        cids = sorted(grp["dedup_cluster_id"].astype(int).unique().tolist())
        if len(cids) < 2:
            continue
        rng.shuffle(cids)
        mid = len(cids) // 2
        tr_cids = set(cids[:mid])
        te_cids = set(cids[mid:])
        tr_idx.extend(grp[grp["dedup_cluster_id"].astype(int).isin(tr_cids)]["_row_i"].tolist())
        te_idx.extend(grp[grp["dedup_cluster_id"].astype(int).isin(te_cids)]["_row_i"].tolist())

    if not tr_idx or not te_idx:
        return {"status": "SKIPPED_TOO_FEW_CLUSTERS", "probe_top1_accuracy": None, "probe_macro_f1": None}

    shared_sources = set(df.iloc[tr_idx]["source_dataset"].astype(str)) & set(df.iloc[te_idx]["source_dataset"].astype(str))
    if len(shared_sources) < 2:
        return {
            "status": f"SKIPPED_LT2_SOURCES({sorted(shared_sources)})",
            "probe_top1_accuracy": None,
            "probe_macro_f1": None,
        }

    tr_keep = [i for i in tr_idx if str(df.iloc[i]["source_dataset"]) in shared_sources]
    te_keep = [i for i in te_idx if str(df.iloc[i]["source_dataset"]) in shared_sources]
    res = fit_source_linear_probe(
        X_train=embeddings[tr_keep],
        y_train=df.iloc[tr_keep]["source_dataset"].astype(str).tolist(),
        cids_train=df.iloc[tr_keep]["dedup_cluster_id"].astype(int).tolist(),
        X_test=embeddings[te_keep],
        y_test=df.iloc[te_keep]["source_dataset"].astype(str).tolist(),
        cids_test=df.iloc[te_keep]["dedup_cluster_id"].astype(int).tolist(),
        seed=seed,
    )
    res["status"] = "OK"
    return res


def _compute_l5_calibration(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    test_logits: np.ndarray,
    test_targets: np.ndarray,
) -> Dict[str, Any]:
    """Compute L5 OOD ECE, NLL, and selective risk across T_cal_val, T=1.0, T_ood_diag."""
    t_cal_val = fit_temperature_lbfgs(val_logits, val_targets)
    t_ood_diag = fit_temperature_lbfgs(test_logits, test_targets)

    # Energy scores are computed from raw logits (T=1.0) over CROP_COLS
    neg_energy = -open_set_energy(test_logits, CROP_COLS, T=1.0)

    temp_specs = [
        ("T_cal_val", float(t_cal_val), "Fitted via L-BFGS NLL on val.csv"),
        ("T_1.0", 1.0, "Uncalibrated raw logits"),
        ("T_ood_diag", float(t_ood_diag), "DIAGNOSTIC_ONLY_FITTED_ON_HELDOUT"),
    ]
    temps_out: Dict[str, Any] = {}
    for tag, temp_val, tag_note in temp_specs:
        nll, ece, _ = compute_nll_and_ece(test_logits, test_targets, temperature=temp_val, n_bins=15)
        probs = softmax(test_logits, T=float(temp_val))
        msp = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        correct = (preds == test_targets)

        rc_msp = compute_risk_coverage_table(msp, correct, coverages_pct=COVERAGE_LEVELS)
        rc_eng = compute_risk_coverage_table(neg_energy, correct, coverages_pct=COVERAGE_LEVELS)
        risk80_msp = next(r["selective_risk"] for r in rc_msp if r["target_coverage_pct"] == 80)
        risk80_eng = next(r["selective_risk"] for r in rc_eng if r["target_coverage_pct"] == 80)

        temps_out[tag] = {
            "temperature": float(temp_val),
            "governance_note": tag_note,
            "nll": float(nll),
            "ece_15bin": float(ece),
            "selective_risk_80pct_msp": float(risk80_msp),
            "selective_risk_80pct_neg_energy": float(risk80_eng),
            "risk_coverage_msp": rc_msp,
            "risk_coverage_neg_energy": rc_eng,
        }

    return {
        "T_cal_val": float(t_cal_val),
        "T_ood_diag": float(t_ood_diag),
        "temperatures": temps_out,
    }


def evaluate_single_fold(
    fold_idx: int,
    ckpt_path: Path,
    val_csv: Path,
    test_csv: Path,
    output_dir: Path,
    eval_weights: str = "ema",
    root_dir: Path = ROOT,
    storage_root_map: Optional[Dict[str, Union[str, Path]]] = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    device: Optional[torch.device] = None,
    seed: int = 42,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a single LOSO fold checkpoint (EMA) on val.csv and test_loso.csv."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    model = build_model(num_classes=NUM_CLASSES, pretrained=False).to(device)
    model, weights_used = load_checkpoint_for_eval(
        checkpoint_path=ckpt_path,
        model=model,
        eval_weights=eval_weights,
        device=device,
    )

    # 1. Inference on val.csv & test_loso.csv
    val_df, val_logits, val_targets, val_embs = _extract_logits_targets_and_embeddings(
        model=model,
        csv_path=val_csv,
        device=device,
        root_dir=root_dir,
        storage_root_map=storage_root_map,
        batch_size=batch_size,
        num_workers=num_workers,
        max_steps=max_steps,
    )
    test_df, test_logits, test_targets, test_embs = _extract_logits_targets_and_embeddings(
        model=model,
        csv_path=test_csv,
        device=device,
        root_dir=root_dir,
        storage_root_map=storage_root_map,
        batch_size=batch_size,
        num_workers=num_workers,
        max_steps=max_steps,
    )

    val_preds = np.argmax(val_logits, axis=1).astype(np.int64)
    test_preds = np.argmax(test_logits, axis=1).astype(np.int64)

    val_top1, val_macro_f1, val_micro_f1, val_per_class, _ = compute_split_metrics(
        val_targets.tolist(), val_preds.tolist(), CLASS_NAMES
    )
    test_top1, test_macro_f1, test_micro_f1, test_per_class, test_cm = compute_split_metrics(
        test_targets.tolist(), test_preds.tolist(), CLASS_NAMES
    )

    # Per-source metrics on test_loso.csv
    per_source: Dict[str, Dict[str, Any]] = {}
    if "source_dataset" in test_df.columns and len(test_df) > 0:
        for src, grp in sorted(test_df.groupby("source_dataset"), key=lambda x: str(x[0])):
            idx_list = grp.index.to_numpy()
            s_t = test_targets[idx_list]
            s_p = test_preds[idx_list]
            s_top1 = float(np.mean(s_p == s_t))
            s_mf1 = compute_macro_f1_present(s_p, s_t)
            per_source[str(src)] = {
                "n_rows": int(len(idx_list)),
                "top1": s_top1,
                "macro_f1": float(s_mf1),
            }

    # 2. L5 OOD Calibration & Risk-Coverage on test_loso
    l5_cal = _compute_l5_calibration(
        val_logits=val_logits,
        val_targets=val_targets,
        test_logits=test_logits,
        test_targets=test_targets,
    )

    # 3. L4 Background-only probes on val & test_loso
    bg_val = _run_blackout_probe_df(
        model=model,
        df=val_df,
        device=device,
        output_csv=output_dir / f"fold_{fold_idx}_bg_only_val.csv",
        root_dir=root_dir,
        storage_root_map=storage_root_map,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    bg_test = _run_blackout_probe_df(
        model=model,
        df=test_df,
        device=device,
        output_csv=output_dir / f"fold_{fold_idx}_bg_only_test_loso.csv",
        root_dir=root_dir,
        storage_root_map=storage_root_map,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # 4. L4 Source linear probes (seen val vs unseen test_loso)
    src_probe_val = _cluster_disjoint_50_50_source_probe(val_df, val_embs, seed=seed + fold_idx)
    src_probe_test = _cluster_disjoint_50_50_source_probe(test_df, test_embs, seed=seed + fold_idx)

    # Save fold predictions + confusion matrix + JSON
    np.save(output_dir / f"fold_{fold_idx}_test_confusion_matrix.npy", test_cm)
    np.savez(
        output_dir / f"fold_{fold_idx}_test_preds.npz",
        targets=test_targets,
        preds=test_preds,
        logits=test_logits,
    )

    fold_result = {
        "fold": int(fold_idx),
        "checkpoint_path": str(ckpt_path),
        "weights_used": weights_used,
        "val_metrics": {
            "n_rows": int(len(val_targets)),
            "top1": float(val_top1),
            "macro_f1": float(val_macro_f1),
            "micro_f1": float(val_micro_f1),
        },
        "test_loso_metrics": {
            "n_rows": int(len(test_targets)),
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
            "test_targets": test_targets.tolist(),
            "test_preds": test_preds.tolist(),
        },
    }

    serializable = {k: v for k, v in fold_result.items() if k != "_pooled_arrays"}
    with open(output_dir / f"fold_{fold_idx}_eval.json", "w") as f:
        json.dump(serializable, f, indent=2)

    print(
        f"[eval_loso_fold] Fold {fold_idx} ({weights_used}): "
        f"val Top-1={val_top1*100:.2f}% Macro-F1={val_macro_f1:.4f} | "
        f"test_loso Top-1={test_top1*100:.2f}% Macro-F1={test_macro_f1:.4f} | "
        f"ECE(T_cal_val)={l5_cal['temperatures']['T_cal_val']['ece_15bin']:.4f} | "
        f"bg_only(test)={bg_test['bg_only_acc_overall']*100:.2f}%",
        flush=True,
    )
    return fold_result


def aggregate_loso_folds(
    fold_results: Sequence[Dict[str, Any]],
    output_dir: Path,
    prefix: str,
) -> Dict[str, Any]:
    """Aggregate per-fold LOSO metrics and pooled predictions into summary JSON + CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    f1s = [float(r["test_loso_metrics"]["macro_f1"]) for r in fold_results]
    top1s = [float(r["test_loso_metrics"]["top1"]) for r in fold_results]

    pooled_targets: List[int] = []
    pooled_preds: List[int] = []
    for r in fold_results:
        if "_pooled_arrays" in r:
            pooled_targets.extend(r["_pooled_arrays"]["test_targets"])
            pooled_preds.extend(r["_pooled_arrays"]["test_preds"])
        else:
            npz_p = output_dir / f"fold_{r['fold']}_test_preds.npz"
            if not npz_p.exists():
                raise FileNotFoundError(f"Missing pooled predictions array: {npz_p}")
            arr = np.load(npz_p)
            pooled_targets.extend(arr["targets"].tolist())
            pooled_preds.extend(arr["preds"].tolist())

    pooled_top1, pooled_macro_f1, pooled_micro_f1, pooled_per_class, _ = compute_split_metrics(
        pooled_targets, pooled_preds, CLASS_NAMES
    )

    def _mean_opt(vals: List[Optional[float]]) -> Optional[float]:
        valid = [float(v) for v in vals if v is not None]
        return float(np.mean(valid)) if valid else None

    l5_summary: Dict[str, Any] = {}
    for temp_tag in ("T_cal_val", "T_1.0", "T_ood_diag"):
        eces = [r["l5_calibration"]["temperatures"][temp_tag]["ece_15bin"] for r in fold_results]
        risks_msp = [r["l5_calibration"]["temperatures"][temp_tag]["selective_risk_80pct_msp"] for r in fold_results]
        risks_eng = [r["l5_calibration"]["temperatures"][temp_tag]["selective_risk_80pct_neg_energy"] for r in fold_results]
        l5_summary[temp_tag] = {
            "ood_ece_mean": float(np.mean(eces)),
            "ood_ece_per_fold": {f"fold_{r['fold']}": float(r["l5_calibration"]["temperatures"][temp_tag]["ece_15bin"]) for r in fold_results},
            "selective_risk_80pct_msp_mean": float(np.mean(risks_msp)),
            "selective_risk_80pct_neg_energy_mean": float(np.mean(risks_eng)),
        }

    # L4 aggregates
    bg_val_accs = [r["l4_probes"]["bg_only_val"]["bg_only_acc_overall"] for r in fold_results]
    bg_test_accs = [r["l4_probes"]["bg_only_test_loso"]["bg_only_acc_overall"] for r in fold_results]
    src_val_accs = [r["l4_probes"]["source_probe_seen_val"].get("probe_top1_accuracy") for r in fold_results]
    src_test_accs = [r["l4_probes"]["source_probe_unseen_test_loso"].get("probe_top1_accuracy") for r in fold_results]

    summary = {
        "prefix": prefix,
        "num_folds": len(fold_results),
        "loso_macro_f1_mean": float(np.mean(f1s)),
        "loso_macro_f1_worst": float(np.min(f1s)),
        "loso_top1_mean": float(np.mean(top1s)),
        "loso_top1_worst": float(np.min(top1s)),
        "pooled_test_loso": {
            "n_rows": int(len(pooled_targets)),
            "top1": float(pooled_top1),
            "macro_f1": float(pooled_macro_f1),
            "micro_f1": float(pooled_micro_f1),
            "per_class": pooled_per_class,
        },
        "l5_calibration_summary": l5_summary,
        "l4_probes_summary": {
            "bg_only_acc_overall_val_mean": float(np.mean(bg_val_accs)),
            "bg_only_acc_overall_test_loso_mean": float(np.mean(bg_test_accs)),
            "bg_only_max_class_test_loso_per_fold": {
                f"fold_{r['fold']}": r["l4_probes"]["bg_only_test_loso"]["bg_only_max_class"]
                for r in fold_results
            },
            "source_probe_acc_seen_val_mean": _mean_opt(src_val_accs),
            "source_probe_acc_unseen_test_loso_mean": _mean_opt(src_test_accs),
        },
        "folds": [{k: v for k, v in r.items() if k != "_pooled_arrays"} for r in fold_results],
    }

    summary_path = output_dir / f"{prefix}_loso_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save per-class recall CSV across folds + pooled
    csv_rows: List[Dict[str, Any]] = []
    for cls in CLASS_NAMES:
        row: Dict[str, Any] = {
            "class_name": cls,
            "pooled_support": pooled_per_class[cls]["support"],
            "pooled_recall": pooled_per_class[cls]["recall"],
            "pooled_f1": pooled_per_class[cls]["f1"],
        }
        for r in fold_results:
            fk = int(r["fold"])
            fc = r["test_loso_metrics"]["per_class"][cls]
            row[f"fold_{fk}_support"] = fc["support"]
            row[f"fold_{fk}_recall"] = fc["recall"]
        csv_rows.append(row)

    recall_csv = output_dir / f"{prefix}_per_class_recall.csv"
    pd.DataFrame(csv_rows).to_csv(recall_csv, index=False)
    print(f"[eval_loso_fold] Saved LOSO summary -> {summary_path}", flush=True)
    print(f"[eval_loso_fold] Saved per-class recall CSV -> {recall_csv}", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a single LOSO fold checkpoint (EMA).")
    parser.add_argument("--fold_idx", type=int, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--val_csv", type=str, required=True)
    parser.add_argument("--test_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--eval_weights", type=str, default="ema", choices=["auto", "ema", "model"])
    parser.add_argument("--root_dir", type=str, default=str(ROOT))
    parser.add_argument("--storage_root_map", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(args.device)

    evaluate_single_fold(
        fold_idx=args.fold_idx,
        ckpt_path=Path(args.ckpt),
        val_csv=Path(args.val_csv),
        test_csv=Path(args.test_csv),
        output_dir=Path(args.output_dir),
        eval_weights=args.eval_weights,
        root_dir=Path(args.root_dir),
        storage_root_map=parse_storage_root_map(args.storage_root_map),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=dev,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
