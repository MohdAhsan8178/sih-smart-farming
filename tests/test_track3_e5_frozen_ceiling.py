"""Mac-only unit tests for Track 3 E5 frozen foundation-model ceiling (NOT Jetson Nano evidence)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tarfile
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import pytest
import timm
import torch
import torch.nn as nn

from configs.classes import CLASS_NAMES, NUM_CLASSES
from train.run_e5_frozen_ceiling import (
    E0_V4_BASELINE_LOSO_MACRO_F1,
    _assemble_variant_features,
    _l2_normalize_rows,
    run_e5_frozen_ceiling,
)
from train.train_model_a import compute_fold_class_weights


class _MockFrozenBackbone(nn.Module):
    """Lightweight CPU feature extractor returning deterministic embeddings from input RGB channels."""

    def __init__(self, out_dim: int, mode: str) -> None:
        super().__init__()
        self.num_features = out_dim
        self.mode = mode
        # Unused dummy parameter to verify requires_grad_(False) freezing works on parameters()
        self.proj = nn.Linear(3, out_dim, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pool centre crop & full image channel stats so clean vs bg-only blackout differ distinctly
        full_mean = x.mean(dim=(2, 3))  # (B, 3)
        full_std = x.std(dim=(2, 3), unbiased=False)  # (B, 3)
        centre_mean = x[:, :, 60:164, 60:164].mean(dim=(2, 3))  # (B, 3)
        border_mean = x[:, :, :24, :24].mean(dim=(2, 3))  # (B, 3)
        if self.mode == "dino":
            base = torch.cat([centre_mean, full_mean, full_std, border_mean], dim=1)  # (B, 12)
        else:
            # 8 dims for clip mock
            base = torch.cat([centre_mean, full_mean, border_mean[:, :2]], dim=1)  # (B, 8)
        return base + 0.0 * self.proj(full_mean)


def _mock_backbone_factory(backbone_key: str, pretrained: bool) -> Tuple[nn.Module, Dict[str, Any]]:
    if backbone_key == "dinov2_vits14":
        return (
            _MockFrozenBackbone(out_dim=12, mode="dino"),
            {
                "model_name": "mock_vit_small_patch14_dinov2",
                "resolved_pretrained_tag": "lvd142m_mock",
                "num_features": 12,
                "input_size": [3, 224, 224],
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        )
    if backbone_key == "clip_vitb16":
        return (
            _MockFrozenBackbone(out_dim=8, mode="clip"),
            {
                "model_name": "mock_vit_base_patch16_clip_224",
                "resolved_pretrained_tag": "openai_mock",
                "num_features": 8,
                "input_size": [3, 224, 224],
                "mean": [0.48145466, 0.4578275, 0.40821073],
                "std": [0.26862954, 0.26130258, 0.27577711],
            },
        )
    raise ValueError(backbone_key)


def _write_synthetic_v4_fixture(tmp_path: Path, border_shift: int = 0) -> Dict[str, Path]:
    """Create synthetic V3 + V4 tar + 2-fold LOSO CSVs with absent classes in fold 1."""
    v3_root = tmp_path / "v3_root"
    v4_src = tmp_path / "v4_src"
    folds_dir = tmp_path / "v4_folds"
    (v3_root / "images").mkdir(parents=True)
    (v4_src / "v4_images").mkdir(parents=True)

    # 3 crop classes + not_crop; fold 1 intentionally omits 'wheat__yellow_rust' from train!
    # Multiple sources with distinct cluster IDs per split so source probes & LOSO run cleanly.
    specs = [
        # (storage_root, rel_path, label, source, cluster_id, rgb_center, rgb_border)
        # Fold 0 train sources / Fold 1 unseen sources: src_a, src_b
        ("v3", "images/a1.png", "rice__normal", "src_a", 1, (30, 200, 40), (15, 25, 20)),
        ("v3", "images/a2.png", "rice__normal", "src_a", 2, (35, 205, 45), (15, 25, 20)),
        ("v3", "images/a3.png", "rice__normal", "src_a", 3, (28, 198, 38), (15, 25, 20)),
        ("v3", "images/a4.png", "rice__normal", "src_a", 4, (32, 202, 42), (15, 25, 20)),
        ("v3", "images/a5.png", "rice__blast", "src_a", 5, (210, 50, 40), (15, 25, 20)),
        ("v3", "images/a6.png", "rice__blast", "src_a", 6, (215, 55, 45), (15, 25, 20)),
        ("v3", "images/a7.png", "wheat__yellow_rust", "src_b", 7, (220, 210, 30), (60, 60, 60)),
        ("v3", "images/a8.png", "wheat__yellow_rust", "src_b", 8, (225, 215, 35), (60, 60, 60)),
        ("v3", "images/a9.png", "wheat__yellow_rust", "src_b", 9, (215, 205, 25), (60, 60, 60)),
        ("v3", "images/a10.png", "wheat__yellow_rust", "src_b", 10, (230, 220, 40), (60, 60, 60)),
        # Fold 0 unseen sources / Fold 1 train sources: src_c, src_d (omit wheat__yellow_rust)
        ("v4_additions", "v4_images/c1.png", "rice__normal", "src_c", 11, (30, 200, 40), (40 + border_shift, 40, 80)),
        ("v4_additions", "v4_images/c2.png", "rice__normal", "src_c", 12, (34, 204, 44), (40 + border_shift, 40, 80)),
        ("v4_additions", "v4_images/c3.png", "rice__normal", "src_c", 13, (29, 199, 39), (40 + border_shift, 40, 80)),
        ("v4_additions", "v4_images/c4.png", "rice__normal", "src_c", 14, (33, 203, 43), (40 + border_shift, 40, 80)),
        ("v4_additions", "v4_images/d1.png", "rice__blast", "src_d", 15, (210, 50, 40), (90, 30, 30)),
        ("v4_additions", "v4_images/d2.png", "rice__blast", "src_d", 16, (214, 54, 44), (90, 30, 30)),
        ("v4_additions", "v4_images/d3.png", "rice__blast", "src_d", 17, (208, 48, 38), (90, 30, 30)),
        ("v4_additions", "v4_images/d4.png", "rice__blast", "src_d", 18, (212, 52, 42), (90, 30, 30)),
        ("v3", "images/d5.png", "sugarcane__healthy", "src_d", 19, (40, 120, 220), (90, 30, 30)),
        ("v3", "images/d6.png", "sugarcane__healthy", "src_d", 20, (44, 124, 224), (90, 30, 30)),
    ]

    rows = []
    for sr, rel_p, lbl, src, cid, ctr_rgb, brd_rgb in specs:
        base_dir = v3_root if sr == "v3" else v4_src
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        img[:, :] = brd_rgb[::-1]  # BGR
        img[48:208, 48:208] = ctr_rgb[::-1]  # Distinct center patch zeroed by centre-60% blackout
        out_p = base_dir / rel_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(out_p), img)
        assert ok
        rows.append({
            "path": rel_p,
            "label": lbl,
            "source_dataset": src,
            "dedup_cluster_id": cid,
            "storage_root": sr,
        })

    all_df = pd.DataFrame(rows)
    v4_all_csv = tmp_path / "v4_all_images.csv"
    all_df.to_csv(v4_all_csv, index=False)

    # Create tar archive for v4_additions
    v4_tar = tmp_path / "v4_additions.tar"
    with tarfile.open(v4_tar, "w") as tf:
        for p in sorted((v4_src / "v4_images").rglob("*.png")):
            tf.add(p, arcname=str(p.relative_to(v4_src)))

    # Fold 0: train+val on {src_a, src_b}, test_loso on {src_c, src_d}
    f0_dir = folds_dir / "fold_0"
    f0_dir.mkdir(parents=True)
    ab = all_df[all_df["source_dataset"].isin(["src_a", "src_b"])].reset_index(drop=True)
    cd = all_df[all_df["source_dataset"].isin(["src_c", "src_d"])].reset_index(drop=True)
    # Cluster-disjoint val (2 clusters from src_a, 2 from src_b)
    f0_val_mask = ab["dedup_cluster_id"].isin([3, 4, 9, 10])
    ab[~f0_val_mask].to_csv(f0_dir / "train.csv", index=False)
    ab[f0_val_mask].to_csv(f0_dir / "val.csv", index=False)
    cd.to_csv(f0_dir / "test_loso.csv", index=False)

    # Fold 1: train+val on {src_c, src_d} (notice wheat__yellow_rust has 0 samples in fold 1 train!),
    # test_loso on {src_a, src_b}
    f1_dir = folds_dir / "fold_1"
    f1_dir.mkdir(parents=True)
    f1_val_mask = cd["dedup_cluster_id"].isin([13, 14, 17, 18, 20])
    cd[~f1_val_mask].to_csv(f1_dir / "train.csv", index=False)
    cd[f1_val_mask].to_csv(f1_dir / "val.csv", index=False)
    ab.to_csv(f1_dir / "test_loso.csv", index=False)

    return {
        "v3_root": v3_root,
        "v4_tar": v4_tar,
        "v4_folds_dir": folds_dir,
        "v4_all_csv": v4_all_csv,
    }


def test_timm_pretrained_backbone_ids_exist_without_download() -> None:
    """Verify exact DINOv2 and CLIP pretrained tags exist in local timm registry."""
    pretrained_models = set(timm.list_models(pretrained=True))
    assert "vit_small_patch14_dinov2.lvd142m" in pretrained_models
    assert "vit_base_patch16_clip_224.openai" in pretrained_models


def test_e5_end_to_end_synthetic_dry_run_and_outputs(tmp_path: Path) -> None:
    """Verify E5 extracts features once, enforces fold isolation, handles 0-count fold classes, and writes all deliverables."""
    fx = _write_synthetic_v4_fixture(tmp_path)
    out_dir = tmp_path / "e5_out"
    cache_dir = out_dir / "cache"

    summary = run_e5_frozen_ceiling(
        v3_root=fx["v3_root"],
        v4_folds_dir=fx["v4_folds_dir"],
        v4_tar=fx["v4_tar"],
        v4_all_csv=fx["v4_all_csv"],
        output_dir=out_dir,
        cache_dir=cache_dir,
        keep_cache=False,
        pretrained=False,
        device="cpu",
        extract_batch_size=8,
        linear_epochs=8,
        weight_decays=(1e-4, 1e-2),
        seed=42,
        latency_warmup=1,
        latency_iters=2,
        use_wandb=False,
        backbone_factory=_mock_backbone_factory,
    )

    # 1. Exact top-level JSON/CSV outputs exist and are non-empty, cache cleaned up
    summary_path = out_dir / "e5_frozen_ceiling_summary.json"
    state_path = out_dir / "e5_frozen_ceiling_run_state.json"
    assert summary_path.exists() and summary_path.stat().st_size > 0
    assert state_path.exists() and state_path.stat().st_size > 0
    assert not cache_dir.exists()

    expected_variants = ["e5_dinov2_vits14", "e5_clip_vitb16", "e5_concat_dinov2_clip"]
    assert list(summary["variants"].keys()) == expected_variants
    for vid in expected_variants:
        csv_p = out_dir / f"{vid}_per_class_recall.csv"
        assert csv_p.exists() and csv_p.stat().st_size > 0
        df_rec = pd.read_csv(csv_p)
        assert len(df_rec) == NUM_CLASSES

    # 2. Verify concat feature dimension == D_dino + D_clip (12 + 8 = 20)
    assert summary["variants"]["e5_dinov2_vits14"]["feature_dim"] == 12
    assert summary["variants"]["e5_clip_vitb16"]["feature_dim"] == 8
    assert summary["variants"]["e5_concat_dinov2_clip"]["feature_dim"] == 20

    # 3. Verify latency benchmark schema & Jetson Nano non-equivalence label
    for bkey in ("dinov2_vits14", "clip_vitb16"):
        lat = summary["latency_benchmark"][bkey]
        assert lat["label"] == "KAGGLE_GPU_ONLY_NOT_JETSON_NANO"
        assert lat["ms_per_image_b1"] > 0.0
        assert lat["ms_per_9tiles_b9"] > 0.0

    # 4. Verify Fold 1 absent class (wheat__yellow_rust) handled cleanly with weight=0.0 and finite L5 metrics
    f1_train = pd.read_csv(fx["v4_folds_dir"] / "fold_1" / "train.csv")
    f1_weights = compute_fold_class_weights(f1_train, CLASS_NAMES)
    assert f1_weights[CLASS_NAMES.index("wheat__yellow_rust")].item() == pytest.approx(0.0)

    for vid in expected_variants:
        vres = summary["variants"][vid]
        assert len(vres["folds"]) == 2
        f1_res = vres["folds"][1]
        assert "wheat__yellow_rust" in f1_res["absent_classes_weight_zero"]
        for tk in ("T_cal_val", "T_1.0", "T_ood_diag"):
            tdict = f1_res["l5_calibration"]["temperatures"][tk]
            for mkey in ("temperature", "nll", "ece_15bin", "selective_risk_80pct_msp", "selective_risk_80pct_neg_energy"):
                assert math.isfinite(float(tdict[mkey])), f"Non-finite {mkey} in {vid} {tk}"
        # L4 probes present and finite
        assert math.isfinite(float(f1_res["l4_probes"]["bg_only_val"]["bg_only_acc_overall"]))
        assert math.isfinite(float(f1_res["l4_probes"]["bg_only_test_loso"]["bg_only_acc_overall"]))
        assert f1_res["l4_probes"]["source_probe_seen_val"]["status"] == "OK"
        assert f1_res["l4_probes"]["source_probe_unseen_test_loso"]["status"] == "OK"

    # 5. Verify E6 decision gate check delta vs E0_V4_BASELINE_LOSO_MACRO_F1
    gate = summary["e6_decision_gate"]
    best_vid = gate["best_variant_id"]
    expected_delta = round(
        (float(summary["variants"][best_vid]["loso_macro_f1_mean"]) - E0_V4_BASELINE_LOSO_MACRO_F1) * 100.0,
        4,
    )
    assert gate["delta_vs_e0_loso_macro_f1_pts"] == pytest.approx(expected_delta)


def test_e5_strict_fold_isolation_and_l2_concat_norm(tmp_path: Path) -> None:
    """Verify train-only StandardScaler/linear fit is 100% invariant to unseen test_loso shifts and concat L2-normalizes each backbone."""
    # Direct unit test on independent L2-normalization before concat
    dino_raw = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32) * 100.0
    clip_raw = np.array([[1.0, 0.0, 0.0], [0.0, 3.0, 4.0]], dtype=np.float32) * 0.01
    dummy_df = pd.DataFrame({"path": ["p0", "p1"], "storage_root": ["v3", "v3"]})
    kmap = {"v3::p0": 0, "v3::p1": 1}
    concat = _assemble_variant_features(
        "e5_concat_dinov2_clip",
        dummy_df,
        {"dinov2_vits14": (kmap, dino_raw), "clip_vitb16": (kmap, clip_raw)},
    )
    assert concat.shape == (2, 5)
    np.testing.assert_allclose(np.linalg.norm(concat[:, :2], axis=1), np.ones(2), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(concat[:, 2:], axis=1), np.ones(2), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(concat, axis=1), np.full(2, np.sqrt(2.0)), atol=1e-6)

    # Fold 0 val_metrics & selected_weight_decay must be byte/float identical when Fold 0 test_loso borders shift
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    fx_a = _write_synthetic_v4_fixture(dir_a / "fx", border_shift=0)
    fx_b = _write_synthetic_v4_fixture(dir_b / "fx", border_shift=80)

    sum_a = run_e5_frozen_ceiling(
        v3_root=fx_a["v3_root"],
        v4_folds_dir=fx_a["v4_folds_dir"],
        v4_tar=fx_a["v4_tar"],
        v4_all_csv=fx_a["v4_all_csv"],
        output_dir=dir_a / "out",
        cache_dir=dir_a / "out" / "cache",
        keep_cache=True,
        pretrained=False,
        device="cpu",
        extract_batch_size=8,
        linear_epochs=6,
        weight_decays=(1e-4, 1e-1),
        seed=42,
        latency_warmup=1,
        latency_iters=1,
        use_wandb=False,
        backbone_factory=_mock_backbone_factory,
    )
    sum_b = run_e5_frozen_ceiling(
        v3_root=fx_b["v3_root"],
        v4_folds_dir=fx_b["v4_folds_dir"],
        v4_tar=fx_b["v4_tar"],
        v4_all_csv=fx_b["v4_all_csv"],
        output_dir=dir_b / "out",
        cache_dir=dir_b / "out" / "cache",
        keep_cache=False,
        pretrained=False,
        device="cpu",
        extract_batch_size=8,
        linear_epochs=6,
        weight_decays=(1e-4, 1e-1),
        seed=42,
        latency_warmup=1,
        latency_iters=1,
        use_wandb=False,
        backbone_factory=_mock_backbone_factory,
    )

    # Verify keep_cache=True saved .npy files in cache/
    assert (dir_a / "out" / "cache" / "dinov2_vits14_clean.npy").exists()
    assert (dir_a / "out" / "cache" / "clip_vitb16_bg_only.npy").exists()

    # In Fold 0, src_c shifted only in test_loso, NOT in train/val -> val metrics & selected wd must be identical
    f0_a = sum_a["variants"]["e5_concat_dinov2_clip"]["folds"][0]
    f0_b = sum_b["variants"]["e5_concat_dinov2_clip"]["folds"][0]
    assert f0_a["selected_weight_decay"] == f0_b["selected_weight_decay"]
    assert f0_a["weight_decay_sweep"] == f0_b["weight_decay_sweep"]
    assert f0_a["val_metrics"] == f0_b["val_metrics"]


def test_kaggle_e5_kernel_metadata_exact_config() -> None:
    """Verify staged Kaggle E5 kernel-metadata.json matches GPU + dataset + kernel requirements."""
    meta_path = Path(__file__).resolve().parent.parent / "kaggle" / "track3_e5_frozen_ceiling" / "kernel-metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "mohdahsan8178/aegis-track-3-e5-frozen-ceiling"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["code_file"] == "run_e5_frozen_ceiling.py"
    assert meta["dataset_sources"] == [
        "mohdahsan8178/sih-smart-farming-dataset",
        "mohdahsan8178/aegis-track3-code",
    ]
    assert meta["kernel_sources"] == ["mohdahsan8178/aegis-track-2-build-v4-dataset"]
