"""Unit tests for Track 3 E3 (tile view) and E4 (source-balanced sampler & GroupDRO).

Note: Mac-only unit tests — NOT Jetson Nano evidence.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tarfile
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from configs.classes import CLASS_NAMES, IDX
from scripts.run_track3_loso_experiment import run_loso_experiment
from train.dataset import PlantDataset, build_loaders, build_source_balanced_sampler
from train.train_model_a import train_one_epoch


REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(path), bgr), f"Failed to write {path}"


def test_e3_tile_view_relabels_low_veg_crop_tile_to_not_crop(tmp_path: Path) -> None:
    # Synthetic 640x640 image: left half is green foliage (ExG > 20), right half is bare soil (ExG <= 20)
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    img[:, :320] = (35, 160, 25)   # RGB green foliage: ExG = 2*160 - 35 - 25 = 260 > 20
    img[:, 320:] = (90, 60, 40)    # RGB bare soil: ExG = 2*60 - 90 - 40 = -10 -> clipped 0 <= 20

    img_path = tmp_path / "split_veg_soil.png"
    _write_rgb(img_path, img)

    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    pd.DataFrame([
        {"path": str(img_path), "label": "rice__blast", "source_dataset": "src_a"},
        {"path": str(img_path), "label": "not_crop", "source_dataset": "not_crop"},
    ]).to_csv(train_csv, index=False)
    pd.DataFrame([
        {"path": str(img_path), "label": "rice__blast", "source_dataset": "src_a"},
        {"path": str(img_path), "label": "not_crop", "source_dataset": "not_crop"},
    ]).to_csv(val_csv, index=False)

    train_loader, val_loader = build_loaders(
        train_csv=train_csv,
        val_csv=val_csv,
        batch_size=2,
        num_workers=0,
        stage=1,
        slicing_factor=1,
        enforce_manifest_agreement=False,
        root_dir=tmp_path,
        seed=42,
        transform_preset="baseline",
        e3_tile_view=True,
        e3_min_veg_frac=0.40,
    )

    assert train_loader.dataset.slicing_factor == 1
    assert val_loader.dataset.slicing_factor == 0

    ds = PlantDataset(
        data_source=train_csv,
        transform=None,
        is_train=True,
        slicing_factor=1,
        enforce_manifest_agreement=False,
        root_dir=tmp_path,
        e3_tile_view=True,
        e3_min_veg_frac=0.40,
    )
    # Index 0 is whole image (is_slice=False), index 1 is tile crop (is_slice=True) of rice__blast
    assert ds.samples[0] == (0, False)
    assert ds.samples[1] == (0, True)

    np.random.seed(123)
    seen_targets = set()
    for _ in range(40):
        _, target = ds[1]
        seen_targets.add(int(target))

    assert IDX["rice__blast"] in seen_targets, "Expected leafy tiles to keep rice__blast label"
    assert IDX["not_crop"] in seen_targets, "Expected bare-soil tiles to be relabelled to not_crop"


def test_e4_source_balanced_sampler_equalizes_rare_and_dominant_sources(tmp_path: Path) -> None:
    img = np.full((64, 64, 3), (35, 160, 25), dtype=np.uint8)
    img_path = tmp_path / "leaf.png"
    _write_rgb(img_path, img)

    rows = [{"path": str(img_path), "label": "rice__blast", "source_dataset": "source_A"} for _ in range(100)]
    rows += [{"path": str(img_path), "label": "rice__blast", "source_dataset": "source_B"} for _ in range(5)]
    train_csv = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(train_csv, index=False)

    ds = PlantDataset(
        data_source=train_csv,
        transform=None,
        is_train=True,
        slicing_factor=0,
        enforce_manifest_agreement=False,
        root_dir=tmp_path,
    )
    sampler = build_source_balanced_sampler(ds, seed=42)
    assert sampler.num_samples == len(ds)

    counts: Dict[str, int] = {"source_A": 0, "source_B": 0}
    for _ in range(20):
        for idx in sampler:
            counts[ds.sources[ds.samples[idx][0]]] += 1

    total = counts["source_A"] + counts["source_B"]
    frac_b = counts["source_B"] / float(total)
    assert 0.42 <= frac_b <= 0.58, f"Expected ~50% draws from rare source_B, got {frac_b:.4f} ({counts})"


def test_e4_groupdro_step_upweights_high_loss_source_group() -> None:
    torch.manual_seed(0)
    # Simple linear model on flattened 3x8x8 inputs -> 2 classes
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].bias.copy_(torch.tensor([3.0, -3.0]))  # Strongly predicts class 0

    # Group 0 has target=0 (low loss), Group 1 has target=1 (high loss)
    x = torch.zeros((8, 3, 8, 8), dtype=torch.float32)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    g = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y, g), batch_size=8, shuffle=False)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    criterion_per_sample = nn.CrossEntropyLoss(reduction="none")
    groupdro_q = torch.tensor([0.5, 0.5], dtype=torch.float32)

    for _ in range(2):
        loss, _ = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            ema=None,
            device=torch.device("cpu"),
            use_amp=False,
            groupdro_q=groupdro_q,
            groupdro_eta=0.2,
            criterion_per_sample=criterion_per_sample,
        )
        assert np.isfinite(loss)

    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.parameters())
    assert float(groupdro_q[1]) > float(groupdro_q[0]), (
        f"Expected GroupDRO q to upweight high-loss group 1, got q={groupdro_q.tolist()}"
    )
    assert abs(float(groupdro_q.sum()) - 1.0) < 1e-5


def test_e3_e4_end_to_end_synthetic_dry_run_and_kaggle_metadata(tmp_path: Path) -> None:
    # 1. Validate staged Kaggle E3 kernel metadata & runner script AST
    meta_path = REPO_ROOT / "kaggle" / "track3_e3_tile_view" / "kernel-metadata.json"
    runner_path = REPO_ROOT / "kaggle" / "track3_e3_tile_view" / "run_e3_tile_view.py"
    assert meta_path.exists()
    assert runner_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "mohdahsan8178/aegis-track-3-e3-tile-view"
    assert meta["code_file"] == "run_e3_tile_view.py"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["is_private"] is True
    assert "mohdahsan8178/aegis-track3-code" in meta["dataset_sources"]
    assert "mohdahsan8178/aegis-track-2-build-v4-dataset" in meta["kernel_sources"]

    runner_src = runner_path.read_text(encoding="utf-8")
    ast.parse(runner_src)
    assert "--e3_tile_view" in runner_src
    assert "--slicing_factor" in runner_src
    assert "e3_tile_view" in runner_src

    # 2. Synthetic 1-epoch/1-step dry run of run_loso_experiment with E3 + E4 flags
    v3_root = tmp_path / "v3_root"
    additions_src = tmp_path / "additions_src"
    v4_folds_dir = tmp_path / "v4_folds"
    out_dir = tmp_path / "out"

    img_v3 = np.full((400, 400, 3), (35, 160, 25), dtype=np.uint8)
    img_v4 = np.full((400, 400, 3), (90, 60, 40), dtype=np.uint8)
    _write_rgb(v3_root / "images" / "v3_a.png", img_v3)
    _write_rgb(v3_root / "images" / "v3_nc.png", img_v4)
    _write_rgb(additions_src / "add_b.png", img_v3)

    v4_tar = tmp_path / "v4_additions.tar"
    with tarfile.open(v4_tar, "w") as tf:
        tf.add(additions_src / "add_b.png", arcname="add_b.png")

    # Build 2 minimal folds with 2 sources each so source probes & GroupDRO both run
    for f_idx, (tr_src, te_src) in enumerate([("src_a", "src_b"), ("src_b", "src_a")]):
        fdir = v4_folds_dir / f"fold_{f_idx}"
        fdir.mkdir(parents=True, exist_ok=True)
        train_rows = [
            {"path": "images/v3_a.png", "label": "rice__blast", "source_dataset": tr_src, "storage_root": "v3", "cluster_id": f"c{i}"}
            for i in range(4)
        ] + [
            {"path": "add_b.png", "label": "sugarcane__healthy", "source_dataset": f"{tr_src}_2", "storage_root": "v4_additions", "cluster_id": f"d{i}"}
            for i in range(4)
        ] + [
            {"path": "images/v3_nc.png", "label": "not_crop", "source_dataset": "not_crop", "storage_root": "v3", "cluster_id": f"n{i}"}
            for i in range(4)
        ]
        val_rows = [
            {"path": "images/v3_a.png", "label": "rice__blast", "source_dataset": tr_src, "storage_root": "v3", "cluster_id": f"vc{i}"}
            for i in range(2)
        ] + [
            {"path": "add_b.png", "label": "sugarcane__healthy", "source_dataset": f"{tr_src}_2", "storage_root": "v4_additions", "cluster_id": f"vd{i}"}
            for i in range(2)
        ]
        test_rows = [
            {"path": "images/v3_a.png", "label": "rice__blast", "source_dataset": te_src, "storage_root": "v3", "cluster_id": f"tc{i}"}
            for i in range(4)
        ] + [
            {"path": "add_b.png", "label": "sugarcane__healthy", "source_dataset": f"{te_src}_2", "storage_root": "v4_additions", "cluster_id": f"td{i}"}
            for i in range(4)
        ]
        pd.DataFrame(train_rows).to_csv(fdir / "train.csv", index=False)
        pd.DataFrame(val_rows).to_csv(fdir / "val.csv", index=False)
        pd.DataFrame(test_rows).to_csv(fdir / "test_loso.csv", index=False)

    summary = run_loso_experiment(
        exp_id="e3_e4_dry",
        transform_preset="baseline",
        seed=42,
        epochs=1,
        batch_size=4,
        num_workers=0,
        v3_root=v3_root,
        v4_tar=v4_tar,
        v4_folds_dir=v4_folds_dir,
        output_dir=out_dir,
        max_steps=1,
        pretrained=False,
        device="cpu",
        use_wandb=False,
        slicing_factor=1,
        e3_tile_view=True,
        e3_min_veg_frac=0.40,
        e4_source_balanced=True,
        e4_groupdro=True,
        groupdro_eta=0.01,
    )

    assert summary["e3_tile_view"] is True
    assert summary["slicing_factor"] == 1
    assert summary["e4_source_balanced"] is True
    assert summary["e4_groupdro"] is True
    assert summary["num_folds"] == 2
    assert (out_dir / "e3_e4_dry_loso_summary.json").exists()
    tm0 = json.loads((out_dir / "fold_0" / "train_metrics.json").read_text(encoding="utf-8"))
    assert tm0["e3_tile_view"] is True
    assert tm0["e4_source_balanced"] is True
    assert tm0["e4_groupdro"] is True
