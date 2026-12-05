"""Deterministic Mac-only unit tests and synthetic dry-run for Track 3 LOSO pipeline."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, IDX
from configs.train_config import IMAGE_SIZE
from train.dataset import PlantDataset
from train.train_model_a import compute_fold_class_weights
from train.transforms import (
    HUE_SHIFT_LIMIT,
    baseline_train_transform,
    e1_color_illum_transform,
    eval_transform,
)


def _write_rgb_jpg(path: Path, seed: int, size: tuple[int, int] = (240, 240)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = rng.integers(20, 235, size=(16, 16, 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB").resize(size, Image.Resampling.BILINEAR)
    img.save(path, format="JPEG", quality=92)


def test_plant_dataset_multi_root_resolution_and_unknown_root_error(tmp_path: Path) -> None:
    v3_root = tmp_path / "v3_root"
    v4_root = tmp_path / "v4_root"

    # v3 image stored without data/packaged_min/ prefix (matches Kaggle sih-smart-farming-dataset layout)
    _write_rgb_jpg(v3_root / "paddy_doctor/normal/img0.jpg", seed=1)
    # v4_additions image stored under v4_additions/...
    _write_rgb_jpg(v4_root / "v4_additions/sugarcane_7class/sugarcane__rust/000001_a.jpg", seed=2)

    df = pd.DataFrame([
        {
            "path": "data/packaged_min/paddy_doctor/normal/img0.jpg",
            "label": "rice__normal",
            "source_dataset": "paddy_doctor",
            "storage_root": "v3",
        },
        {
            "path": "v4_additions/sugarcane_7class/sugarcane__rust/000001_a.jpg",
            "label": "sugarcane__rust",
            "source_dataset": "sugarcane_7class",
            "storage_root": "v4_additions",
        },
    ])
    ds = PlantDataset(
        data_source=df,
        transform=eval_transform(IMAGE_SIZE),
        is_train=False,
        storage_root_map={"v3": v3_root, "v4_additions": v4_root},
    )
    assert len(ds) == 2
    t0, y0 = ds[0]
    t1, y1 = ds[1]
    assert tuple(t0.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tuple(t1.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert y0 == IDX["rice__normal"]
    assert y1 == IDX["sugarcane__rust"]

    # Unknown storage_root key must raise ValueError
    df_bad = df.copy()
    df_bad.loc[1, "storage_root"] = "unknown_root"
    with pytest.raises(ValueError, match="Unknown storage_root"):
        PlantDataset(
            data_source=df_bad,
            transform=eval_transform(IMAGE_SIZE),
            storage_root_map={"v3": v3_root, "v4_additions": v4_root},
        )


def test_compute_fold_class_weights_zero_counts_and_loss_backward() -> None:
    absent_classes = {
        "rice__bacterial_panicle_blight",
        "rice__downy_mildew",
        "rice__leaf_roller",
        "rice__yellow_stem_borer",
        "sugarcane__smut",
        "sugarcane__brown_spot",
        "sugarcane__banded_chlorosis",
        "sugarcane__sett_rot",
    }
    present_classes = [c for c in CLASS_NAMES if c not in absent_classes]
    assert len(present_classes) == 21

    rows = []
    for i, c in enumerate(present_classes):
        n_rep = 2 + (i % 5)
        for _ in range(n_rep):
            rows.append({"label": c})
    train_df = pd.DataFrame(rows)

    w = compute_fold_class_weights(train_df, class_names=CLASS_NAMES, device="cpu")
    assert w.shape == (len(CLASS_NAMES),)
    assert torch.isfinite(w).all()

    for c in absent_classes:
        assert w[IDX[c]].item() == 0.0
    present_idx = [IDX[c] for c in present_classes]
    assert w[present_idx].mean().item() == pytest.approx(1.0, rel=1e-5)

    # Verify finite loss and finite gradients with CrossEntropyLoss(weight=w, label_smoothing=0.1)
    lin = nn.Linear(8, len(CLASS_NAMES))
    x = torch.randn(4, 8)
    targets = torch.tensor([IDX[present_classes[0]], IDX[present_classes[1]], IDX[present_classes[2]], IDX[present_classes[3]]])
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    loss = criterion(lin(x), targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(lin.weight.grad).all()
    assert torch.isfinite(lin.bias.grad).all()


def test_e1_color_illum_transform_and_baseline_unchanged() -> None:
    assert HUE_SHIFT_LIMIT == 12
    e1_tf = e1_color_illum_transform(size=IMAGE_SIZE)
    base_tf = baseline_train_transform(size=IMAGE_SIZE)

    e1_names = [type(t).__name__ for t in e1_tf.transforms]
    base_names = [type(t).__name__ for t in base_tf.transforms]

    for expected in ("Affine", "HueSaturationValue", "RandomBrightnessContrast", "CLAHE", "RandomShadow", "RandomToneCurve", "ToGray", "CoarseDropout"):
        assert expected in e1_names, f"Missing {expected} in e1_color_illum_transform"
        assert expected not in base_names, f"Unexpected {expected} in baseline_train_transform"

    hsv = next(t for t in e1_tf.transforms if type(t).__name__ == "HueSaturationValue")
    assert hsv.hue_shift_limit == (-12, 12)

    img = np.random.default_rng(42).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    out = e1_tf(image=img)["image"]
    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def _build_synthetic_2fold_v4_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    v3_root = tmp_path / "v3_data"
    v4_stage = tmp_path / "v4_stage"
    folds_dir = tmp_path / "v4_folds"
    v4_tar = tmp_path / "v4_additions.tar"

    # Build tiny synthetic V3 and v4_additions datasets with >= 2 sources & >= 2 clusters per source
    # so both train, val, and test_loso source linear probes execute cleanly, plus a 0-count class in fold_1.
    fold_specs = {
        0: {
            "train": [
                ("rice__normal", "paddy_doctor", "v3", 6),
                ("rice__blast", "paddy_doctor", "v3", 4),
                ("sugarcane__healthy", "sugarcane_thite", "v3", 4),
                ("rice__leaf_roller", "rice_rifat", "v3", 4),
            ],
            "val": [
                ("rice__normal", "paddy_doctor", "v3", 2),
                ("rice__blast", "paddy_doctor", "v3", 2),
                ("sugarcane__healthy", "sugarcane_thite", "v3", 2),
                ("rice__leaf_roller", "rice_rifat", "v3", 2),
            ],
            "test_loso": [
                ("rice__normal", "banglariceleaf", "v3", 2),
                ("rice__blast", "banglariceleaf", "v3", 2),
                ("sugarcane__healthy", "sugarcane_7class", "v4_additions", 2),
                ("sugarcane__rust", "sugarcane_7class", "v4_additions", 2),
            ],
        },
        1: {
            # rice__leaf_roller absent in fold_1 train (tests 0-count class weight handling!)
            "train": [
                ("rice__normal", "banglariceleaf", "v3", 6),
                ("rice__blast", "banglariceleaf", "v3", 4),
                ("sugarcane__healthy", "sugarcane_7class", "v4_additions", 4),
                ("sugarcane__rust", "sugarcane_7class", "v4_additions", 4),
            ],
            "val": [
                ("rice__normal", "banglariceleaf", "v3", 4),
                ("sugarcane__healthy", "sugarcane_7class", "v4_additions", 2),
                ("sugarcane__rust", "sugarcane_7class", "v4_additions", 2),
            ],
            "test_loso": [
                ("rice__normal", "paddy_doctor", "v3", 2),
                ("rice__blast", "paddy_doctor", "v3", 2),
                ("sugarcane__healthy", "sugarcane_thite", "v3", 4),
            ],
        },
    }

    cid = 100
    gid = 100
    seed_counter = 10
    for fidx, splits in fold_specs.items():
        fdir = folds_dir / f"fold_{fidx}"
        fdir.mkdir(parents=True, exist_ok=True)
        for sp_name, specs in splits.items():
            rows = []
            for lbl, src, sroot, cnt in specs:
                for i in range(cnt):
                    if sroot == "v3":
                        rel_disk = f"{src}/{lbl}/f{fidx}_{sp_name}_{i}.jpg"
                        rel_csv = f"data/packaged_min/{rel_disk}"
                        _write_rgb_jpg(v3_root / rel_disk, seed=seed_counter)
                    else:
                        rel_csv = f"v4_additions/{src}/{lbl}/f{fidx}_{sp_name}_{i:03d}.jpg"
                        _write_rgb_jpg(v4_stage / rel_csv, seed=seed_counter)
                    rows.append({
                        "path": rel_csv,
                        "label": lbl,
                        "source_dataset": src,
                        "orig_folder": lbl,
                        "orig_group_id": gid,
                        "dedup_cluster_id": cid,
                        "cluster_size": 1,
                        "storage_root": sroot,
                    })
                    cid += 1
                    gid += 1
                    seed_counter += 1
            pd.DataFrame(rows).to_csv(fdir / f"{sp_name}.csv", index=False)

    # Tar v4_stage/v4_additions -> v4_additions.tar
    with tarfile.open(v4_tar, "w") as tf:
        for p in sorted((v4_stage / "v4_additions").rglob("*.jpg")):
            tf.add(p, arcname=str(p.relative_to(v4_stage)))

    return v3_root, v4_tar, folds_dir


def test_end_to_end_synthetic_loso_dry_run(tmp_path: Path) -> None:
    v3_root, v4_tar, folds_dir = _build_synthetic_2fold_v4_fixture(tmp_path)
    out_dir = tmp_path / "run_out"

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_track3_loso_experiment.py"),
        "--exp_id", "dry_run_e1",
        "--transform_preset", "e1_color_illum",
        "--seed", "42",
        "--epochs", "1",
        "--max_steps", "2",
        "--batch_size", "4",
        "--num_workers", "0",
        "--v3_root", str(v3_root),
        "--v4_tar", str(v4_tar),
        "--v4_folds_dir", str(folds_dir),
        "--output_dir", str(out_dir),
        "--no_wandb",
        "--no_pretrained",
        "--device", "cpu",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert res.returncode == 0, f"Dry-run failed:\n{res.stdout}"

    assert (out_dir / "fold_0" / "best.pt").exists()
    assert (out_dir / "fold_1" / "best.pt").exists()

    summary_json = out_dir / "dry_run_e1_loso_summary.json"
    recall_csv = out_dir / "dry_run_e1_per_class_recall.csv"
    assert summary_json.exists()
    assert recall_csv.exists()

    # Verify temporary extracted directory was cleaned up
    leftover_tmp = list(out_dir.glob("_tmp_v4_root_*"))
    assert leftover_tmp == [], f"Temp extracted dir was not cleaned up: {leftover_tmp}"

    summary = json.loads(summary_json.read_text())
    assert summary["num_folds"] == 2
    expected_pooled = min(2 * 4, len(pd.read_csv(folds_dir / "fold_0/test_loso.csv"))) + min(
        2 * 4, len(pd.read_csv(folds_dir / "fold_1/test_loso.csv"))
    )
    assert summary["pooled_test_loso"]["n_rows"] == expected_pooled

    for tag in ("T_cal_val", "T_1.0", "T_ood_diag"):
        t_info = summary["l5_calibration_summary"][tag]
        assert np.isfinite(t_info["ood_ece_mean"])
        assert np.isfinite(t_info["selective_risk_80pct_msp_mean"])
        assert np.isfinite(t_info["selective_risk_80pct_neg_energy_mean"])

    l4 = summary["l4_probes_summary"]
    assert np.isfinite(l4["bg_only_acc_overall_val_mean"])
    assert np.isfinite(l4["bg_only_acc_overall_test_loso_mean"])
    assert np.isfinite(l4["source_probe_acc_seen_val_mean"])
    assert np.isfinite(l4["source_probe_acc_unseen_test_loso_mean"])

    rc_df = pd.read_csv(recall_csv)
    assert len(rc_df) == len(CLASS_NAMES)


def test_kaggle_track3_kernels_metadata_and_ast_valid() -> None:
    expected_specs = [
        ("kaggle/track3_e0_baseline", "run_e0_v4_baseline.py", "e0_v4_baseline", "baseline"),
        ("kaggle/track3_e1_color_illum", "run_e1_color_illum.py", "e1_color_illum", "e1_color_illum"),
    ]
    for folder, code_file, exp_id, preset in expected_specs:
        kdir = ROOT / folder
        meta_path = kdir / "kernel-metadata.json"
        script_path = kdir / code_file
        assert meta_path.exists(), f"Missing {meta_path}"
        assert script_path.exists(), f"Missing {script_path}"

        meta = json.loads(meta_path.read_text())
        assert meta["enable_gpu"] is True
        assert meta["enable_tpu"] is False
        assert meta["is_private"] is True
        assert meta["code_file"] == code_file
        assert meta["dataset_sources"] == [
            "mohdahsan8178/sih-smart-farming-dataset",
            "mohdahsan8178/aegis-track3-code",
        ]
        assert meta["kernel_sources"] == [
            "mohdahsan8178/aegis-track-2-build-v4-dataset",
        ]

        src = script_path.read_text(encoding="utf-8")
        ast.parse(src)
        assert exp_id in src
        assert preset in src
        assert "--max_runtime_hours" in src
        assert "10.5" in src
        assert "V4_Track3" in src
        assert "UserSecretsClient" in src


def test_train_one_epoch_and_evaluate_preserve_tuples_and_populate_stats() -> None:
    import train.train_model_a as tma

    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, len(CLASS_NAMES)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    x = torch.randn(6, 3, 8, 8)
    y = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=3, shuffle=False)

    tr_stats: dict[str, float] = {}
    ret_tr = tma.train_one_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=None,
        ema=None,
        device=torch.device("cpu"),
        use_amp=False,
        stats_out=tr_stats,
    )
    assert isinstance(ret_tr, tuple) and len(ret_tr) == 2
    avg_loss, step_losses = ret_tr
    assert isinstance(avg_loss, float) and isinstance(step_losses, list) and len(step_losses) == 2
    for key in ("train_top1", "train_macro_f1", "grad_norm_mean", "grad_norm_max", "grad_clip_frac", "amp_scale", "epoch_train_seconds", "train_imgs_per_sec"):
        assert key in tr_stats and np.isfinite(tr_stats[key]), f"Missing/non-finite {key}"

    ev_stats: dict[str, float] = {}
    ret_ev = tma.evaluate(
        model=model,
        loader=loader,
        device=torch.device("cpu"),
        class_names=CLASS_NAMES,
        criterion=criterion,
        stats_out=ev_stats,
    )
    assert isinstance(ret_ev, tuple) and len(ret_ev) == 3
    macro_f1, top1, per_cls = ret_ev
    assert isinstance(macro_f1, float) and isinstance(top1, float) and isinstance(per_cls, dict)
    for key in ("val_loss", "val_ce_unweighted", "val_macro_f1_present", "min_present_recall", "worst5_mean_recall"):
        assert key in ev_stats and np.isfinite(ev_stats[key]), f"Missing/non-finite {key}"


def test_wandb_naming_grouping_define_metric_and_full_telemetry_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import train.train_model_a as tma

    assert tma.wandb is not None
    captured_init: list[dict] = []
    defined_metrics: list[tuple[str, object]] = []
    logged_payloads: list[dict] = []

    class DummyRun:
        id = "mock-track3-run-001"
        summary: dict = {}

    dummy_run = DummyRun()

    def mock_init(**kwargs):
        captured_init.append(kwargs)
        monkeypatch.setattr(tma.wandb, "run", dummy_run)
        return dummy_run

    def mock_define_metric(name, step_metric=None, **kwargs):
        defined_metrics.append((name, step_metric))

    def mock_log(data, *args, **kwargs):
        logged_payloads.append(dict(data))

    monkeypatch.setattr(tma.wandb, "init", mock_init)
    monkeypatch.setattr(tma.wandb, "define_metric", mock_define_metric)
    monkeypatch.setattr(tma.wandb, "log", mock_log)
    monkeypatch.setattr(tma.wandb, "finish", lambda: None)

    out_ckpt = tmp_path / "best.pt"
    out_metrics = tmp_path / "train_metrics.json"
    tma.main([
        "--stage", "1",
        "--epochs", "1",
        "--max_steps", "2",
        "--batch_size", "4",
        "--device", "cpu",
        "--out", str(out_ckpt),
        "--metrics_out", str(out_metrics),
        "--no_eval_splits",
        "--no_pretrained",
        "--wandb_entity", "prism-team",
        "--wandb_project", "SIH",
        "--wandb_name", "V4_Track3_e0_fold0_s42",
        "--wandb_group", "V4_Track3_e0_s42",
        "--wandb_tags", "v4,track3,fold0",
    ])

    assert len(captured_init) == 1
    assert captured_init[0]["name"] == "V4_Track3_e0_fold0_s42"
    assert captured_init[0]["group"] == "V4_Track3_e0_s42"
    assert captured_init[0]["tags"] == ["v4", "track3", "fold0"]

    assert ("global_step", None) in defined_metrics
    assert ("epoch", None) in defined_metrics
    assert ("train/step_*", "global_step") in defined_metrics
    for pref in ("train/*", "val/*", "gap/*", "lr/*", "sys/*", "recall/*"):
        assert (pref, "epoch") in defined_metrics

    step_logs = [p for p in logged_payloads if "train/step_loss" in p]
    epoch_logs = [p for p in logged_payloads if "val/raw_macro_f1" in p]
    assert len(step_logs) == 2
    assert len(epoch_logs) == 1

    for k in ("global_step", "train/step_loss", "train/step_grad_norm", "train/lr", "train/lr_head"):
        assert k in step_logs[0]

    required_epoch_keys = (
        "epoch", "train/loss", "train/top1_accuracy", "train/macro_f1",
        "train/grad_norm_mean", "train/grad_norm_max", "train/grad_clip_frac", "train/amp_scale",
        "val/raw_loss", "val/raw_ce_unweighted", "val/raw_top1_accuracy", "val/raw_macro_f1",
        "val/raw_macro_f1_present", "val/raw_worst5_mean_recall", "val/raw_min_present_recall",
        "val/best_raw_macro_f1", "val/epochs_since_best",
        "val/ema_loss", "val/ema_ce_unweighted", "val/ema_top1_accuracy", "val/ema_macro_f1",
        "val/ema_macro_f1_present", "val/ema_worst5_mean_recall", "val/ema_min_present_recall",
        "val/ema_minus_raw_macro_f1",
        "gap/loss_val_minus_train", "gap/top1_train_minus_val", "gap/macro_f1_train_minus_val",
        "lr/backbone", "lr/head",
        "sys/epoch_seconds", "sys/train_imgs_per_sec", "sys/gpu_max_mem_mb",
    )
    for k in required_epoch_keys:
        assert k in epoch_logs[0], f"Missing required W&B epoch telemetry key: {k}"


def test_time_budget_guard_pause_and_clean_resume(tmp_path: Path) -> None:
    v3_root, v4_tar, folds_dir = _build_synthetic_2fold_v4_fixture(tmp_path)
    out1 = tmp_path / "session1"
    out2 = tmp_path / "session2"

    # Session 1: tiny time budget forces PAUSED_TIME_BUDGET cleanly after Fold 0 Epoch 1 (< epochs=2)
    cmd1 = [
        sys.executable,
        str(ROOT / "scripts" / "run_track3_loso_experiment.py"),
        "--exp_id", "resume_test",
        "--transform_preset", "baseline",
        "--seed", "42",
        "--epochs", "2",
        "--max_steps", "2",
        "--batch_size", "4",
        "--num_workers", "0",
        "--v3_root", str(v3_root),
        "--v4_tar", str(v4_tar),
        "--v4_folds_dir", str(folds_dir),
        "--output_dir", str(out1),
        "--max_runtime_hours", "1e-6",
        "--no_wandb",
        "--no_pretrained",
        "--device", "cpu",
    ]
    r1 = subprocess.run(cmd1, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r1.returncode == 0, f"Session 1 failed:\n{r1.stdout}"
    assert list(out1.glob("_tmp_v4_root_*")) == []
    assert (out1 / "fold_0" / "last.pt").exists()

    state1 = json.loads((out1 / "resume_test_run_state.json").read_text())
    assert state1["status"] == "PAUSED_TIME_BUDGET"
    assert state1["paused_fold"] == 0
    assert state1["last_completed_epoch"] == 1
    tm1 = json.loads((out1 / "fold_0" / "train_metrics.json").read_text())
    assert tm1["stopped_early_time_budget"] is True

    # Session 2: resume from out1 with unlimited budget -> completes Fold 0 Ep 2 + Fold 1 Ep 1..2
    cmd2 = [
        sys.executable,
        str(ROOT / "scripts" / "run_track3_loso_experiment.py"),
        "--exp_id", "resume_test",
        "--transform_preset", "baseline",
        "--seed", "42",
        "--epochs", "2",
        "--max_steps", "2",
        "--batch_size", "4",
        "--num_workers", "0",
        "--v3_root", str(v3_root),
        "--v4_tar", str(v4_tar),
        "--v4_folds_dir", str(folds_dir),
        "--output_dir", str(out2),
        "--resume_from_dir", str(out1),
        "--max_runtime_hours", "0",
        "--no_wandb",
        "--no_pretrained",
        "--device", "cpu",
    ]
    r2 = subprocess.run(cmd2, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r2.returncode == 0, f"Session 2 resume failed:\n{r2.stdout}"
    assert list(out2.glob("_tmp_v4_root_*")) == []

    state2 = json.loads((out2 / "resume_test_run_state.json").read_text())
    assert state2["status"] == "COMPLETE"
    assert state2["completed_folds"] == [0, 1]

    ck0 = torch.load(out2 / "fold_0" / "last.pt", map_location="cpu")
    ck1 = torch.load(out2 / "fold_1" / "last.pt", map_location="cpu")
    assert ck0["epoch"] == 2
    assert ck1["epoch"] == 2
    assert (out2 / "resume_test_loso_summary.json").exists()
    assert (out2 / "resume_test_per_class_recall.csv").exists()


def test_configs_paths_importable_on_readonly_mount(tmp_path: Path) -> None:
    import os
    import shutil

    ro_root = tmp_path / "ro_mount"
    cfg_dir = ro_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(ROOT / "configs" / "paths.py", cfg_dir / "paths.py")

    os.chmod(cfg_dir, 0o555)
    os.chmod(ro_root, 0o555)
    try:
        code = (
            "import sys; sys.path.insert(0, r'" + str(ro_root) + "'); "
            "import configs.paths as p; "
            "assert p.ROOT.resolve() == __import__('pathlib').Path(r'" + str(ro_root.resolve()) + "'); "
            "print('OK:', p.ROOT)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.returncode == 0, f"Read-only import failed:\n{proc.stdout}"
        assert "OK:" in proc.stdout
    finally:
        os.chmod(ro_root, 0o755)
        os.chmod(cfg_dir, 0o755)


