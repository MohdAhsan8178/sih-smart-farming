"""Unit tests for final 100% V4 deployment training, calibration, and ONNX export.

Note: Mac-only unit tests — NOT Jetson Nano evidence.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np
import onnx
import pandas as pd
import pytest
import torch

from configs.classes import IDX
from scripts.train_v4_final_deploy import build_v4_deploy_split, run_v4_final_deploy


REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(path), bgr), f"Failed to write {path}"


def test_build_v4_deploy_split_cluster_disjoint_and_stratified(tmp_path: Path) -> None:
    rows = []
    # 3 classes across 2 sources with multiple clusters each
    cid = 0
    for lbl in ("rice__blast", "sugarcane__healthy", "not_crop"):
        for src in ("src_a", "src_b"):
            for k in range(5):
                # Give some clusters 2 rows to test cluster-level grouping
                n_rows = 2 if k == 0 else 1
                for r in range(n_rows):
                    rows.append({
                        "path": f"img_{cid}_{r}.png",
                        "label": lbl,
                        "source_dataset": src,
                        "dedup_cluster_id": f"clu_{cid}",
                        "storage_root": "v3",
                    })
                cid += 1

    all_csv = tmp_path / "v4_all_images.csv"
    pd.DataFrame(rows).to_csv(all_csv, index=False)

    out_a = tmp_path / "split_a"
    out_b = tmp_path / "split_b"
    sum_a = build_v4_deploy_split(all_csv, out_a, val_frac=0.20, seed=42)
    sum_b = build_v4_deploy_split(all_csv, out_b, val_frac=0.20, seed=42)

    tr_a = pd.read_csv(out_a / "deploy_train.csv")
    va_a = pd.read_csv(out_a / "deploy_val.csv")
    tr_b = pd.read_csv(out_b / "deploy_train.csv")
    va_b = pd.read_csv(out_b / "deploy_val.csv")

    assert set(tr_a["dedup_cluster_id"]).isdisjoint(set(va_a["dedup_cluster_id"]))
    assert len(tr_a) + len(va_a) == len(rows)
    assert set(tr_a["label"].unique()) == {"rice__blast", "sugarcane__healthy", "not_crop"}
    assert set(va_a["label"].unique()) == {"rice__blast", "sugarcane__healthy", "not_crop"}
    assert sum_a["train_rows"] == len(tr_a)
    assert sum_a["val_rows"] == len(va_a)

    # Reproducibility check
    assert tr_a["dedup_cluster_id"].tolist() == tr_b["dedup_cluster_id"].tolist()
    assert va_a["dedup_cluster_id"].tolist() == va_b["dedup_cluster_id"].tolist()
    assert sum_a["val_clusters"] == sum_b["val_clusters"]

    # Cross-label cluster conflict raises ValueError
    bad_rows = rows + [{
        "path": "conflict.png",
        "label": "rice__normal",
        "source_dataset": "src_a",
        "dedup_cluster_id": "clu_0",
        "storage_root": "v3",
    }]
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame(bad_rows).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="cross-label"):
        build_v4_deploy_split(bad_csv, tmp_path / "bad_out", val_frac=0.20, seed=42)


def _build_synthetic_v4_fixture(tmp_path: Path, include_openset: bool = True) -> dict:
    v3_root = tmp_path / "v3_root"
    additions_src = tmp_path / "additions_src"
    out_dir = tmp_path / "out"

    img_green = np.full((240, 240, 3), (35, 160, 25), dtype=np.uint8)
    img_brown = np.full((240, 240, 3), (95, 65, 45), dtype=np.uint8)
    img_leaf = np.full((240, 240, 3), (50, 140, 40), dtype=np.uint8)

    rows = []
    # rice__blast in v3 across 5 clusters
    for i in range(5):
        rel = f"images/rb_{i}.png"
        _write_rgb(v3_root / rel, img_green)
        rows.append({
            "path": rel,
            "label": "rice__blast",
            "source_dataset": "src_v3",
            "dedup_cluster_id": f"rb_c{i}",
            "storage_root": "v3",
        })

    # sugarcane__healthy in v4_additions across 5 clusters
    v4_files = []
    for i in range(5):
        rel = f"add/sh_{i}.png"
        _write_rgb(additions_src / rel, img_leaf)
        v4_files.append(rel)
        rows.append({
            "path": rel,
            "label": "sugarcane__healthy",
            "source_dataset": "src_v4",
            "dedup_cluster_id": f"sh_c{i}",
            "storage_root": "v4_additions",
        })

    # not_crop in v3 across 5 clusters
    for i in range(5):
        rel = f"images/nc_{i}.png"
        _write_rgb(v3_root / rel, img_brown)
        rows.append({
            "path": rel,
            "label": "not_crop",
            "source_dataset": "not_crop",
            "dedup_cluster_id": f"nc_c{i}",
            "storage_root": "v3",
        })

    v4_tar = tmp_path / "v4_additions.tar"
    with tarfile.open(v4_tar, "w") as tf:
        for rel in v4_files:
            tf.add(additions_src / rel, arcname=rel)

    v4_all_csv = tmp_path / "v4_all_images.csv"
    pd.DataFrame(rows).to_csv(v4_all_csv, index=False)

    openset_dir = None
    if include_openset:
        openset_dir = tmp_path / "openset"
        for i in range(4):
            _write_rgb(openset_dir / f"ood_{i}.png", np.full((240, 240, 3), (120, 120, 180), dtype=np.uint8))

    return {
        "v3_root": v3_root,
        "v4_tar": v4_tar,
        "v4_all_csv": v4_all_csv,
        "openset_dir": openset_dir,
        "out_dir": out_dir,
    }


def test_v4_final_deploy_end_to_end_synthetic_train_calibrate_and_onnx_export(tmp_path: Path) -> None:
    fx = _build_synthetic_v4_fixture(tmp_path, include_openset=True)
    summary = run_v4_final_deploy(
        exp_id="v4_deploy_test",
        transform_preset="e1_color_illum",
        e2_bg_rand=True,
        e2_bg_prob=0.5,
        e4_source_balanced=True,
        seed=42,
        epochs=1,
        batch_size=4,
        num_workers=0,
        max_steps=1,
        pretrained=False,
        device="cpu",
        v3_root=fx["v3_root"],
        v4_tar=fx["v4_tar"],
        v4_all_csv=fx["v4_all_csv"],
        openset_dir=fx["openset_dir"],
        output_dir=fx["out_dir"],
        val_frac=0.20,
        max_val_onnx_samples=20,
        onnx_batch=9,
        onnx_opset=13,
        use_wandb=False,
    )

    out_dir = fx["out_dir"]
    run_state = json.loads((out_dir / "v4_deploy_test_run_state.json").read_text(encoding="utf-8"))
    assert run_state["status"] == "COMPLETE"
    assert summary["deploy_val_is_seen_source_only"] is True
    assert summary["not_jetson_nano_evidence"] is True
    assert summary["recipe"]["transform_preset"] == "e1_color_illum"
    assert summary["recipe"]["e2_bg_rand"] is True
    assert summary["recipe"]["e4_source_balanced"] is True

    ckpt = torch.load(out_dir / "ckpt" / "last.pt", map_location="cpu")
    cw = ckpt["class_weights"]
    present = {"rice__blast", "sugarcane__healthy", "not_crop"}
    for cname, idx in IDX.items():
        expected = 1.0 if cname in present else 0.0
        assert float(cw[idx]) == pytest.approx(expected)

    cal = json.loads((out_dir / "v4_deploy_test_calibration.json").read_text(encoding="utf-8"))
    assert np.isfinite(cal["T_CAL"]) and cal["T_CAL"] > 0.0
    assert cal["tau_energy_status"] == "FITTED"
    assert cal["TAU_ENERGY"] is not None and np.isfinite(cal["TAU_ENERGY"])
    assert cal["n_openset_rows"] == 4

    onnx_path = Path(summary["onnx"]["onnx_path"])
    assert onnx_path.exists()
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    assert [int(d.dim_value) for d in model_proto.graph.input[0].type.tensor_type.shape.dim] == [9, 224, 224, 3]
    assert [int(d.dim_value) for d in model_proto.graph.output[0].type.tensor_type.shape.dim] == [9, 29]
    assert summary["onnx"]["opset"] == 13

    parity = summary["onnx"]["parity_checks"]
    assert parity["check_1_max_diff_bgr"] < 1e-4
    assert parity["check_2_delta_f1"] <= 1e-3
    assert parity["check_3_max_abs_diff"] < 1e-4
    assert parity["check_3_min_cosine_sim"] > 0.99999


def test_v4_final_deploy_missing_openset_sets_null_tau_energy_honestly(tmp_path: Path) -> None:
    fx = _build_synthetic_v4_fixture(tmp_path, include_openset=False)
    summary = run_v4_final_deploy(
        exp_id="v4_deploy_no_ood",
        transform_preset="baseline",
        e2_bg_rand=False,
        e4_source_balanced=False,
        seed=42,
        epochs=1,
        batch_size=4,
        num_workers=0,
        max_steps=1,
        pretrained=False,
        device="cpu",
        v3_root=fx["v3_root"],
        v4_tar=fx["v4_tar"],
        v4_all_csv=fx["v4_all_csv"],
        openset_dir=None,
        output_dir=fx["out_dir"],
        val_frac=0.20,
        max_val_onnx_samples=20,
        onnx_batch=9,
        onnx_opset=13,
        use_wandb=False,
    )

    cal = json.loads((fx["out_dir"] / "v4_deploy_no_ood_calibration.json").read_text(encoding="utf-8"))
    assert cal["TAU_ENERGY"] is None
    assert cal["tau_energy_status"] == "OPENSET_NOT_FOUND"
    assert cal["n_openset_rows"] == 0
    assert summary["calibration"]["TAU_ENERGY"] is None


def test_v4_final_deploy_fixes_symbolic_output_batch_dim_without_onnxsim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.train_v4_final_deploy as deploy_mod

    fx = _build_synthetic_v4_fixture(tmp_path, include_openset=False)
    monkeypatch.setattr(deploy_mod, "HAS_ONNXSIM", False)
    monkeypatch.setattr(deploy_mod, "onnxsim", None)

    orig_export = deploy_mod.export_onnx

    def export_with_symbolic_output_dim(*args, **kwargs):
        fused_model, raw_onnx_path = orig_export(*args, **kwargs)
        proto = onnx.load(str(raw_onnx_path))
        dim0 = proto.graph.output[0].type.tensor_type.shape.dim[0]
        dim0.dim_value = 0
        dim0.dim_param = "Gemmlogits_dim_0"
        onnx.save(proto, str(raw_onnx_path))
        return fused_model, raw_onnx_path

    monkeypatch.setattr(deploy_mod, "export_onnx", export_with_symbolic_output_dim)

    summary = deploy_mod.run_v4_final_deploy(
        exp_id="v4_deploy_sym_fix",
        transform_preset="e1_color_illum",
        e2_bg_rand=False,
        e4_source_balanced=True,
        seed=42,
        epochs=1,
        batch_size=4,
        num_workers=0,
        max_steps=1,
        pretrained=False,
        device="cpu",
        v3_root=fx["v3_root"],
        v4_tar=fx["v4_tar"],
        v4_all_csv=fx["v4_all_csv"],
        openset_dir=None,
        output_dir=fx["out_dir"],
        val_frac=0.20,
        max_val_onnx_samples=20,
        onnx_batch=9,
        onnx_opset=13,
        use_wandb=False,
    )

    assert summary["onnx"]["onnxsim_used"] is False
    assert summary["onnx"]["input_shape"] == [9, 224, 224, 3]
    assert summary["onnx"]["output_shape"] == [9, 29]
    onnx_path = Path(summary["onnx"]["onnx_path"])
    fixed_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(fixed_proto)
    out_dim0 = fixed_proto.graph.output[0].type.tensor_type.shape.dim[0]
    assert out_dim0.dim_value == 9
    assert out_dim0.dim_param == ""
    assert summary["onnx"]["parity_checks"]["check_1_max_diff_bgr"] < 1e-4
    assert summary["onnx"]["parity_checks"]["check_2_delta_f1"] <= 1e-3
    assert summary["onnx"]["parity_checks"]["check_3_max_abs_diff"] < 1e-4
    assert summary["onnx"]["parity_checks"]["check_3_min_cosine_sim"] > 0.99999


def test_kaggle_v4_final_deploy_metadata_and_ast() -> None:
    kdir = REPO_ROOT / "kaggle" / "track3_v4_final_deploy"
    meta_path = kdir / "kernel-metadata.json"
    runner_path = kdir / "run_v4_final_deploy.py"
    assert meta_path.exists()
    assert runner_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "mohdahsan8178/aegis-track-3-v4-final-deploy"
    assert meta["code_file"] == "run_v4_final_deploy.py"
    assert meta["enable_gpu"] is True
    assert meta["is_private"] is True
    assert meta["dataset_sources"] == [
        "mohdahsan8178/sih-smart-farming-dataset",
        "mohdahsan8178/aegis-track3-code",
    ]
    assert meta["kernel_sources"] == [
        "mohdahsan8178/aegis-track-2-build-v4-dataset",
    ]

    src = runner_path.read_text(encoding="utf-8")
    ast.parse(src)
    for token in (
        "--transform_preset",
        "e1_color_illum",
        "--e2_bg_rand",
        "--e4_source_balanced",
        "train_v4_final_deploy.py",
    ):
        assert token in src
