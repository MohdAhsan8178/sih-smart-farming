"""Deterministic Mac-only synthetic unit tests for scripts/build_v4_dataset.py (zero network)."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from configs.classes import CLASS_NAMES
from scripts.audit_dedup_cross_label import compute_best_rot_ssim
from scripts.build_v4_dataset import (
    TRACK2_INGEST_MAP,
    TRACK2_REJECT_REASONS,
    build_v4_dataset,
    compute_fg_best_rot_ssim,
    crop_nonwhite_foreground,
)


def _save_pattern_img(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="JPEG", quality=95)


def _make_white_bg_strip_pair() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (A, B_diff_wb_false_pos, C_rot90_true_dup) on 320x320 white canvas.

    A and B differ markedly inside their small foreground strips so global SSIM >= 0.80
    (dominated by shared white background) while cropped fg_ssim < 0.80.
    C is 90-deg rotated A, so fg_ssim >= 0.80.
    """
    h, w = 320, 320
    img_a = np.full((h, w, 3), 255, dtype=np.uint8)
    img_b = np.full((h, w, 3), 255, dtype=np.uint8)

    # Vertical strip in A (28x110) with high-contrast vertical/step gradients
    strip_a = np.zeros((110, 28, 3), dtype=np.uint8)
    for y in range(110):
        for x in range(28):
            strip_a[y, x] = [
                20 + ((y * 17) % 160),
                120 + (((y // 8) % 2) * 80) - (x * 2),
                30 + ((x * 9) % 120),
            ]
    img_a[105:215, 146:174] = strip_a

    # Same bounding region in B, completely opposite pattern (checkerboard dark/bright)
    strip_b = np.zeros((110, 28, 3), dtype=np.uint8)
    for y in range(110):
        for x in range(28):
            if ((y // 5) + (x // 4)) % 2 == 0:
                strip_b[y, x] = [180, 40, 170]
            else:
                strip_b[y, x] = [20, 20, 20]
    img_b[105:215, 146:174] = strip_b

    img_c = np.rot90(img_a, k=1).copy()
    return img_a, img_b, img_c


def test_crop_nonwhite_foreground_separates_wb_false_pos_from_true_dup(tmp_path: Path) -> None:
    arr_a, arr_b, arr_c = _make_white_bg_strip_pair()
    pa = tmp_path / "a.jpg"
    pb = tmp_path / "b.jpg"
    pc = tmp_path / "c.jpg"
    _save_pattern_img(pa, arr_a)
    _save_pattern_img(pb, arr_b)
    _save_pattern_img(pc, arr_c)

    # Tiny <1% non-white area should return original dimensions untouched
    mostly_white = np.full((200, 200, 3), 255, dtype=np.uint8)
    mostly_white[10:15, 10:15] = [10, 20, 30]  # 25 / 40000 = 0.0625% < 1%
    untouched = crop_nonwhite_foreground(Image.fromarray(mostly_white))
    assert untouched.size == (200, 200)

    # Cropping A actually shrinks to tight foreground + 5% pad
    cropped_a = crop_nonwhite_foreground(Image.fromarray(arr_a))
    assert cropped_a.size[0] < 60
    assert cropped_a.size[1] < 140

    # Global SSIM flags A vs B falsely as >= 0.80 due to 90%+ shared white paper
    _, glob_ab = compute_best_rot_ssim(pa, pb, size=256)
    assert glob_ab >= 0.80, f"Expected global white-bg SSIM >= 0.80, got {glob_ab}"

    # Foreground-cropped SSIM rejects A vs B (< 0.80) and catches A vs rotated C (>= 0.80)
    _, fg_ab = compute_fg_best_rot_ssim(pa, pb, size=256)
    _, fg_ac = compute_fg_best_rot_ssim(pa, pc, size=256)
    assert fg_ab < 0.80, f"Expected fg_ssim(A, B) < 0.80, got {fg_ab}"
    assert fg_ac >= 0.80, f"Expected fg_ssim(A, rot90(A)) >= 0.80, got {fg_ac}"


def test_end_to_end_synthetic_v4_build_and_loso_isolation(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    v3_root = tmp_path / "v3_data"
    raw_tars_dir = tmp_path / "raw_tars"
    staging_t2 = tmp_path / "staging_t2"
    out_dir = tmp_path / "v4_out"

    # Helper to make distinct textured RGB images
    def _rand_img(seed_offset: int, size: tuple[int, int] = (96, 96)) -> np.ndarray:
        r = np.random.default_rng(100 + seed_offset)
        base = r.integers(0, 255, size=(12, 12, 3), dtype=np.uint8)
        pil = Image.fromarray(base, mode="RGB").resize(size, Image.Resampling.BILINEAR)
        return np.asarray(pil, dtype=np.uint8)

    # 1. Build synthetic V3 packaged dataset + L1b dedup_clusters.csv
    # Include multiple classes and >= 2 sources per testable class so LOSO packs into folds cleanly,
    # PLUS 1 cross-label V3 conflict cluster (2 rows dropped -> clean V3 matches exact drop logic).
    v3_specs = [
        ("paddy_doctor", "rice__normal", "pd_norm", 4),
        ("dhan_shomadhan", "rice__normal", "ds_norm", 4),
        ("paddy_doctor", "rice__blast", "pd_blast", 4),
        ("rice_mendeley", "rice__blast", "rm_blast", 4),
        ("rice_mendeley", "rice__tungro", "rm_tungro", 4),
        ("dhan_shomadhan", "rice__tungro", "ds_tungro", 4),
        ("rice_rifat", "rice__leaf_roller", "rf_rlf", 3),
        ("sugarcane_daphal", "sugarcane__healthy", "sd_hlth", 4),
        ("sugarcane_thite", "sugarcane__healthy", "st_hlth", 4),
        ("sugarcane_daphal", "sugarcane__rust", "sd_rust", 4),
        ("sugarcane_thite", "sugarcane__yellow_leaf", "st_yl", 4),
        ("sugarcane_thite", "sugarcane__red_rot", "st_rr", 4),
        ("sugarcane_ld_bd", "sugarcane__red_rot", "sb_rr", 3),
    ]
    pk_rows = []
    dc_rows = []
    gid = 0
    cid = 0
    v3_rice_rlf_dup_rel = ""
    arr_a, arr_b, _ = _make_white_bg_strip_pair()

    for src, lbl, folder, cnt in v3_specs:
        for i in range(cnt):
            # Include space/parens in one source to test path normalization V3 join
            raw_fname = f"img ({i}).jpg" if src == "sugarcane_daphal" else f"img_{i}.jpg"
            pk_fname = f"img__{i}_.jpg" if src == "sugarcane_daphal" else f"img_{i}.jpg"
            raw_rel = f"{src}/{folder}/{raw_fname}"
            pk_rel = f"{src}/{folder}/{pk_fname}"
            img_path = v3_root / pk_rel
            if src == "rice_rifat" and i == 0:
                _save_pattern_img(img_path, arr_a)
                v3_rice_rlf_dup_rel = f"data/packaged_min/{pk_rel}"
            else:
                _save_pattern_img(img_path, _rand_img(gid))

            pk_rows.append({
                "path": f"data/packaged_min/{pk_rel}",
                "label": lbl,
                "source_dataset": src,
                "orig_folder": folder,
                "group_id": gid,
            })
            dc_rows.append({
                "path": f"data/raw/{raw_rel}",
                "label": lbl,
                "source_dataset": src,
                "orig_folder": folder,
                "orig_group_id": gid,
                "dedup_cluster_id": cid,
                "cluster_size": 1,
            })
            gid += 1
            cid += 1

    # Add 1 conflicting V3 cluster (2 rows with different labels sharing cid)
    for k_lbl, k_src, k_idx in [("rice__normal", "paddy_doctor", 0), ("rice__blast", "rice_mendeley", 1)]:
        pk_rel = f"{k_src}/conflict/c_{k_idx}.jpg"
        _save_pattern_img(v3_root / pk_rel, _rand_img(900 + k_idx))
        pk_rows.append({
            "path": f"data/packaged_min/{pk_rel}",
            "label": k_lbl,
            "source_dataset": k_src,
            "orig_folder": "conflict",
            "group_id": gid,
        })
        dc_rows.append({
            "path": f"data/raw/{pk_rel}",
            "label": k_lbl,
            "source_dataset": k_src,
            "orig_folder": "conflict",
            "orig_group_id": gid,
            "dedup_cluster_id": cid,
            "cluster_size": 2,
        })
        gid += 1

    v3_pk_csv = tmp_path / "splits_v3_packaged_all.csv"
    v3_dc_csv = tmp_path / "v3_dedup_clusters.csv"
    pd.DataFrame(pk_rows).to_csv(v3_pk_csv, index=False)
    pd.DataFrame(dc_rows).to_csv(v3_dc_csv, index=False)
    expected_clean_v3 = len(pk_rows) - 2

    # 2. Populate synthetic Track 2 tars covering ALL 10 TRACK2_INGEST_MAP subfolders + 1 rejected subfolder
    img_seed = 2000
    sc_brown_img1 = ""
    sc_yellow_img1 = ""
    assam_gs_dup0 = ""
    assam_gs_dup1 = ""
    rice_hlth_true_dup = ""
    rice_hlth_wb_a = ""
    rice_blast_wb_b = ""

    for (orig_ds, sub) in sorted(TRACK2_INGEST_MAP.keys()):
        sub_dir = staging_t2 / orig_ds / sub
        if (orig_ds, sub) == ("sugarcane_7class", "Diseases/Diseases/BrownRust"):
            _save_pattern_img(sub_dir / "image1.JPG", _rand_img(7777))
            _save_pattern_img(sub_dir / "clean_0.jpg", _rand_img(img_seed + 1))
            _save_pattern_img(sub_dir / "clean_1.jpg", _rand_img(img_seed + 2))
            sc_brown_img1 = f"{sub}/image1.JPG"
            img_seed += 10
        elif (orig_ds, sub) == ("sugarcane_7class", "Diseases/Diseases/YellowLeaf"):
            _save_pattern_img(sub_dir / "image1.JPG", _rand_img(7777))
            _save_pattern_img(sub_dir / "clean_0.jpg", _rand_img(img_seed + 1))
            sc_yellow_img1 = f"{sub}/image1.JPG"
            img_seed += 10
        elif (orig_ds, sub) == ("sugarcane_assam", "Grassy Shoot"):
            dup_arr = _rand_img(img_seed + 1)
            _save_pattern_img(sub_dir / "gs_0.jpeg", dup_arr)
            _save_pattern_img(sub_dir / "gs_1.jpeg", dup_arr)
            _save_pattern_img(sub_dir / "gs_2.jpeg", _rand_img(img_seed + 2))
            assam_gs_dup0 = f"{sub}/gs_0.jpeg"
            assam_gs_dup1 = f"{sub}/gs_1.jpeg"
            img_seed += 10
        elif (orig_ds, sub) == ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Healthy"):
            _save_pattern_img(sub_dir / "h_true_dup.jpg", arr_a)  # true dup vs V3 rice_rifat
            _save_pattern_img(sub_dir / "h_wb_fp.jpg", arr_a)     # white-bg false pos vs b in Blast
            _save_pattern_img(sub_dir / "h_clean.jpg", _rand_img(img_seed + 1))
            rice_hlth_true_dup = f"{sub}/h_true_dup.jpg"
            rice_hlth_wb_a = f"{sub}/h_wb_fp.jpg"
            img_seed += 10
        elif (orig_ds, sub) == ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Rice Blast"):
            _save_pattern_img(sub_dir / "b_wb_fp.jpg", arr_b)     # different shape on white bg -> fg_ssim < 0.80
            _save_pattern_img(sub_dir / "b_clean.jpg", _rand_img(img_seed + 1))
            rice_blast_wb_b = f"{sub}/b_wb_fp.jpg"
            img_seed += 10
        else:
            for k in range(2):
                _save_pattern_img(sub_dir / f"sample_{k}.jpg", _rand_img(img_seed + k))
            img_seed += 10

    # Rejected folder inside tar (must NOT appear in v4_additions.tar)
    _save_pattern_img(staging_t2 / "sugarcane_7class" / "Diseases/Diseases/Mawa/image1.JPG", _rand_img(7777))

    raw_tars_dir.mkdir(parents=True, exist_ok=True)
    for ds_name in ("sugarcane_7class", "sugarcane_assam", "rice_rifat_full"):
        ds_dir = staging_t2 / ds_name
        with tarfile.open(raw_tars_dir / f"{ds_name}.tar", "w") as tf:
            for p in sorted(ds_dir.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=f"{ds_name}/{p.relative_to(ds_dir)}")

    # 3. Synthetic t2_folder_inventory.csv covering ALL 35 keys (exact zero silent drops check)
    inv_rows = []
    for ds_name, sub in sorted(TRACK2_INGEST_MAP.keys()) + sorted(TRACK2_REJECT_REASONS.keys()):
        inv_rows.append({
            "dataset_name": ds_name,
            "subfolder": sub,
            "total_files": 2,
            "readable_images": 2,
            "unreadable_images": 0,
            "min_wh": "96x96",
            "median_wh": "96x96",
            "max_wh": "96x96",
            "exif_non1_count": 0,
            "licence": "CC BY 4.0",
        })
    t2_inv_csv = tmp_path / "t2_folder_inventory.csv"
    pd.DataFrame(inv_rows).to_csv(t2_inv_csv, index=False)

    # 4. Synthetic t2_confirmed_duplicates.csv
    t2_conf_rows = [
        # sugarcane_7class image1.JPG cross-folder conflict (including rejected Mawa edge)
        {
            "match_type": "internal_cross_folder",
            "path_a": sc_brown_img1,
            "label_a": "Diseases/Diseases/BrownRust",
            "source_a": "sugarcane_7class",
            "path_b": sc_yellow_img1,
            "label_b": "Diseases/Diseases/YellowLeaf",
            "source_b": "sugarcane_7class",
            "min_hamming": 0,
            "best_rot_deg": 0,
            "max_ssim": 1.0,
        },
        {
            "match_type": "internal_cross_folder",
            "path_a": sc_brown_img1,
            "label_a": "Diseases/Diseases/BrownRust",
            "source_a": "sugarcane_7class",
            "path_b": "Diseases/Diseases/Mawa/image1.JPG",
            "label_b": "Diseases/Diseases/Mawa",
            "source_b": "sugarcane_7class",
            "min_hamming": 0,
            "best_rot_deg": 0,
            "max_ssim": 1.0,
        },
        # sugarcane_assam same-folder duplicate -> must be kept and share dedup_cluster_id
        {
            "match_type": "internal_same_folder",
            "path_a": assam_gs_dup0,
            "label_a": "Grassy Shoot",
            "source_a": "sugarcane_assam",
            "path_b": assam_gs_dup1,
            "label_b": "Grassy Shoot",
            "source_b": "sugarcane_assam",
            "min_hamming": 0,
            "best_rot_deg": 0,
            "max_ssim": 1.0,
        },
        # rice_rifat_full true duplicate vs V3 rice_rifat -> fg_ssim >= 0.80 -> must drop h_true_dup.jpg
        {
            "match_type": "vs_existing",
            "path_a": rice_hlth_true_dup,
            "label_a": "Rice Dataset/Rice Dataset/Original Dataset/Healthy",
            "source_a": "rice_rifat_full",
            "path_b": v3_rice_rlf_dup_rel,
            "label_b": "rice__leaf_roller",
            "source_b": "rice_rifat",
            "min_hamming": 0,
            "best_rot_deg": 0,
            "max_ssim": 1.0,
        },
        # rice_rifat_full white-bg false positive -> global >= 0.80, fg < 0.80 -> BOTH kept!
        {
            "match_type": "internal_cross_folder",
            "path_a": rice_hlth_wb_a,
            "label_a": "Rice Dataset/Rice Dataset/Original Dataset/Healthy",
            "source_a": "rice_rifat_full",
            "path_b": rice_blast_wb_b,
            "label_b": "Rice Dataset/Rice Dataset/Original Dataset/Rice Blast",
            "source_b": "rice_rifat_full",
            "min_hamming": 4,
            "best_rot_deg": 0,
            "max_ssim": 0.86,
        },
    ]
    t2_conf_csv = tmp_path / "t2_confirmed_duplicates.csv"
    pd.DataFrame(t2_conf_rows).to_csv(t2_conf_csv, index=False)

    # 5. Run end-to-end build_v4_dataset
    summary = build_v4_dataset(
        v3_packaged_csv=v3_pk_csv,
        v3_dedup_clusters_csv=v3_dc_csv,
        v3_root=v3_root,
        t2_inventory_csv=t2_inv_csv,
        t2_confirmed_csv=t2_conf_csv,
        raw_tars_dir=raw_tars_dir,
        output_dir=out_dir,
        v4_tar_path=out_dir / "v4_additions.tar",
        extract_dir=tmp_path / "ext",
        workers=1,
        val_frac=0.20,
        seed=42,
    )

    assert summary["ingested_subfolders"] == 10
    assert summary["rejected_subfolders"] == 25
    assert summary["ingestion_decisions_subfolders"] == 35
    assert summary["v3_clean_rows"] == expected_clean_v3
    # Candidate total across 10 folders:
    # BrownRust(3) + YellowLeaf(2) + Assam Grassy Shoot(3) + Rice Healthy(3) + Rice Blast(2) + 5*(2) = 23
    # Dropped: BrownRust/image1(1) + YellowLeaf/image1(1) + Rice Healthy/h_true_dup(1) = 3 -> Retained = 20
    assert summary["track2_candidate_rows_in_approved_folders"] == 23
    assert summary["track2_dropped_rows"] == 3
    assert summary["track2_retained_rows"] == 20
    assert summary["v4_total_rows"] == expected_clean_v3 + 20

    # Verify fg report counts
    fg_rep = json.loads((out_dir / "rice_rifat_fg_dedup_report.json").read_text())
    assert fg_rep["total_pairs_rechecked"] == 2
    assert fg_rep["fg_confirmed_total"] == 1
    assert fg_rep["wb_false_positives_total"] == 1
    assert (out_dir / "rice_rifat_fg_confirmed_20.png").exists()
    assert (out_dir / "rice_rifat_wb_false_pos_20.png").exists()

    # Verify v4_additions.tar contents match v4_all_images[storage_root=="v4_additions"] 1-to-1
    v4_df = pd.read_csv(out_dir / "v4_all_images.csv")
    t2_rows = v4_df[v4_df["storage_root"] == "v4_additions"]
    v3_rows = v4_df[v4_df["storage_root"] == "v3"]
    assert len(t2_rows) == 20
    assert len(v3_rows) == expected_clean_v3
    assert set(v4_df["storage_root"].unique()) == {"v3", "v4_additions"}
    assert not t2_rows["orig_folder"].astype(str).str.contains("Mawa").any()
    assert not t2_rows["path"].astype(str).str.contains("image1").any()

    # Grassy Shoot same-folder duplicate pair shares 1 dedup_cluster_id with cluster_size == 2
    gs_rows = t2_rows[t2_rows["label"] == "sugarcane__grassy_shoot"]
    assert len(gs_rows) == 3
    assert gs_rows["dedup_cluster_id"].nunique() == 2
    assert sorted(gs_rows["cluster_size"].tolist()) == [1, 2, 2]

    with tarfile.open(out_dir / "v4_additions.tar", "r") as tf:
        tar_names = sorted(m.name for m in tf.getmembers() if m.isfile())
    assert tar_names == sorted(t2_rows["path"].astype(str).tolist())

    # Verify LOSO fold CSVs preserve storage_root and isolate clusters cleanly
    fold_manifest = json.loads((out_dir / "v4_folds" / "folds_manifest.json").read_text())
    assert fold_manifest["conflicting_cluster_count"] == 0
    assert fold_manifest["num_folds"] >= 2
    fold0_train = pd.read_csv(out_dir / "v4_folds" / "fold_0" / "train.csv")
    assert "storage_root" in fold0_train.columns
