"""Deterministic synthetic unit tests for scripts/track2_mendeley_audit.py (no network calls)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.track2_mendeley_audit import (
    archive_raw_sources,
    build_folder_inventory,
    run_track2_dedup,
    verify_v3_coverage,
)


def _make_pattern_image(seed: int, width: int = 160, height: int = 120) -> Image.Image:
    """Create a deterministic, textured, asymmetric RGB image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # Vary spatial frequencies by seed so different seeds have low SSIM (< 0.5)
    freq_x = 5.0 + (seed % 7) * 3.0
    freq_y = 4.0 + ((seed * 3) % 7) * 3.0
    arr[:, :, 0] = ((np.sin(xx / freq_x) + 1.0) * 120).astype(np.uint8)
    arr[:, :, 1] = ((np.cos(yy / freq_y) + 1.0) * 120).astype(np.uint8)
    arr[:, :, 2] = (((xx * (seed % 5 + 1) + yy * (seed % 3 + 1)) * 255) // (width * 6 + height * 4)).astype(np.uint8)
    # Add unique asymmetric patches
    bx = (seed * 17) % (width - 50)
    by = (seed * 13) % (height - 40)
    arr[by : by + 35, bx : bx + 45] = [245, 25, 35]
    noise = rng.integers(-12, 13, size=(height, width, 3), dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_checkerboard_image(width: int = 160, height: int = 120, tile: int = 16) -> Image.Image:
    """Create a high-contrast checkerboard distinct from sine-gradient patterns."""
    yy, xx = np.mgrid[0:height, 0:width]
    pat = (((xx // tile) + (yy // tile)) % 2) * 255
    arr = np.stack([pat, 255 - pat, pat], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_stripe_image(width: int = 160, height: int = 120, period: int = 10) -> Image.Image:
    """Create a diagonal stripe image distinct from both sine-gradient and checkerboard."""
    yy, xx = np.mgrid[0:height, 0:width]
    pat = (((xx + 2 * yy) // period) % 2) * 255
    arr = np.stack([255 - pat, pat, 128 * np.ones_like(pat)], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_track2_dedup_audit_exact_flags_and_counts(tmp_path: Path):
    """Verify vs_existing (>2% FAIL_GT_2PCT with 90-rot and EXIF-6), internal_cross_folder,
    cross_new_dataset, clean_new_images, and clean_unique_clusters using exact == assertions."""
    # 1. Build synthetic V3 packaged dataset (2 reference images)
    v3_root = tmp_path / "v3_input"
    v3_img_a_rel = "data/packaged_min/sugarcane_thite/red_rot/v3_a.png"
    v3_img_b_rel = "data/packaged_min/paddy_doctor/blast/v3_b.png"
    p_v3_a = v3_root / "sugarcane_thite/red_rot/v3_a.png"
    p_v3_b = v3_root / "paddy_doctor/blast/v3_b.png"
    p_v3_a.parent.mkdir(parents=True, exist_ok=True)
    p_v3_b.parent.mkdir(parents=True, exist_ok=True)

    ref_a = _make_pattern_image(seed=10)
    ref_b = _make_checkerboard_image()
    ref_a.save(p_v3_a, format="PNG")
    ref_b.save(p_v3_b, format="PNG")

    v3_csv = tmp_path / "v3_all_images.csv"
    pd.DataFrame([
        {
            "path": v3_img_a_rel,
            "label": "sugarcane__red_rot",
            "source_dataset": "sugarcane_thite",
            "orig_folder": "red_rot",
            "group_id": 0,
        },
        {
            "path": v3_img_b_rel,
            "label": "rice__blast",
            "source_dataset": "paddy_doctor",
            "orig_folder": "blast",
            "group_id": 1,
        },
    ]).to_csv(v3_csv, index=False)

    out_dir = tmp_path / "audit_out"
    v3_df, v3_abs, cov = verify_v3_coverage(v3_csv, v3_root, out_dir / "v3_kaggle_coverage.json")
    assert cov["total_v3_rows"] == 2
    assert cov["found_on_kaggle"] == 2
    assert cov["missing_on_kaggle"] == 0

    # 2. Build 2 synthetic candidate datasets: ds_alpha (2 subfolders) and ds_beta (1 subfolder)
    raw_dir = tmp_path / "cand_raw"
    ds_alpha = raw_dir / "ds_alpha"
    ds_beta = raw_dir / "ds_beta"

    # ds_alpha / class_one: 4 images total:
    #   - dup_rot90.png: 90-deg rotated copy of ref_a (vs_existing)
    #   - dup_exif6.png: ref_b saved with EXIF tag 6 (vs_existing)
    #   - cross_fld_1.png: shared with ds_alpha/class_two (internal_cross_folder)
    #   - clean_same_1.png + clean_same_2.png: 2 identical clean copies (1 clean_unique_cluster, 2 clean_new_images)
    # Total in class_one = 5 images -> 2/5 = 40.0% vs_existing -> FAIL_GT_2PCT
    c1 = ds_alpha / "class_one"
    c1.mkdir(parents=True, exist_ok=True)
    ref_a.rotate(90, expand=True).save(c1 / "dup_rot90.png", format="PNG")
    exif6 = Image.Exif()
    exif6[0x0112] = 6
    ref_b.save(c1 / "dup_exif6.png", format="PNG", exif=exif6.tobytes())

    shared_internal = _make_stripe_image(period=11)
    shared_internal.save(c1 / "cross_fld_1.png", format="PNG")

    clean_c1 = _make_pattern_image(seed=77)
    clean_c1.save(c1 / "clean_same_1.png", format="PNG")
    clean_c1.save(c1 / "clean_same_2.png", format="PNG")

    # ds_alpha / class_two: 3 images total:
    #   - cross_fld_2.png: 180-deg rotated copy of shared_internal (internal_cross_folder with class_one)
    #   - cross_ds_a.png: shared with ds_beta/class_clean (cross_new_dataset)
    #   - clean_c2.png: distinct clean pattern
    # Total in class_two = 3 images -> 0/3 = 0.0% vs_existing -> PASS; clean_new_images == 1, clean_unique_clusters == 1
    c2 = ds_alpha / "class_two"
    c2.mkdir(parents=True, exist_ok=True)
    shared_internal.rotate(180, expand=True).save(c2 / "cross_fld_2.png", format="PNG")

    shared_cross_ds = _make_pattern_image(seed=99)
    shared_cross_ds.save(c2 / "cross_ds_a.png", format="PNG")
    _make_pattern_image(seed=150).save(c2 / "clean_c2.png", format="PNG")

    # ds_beta / class_clean: 3 images total:
    #   - cross_ds_b.png: 270-deg rotated copy of shared_cross_ds (cross_new_dataset with ds_alpha/class_two)
    #   - clean_b1.png, clean_b2.png: 2 distinct clean patterns
    # Total in class_clean = 3 images -> 0/3 = 0.0% vs_existing -> PASS; clean_new_images == 2, clean_unique_clusters == 2
    cb = ds_beta / "class_clean"
    cb.mkdir(parents=True, exist_ok=True)
    shared_cross_ds.rotate(270, expand=True).save(cb / "cross_ds_b.png", format="PNG")
    _make_pattern_image(seed=210).save(cb / "clean_b1.png", format="PNG")
    _make_checkerboard_image(tile=32).save(cb / "clean_b2.png", format="PNG")

    dataset_dirs = {"ds_alpha": ds_alpha, "ds_beta": ds_beta}
    meta_by_ds = {
        "ds_alpha": {"licence": {"display": "CC BY 4.0"}},
        "ds_beta": {"licence": {"display": "CC BY 4.0"}},
    }
    inv_df, readable_records = build_folder_inventory(
        dataset_dirs=dataset_dirs,
        metadata_by_dataset=meta_by_ds,
        output_csv_path=out_dir / "t2_folder_inventory.csv",
    )
    assert len(readable_records) == 11
    assert int(inv_df[inv_df["subfolder"] == "class_one"]["exif_non1_count"].iloc[0]) == 1

    summary = run_track2_dedup(
        readable_records=readable_records,
        v3_df=v3_df,
        v3_abs_paths=v3_abs,
        output_dir=out_dir,
        workers=1,
        seed=42,
    )

    audit = pd.read_csv(out_dir / "t2_candidate_audit.csv")
    row_c1 = audit[(audit["dataset_name"] == "ds_alpha") & (audit["subfolder"] == "class_one")].iloc[0]
    row_c2 = audit[(audit["dataset_name"] == "ds_alpha") & (audit["subfolder"] == "class_two")].iloc[0]
    row_cb = audit[(audit["dataset_name"] == "ds_beta") & (audit["subfolder"] == "class_clean")].iloc[0]

    # Exact assertions for ds_alpha / class_one
    assert int(row_c1["total_images"]) == 5
    assert int(row_c1["internal_unique_clusters"]) == 4  # 2 identical clean_same_* collapsed to 1 cluster
    assert int(row_c1["dup_vs_existing_count"]) == 2
    assert float(row_c1["dup_vs_existing_pct"]) == pytest.approx(40.0, abs=1e-4)
    assert row_c1["scrape_flag"] == "FAIL_GT_2PCT"
    assert int(row_c1["internal_cross_folder_dup_count"]) == 1
    assert int(row_c1["cross_new_dataset_dup_count"]) == 0
    assert int(row_c1["clean_new_images"]) == 2
    assert int(row_c1["clean_unique_clusters"]) == 1

    # Exact assertions for ds_alpha / class_two
    assert int(row_c2["total_images"]) == 3
    assert int(row_c2["dup_vs_existing_count"]) == 0
    assert float(row_c2["dup_vs_existing_pct"]) == 0.0
    assert row_c2["scrape_flag"] == "PASS"
    assert int(row_c2["internal_cross_folder_dup_count"]) == 1
    assert int(row_c2["cross_new_dataset_dup_count"]) == 1
    assert int(row_c2["clean_new_images"]) == 1
    assert int(row_c2["clean_unique_clusters"]) == 1

    # Exact internal_cross_folder total image count across ds_alpha == 2
    ds_alpha_internal_cross = int(audit[audit["dataset_name"] == "ds_alpha"]["internal_cross_folder_dup_count"].sum())
    assert ds_alpha_internal_cross == 2

    # Exact assertions for ds_beta / class_clean
    assert int(row_cb["total_images"]) == 3
    assert int(row_cb["dup_vs_existing_count"]) == 0
    assert row_cb["scrape_flag"] == "PASS"
    assert int(row_cb["internal_cross_folder_dup_count"]) == 0
    assert int(row_cb["cross_new_dataset_dup_count"]) == 1
    assert int(row_cb["clean_new_images"]) == 2
    assert int(row_cb["clean_unique_clusters"]) == 2

    # Exact summary checks
    assert summary["confirmed_vs_existing_pairs"] == 2
    assert summary["confirmed_internal_cross_folder_pairs"] == 1
    assert summary["confirmed_cross_new_dataset_pairs"] == 1
    assert summary["total_clean_new_images"] == 5
    assert summary["total_clean_unique_clusters"] == 4
    assert (out_dir / "t2_duplicate_contact_sheet_40.png").exists()

    # Verify tar archival helper packs cleanly
    tar_res = archive_raw_sources(dataset_dirs, readable_records, tmp_path / "raw_tars")
    assert tar_res["datasets"]["ds_alpha"]["status"] == "ARCHIVED"
    assert tar_res["datasets"]["ds_alpha"]["file_count"] == 8
    assert tar_res["datasets"]["ds_beta"]["status"] == "ARCHIVED"
    assert tar_res["datasets"]["ds_beta"]["file_count"] == 3
