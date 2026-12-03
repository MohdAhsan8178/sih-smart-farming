"""Unit tests for cross-label 4-orientation pHash + SSIM deduplication and EXIF handling."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_dedup_cross_label import (
    build_dedup_clusters,
    compute_best_rot_ssim,
    run_audit,
)
from train import dedup as train_dedup


def _make_textured_image(width: int = 160, height: int = 120, seed: int = 11) -> Image.Image:
    """Create an asymmetric, textured non-square RGB image for rotation and pHash tests."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # Asymmetric gradient + blocks + fine texture
    yy, xx = np.mgrid[0:height, 0:width]
    arr[:, :, 0] = ((xx * 255) // max(1, width - 1)).astype(np.uint8)
    arr[:, :, 1] = ((yy * 255) // max(1, height - 1)).astype(np.uint8)
    arr[:, :, 2] = ((np.sin(xx / 9.0) * np.cos(yy / 7.0) + 1.0) * 120).astype(np.uint8)
    arr[10:45, 15:65] = [240, 30, 40]
    arr[65:110, 95:145] = [20, 230, 210]
    noise = rng.integers(-15, 16, size=(height, width, 3), dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_checkerboard_image(width: int = 160, height: int = 120, tile: int = 16) -> Image.Image:
    """Create a distinct high-contrast checkerboard image with low SSIM vs textured gradient."""
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = (((xx // tile) + (yy // tile)) % 2) * 255
    arr = np.stack([pattern, 255 - pattern, pattern], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_exif_tag6_vs_prerotated_copy_exact_duplicate(tmp_path: Path):
    """EXIF orientation tag 6 image vs pre-rotated copy gives Hamming == 0 and SSIM == 1.0."""
    base = _make_textured_image(width=160, height=120, seed=101)
    prerotated = base.transpose(Image.Transpose.ROTATE_270)  # 90 deg CW == EXIF tag 6

    exif_path = tmp_path / "exif_tag6.png"
    prerot_path = tmp_path / "prerotated.png"

    exif = Image.Exif()
    exif[0x0112] = 6
    base.save(exif_path, format="PNG", exif=exif.tobytes())
    prerotated.save(prerot_path, format="PNG")

    manifest_df = pd.DataFrame([
        {
            "path": str(exif_path),
            "label": "rice__blast",
            "source_dataset": "src_a",
            "orig_folder": "f1",
            "group_id": 0,
        },
        {
            "path": str(prerot_path),
            "label": "rice__blast",
            "source_dataset": "src_b",
            "orig_folder": "f2",
            "group_id": 1,
        },
    ])
    manifest_csv = tmp_path / "manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    out_dir = tmp_path / "out"
    summary = run_audit(
        manifest_path=manifest_csv,
        output_dir=out_dir,
        root_dir=tmp_path,
        workers=1,
    )

    assert summary["total_images"] == 2
    assert summary["unreadable_images"] == []
    assert summary["confirmed_pairs"] == 1
    assert summary["cross_source_pairs"] == 1
    assert summary["total_clusters"] == 1

    conf = pd.read_csv(out_dir / "confirmed_duplicates.csv")
    assert len(conf) == 1
    assert int(conf.loc[0, "min_hamming"]) == 0
    assert float(conf.loc[0, "max_ssim"]) == pytest.approx(1.0, abs=1e-6)
    assert bool(conf.loc[0, "is_cross_source"]) is True

    # Also verify train/dedup.py compute_hashes normalizes EXIF orientation
    orig_root = train_dedup.ROOT
    try:
        train_dedup.ROOT = tmp_path
        _, _, ph_exif = train_dedup.compute_hashes(("exif_tag6.png", "rice__blast"))
        _, _, ph_pre = train_dedup.compute_hashes(("prerotated.png", "rice__blast"))
        assert ph_exif == ph_pre
    finally:
        train_dedup.ROOT = orig_root


@pytest.mark.parametrize("rot_deg", [90, 180, 270])
def test_rotated_copy_different_label_caught_as_cross_label(tmp_path: Path, rot_deg: int):
    """90/180/270-degree rotated copy with a different label is caught with is_cross_label == True."""
    img_a = _make_textured_image(width=160, height=120, seed=202)
    img_b = img_a.rotate(rot_deg, expand=True)

    path_a = tmp_path / "orig.png"
    path_b = tmp_path / f"rot_{rot_deg}.png"
    img_a.save(path_a, format="PNG")
    img_b.save(path_b, format="PNG")

    manifest_df = pd.DataFrame([
        {
            "path": str(path_a),
            "label": "rice__blast",
            "source_dataset": "src_a",
            "orig_folder": "f1",
            "group_id": 0,
        },
        {
            "path": str(path_b),
            "label": "rice__brown_spot",
            "source_dataset": "src_a",
            "orig_folder": "f2",
            "group_id": 1,
        },
    ])
    manifest_csv = tmp_path / "manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    out_dir = tmp_path / "out"
    summary = run_audit(
        manifest_path=manifest_csv,
        output_dir=out_dir,
        root_dir=tmp_path,
        workers=1,
    )

    assert summary["confirmed_pairs"] == 1
    assert summary["cross_label_pairs"] == 1
    assert summary["total_clusters"] == 1

    conf = pd.read_csv(out_dir / "confirmed_duplicates.csv")
    assert len(conf) == 1
    assert int(conf.loc[0, "min_hamming"]) == 0
    assert float(conf.loc[0, "max_ssim"]) == pytest.approx(1.0, abs=1e-6)
    assert bool(conf.loc[0, "is_cross_label"]) is True

    clusters = pd.read_csv(out_dir / "dedup_clusters.csv")
    assert clusters.loc[0, "dedup_cluster_id"] == clusters.loc[1, "dedup_cluster_id"]
    assert int(clusters.loc[0, "cluster_size"]) == 2


def test_distinct_patterns_not_merged(tmp_path: Path):
    """Two distinct synthetic patterns produce SSIM < 0.80 and remain in separate clusters."""
    img_a = _make_textured_image(width=160, height=120, seed=303)
    img_b = _make_checkerboard_image(width=160, height=120, tile=16)

    path_a = tmp_path / "pattern_a.png"
    path_b = tmp_path / "pattern_b.png"
    img_a.save(path_a, format="PNG")
    img_b.save(path_b, format="PNG")

    _, ssim_val = compute_best_rot_ssim(path_a, path_b, size=256)
    assert ssim_val < 0.80

    manifest_df = pd.DataFrame([
        {
            "path": str(path_a),
            "label": "wheat__healthy",
            "source_dataset": "src_a",
            "orig_folder": "f1",
            "group_id": 0,
        },
        {
            "path": str(path_b),
            "label": "wheat__septoria",
            "source_dataset": "src_b",
            "orig_folder": "f2",
            "group_id": 1,
        },
    ])
    manifest_csv = tmp_path / "manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    out_dir = tmp_path / "out"
    summary = run_audit(
        manifest_path=manifest_csv,
        output_dir=out_dir,
        root_dir=tmp_path,
        workers=1,
    )

    assert summary["confirmed_pairs"] == 0
    assert summary["total_clusters"] == 2
    assert summary["clusters_ge_2"] == 0

    clusters = pd.read_csv(out_dir / "dedup_clusters.csv")
    assert clusters.loc[0, "dedup_cluster_id"] != clusters.loc[1, "dedup_cluster_id"]
    assert clusters["cluster_size"].tolist() == [1, 1]


def test_union_find_transitive_closure():
    """If (A, B) and (B, C) are confirmed duplicates, A, B, C share cluster_id with cluster_size == 3."""
    cluster_ids, cluster_sizes = build_dedup_clusters(
        n_items=4,
        confirmed_pairs=[(0, 1), (1, 2)],
    )
    assert cluster_ids[0] == cluster_ids[1] == cluster_ids[2]
    assert cluster_ids[3] != cluster_ids[0]
    assert cluster_sizes[0] == 3
    assert cluster_sizes[1] == 3
    assert cluster_sizes[2] == 3
    assert cluster_sizes[3] == 1
