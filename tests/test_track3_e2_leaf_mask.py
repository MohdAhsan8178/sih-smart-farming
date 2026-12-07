"""Mac-only unit tests for E2a leaf masking and background randomisation (NOT Jetson Nano evidence)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from train.leaf_mask import (
    apply_e2_bg_randomisation,
    composite_leaf_on_background,
    segment_leaf_mask,
)


def test_studio_white_bg_preserves_interior_brown_lesion() -> None:
    """White studio backdrop triggers studio_lab and encloses central brown/yellow lesion as foreground."""
    img = np.full((224, 224, 3), 245, dtype=np.uint8)
    # Green elliptical leaf in centre
    cv2.ellipse(img, (112, 112), (48, 72), 0, 0, 360, (35, 160, 45), -1)
    # Large brown/yellow lesion completely enclosed at centre (112, 112)
    cv2.circle(img, (112, 112), 18, (185, 150, 55), -1)
    snap = img.copy()

    mask, meta = segment_leaf_mask(img)
    # Input must not be mutated
    assert np.array_equal(img, snap)
    assert meta["method"] == "studio_lab"
    assert meta["usable_for_composite"] is True
    assert meta["skip_reason"] is None
    assert set(np.unique(mask).tolist()).issubset({0, 255})
    assert mask[112, 112] == 255
    for cy, cx in ((0, 0), (0, 223), (223, 0), (223, 223)):
        assert mask[cy, cx] == 0


def test_field_cluttered_bg_segments_leaf_via_grabcut() -> None:
    """Cluttered sky+soil background triggers field_grabcut and segments diagonal green/yellow leaf."""
    rng = np.random.default_rng(123)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Top half: bright blue sky with subtle gradient
    img[:112, :, :] = np.array([120, 175, 230], dtype=np.uint8)
    # Bottom half: textured brown soil
    soil_base = np.array([110, 82, 58], dtype=np.float32)
    soil_noise = rng.normal(0.0, 22.0, size=(112, 224, 3)).astype(np.float32)
    img[112:, :, :] = np.clip(soil_base + soil_noise, 0, 255).astype(np.uint8)

    # Diagonal green leaf with yellow-rust lesion strip near centre
    cv2.ellipse(img, (112, 112), (72, 28), 35, 0, 360, (40, 170, 45), -1)
    cv2.ellipse(img, (112, 112), (24, 12), 35, 0, 360, (205, 185, 40), -1)

    mask, meta = segment_leaf_mask(img)
    assert meta["method"] == "field_grabcut"
    assert meta["usable_for_composite"] is True
    assert mask[112, 112] == 255
    assert mask[0, 0] == 0
    assert mask[0, 223] == 0


def test_mask_sanity_gate_skips_extreme_fg_fractions() -> None:
    """All-green full-frame and all-white empty images fail sanity gate with exact skip_reason."""
    all_green = np.full((224, 224, 3), (30, 180, 30), dtype=np.uint8)
    mask_g, meta_g = segment_leaf_mask(all_green)
    assert meta_g["fg_fraction"] > 0.92
    assert meta_g["usable_for_composite"] is False
    assert meta_g["skip_reason"] == "fg_too_large"
    out_g, app_g = apply_e2_bg_randomisation(all_green, label_name="rice__normal", p=1.0, rng=np.random.default_rng(0))
    assert app_g["applied"] is False
    assert app_g["reason"] == "fg_too_large"
    assert np.array_equal(out_g, all_green)

    all_white = np.full((224, 224, 3), 250, dtype=np.uint8)
    mask_w, meta_w = segment_leaf_mask(all_white)
    assert meta_w["fg_fraction"] < 0.08
    assert meta_w["usable_for_composite"] is False
    assert meta_w["skip_reason"] == "fg_too_small"
    out_w, app_w = apply_e2_bg_randomisation(all_white, label_name="rice__normal", p=1.0, rng=np.random.default_rng(1))
    assert app_w["applied"] is False
    assert app_w["reason"] == "fg_too_small"
    assert np.array_equal(out_w, all_white)


def test_not_crop_is_strictly_excluded_from_masking() -> None:
    """Images labelled not_crop must never be masked or background-replaced."""
    img = np.full((224, 224, 3), 240, dtype=np.uint8)
    cv2.circle(img, (112, 112), 50, (40, 175, 40), -1)

    out, info = apply_e2_bg_randomisation(img, label_name="not_crop", p=1.0, rng=np.random.default_rng(7))
    assert info["applied"] is False
    assert info["reason"] == "not_crop_excluded"
    assert np.array_equal(out, img)


def test_composite_all_three_bg_modes_preserve_fg_and_change_bg(tmp_path: Path) -> None:
    """All 3 composition modes keep deep interior foreground exact while replacing exterior background."""
    img = np.full((224, 224, 3), 245, dtype=np.uint8)
    cv2.circle(img, (112, 112), 60, (30, 165, 45), -1)
    mask = np.zeros((224, 224), dtype=np.uint8)
    cv2.circle(mask, (112, 112), 60, 255, -1)

    # Temp non-uniform not_crop image so bg pixels reliably differ from solid 245 white
    nc_path = tmp_path / "soil_bg.png"
    nc_img = np.full((256, 256, 3), (95, 70, 50), dtype=np.uint8)
    cv2.imwrite(str(nc_path), cv2.cvtColor(nc_img, cv2.COLOR_RGB2BGR))

    interior_mask = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
    exterior_mask = cv2.erode((mask == 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    for mode in ("not_crop", "solid_or_gradient", "blurred_texture"):
        comp, chosen_mode = composite_leaf_on_background(
            rgb_uint8=img,
            mask_uint8=mask,
            rng=np.random.default_rng(42),
            bg_pool_paths=[nc_path],
            feather_ksize=5,
            mode=mode,
        )
        assert comp.shape == (224, 224, 3)
        assert comp.dtype == np.uint8
        assert chosen_mode == mode
        fg_diff = float(np.mean(np.abs(comp[interior_mask].astype(np.float32) - img[interior_mask].astype(np.float32))))
        assert fg_diff == 0.0
        assert not np.array_equal(comp[exterior_mask], img[exterior_mask])


def test_studio_pale_dried_leaf_on_grey_bg_captured_via_texture() -> None:
    """Low-Delta-E pale dried leaf with crisp vertical veins on smooth grey studio backdrop is segmented."""
    img = np.full((224, 224, 3), (170, 170, 170), dtype=np.uint8)
    # Pale beige vertical leaf strip (small Delta-E ~ 5-8 from grey, but crisp vertical veins)
    img[:, 94:130] = np.array([178, 172, 160], dtype=np.uint8)
    for x in range(95, 130, 4):
        img[:, x] = np.array([120, 110, 95], dtype=np.uint8)

    mask, meta = segment_leaf_mask(img)
    assert meta["method"] == "studio_lab"
    assert meta["usable_for_composite"] is True
    assert mask[112, 112] == 255
    assert mask[112, 10] == 0
    assert mask[112, 210] == 0


def test_field_edge_lesion_preserved_by_halo_and_necrotic_seed() -> None:
    """Brown/red necrotic lesion touching the right margin of a green leaf in field scene stays foreground."""
    rng = np.random.default_rng(77)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    img[:112, :, :] = np.array([125, 175, 225], dtype=np.uint8)
    img[112:, :, :] = np.clip(
        np.array([105, 80, 58], dtype=np.float32) + rng.normal(0.0, 20.0, size=(112, 224, 3)),
        0,
        255,
    ).astype(np.uint8)

    # Green leaf centered horizontally from x=60..145, y=45..180
    cv2.rectangle(img, (60, 45), (145, 180), (35, 170, 45), -1)
    # Brown/red necrotic lesion directly bordering & overlapping the right leaf edge (x=135..155)
    cv2.ellipse(img, (145, 112), (12, 26), 0, 0, 360, (165, 55, 40), -1)

    mask, meta = segment_leaf_mask(img)
    assert meta["usable_for_composite"] is True
    # Lesion core and right margin pixel inside the lesion must remain foreground
    assert mask[112, 145] == 255
    assert mask[112, 152] == 255
    assert mask[0, 0] == 0


def test_nonsquare_precomputed_bitmask_cache_pixel_alignment(tmp_path: Path) -> None:
    """Packed-bitmask cache computed on full-frame resize realigns cleanly to non-square (300, 500) images."""
    from train.leaf_mask import E2MaskCache, build_e2_mask_cache

    h, w = 300, 500
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    # Off-center green leaf rectangle: y in [40:200], x in [280:450]
    gt = np.zeros((h, w), dtype=bool)
    gt[40:200, 280:450] = True
    img[gt] = np.array([35, 175, 45], dtype=np.uint8)

    img_path = tmp_path / "nonsq_leaf.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    df = pd.DataFrame([
        {"path": "nonsq_leaf.png", "storage_root": "v3", "label": "rice__normal", "source_dataset": "src_a"}
    ])
    cache_p = tmp_path / "cache" / "e2.npz"
    stats = build_e2_mask_cache(
        df_unique=df,
        root_dir=tmp_path,
        storage_root_map={"v3": tmp_path},
        cache_path=cache_p,
        mask_size=224,
        num_workers=1,
    )
    assert stats["n_total"] == 1
    assert stats["n_usable"] == 1

    cache = E2MaskCache(cache_p)
    m224 = cache.get_mask("v3", "nonsq_leaf.png")
    assert m224 is not None and m224.shape == (224, 224)
    m_full = cv2.resize(m224, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    inter = float(np.sum(m_full & gt))
    union = float(np.sum(m_full | gt))
    iou = inter / max(1.0, union)
    assert iou >= 0.90


def test_e2_fold_train_only_bg_pool_and_val_untouched(tmp_path: Path) -> None:
    """Verify build_loaders strictly isolates not_crop pool to train_df and E2 LOSO runner cleans cache."""
    import tarfile
    from configs.classes import IDX
    from scripts.run_track3_loso_experiment import run_loso_experiment
    from train.dataset import build_loaders

    v3_root = tmp_path / "v3"
    v4_src = tmp_path / "v4_src"
    folds_dir = tmp_path / "v4_folds"
    (v3_root / "images").mkdir(parents=True)
    (v4_src / "v4_images").mkdir(parents=True)

    # Create crop images (with clear white bg) + train/val not_crop images on distinct clusters/sources
    items = [
        # Fold 0 train/val sources: src_a + not_crop
        ("v3", "images/tr_rice1.png", "rice__normal", "src_a", 1, True),
        ("v3", "images/tr_rice2.png", "rice__blast", "src_a", 2, True),
        ("v3", "images/tr_nc1.png", "not_crop", "not_crop", 3, False),
        ("v3", "images/va_rice1.png", "rice__normal", "src_a", 4, True),
        ("v3", "images/va_nc1.png", "not_crop", "not_crop", 5, False),
        # Fold 0 unseen test_loso / Fold 1 train+val sources: src_b + src_c
        ("v4_additions", "v4_images/te_b1.png", "rice__normal", "src_b", 6, True),
        ("v4_additions", "v4_images/te_b2.png", "rice__normal", "src_b", 7, True),
        ("v3", "images/te_c1.png", "rice__blast", "src_c", 8, True),
        ("v3", "images/te_c2.png", "rice__blast", "src_c", 9, True),
        ("v3", "images/te_nc2.png", "not_crop", "not_crop", 10, False),
    ]
    rows = []
    for sr, rel_p, lbl, src, cid, is_crop in items:
        img = np.full((256, 256, 3), 245 if is_crop else 90, dtype=np.uint8)
        if is_crop:
            color = (35, 175, 45) if lbl == "rice__normal" else (190, 60, 45)
            cv2.circle(img, (128, 128), 65, color, -1)
        else:
            cv2.rectangle(img, (20, 20), (200, 200), (120, 95, 70), -1)
        out_p = (v3_root if sr == "v3" else v4_src) / rel_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rows.append({"path": rel_p, "label": lbl, "source_dataset": src, "dedup_cluster_id": cid, "storage_root": sr})

    df_all = pd.DataFrame(rows)
    v4_tar = tmp_path / "v4_additions.tar"
    with tarfile.open(v4_tar, "w") as tf:
        for p in sorted((v4_src / "v4_images").rglob("*.png")):
            tf.add(p, arcname=str(p.relative_to(v4_src)))

    f0_dir = folds_dir / "fold_0"
    f0_dir.mkdir(parents=True)
    df_all[df_all["dedup_cluster_id"].isin([1, 2, 3])].to_csv(f0_dir / "train.csv", index=False)
    df_all[df_all["dedup_cluster_id"].isin([4, 5])].to_csv(f0_dir / "val.csv", index=False)
    df_all[df_all["dedup_cluster_id"].isin([6, 7, 8, 9])].to_csv(f0_dir / "test_loso.csv", index=False)

    # 1. Verify build_loaders strictly isolates e2_bg_pool_paths to train not_crop and leaves val_loader untouched
    train_loader, val_loader = build_loaders(
        train_csv=f0_dir / "train.csv",
        val_csv=f0_dir / "val.csv",
        batch_size=2,
        num_workers=0,
        stage=1,
        enforce_manifest_agreement=False,
        root_dir=v3_root,
        storage_root_map={"v3": v3_root, "v4_additions": v4_src},
        transform_preset="baseline",
        e2_bg_rand=True,
        e2_bg_prob=0.5,
    )
    assert train_loader.dataset.e2_bg_rand is True
    assert val_loader.dataset.e2_bg_rand is False
    pool_resolved = {str(Path(p).resolve()) for p in train_loader.dataset.e2_bg_pool_paths}
    assert pool_resolved == {str((v3_root / "images/tr_nc1.png").resolve())}
    assert str((v3_root / "images/va_nc1.png").resolve()) not in pool_resolved

    # 2. Verify end-to-end 1-fold 1-epoch E2 dry-run via run_track3_loso_experiment
    out_dir = tmp_path / "e2_runner_out"
    summary = run_loso_experiment(
        exp_id="e2_bg_rand",
        transform_preset="baseline",
        seed=42,
        epochs=1,
        batch_size=2,
        num_workers=0,
        v3_root=v3_root,
        v4_tar=v4_tar,
        v4_folds_dir=folds_dir,
        output_dir=out_dir,
        max_steps=2,
        pretrained=False,
        device="cpu",
        use_wandb=False,
        e2_bg_rand=True,
        e2_bg_prob=0.5,
    )
    assert summary["e2_bg_rand"] is True
    assert summary["e2_bg_prob"] == 0.5
    assert (out_dir / "e2_bg_rand_e2_mask_cache_stats.json").exists()
    assert not (out_dir / "e2_mask_cache").exists()


def test_kaggle_e2_kernel_metadata_and_ast_valid() -> None:
    """Verify staged Kaggle E2 kernel-metadata.json and run_e2_bg_rand.py AST + flags."""
    import ast
    import json

    kdir = Path(__file__).resolve().parent.parent / "kaggle" / "track3_e2_bg_rand"
    meta_path = kdir / "kernel-metadata.json"
    script_path = kdir / "run_e2_bg_rand.py"
    assert meta_path.exists()
    assert script_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "mohdahsan8178/aegis-track-3-e2-bg-randomisation"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["dataset_sources"] == [
        "mohdahsan8178/sih-smart-farming-dataset",
        "mohdahsan8178/aegis-track3-code",
    ]
    assert meta["kernel_sources"] == ["mohdahsan8178/aegis-track-2-build-v4-dataset"]

    src = script_path.read_text(encoding="utf-8")
    ast.parse(src)
    assert "--e2_bg_rand" in src
    assert '"--transform_preset", "baseline"' in src


def test_closeup_split_midrib_lesion_rejected_by_geometric_guard() -> None:
    """Full-frame leaf split by a vertical necrotic midrib band must be rejected by geometric safety gate."""
    img = np.full((224, 224, 3), (55, 130, 50), dtype=np.uint8)
    # Full-height brown/red necrotic midrib band mimicking #25 sugarcane__red_rot
    img[:, 90:134] = np.array([150, 75, 65], dtype=np.uint8)

    _, meta = segment_leaf_mask(img)
    assert meta["usable_for_composite"] is False
    assert meta["skip_reason"] in {"fg_too_large", "full_frame_perim", "interior_lesion_channel"}
