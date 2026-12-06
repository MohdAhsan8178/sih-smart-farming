"""Mac-only unit tests for E2a leaf masking and background randomisation (NOT Jetson Nano evidence)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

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
