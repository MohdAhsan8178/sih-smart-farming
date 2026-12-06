"""E2a Leaf Masking & Background Randomisation utilities.

Pure OpenCV / NumPy / SciPy / PIL implementation (zero external model downloads).
Supports:
  - Two-regime foreground leaf + lesion segmentation (`studio_lab` for uniform paper/cloth
    backdrops preserving interior pale lesions; `field_grabcut` with plant+lesion trimap for
    cluttered outdoor scenes).
  - Three synthetic/real background composition modes (`not_crop`, `solid_or_gradient`,
    `blurred_texture`) with strict `not_crop` label exclusion and fold-isolated `not_crop` pool
    contract during training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage


def _largest_and_significant_components(
    mask_bool: np.ndarray,
    min_component_frac: float,
) -> np.ndarray:
    """Drop connected components smaller than `min_component_frac` of image area."""
    h, w = mask_bool.shape
    min_area = max(1, int(round(min_component_frac * h * w)))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    out = np.zeros((h, w), dtype=bool)
    for lbl in range(1, n_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            out[labels == lbl] = True
    return out


def _border_connected_background(raw_bg_bool: np.ndarray) -> np.ndarray:
    """Return subset of `raw_bg_bool` pixels connected to the 1-px image perimeter."""
    n_labels, labels = cv2.connectedComponents(raw_bg_bool.astype(np.uint8), connectivity=8)
    border_ids = set(np.unique(labels[0, :]).tolist())
    border_ids.update(np.unique(labels[-1, :]).tolist())
    border_ids.update(np.unique(labels[:, 0]).tolist())
    border_ids.update(np.unique(labels[:, -1]).tolist())
    border_ids.discard(0)
    if not border_ids:
        return np.zeros_like(raw_bg_bool, dtype=bool)
    return np.isin(labels, list(border_ids))


def segment_leaf_mask(
    rgb_uint8: np.ndarray,
    min_fg_frac: float = 0.08,
    max_fg_frac: float = 0.92,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Segment leaf + foliar lesion foreground from uniform studio or cluttered field backgrounds.

    Args:
        rgb_uint8: `H x W x 3` uint8 RGB image (not mutated).
        min_fg_frac: Minimum foreground fraction to consider composite-usable.
        max_fg_frac: Maximum foreground fraction to consider composite-usable.

    Returns:
        `(mask_uint8, meta)` where `mask_uint8` is `H x W` uint8 strictly in `{0, 255}`.
    """
    img = np.asarray(rgb_uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    else:
        img = img.copy()

    h, w = img.shape[:2]
    border_w = max(4, min(h, w) // 24)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_w, :] = True
    border_mask[-border_w:, :] = True
    border_mask[:, :border_w] = True
    border_mask[:, -border_w:] = True

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_median = np.median(lab[border_mask], axis=0)
    delta_e = np.linalg.norm(lab - border_median[None, None, :], axis=2)
    border_uniform_frac = float(np.mean(delta_e[border_mask] <= 14.0))

    rgb_f = img.astype(np.float32)
    exg = 2.0 * rgb_f[:, :, 1] - rgb_f[:, :, 0] - rgb_f[:, :, 2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_cue = (exg > 12.0) | ((h_ch >= 24) & (h_ch <= 95) & (s_ch >= 25) & (v_ch >= 25))
    border_green_frac = float(np.mean(green_cue[border_mask]))

    # Do not mistake a full-frame green leaf canopy for a studio paper backdrop
    is_studio = (border_uniform_frac >= 0.72) and (border_green_frac < 0.70)

    if is_studio:
        method = "studio_lab"
        de_u8 = np.clip(delta_e, 0.0, 255.0).astype(np.uint8)
        otsu_thr, _ = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(np.clip(max(14.0, float(otsu_thr)), 14.0, 42.0))

        # Preserve enclosed pale lesions / specular highlights by keeping only border-connected bg
        raw_bg = delta_e <= thr
        ext_bg = _border_connected_background(raw_bg)
        fg_raw = ~ext_bg

        k3 = np.ones((3, 3), dtype=np.uint8)
        fg_open = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        fg_clean = _largest_and_significant_components(fg_open, min_component_frac=0.005)
        fg_final = ndimage.binary_fill_holes(fg_clean)
    else:
        # Cluttered field regime: plant + lesion-aware GrabCut trimap
        cy0, cy1 = int(round(0.125 * h)), int(round(0.875 * h))
        cx0, cx1 = int(round(0.125 * w)), int(round(0.875 * w))
        central_75 = np.zeros((h, w), dtype=bool)
        central_75[cy0:cy1, cx0:cx1] = True

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        yellow_brown_cue = (h_ch >= 8) & (h_ch <= 36) & (s_ch >= 35) & (v_ch >= 35)
        sharp_cue = grad_mag > 18.0
        # Dilate sharp lesion cue slightly so interior necrotic spots stay foreground while
        # smooth/blurry soil or skin backgrounds remain GC_PR_BGD.
        sharp_region = cv2.dilate(sharp_cue.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        lesion_cue = central_75 & (
            (yellow_brown_cue & sharp_region)
            | ((delta_e > 18.0) & (grad_mag > 25.0))
        )
        plant_cue = green_cue | lesion_cue

        bw6 = max(2, int(round(0.06 * min(h, w))))
        outer_6 = np.zeros((h, w), dtype=bool)
        outer_6[:bw6, :] = True
        outer_6[-bw6:, :] = True
        outer_6[:, :bw6] = True
        outer_6[:, -bw6:] = True

        bw2 = max(1, int(round(0.02 * min(h, w))))
        outer_2 = np.zeros((h, w), dtype=bool)
        outer_2[:bw2, :] = True
        outer_2[-bw2:, :] = True
        outer_2[:, :bw2] = True
        outer_2[:, -bw2:] = True

        trimap = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        trimap[plant_cue] = cv2.GC_PR_FGD

        inner_core = cv2.erode((green_cue & central_75).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if float(np.mean(inner_core)) >= 0.02:
            trimap[inner_core] = cv2.GC_FGD

        trimap[outer_6 & (~green_cue)] = cv2.GC_PR_BGD
        trimap[outer_2 & (~green_cue)] = cv2.GC_BGD

        has_fg_seed = bool(np.any((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)))
        has_bg_seed = bool(np.any((trimap == cv2.GC_BGD) | (trimap == cv2.GC_PR_BGD)))

        fg_raw: Optional[np.ndarray] = None
        if has_fg_seed and has_bg_seed:
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            try:
                cv2.grabCut(bgr, trimap, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                gc_fg = (trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)
                if np.any(gc_fg):
                    fg_raw = gc_fg
                    method = "field_grabcut"
            except cv2.error:
                fg_raw = None

        if fg_raw is None:
            method = "field_fallback"
            fg_raw = plant_cue | (central_75 & (delta_e > 16.0))

        k5 = np.ones((5, 5), dtype=np.uint8)
        fg_closed = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, k5) > 0
        fg_filled = ndimage.binary_fill_holes(fg_closed)
        fg_final = _largest_and_significant_components(fg_filled, min_component_frac=0.01)

    mask_uint8 = np.where(fg_final, np.uint8(255), np.uint8(0))
    fg_fraction = float(np.mean(mask_uint8 > 0))
    if fg_fraction < min_fg_frac:
        usable = False
        skip_reason: Optional[str] = "fg_too_small"
    elif fg_fraction > max_fg_frac:
        usable = False
        skip_reason = "fg_too_large"
    else:
        usable = True
        skip_reason = None

    meta: Dict[str, Any] = {
        "method": method,
        "border_uniform_frac": round(border_uniform_frac, 6),
        "fg_fraction": round(fg_fraction, 6),
        "usable_for_composite": bool(usable),
        "skip_reason": skip_reason,
    }
    return mask_uint8, meta


def generate_synthetic_background(
    height: int,
    width: int,
    mode: str,
    rng: np.random.Generator,
    bg_pool_paths: Optional[Sequence[Path]] = None,
) -> np.ndarray:
    """Generate a synthetic `(H, W, 3)` uint8 RGB background.

    Contract: during LOSO training, `bg_pool_paths` MUST contain ONLY `not_crop` image paths
    from `fold_k/train.csv` (never `val.csv` or `test_loso.csv`) to prevent data leakage.
    """
    if mode == "not_crop":
        if bg_pool_paths:
            pool_len = len(bg_pool_paths)
            for _ in range(min(5, pool_len)):
                p = Path(bg_pool_paths[int(rng.integers(0, pool_len))])
                bgr = cv2.imread(str(p))
                if bgr is None:
                    continue
                bg = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                bh, bw = bg.shape[:2]
                # Random crop covering 50%-100% of shorter dim, then resize to (width, height)
                scale = float(rng.uniform(0.55, 1.0))
                ch = max(8, min(bh, int(round(bh * scale))))
                cw = max(8, min(bw, int(round(bw * scale))))
                y0 = int(rng.integers(0, max(1, bh - ch + 1)))
                x0 = int(rng.integers(0, max(1, bw - cw + 1)))
                crop = bg[y0 : y0 + ch, x0 : x0 + cw]
                crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
                if float(rng.random()) < 0.5:
                    crop = cv2.flip(crop, 1)
                alpha_c = float(rng.uniform(0.85, 1.15))
                beta_b = float(rng.uniform(-16.0, 16.0))
                jittered = np.clip(crop.astype(np.float32) * alpha_c + beta_b, 0.0, 255.0).astype(np.uint8)
                return jittered
        mode = "blurred_texture"

    if mode == "solid_or_gradient":
        palette = np.array([
            [242, 240, 235],  # off-white paper
            [215, 218, 222],  # light neutral grey
            [52, 54, 58],     # dark studio charcoal
            [135, 175, 215],  # sky blue
            [115, 88, 62],    # agricultural soil brown
            [185, 162, 112],  # dry straw
            [58, 78, 52],     # muted dark green foliage shadow
        ], dtype=np.float32)
        c1 = palette[int(rng.integers(0, len(palette)))] + rng.uniform(-12.0, 12.0, size=3)
        c1 = np.clip(c1, 0.0, 255.0)
        if float(rng.random()) < 0.45:
            out = np.broadcast_to(c1[None, None, :], (height, width, 3)).astype(np.uint8).copy()
            return out
        c2 = palette[int(rng.integers(0, len(palette)))] + rng.uniform(-12.0, 12.0, size=3)
        c2 = np.clip(c2, 0.0, 255.0)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        yy = (yy / max(1, height - 1)) - 0.5
        xx = (xx / max(1, width - 1)) - 0.5
        proj = xx * np.cos(theta) + yy * np.sin(theta)
        pmin, pmax = float(proj.min()), float(proj.max())
        t = (proj - pmin) / max(1e-6, pmax - pmin)
        grad = c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None]
        return np.clip(grad, 0.0, 255.0).astype(np.uint8)

    if mode == "blurred_texture":
        gh = max(4, height // 12)
        gw = max(4, width // 12)
        base_tone = rng.uniform(35.0, 215.0, size=(1, 1, 3)).astype(np.float32)
        coarse = base_tone + rng.normal(0.0, 48.0, size=(gh, gw, 3)).astype(np.float32)
        coarse = np.clip(coarse, 0.0, 255.0).astype(np.uint8)
        up = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        k = max(15, (min(height, width) // 8) | 1)
        blurred = cv2.GaussianBlur(up, (k, k), 0)
        return blurred.astype(np.uint8)

    raise ValueError(f"Unknown synthetic background mode: {mode!r}")


def composite_leaf_on_background(
    rgb_uint8: np.ndarray,
    mask_uint8: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    bg_pool_paths: Optional[Sequence[Path]] = None,
    feather_ksize: int = 5,
    mode: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Alpha-composite leaf foreground onto a randomized synthetic/non-crop background."""
    if rng is None:
        rng = np.random.default_rng()
    img = np.asarray(rgb_uint8)
    h, w = img.shape[:2]

    if mode is None:
        if bg_pool_paths:
            modes = ["not_crop", "solid_or_gradient", "blurred_texture"]
            probs = [0.40, 0.30, 0.30]
        else:
            modes = ["solid_or_gradient", "blurred_texture"]
            probs = [0.50, 0.50]
        chosen_mode = str(rng.choice(modes, p=probs))
    else:
        chosen_mode = mode

    bg = generate_synthetic_background(
        height=h,
        width=w,
        mode=chosen_mode,
        rng=rng,
        bg_pool_paths=bg_pool_paths,
    )
    if chosen_mode == "not_crop" and not bg_pool_paths:
        chosen_mode = "blurred_texture"

    alpha = (np.asarray(mask_uint8) > 0).astype(np.float32)
    if feather_ksize >= 3 and (feather_ksize % 2 == 1):
        alpha = cv2.GaussianBlur(alpha, (feather_ksize, feather_ksize), 0)
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]

    comp = img.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)
    return np.clip(np.round(comp), 0.0, 255.0).astype(np.uint8), chosen_mode


def apply_e2_bg_randomisation(
    rgb_uint8: np.ndarray,
    label_name: str,
    p: float = 0.5,
    mask_uint8: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    bg_pool_paths: Optional[Sequence[Path]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply E2a leaf masking & background randomisation with strict `not_crop` exclusion."""
    if label_name == "not_crop":
        return np.asarray(rgb_uint8, dtype=np.uint8).copy(), {
            "applied": False,
            "reason": "not_crop_excluded",
        }

    if rng is None:
        rng = np.random.default_rng()

    if float(rng.random()) >= float(p):
        return np.asarray(rgb_uint8, dtype=np.uint8).copy(), {
            "applied": False,
            "reason": "probability_skip",
        }

    if mask_uint8 is None:
        seg_mask, meta = segment_leaf_mask(rgb_uint8)
    else:
        seg_mask = np.asarray(mask_uint8, dtype=np.uint8)
        fg_frac = float(np.mean(seg_mask > 0))
        if fg_frac < 0.08:
            usable, skip_reason = False, "fg_too_small"
        elif fg_frac > 0.92:
            usable, skip_reason = False, "fg_too_large"
        else:
            usable, skip_reason = True, None
        meta = {
            "method": "precomputed",
            "border_uniform_frac": None,
            "fg_fraction": round(fg_frac, 6),
            "usable_for_composite": usable,
            "skip_reason": skip_reason,
        }

    if not meta["usable_for_composite"]:
        return np.asarray(rgb_uint8, dtype=np.uint8).copy(), {
            "applied": False,
            "reason": meta["skip_reason"],
            **meta,
        }

    comp_img, bg_mode = composite_leaf_on_background(
        rgb_uint8=rgb_uint8,
        mask_uint8=seg_mask,
        rng=rng,
        bg_pool_paths=bg_pool_paths,
    )
    return comp_img, {
        "applied": True,
        "bg_mode": bg_mode,
        **meta,
    }
