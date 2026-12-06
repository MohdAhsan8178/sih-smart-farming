"""E2a Leaf Masking, Packed-Bitmask Cache & Background Randomisation utilities.

Pure OpenCV / NumPy / SciPy implementation (zero external model downloads).
Supports:
  - Two-regime foreground leaf + foliar lesion segmentation:
      1. `studio_lab`: uniform/studio paper or cloth backdrops combining CIELAB Delta-E
         with border-baseline Sobel texture so pale dried leaves on grey backdrops are
         captured while enclosed lesions stay intact via border-connected bg floodfill.
      2. `field_grabcut`: plant + marginal/necrotic lesion-aware GrabCut trimap with a
         conservative 7x7 elliptical safety dilation halo (~3 px radius) so leaf-edge
         lesions (BLB, tungro, red rot) are preserved.
  - Packed-bitmask cache (`build_e2_mask_cache` / `E2MaskCache`) computed once per
    unique image on full-frame `mask_size x mask_size` resize (no center crop).
  - Three background composition modes (`not_crop`, `solid_or_gradient`, `blurred_texture`)
    with strict `not_crop` exclusion and fold-isolated `not_crop` pool contract.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

DEFAULT_MIN_FG_FRAC: float = 0.04
DEFAULT_MAX_FG_FRAC: float = 0.92
DEFAULT_MAX_PERIM_FG_FRAC: float = 0.78
DEFAULT_MAX_BG_SANDWICHED_FRAC: float = 0.65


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
    min_fg_frac: float = DEFAULT_MIN_FG_FRAC,
    max_fg_frac: float = DEFAULT_MAX_FG_FRAC,
    max_perim_fg_frac: float = DEFAULT_MAX_PERIM_FG_FRAC,
    max_bg_sandwiched_frac: float = DEFAULT_MAX_BG_SANDWICHED_FRAC,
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

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    border_grad_p90 = float(np.percentile(grad_mag[border_mask], 90))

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
        thr = float(np.clip(max(12.0, float(otsu_thr) * 0.85), 12.0, 34.0))

        fg_cue = delta_e > thr
        if border_grad_p90 <= 25.0:
            # Capture low-Delta-E pale dried leaves (veins/margins) on smooth backdrops
            grad_thr = max(12.0, 2.0 * border_grad_p90)
            fg_cue = fg_cue | (grad_mag > grad_thr)

        # Bridge fibrous veins horizontally/vertically before floodfilling exterior background
        k_bridge = np.ones((5, 9), dtype=np.uint8)
        fg_bridged = cv2.morphologyEx(fg_cue.astype(np.uint8), cv2.MORPH_CLOSE, k_bridge) > 0
        ext_bg = _border_connected_background(~fg_bridged)
        fg_raw = ~ext_bg

        k3 = np.ones((3, 3), dtype=np.uint8)
        fg_open = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        fg_filled = ndimage.binary_fill_holes(fg_open)
        fg_final = _largest_and_significant_components(fg_filled, min_component_frac=0.005)
    else:
        # Cluttered field regime: plant + marginal lesion-aware GrabCut trimap
        cy0, cy1 = int(round(0.125 * h)), int(round(0.875 * h))
        cx0, cx1 = int(round(0.125 * w)), int(round(0.875 * w))
        central_75 = np.zeros((h, w), dtype=bool)
        central_75[cy0:cy1, cx0:cx1] = True

        cy85_0, cy85_1 = int(round(0.075 * h)), int(round(0.925 * h))
        cx85_0, cx85_1 = int(round(0.075 * w)), int(round(0.925 * w))
        central_85 = np.zeros((h, w), dtype=bool)
        central_85[cy85_0:cy85_1, cx85_0:cx85_1] = True

        near_green_zone = cv2.dilate(
            green_cue.astype(np.uint8), np.ones((25, 25), dtype=np.uint8)
        ) > 0
        # Compact 1D horizontal close bridges narrow necrotic midribs inside a blade
        # without bridging wide soil/sky gaps between separate leaves.
        midrib_cue = central_85 & (
            cv2.morphologyEx(
                green_cue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 25), dtype=np.uint8)
            ) > 0
        )

        necrotic_hue = ((h_ch <= 38) | (h_ch >= 160)) & (s_ch >= 20) & (v_ch >= 25)
        dark_or_contrast_spot = (delta_e > 16.0) & ((v_ch < 85) | (s_ch >= 35) | (grad_mag > 18.0))
        edge_lesion_cue = (
            central_85 & near_green_zone & (necrotic_hue | dark_or_contrast_spot)
        ) | midrib_cue

        yellow_brown_cue = (h_ch >= 8) & (h_ch <= 36) & (s_ch >= 35) & (v_ch >= 35)
        sharp_region = cv2.dilate(
            (grad_mag > 18.0).astype(np.uint8), np.ones((7, 7), np.uint8)
        ) > 0
        isolated_lesion_cue = central_75 & (
            (yellow_brown_cue & sharp_region)
            | ((delta_e > 18.0) & (grad_mag > 25.0))
        )
        plant_cue = green_cue | edge_lesion_cue | isolated_lesion_cue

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

        trimap[outer_6 & (~green_cue) & (~edge_lesion_cue)] = cv2.GC_PR_BGD
        trimap[outer_2 & (~green_cue) & (~edge_lesion_cue)] = cv2.GC_BGD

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

        # Conservative ~3 px elliptical safety dilation halo so marginal lesions are not clipped
        if np.any(fg_final):
            halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            fg_final = cv2.dilate(fg_final.astype(np.uint8), halo_kernel) > 0

    mask_uint8 = np.where(fg_final, np.uint8(255), np.uint8(0))
    fg = mask_uint8 > 0
    fg_fraction = float(np.mean(fg))
    perim = np.concatenate([fg[0, :], fg[-1, :], fg[:, 0], fg[:, -1]])
    perim_fg_frac = float(perim.mean())
    bg = ~fg
    if bg.any():
        left_fg = np.maximum.accumulate(fg, axis=1)
        right_fg = np.maximum.accumulate(fg[:, ::-1], axis=1)[:, ::-1]
        top_fg = np.maximum.accumulate(fg, axis=0)
        bot_fg = np.maximum.accumulate(fg[::-1, :], axis=0)[::-1, :]
        sandwiched = ((left_fg & right_fg) | (top_fg & bot_fg)) & bg
        bg_sandwiched_frac = float(sandwiched.sum() / bg.sum())
    else:
        bg_sandwiched_frac = 0.0

    if fg_fraction < min_fg_frac:
        usable = False
        skip_reason: Optional[str] = "fg_too_small"
    elif fg_fraction > max_fg_frac:
        usable = False
        skip_reason = "fg_too_large"
    elif perim_fg_frac > max_perim_fg_frac:
        usable = False
        skip_reason = "full_frame_perim"
    elif bg_sandwiched_frac > max_bg_sandwiched_frac:
        usable = False
        skip_reason = "interior_lesion_channel"
    else:
        usable = True
        skip_reason = None

    meta: Dict[str, Any] = {
        "method": method,
        "border_uniform_frac": round(border_uniform_frac, 6),
        "fg_fraction": round(fg_fraction, 6),
        "perim_fg_frac": round(perim_fg_frac, 6),
        "bg_sandwiched_frac": round(bg_sandwiched_frac, 6),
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
            [242, 240, 235],
            [215, 218, 222],
            [52, 54, 58],
            [135, 175, 215],
            [115, 88, 62],
            [185, 162, 112],
            [58, 78, 52],
        ], dtype=np.float32)
        c1 = palette[int(rng.integers(0, len(palette)))] + rng.uniform(-12.0, 12.0, size=3)
        c1 = np.clip(c1, 0.0, 255.0)
        if float(rng.random()) < 0.45:
            return np.broadcast_to(c1[None, None, :], (height, width, 3)).astype(np.uint8).copy()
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
    min_fg_frac: float = DEFAULT_MIN_FG_FRAC,
    max_fg_frac: float = DEFAULT_MAX_FG_FRAC,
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
        seg_mask, meta = segment_leaf_mask(
            rgb_uint8, min_fg_frac=min_fg_frac, max_fg_frac=max_fg_frac
        )
    else:
        seg_mask = np.asarray(mask_uint8, dtype=np.uint8)
        fg_frac = float(np.mean(seg_mask > 0))
        if fg_frac < min_fg_frac:
            usable, skip_reason = False, "fg_too_small"
        elif fg_frac > max_fg_frac:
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


def _cache_key(storage_root: Optional[str], rel_path: str) -> str:
    sr = "" if storage_root is None else str(storage_root)
    return f"{sr}::{str(rel_path)}"


def _resolve_manifest_image_path(
    rel_path: str,
    storage_root: Optional[str],
    root_dir: Path,
    storage_root_map: Optional[Dict[str, Path]],
) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if storage_root_map is not None and storage_root is not None:
        base_root = storage_root_map[str(storage_root)]
        cand = base_root / p
        if not cand.exists() and rel_path.startswith("data/packaged_min/"):
            stripped = base_root / rel_path[len("data/packaged_min/"):]
            if stripped.exists():
                return stripped
        return cand
    return root_dir / p


def _mask_cache_worker(
    task: Tuple[int, str, str, int, float, float],
) -> Tuple[int, np.ndarray, bool, str, str]:
    idx, abs_path, source_dataset, mask_size, min_fg, max_fg = task
    bgr = cv2.imread(abs_path)
    if bgr is None:
        raise RuntimeError(f"Unreadable image during E2 mask cache build: {abs_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Full-frame resize (no center crop) so mask aligns pixel-for-pixel with any (H, W)
    rgb_resized = cv2.resize(rgb, (mask_size, mask_size), interpolation=cv2.INTER_AREA)
    mask_u8, meta = segment_leaf_mask(
        rgb_resized, min_fg_frac=min_fg, max_fg_frac=max_fg
    )
    packed = np.packbits((mask_u8 > 0).astype(np.uint8))
    return idx, packed, bool(meta["usable_for_composite"]), str(meta["method"]), source_dataset


def build_e2_mask_cache(
    df_unique: pd.DataFrame,
    root_dir: Path,
    storage_root_map: Optional[Dict[str, Path]],
    cache_path: Path,
    mask_size: int = 224,
    num_workers: int = 4,
    min_fg_frac: float = DEFAULT_MIN_FG_FRAC,
    max_fg_frac: float = DEFAULT_MAX_FG_FRAC,
) -> Dict[str, Any]:
    """Precompute full-frame packed-bitmask cache ONCE per unique non-not_crop image."""
    t0 = time.time()
    work = df_unique.copy()
    if "label" in work.columns:
        work = work[work["label"].astype(str) != "not_crop"].reset_index(drop=True)

    root_dir = Path(root_dir)
    norm_srm = (
        {str(k): Path(v) for k, v in storage_root_map.items()}
        if storage_root_map is not None
        else None
    )

    has_sr = "storage_root" in work.columns
    has_src = "source_dataset" in work.columns

    keys: List[str] = []
    seen_keys = set()
    tasks: List[Tuple[int, str, str, int, float, float]] = []
    for _, row in work.iterrows():
        rel_p = str(row["path"])
        sr = str(row["storage_root"]) if has_sr else None
        key = _cache_key(sr, rel_p)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        abs_p = _resolve_manifest_image_path(rel_p, sr, root_dir, norm_srm)
        src = str(row["source_dataset"]) if has_src else "unknown"
        idx = len(keys)
        keys.append(key)
        tasks.append((idx, str(abs_p), src, int(mask_size), float(min_fg_frac), float(max_fg_frac)))

    n_total = len(tasks)
    n_bytes = (int(mask_size) * int(mask_size) + 7) // 8
    packed_bits = np.zeros((n_total, n_bytes), dtype=np.uint8)
    usable = np.zeros((n_total,), dtype=bool)
    per_source_tot: Dict[str, int] = {}
    per_source_use: Dict[str, int] = {}
    method_counts: Dict[str, int] = {}

    if num_workers > 1 and n_total > 32:
        try:
            with ProcessPoolExecutor(max_workers=int(num_workers)) as pool:
                for idx, pk, ok, meth, src in pool.map(_mask_cache_worker, tasks, chunksize=32):
                    packed_bits[idx] = pk
                    usable[idx] = ok
                    per_source_tot[src] = per_source_tot.get(src, 0) + 1
                    per_source_use[src] = per_source_use.get(src, 0) + (1 if ok else 0)
                    method_counts[meth] = method_counts.get(meth, 0) + 1
        except Exception:
            for t in tasks:
                idx, pk, ok, meth, src = _mask_cache_worker(t)
                packed_bits[idx] = pk
                usable[idx] = ok
                per_source_tot[src] = per_source_tot.get(src, 0) + 1
                per_source_use[src] = per_source_use.get(src, 0) + (1 if ok else 0)
                method_counts[meth] = method_counts.get(meth, 0) + 1
    else:
        for t in tasks:
            idx, pk, ok, meth, src = _mask_cache_worker(t)
            packed_bits[idx] = pk
            usable[idx] = ok
            per_source_tot[src] = per_source_tot.get(src, 0) + 1
            per_source_use[src] = per_source_use.get(src, 0) + (1 if ok else 0)
            method_counts[meth] = method_counts.get(meth, 0) + 1

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        packed_bits=packed_bits,
        usable=usable,
        keys=np.asarray(keys, dtype=str),
        mask_size=np.int32(mask_size),
    )

    n_usable = int(np.sum(usable))
    per_source_usable_rate = {
        src: round(per_source_use.get(src, 0) / max(1, tot), 4)
        for src, tot in sorted(per_source_tot.items())
    }
    elapsed = round(time.time() - t0, 2)
    return {
        "n_total": n_total,
        "n_usable": n_usable,
        "usable_rate": round(n_usable / max(1, n_total), 4),
        "methods": method_counts,
        "per_source_usable_rate": per_source_usable_rate,
        "elapsed_seconds": elapsed,
        "cache_path": str(cache_path),
    }


class E2MaskCache:
    """In-memory reader for precomputed packed-bitmask `.npz` caches."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = Path(cache_path)
        with np.load(self.cache_path, allow_pickle=False) as data:
            self.packed_bits: np.ndarray = data["packed_bits"]
            self.usable: np.ndarray = data["usable"].astype(bool)
            self.keys: List[str] = [str(k) for k in data["keys"].tolist()]
            self.mask_size: int = int(data["mask_size"])
        self.key_to_idx: Dict[str, int] = {k: i for i, k in enumerate(self.keys)}

    def __len__(self) -> int:
        return len(self.keys)

    def get_mask(self, storage_root: Optional[str], path: str) -> Optional[np.ndarray]:
        """Return unpacked `(mask_size, mask_size)` `{0, 255}` uint8 mask or None if unusable/missing."""
        key = _cache_key(storage_root, path)
        idx = self.key_to_idx.get(key)
        if idx is None and storage_root is not None:
            idx = self.key_to_idx.get(_cache_key(None, path))
        if idx is None or not bool(self.usable[idx]):
            return None
        n_bits = self.mask_size * self.mask_size
        bits = np.unpackbits(self.packed_bits[idx])[:n_bits]
        return (bits.reshape(self.mask_size, self.mask_size) * np.uint8(255))
