#!/usr/bin/env python3
"""Track 2 Deliverable 2: Build leakage-free V4 dataset, foreground-SSIM Rice verification,
uncompressed /kaggle/working/v4_additions.tar, unified V4 manifest, L6 source matrix,
and strict L2 LOSO folds.

Importable and locally testable with synthetic directories/tarballs (zero network calls).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES
from scripts.audit_dedup_cross_label import ROTATIONS, UnionFind, load_rgb_exif
from scripts.report_source_matrix import build_source_matrix, print_source_matrix_report
from train.loso import generate_loso_folds

IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Explicit, auditable ingestion map: ONLY these 10 subfolders are ingested.
TRACK2_INGEST_MAP: Dict[Tuple[str, str], Dict[str, str]] = {
    # sugarcane_7class (4 folders)
    ("sugarcane_7class", "Diseases/Diseases/BrownRust"): {
        "label": "sugarcane__rust",
        "source_dataset": "sugarcane_7class",
    },
    ("sugarcane_7class", "Diseases/Diseases/YellowLeaf"): {
        "label": "sugarcane__yellow_leaf",
        "source_dataset": "sugarcane_7class",
    },
    ("sugarcane_7class", "Dried Leaves/Dried Leaves"): {
        "label": "sugarcane__dried_leaf",
        "source_dataset": "sugarcane_7class",
    },
    ("sugarcane_7class", "Healthy Leaves/Healthy Leaves"): {
        "label": "sugarcane__healthy",
        "source_dataset": "sugarcane_7class",
    },
    # sugarcane_assam (3 clean folders)
    ("sugarcane_assam", "Grassy Shoot"): {
        "label": "sugarcane__grassy_shoot",
        "source_dataset": "sugarcane_assam",
    },
    ("sugarcane_assam", "Pokkah Boeng"): {
        "label": "sugarcane__pokkah_boeng",
        "source_dataset": "sugarcane_assam",
    },
    ("sugarcane_assam", "Red Rot"): {
        "label": "sugarcane__red_rot",
        "source_dataset": "sugarcane_assam",
    },
    # rice_rifat_full (3 clean Original Dataset folders -> mapped to source_dataset="rice_rifat")
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Healthy"): {
        "label": "rice__normal",
        "source_dataset": "rice_rifat",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Rice Blast"): {
        "label": "rice__blast",
        "source_dataset": "rice_rifat",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Rice Tungro"): {
        "label": "rice__tungro",
        "source_dataset": "rice_rifat",
    },
}

# Explicit rejection registry: every other audited subfolder from Deliverable 1.
TRACK2_REJECT_REASONS: Dict[Tuple[str, str], Dict[str, str]] = {
    ("sugarcane_7class", "Diseases/Diseases/Mawa"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Mawa (woolly aphid) is outside the 29-class AEGIS taxonomy (also heavily augmented 433->40 clusters)",
    },
    ("sugarcane_7class", "Diseases/Diseases/Mites"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Sugarcane mites is outside the 29-class AEGIS taxonomy",
    },
    ("sugarcane_7class", "Diseases/Diseases/RedSpot"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Sugarcane RedSpot is distinct from sugarcane__red_rot/brown_spot and outside 29-class taxonomy",
    },
    ("sugarcane_assam", "Healthy"): {
        "reason": "SCRAPE_GT_2PCT",
        "notes": "100.0% (679/679) confirmed duplicate vs V3 sugarcane_daphal:381 + sugarcane_thite:298",
    },
    ("sugarcane_assam", "Mosaic"): {
        "reason": "SCRAPE_GT_2PCT",
        "notes": "18.66% (114/611) confirmed duplicate vs V3 sugarcane_daphal:114",
    },
    ("sugarcane_assam", "Yellow Leaf Disease"): {
        "reason": "SCRAPE_GT_2PCT",
        "notes": "85.69% (581/678) confirmed duplicate vs V3 sugarcane_daphal:487 + sugarcane_thite:94",
    },
    ("sugarcane_assam", "Red Leaf Spot"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Red Leaf Spot is outside the 29-class AEGIS taxonomy",
    },
    ("sugarcane_assam", "Ring Spot"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Ring Spot is outside the 29-class AEGIS taxonomy",
    },
    ("sugarcane_assam", "Wilt"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Sugarcane Wilt is outside the 29-class AEGIS taxonomy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Rice Leaffolder"): {
        "reason": "ALREADY_IN_V3",
        "notes": "100.0% (247/247) already ingested in V3 as rice_rifat (rice__leaf_roller)",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Insect"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Mixed insect pests outside the 29-class AEGIS taxonomy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Leaf Scald"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Rice Leaf Scald is outside the 29-class AEGIS taxonomy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Rice"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Generic/unlabelled rice images outside the 29-class AEGIS taxonomy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Original Dataset/Rice Stripes"): {
        "reason": "OUT_OF_29_TAXONOMY",
        "notes": "Rice Stripes is outside the 29-class AEGIS taxonomy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Healthy"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Healthy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Insect"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Insect",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Leaf scald"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Leaf Scald",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Blast"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Rice Blast",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Leaffolder"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Rice Leaffolder",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Stripes"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Rice Stripes",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Tungro"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Rice Tungro",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/rice"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented copy of Original Dataset/Rice",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-2/After Augmentation/Healthy"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented Part-2 copy of Original Dataset/Healthy",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-2/After Augmentation/Leaf scald"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented Part-2 copy of Original Dataset/Leaf Scald",
    },
    ("rice_rifat_full", "Rice Dataset/Rice Dataset/Augmented Dataset/Part-2/After Augmentation/Rice Blast"): {
        "reason": "PRE_AUGMENTED",
        "notes": "Offline augmented Part-2 copy of Original Dataset/Rice Blast",
    },
}

APPROVED_RICE_SUBFOLDERS: Set[Tuple[str, str]] = {
    (ds, sub) for (ds, sub) in TRACK2_INGEST_MAP if ds == "rice_rifat_full"
}


def validate_ingest_map_labels() -> None:
    """Assert every target label in TRACK2_INGEST_MAP belongs to configs.classes.CLASS_NAMES."""
    valid = set(CLASS_NAMES)
    for (ds, sub), spec in TRACK2_INGEST_MAP.items():
        if spec["label"] not in valid:
            raise AssertionError(
                f"Invalid label {spec['label']!r} for ({ds}, {sub}): not in CLASS_NAMES"
            )
    overlap = set(TRACK2_INGEST_MAP.keys()) & set(TRACK2_REJECT_REASONS.keys())
    if overlap:
        raise AssertionError(f"Subfolder(s) appear in both ingest and reject maps: {sorted(overlap)}")


def _norm_v3_rel_path(path_str: str) -> str:
    """Normalize data/raw/... or data/packaged_min/... into matching relative paths."""
    rel = re.sub(r"^data/(raw|packaged_min)/", "", str(path_str).strip())
    return re.sub(r"[^A-Za-z0-9._/-]", "_", rel)


def _sanitize_filename(name: str) -> str:
    """Return filesystem-safe filename preserving extension."""
    stem = Path(name).stem
    ext = Path(name).suffix.lower()
    clean_stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("_") or "img"
    return f"{clean_stem}{ext}"


def crop_nonwhite_foreground(
    rgb_img: Union[Image.Image, np.ndarray],
    white_thresh: int = 235,
    pad_frac: float = 0.05,
) -> Union[Image.Image, np.ndarray]:
    """Crop image to tight bounding box of non-white pixels expanded by pad_frac.

    Non-white pixels satisfy (R < white_thresh) | (G < white_thresh) | (B < white_thresh).
    If non-white pixels cover < 1% of the image, return the original image unchanged.
    """
    is_pil = isinstance(rgb_img, Image.Image)
    pil_img = rgb_img.convert("RGB") if is_pil else Image.fromarray(np.asarray(rgb_img, dtype=np.uint8)).convert("RGB")
    arr = np.asarray(pil_img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return pil_img if is_pil else np.asarray(pil_img, dtype=np.uint8)

    h, w = arr.shape[:2]
    mask = (arr[:, :, 0] < white_thresh) | (arr[:, :, 1] < white_thresh) | (arr[:, :, 2] < white_thresh)
    if float(mask.mean()) < 0.01:
        return pil_img if is_pil else arr

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = int(round((y1 - y0) * pad_frac))
    pad_x = int(round((x1 - x0) * pad_frac))
    cy0 = max(0, y0 - pad_y)
    cy1 = min(h, y1 + pad_y)
    cx0 = max(0, x0 - pad_x)
    cx1 = min(w, x1 + pad_x)
    cropped = pil_img.crop((cx0, cy0, cx1, cy1))
    return cropped if is_pil else np.asarray(cropped, dtype=np.uint8)


@lru_cache(maxsize=4096)
def _cached_fg_gray_0(abs_path_str: str, white_thresh: int, pad_frac: float, size: int) -> np.ndarray:
    img = load_rgb_exif(Path(abs_path_str))
    fg = crop_nonwhite_foreground(img, white_thresh=white_thresh, pad_frac=pad_frac)
    assert isinstance(fg, Image.Image)
    resized = fg.resize((size, size), Image.Resampling.BILINEAR).convert("L")
    return np.asarray(resized, dtype=np.uint8)


@lru_cache(maxsize=4096)
def _cached_fg_gray_4rot(
    abs_path_str: str, white_thresh: int, pad_frac: float, size: int
) -> Tuple[np.ndarray, ...]:
    img = load_rgb_exif(Path(abs_path_str))
    fg = crop_nonwhite_foreground(img, white_thresh=white_thresh, pad_frac=pad_frac)
    assert isinstance(fg, Image.Image)
    out: List[np.ndarray] = []
    for deg in ROTATIONS:
        rot_img = fg if deg == 0 else fg.rotate(deg, expand=True)
        resized = rot_img.resize((size, size), Image.Resampling.BILINEAR).convert("L")
        out.append(np.asarray(resized, dtype=np.uint8))
    return tuple(out)


def compute_fg_best_rot_ssim(
    path_a: Path,
    path_b: Path,
    white_thresh: int = 235,
    pad_frac: float = 0.05,
    size: int = 256,
) -> Tuple[int, float]:
    """Compute max 256x256 grayscale SSIM across 4 rotations after foreground cropping."""
    gray_a = _cached_fg_gray_0(str(path_a), white_thresh, pad_frac, size)
    grays_b = _cached_fg_gray_4rot(str(path_b), white_thresh, pad_frac, size)
    best_deg = 0
    best_ssim = -1.0
    for deg, gray_b in zip(ROTATIONS, grays_b):
        score = float(structural_similarity(gray_a, gray_b, data_range=255))
        if score > best_ssim:
            best_ssim = score
            best_deg = deg
    return best_deg, best_ssim


def _fg_ssim_worker(
    task: Tuple[int, str, str, int, float, int]
) -> Tuple[int, int, float]:
    row_idx, abs_a, abs_b, white_thresh, pad_frac, ssim_size = task
    best_deg, best_ssim = compute_fg_best_rot_ssim(
        Path(abs_a),
        Path(abs_b),
        white_thresh=white_thresh,
        pad_frac=pad_frac,
        size=ssim_size,
    )
    return row_idx, best_deg, best_ssim


def _extract_approved_from_tars(raw_tars_dir: Path, extract_root: Path) -> Dict[str, Path]:
    """Extract only TRACK2_INGEST_MAP subfolders from raw_tars/*.tar into extract_root.

    If extract_root/<dataset_name> already exists with extracted folders (e.g., synthetic tests),
    also works seamlessly when raw_tars_dir contains unpacked dataset directories instead of .tar files.
    """
    needed_prefixes: Dict[str, List[str]] = defaultdict(list)
    for ds_name, sub in TRACK2_INGEST_MAP:
        needed_prefixes[ds_name].append(f"{ds_name}/{sub}/")

    ds_roots: Dict[str, Path] = {}
    extract_root.mkdir(parents=True, exist_ok=True)

    for ds_name in sorted(needed_prefixes.keys()):
        tar_path = raw_tars_dir / f"{ds_name}.tar"
        target_ds_dir = extract_root / ds_name
        if tar_path.exists():
            prefixes = tuple(needed_prefixes[ds_name])
            extracted_cnt = 0
            print(f"[build_v4] Extracting approved folders from {tar_path.name} -> {extract_root}...", flush=True)
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    norm_name = member.name.lstrip("./")
                    if not norm_name.startswith(prefixes):
                        continue
                    rel_parts = Path(norm_name).parts
                    if ".." in rel_parts:
                        continue
                    dest = extract_root / norm_name
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        src_f = tf.extractfile(member)
                        if src_f is not None:
                            with src_f, open(dest, "wb") as out_f:
                                out_f.write(src_f.read())
                    extracted_cnt += 1
            print(f"[build_v4]   {ds_name}.tar -> extracted {extracted_cnt:,} approved files", flush=True)
            ds_roots[ds_name] = target_ds_dir
        elif (raw_tars_dir / ds_name).is_dir():
            ds_roots[ds_name] = (raw_tars_dir / ds_name).resolve()
        elif target_ds_dir.is_dir():
            ds_roots[ds_name] = target_ds_dir.resolve()
        else:
            raise FileNotFoundError(
                f"Neither {tar_path} nor unpacked directory {raw_tars_dir / ds_name} found"
            )
    return ds_roots


def _build_ingestion_decisions_table(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Create v4_ingestion_decisions.csv covering all 35 audited subfolders (0 silent drops)."""
    validate_ingest_map_labels()
    rows: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()

    for _, r in inventory_df.iterrows():
        key = (str(r["dataset_name"]), str(r["subfolder"]))
        if key in seen_keys:
            raise AssertionError(f"Duplicate (dataset_name, subfolder) in inventory CSV: {key}")
        seen_keys.add(key)

        total_files = int(r["total_files"])
        readable_images = int(r["readable_images"])
        if key in TRACK2_INGEST_MAP:
            spec = TRACK2_INGEST_MAP[key]
            rows.append({
                "dataset_name": key[0],
                "subfolder": key[1],
                "decision": "INGEST",
                "reason_code": "CLEAN_OR_FG_VERIFIED",
                "target_label": spec["label"],
                "target_source_dataset": spec["source_dataset"],
                "inventory_files": total_files,
                "readable_images": readable_images,
                "notes": "Approved for V4 Track 2 ingestion after dedup filtering",
            })
        elif key in TRACK2_REJECT_REASONS:
            rej = TRACK2_REJECT_REASONS[key]
            rows.append({
                "dataset_name": key[0],
                "subfolder": key[1],
                "decision": "REJECT",
                "reason_code": rej["reason"],
                "target_label": "",
                "target_source_dataset": "",
                "inventory_files": total_files,
                "readable_images": readable_images,
                "notes": rej["notes"],
            })
        else:
            raise AssertionError(
                f"Unaccounted subfolder in inventory CSV: {key}. "
                f"Must be listed in TRACK2_INGEST_MAP or TRACK2_REJECT_REASONS."
            )

    decisions_df = pd.DataFrame(rows)
    n_ing = int((decisions_df["decision"] == "INGEST").sum())
    n_rej = int((decisions_df["decision"] == "REJECT").sum())
    assert n_ing + n_rej == len(inventory_df), (
        f"Decision count mismatch: {n_ing}+{n_rej} != {len(inventory_df)}"
    )
    return decisions_df


def _save_pair_contact_sheet(
    rows: pd.DataFrame,
    out_png: Path,
    title_mode: str,
    empty_message: str,
    max_pairs: int = 20,
    seed: int = 42,
    tile_w: int = 200,
    tile_h: int = 200,
) -> int:
    """Save side-by-side comparison contact sheet showing global_ssim, fg_ssim, hamming, labels."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if rows.empty:
        canvas = Image.new("RGB", (900, 120), (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 48), empty_message, fill=(240, 240, 240))
        canvas.save(out_png)
        return 0

    work = rows.copy()
    if title_mode == "confirmed":
        # Prioritize vs_existing and internal_cross_folder first
        prio = {"vs_existing": 0, "internal_cross_folder": 1, "internal_same_folder": 2}
        work["_prio"] = work["match_type"].map(lambda x: prio.get(str(x), 3))
        work = work.sample(frac=1.0, random_state=seed).sort_values("_prio", kind="mergesort")
    else:
        work = work.sample(frac=1.0, random_state=seed)

    sample = work.head(max_pairs).reset_index(drop=True)
    n_pairs = len(sample)
    cols = 4 if n_pairs >= 4 else max(1, n_pairs)
    n_rows = (n_pairs + cols - 1) // cols
    cell_w = tile_w * 2 + 12
    cell_h = tile_h + 62
    canvas = Image.new("RGB", (cols * cell_w + 16, n_rows * cell_h + 16), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)

    def _fit(p: Path) -> Image.Image:
        img = load_rgb_exif(p)
        return ImageOps.pad(img, (tile_w, tile_h), color=(255, 255, 255))

    def _short_lbl(val: str) -> str:
        parts = str(val).split("/")
        return "/".join(parts[-2:]) if len(parts) >= 2 else str(val)

    for idx, row in sample.iterrows():
        r_idx = idx // cols
        c_idx = idx % cols
        ox = 8 + c_idx * cell_w
        oy = 8 + r_idx * cell_h

        hdr1 = (
            f"{row['match_type']} | glob={float(row['max_ssim']):.3f} "
            f"fg={float(row['fg_ssim']):.3f} ham={int(row['min_hamming'])}"
        )[:52]
        hdr2 = f"A: {row['source_a']}:{_short_lbl(row['label_a'])}"[:52]
        hdr3 = f"B: {row['source_b']}:{_short_lbl(row['label_b'])}"[:52]
        hdr_col = (140, 240, 140) if title_mode == "confirmed" else (255, 195, 110)
        draw.text((ox + 2, oy + 2), hdr1, fill=hdr_col)
        draw.text((ox + 2, oy + 17), hdr2, fill=(230, 230, 230))
        draw.text((ox + 2, oy + 32), hdr3, fill=(210, 210, 210))

        try:
            ta = _fit(Path(str(row["abs_path_a"])))
            tb = _fit(Path(str(row["abs_path_b"])))
            canvas.paste(ta, (ox + 2, oy + 50))
            canvas.paste(tb, (ox + 6 + tile_w, oy + 50))
        except Exception as exc:
            draw.text((ox + 6, oy + 90), f"Err: {exc}"[:40], fill=(255, 100, 100))

    canvas.save(out_png)
    return n_pairs


def _resolve_t2_pair_abs_path(
    rel_path: str,
    source_name: str,
    ds_roots: Dict[str, Path],
    v3_root: Path,
    v3_rel_to_abs: Optional[Dict[str, Path]] = None,
) -> Path:
    if source_name in ds_roots:
        return ds_roots[source_name] / rel_path
    if v3_rel_to_abs and rel_path in v3_rel_to_abs:
        return v3_rel_to_abs[rel_path]
    cand = v3_root / rel_path
    if cand.exists():
        return cand
    stripped = re.sub(r"^data/packaged_min/", "", rel_path)
    return v3_root / stripped


def reverify_rice_rifat_fg_ssim(
    confirmed_df: pd.DataFrame,
    ds_roots: Dict[str, Path],
    v3_root: Path,
    v3_rel_to_abs: Dict[str, Path],
    output_dir: Path,
    white_thresh: int = 235,
    pad_frac: float = 0.05,
    ssim_threshold: float = 0.80,
    ssim_size: int = 256,
    workers: int = 4,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Re-verify candidate duplicate pairs for the 3 approved rice_rifat_full folders using fg SSIM."""
    rows_to_check: List[Dict[str, Any]] = []
    for _, r in confirmed_df.iterrows():
        mt = str(r["match_type"])
        sa = str(r["source_a"])
        la = str(r["label_a"])
        sb = str(r["source_b"])
        lb = str(r["label_b"])
        ka = (sa, la)
        kb = (sb, lb)

        if mt == "vs_existing":
            include = (ka in APPROVED_RICE_SUBFOLDERS) or (kb in APPROVED_RICE_SUBFOLDERS)
        elif mt in ("internal_same_folder", "internal_cross_folder"):
            include = (ka in APPROVED_RICE_SUBFOLDERS) and (kb in APPROVED_RICE_SUBFOLDERS)
        else:
            include = False

        if include:
            rows_to_check.append({
                "match_type": mt,
                "path_a": str(r["path_a"]),
                "label_a": la,
                "source_a": sa,
                "path_b": str(r["path_b"]),
                "label_b": lb,
                "source_b": sb,
                "min_hamming": int(r["min_hamming"]),
                "best_rot_deg": int(r["best_rot_deg"]),
                "max_ssim": float(r["max_ssim"]),
                "abs_path_a": str(_resolve_t2_pair_abs_path(str(r["path_a"]), sa, ds_roots, v3_root, v3_rel_to_abs)),
                "abs_path_b": str(_resolve_t2_pair_abs_path(str(r["path_b"]), sb, ds_roots, v3_root, v3_rel_to_abs)),
            })

    recheck_df = pd.DataFrame(rows_to_check)
    n_pairs = len(recheck_df)
    print(f"[build_v4] Re-verifying {n_pairs:,} approved rice_rifat_full pairs with foreground SSIM...", flush=True)

    fg_degs = [0] * n_pairs
    fg_scores = [0.0] * n_pairs
    if n_pairs > 0:
        tasks = [
            (i, row["abs_path_a"], row["abs_path_b"], white_thresh, pad_frac, ssim_size)
            for i, row in enumerate(rows_to_check)
        ]
        t0 = time.time()
        log_step = max(1, n_pairs // 10)
        if workers <= 1 or n_pairs < 64:
            for done_idx, (r_idx, b_deg, b_ssim) in enumerate(map(_fg_ssim_worker, tasks), start=1):
                fg_degs[r_idx] = b_deg
                fg_scores[r_idx] = b_ssim
                if done_idx % log_step == 0 or done_idx == n_pairs:
                    print(f"[build_v4]   FG-SSIM progress: {done_idx:,}/{n_pairs:,} ({time.time()-t0:.1f}s)", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for done_idx, (r_idx, b_deg, b_ssim) in enumerate(ex.map(_fg_ssim_worker, tasks, chunksize=32), start=1):
                    fg_degs[r_idx] = b_deg
                    fg_scores[r_idx] = b_ssim
                    if done_idx % log_step == 0 or done_idx == n_pairs:
                        print(f"[build_v4]   FG-SSIM progress: {done_idx:,}/{n_pairs:,} ({time.time()-t0:.1f}s)", flush=True)

        recheck_df["fg_rot_deg"] = fg_degs
        recheck_df["fg_ssim"] = [round(float(s), 6) for s in fg_scores]
        recheck_df["fg_confirmed"] = recheck_df["fg_ssim"] >= ssim_threshold
    else:
        recheck_df = pd.DataFrame(columns=[
            "match_type", "path_a", "label_a", "source_a", "path_b", "label_b", "source_b",
            "min_hamming", "best_rot_deg", "max_ssim", "abs_path_a", "abs_path_b",
            "fg_rot_deg", "fg_ssim", "fg_confirmed",
        ])

    confirmed_fg = recheck_df[recheck_df["fg_confirmed"]].copy()
    wb_false_pos = recheck_df[(recheck_df["max_ssim"] >= ssim_threshold) & (~recheck_df["fg_confirmed"])].copy()

    by_type: Dict[str, Dict[str, int]] = {}
    for mt in ("vs_existing", "internal_same_folder", "internal_cross_folder"):
        sub = recheck_df[recheck_df["match_type"] == mt]
        by_type[mt] = {
            "total_rechecked": int(len(sub)),
            "fg_confirmed": int(sub["fg_confirmed"].sum()) if len(sub) > 0 else 0,
            "wb_false_positives": int(((sub["max_ssim"] >= ssim_threshold) & (~sub["fg_confirmed"])).sum()) if len(sub) > 0 else 0,
        }

    confirmed_special = confirmed_fg[confirmed_fg["match_type"].isin(["vs_existing", "internal_cross_folder"])]
    special_list = [
        {
            "match_type": str(r["match_type"]),
            "path_a": str(r["path_a"]),
            "label_a": str(r["label_a"]),
            "source_a": str(r["source_a"]),
            "path_b": str(r["path_b"]),
            "label_b": str(r["label_b"]),
            "source_b": str(r["source_b"]),
            "min_hamming": int(r["min_hamming"]),
            "global_ssim": float(r["max_ssim"]),
            "fg_ssim": float(r["fg_ssim"]),
            "fg_rot_deg": int(r["fg_rot_deg"]),
        }
        for _, r in confirmed_special.iterrows()
    ]

    report = {
        "white_thresh": white_thresh,
        "pad_frac": pad_frac,
        "ssim_threshold": ssim_threshold,
        "total_pairs_rechecked": int(n_pairs),
        "fg_confirmed_total": int(len(confirmed_fg)),
        "wb_false_positives_total": int(len(wb_false_pos)),
        "by_match_type": by_type,
        "confirmed_vs_existing_and_cross_folder_pairs": special_list,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "rice_rifat_fg_dedup_report.json", "w") as f:
        json.dump(report, f, indent=2)

    _save_pair_contact_sheet(
        confirmed_fg,
        output_dir / "rice_rifat_fg_confirmed_20.png",
        title_mode="confirmed",
        empty_message="No foreground-confirmed duplicate pairs (fg_ssim >= 0.80).",
        max_pairs=20,
        seed=seed,
    )
    _save_pair_contact_sheet(
        wb_false_pos,
        output_dir / "rice_rifat_wb_false_pos_20.png",
        title_mode="false_pos",
        empty_message="No white-background false positive pairs.",
        max_pairs=20,
        seed=seed,
    )
    return recheck_df, report


def _load_clean_v3_dataframe(v3_packaged_csv: Path, v3_dedup_clusters_csv: Path, v3_root: Path) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    """Join splits_v3_packaged/all_images.csv with V3 L1b dedup_clusters.csv and drop 195 conflicting clusters."""
    pk_df = pd.read_csv(v3_packaged_csv)
    dc_df = pd.read_csv(v3_dedup_clusters_csv)
    if len(pk_df) != len(dc_df):
        raise AssertionError(f"V3 row count mismatch: packaged={len(pk_df)} vs dedup_clusters={len(dc_df)}")

    pk_norm = pk_df["path"].map(_norm_v3_rel_path)
    dc_norm = dc_df["path"].map(_norm_v3_rel_path)

    if pk_norm.nunique() != len(pk_df) or dc_norm.nunique() != len(dc_df):
        raise AssertionError("Non-unique normalized relative path in V3 CSVs!")

    dc_indexed = dc_df.copy()
    dc_indexed["_norm_rel"] = dc_norm
    pk_indexed = pk_df.copy()
    pk_indexed["_norm_rel"] = pk_norm

    merged = pk_indexed.merge(
        dc_indexed[["_norm_rel", "label", "source_dataset", "orig_folder", "orig_group_id", "dedup_cluster_id"]],
        on="_norm_rel",
        how="left",
        suffixes=("", "_dc"),
    )
    unmatched = int(merged["dedup_cluster_id"].isna().sum())
    assert unmatched == 0, f"Unmatched V3 rows between packaged CSV and dedup_clusters.csv: {unmatched}"
    assert (merged["label"].astype(str) == merged["label_dc"].astype(str)).all(), "Label mismatch in V3 join"
    assert (merged["source_dataset"].astype(str) == merged["source_dataset_dc"].astype(str)).all(), "Source mismatch in V3 join"

    v3_rel_to_abs: Dict[str, Path] = {}
    for p_str in pk_df["path"].astype(str):
        rel_stripped = re.sub(r"^data/packaged_min/", "", p_str)
        abs_p = v3_root / rel_stripped
        if not abs_p.exists():
            abs_alt = v3_root / p_str
            abs_p = abs_alt if abs_alt.exists() else abs_p
        v3_rel_to_abs[p_str] = abs_p

    # Drop V3 conflicting clusters (>1 label)
    lbl_counts = merged.groupby("dedup_cluster_id")["label"].nunique()
    conflict_cids = set(lbl_counts[lbl_counts > 1].index.tolist())
    clean_v3 = merged[~merged["dedup_cluster_id"].isin(conflict_cids)].copy().reset_index(drop=True)
    clean_v3["dedup_cluster_id"] = clean_v3["dedup_cluster_id"].astype(int)
    clean_v3["orig_group_id"] = clean_v3["orig_group_id"].astype(int)
    clean_v3["storage_root"] = "v3"
    print(
        f"[build_v4] V3 clean join: total={len(merged):,}, dropped_conflict_clusters={len(conflict_cids)} "
        f"({len(merged) - len(clean_v3):,} rows), clean_v3={len(clean_v3):,}",
        flush=True,
    )
    return clean_v3[[
        "path", "label", "source_dataset", "orig_folder", "orig_group_id", "dedup_cluster_id", "storage_root"
    ]], v3_rel_to_abs


def build_v4_dataset(
    v3_packaged_csv: Path,
    v3_dedup_clusters_csv: Path,
    v3_root: Path,
    t2_inventory_csv: Path,
    t2_confirmed_csv: Path,
    raw_tars_dir: Path,
    output_dir: Path,
    v4_tar_path: Optional[Path] = None,
    extract_dir: Optional[Path] = None,
    white_thresh: int = 235,
    pad_frac: float = 0.05,
    ssim_threshold: float = 0.80,
    ssim_size: int = 256,
    workers: int = 4,
    val_frac: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build complete V4 dataset archive, manifest, L6 source matrix, and L2 LOSO folds."""
    t_start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    if v4_tar_path is None:
        v4_tar_path = output_dir / "v4_additions.tar"
    if extract_dir is None:
        extract_dir = output_dir / "_tmp_extract"

    validate_ingest_map_labels()

    # 1. Ingestion decision table over all 35 audited subfolders
    inventory_df = pd.read_csv(t2_inventory_csv)
    decisions_df = _build_ingestion_decisions_table(inventory_df)
    decisions_csv = output_dir / "v4_ingestion_decisions.csv"
    decisions_df.to_csv(decisions_csv, index=False)

    # 2. Extract only the 10 approved subfolders from raw_tars/*.tar
    ds_roots = _extract_approved_from_tars(raw_tars_dir=raw_tars_dir, extract_root=extract_dir)

    # Collect all readable images from the 10 approved subfolders
    cand_records: List[Dict[str, Any]] = []
    cand_index_by_key: Dict[Tuple[str, str], int] = {}
    for (orig_ds, sub), spec in sorted(TRACK2_INGEST_MAP.items()):
        sub_dir = ds_roots[orig_ds] / sub
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Expected approved subfolder not found: {sub_dir}")
        files = sorted(
            p for p in sub_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for p in files:
            rel_path = str(p.relative_to(ds_roots[orig_ds])).replace("\\", "/")
            idx = len(cand_records)
            cand_records.append({
                "orig_dataset": orig_ds,
                "orig_subfolder": sub,
                "rel_path": rel_path,
                "abs_path": str(p.resolve()),
                "label": spec["label"],
                "source_dataset": spec["source_dataset"],
                "orig_folder": sub,
            })
            cand_index_by_key[(orig_ds, rel_path)] = idx

    print(f"[build_v4] Collected {len(cand_records):,} Track 2 images across {len(TRACK2_INGEST_MAP)} approved folders", flush=True)

    # 3. Clean V3 base
    clean_v3_df, v3_rel_to_abs = _load_clean_v3_dataframe(
        v3_packaged_csv=v3_packaged_csv,
        v3_dedup_clusters_csv=v3_dedup_clusters_csv,
        v3_root=v3_root,
    )

    # 4. Foreground-SSIM re-verification for the 3 approved rice_rifat_full folders
    t2_confirmed_df = pd.read_csv(t2_confirmed_csv)
    rice_recheck_df, rice_fg_report = reverify_rice_rifat_fg_ssim(
        confirmed_df=t2_confirmed_df,
        ds_roots=ds_roots,
        v3_root=v3_root,
        v3_rel_to_abs=v3_rel_to_abs,
        output_dir=output_dir,
        white_thresh=white_thresh,
        pad_frac=pad_frac,
        ssim_threshold=ssim_threshold,
        ssim_size=ssim_size,
        workers=workers,
        seed=seed,
    )

    # 5. Determine excluded candidates and internal same-folder unions
    dropped_indices: Set[int] = set()
    drop_reasons_by_idx: Dict[int, Set[str]] = defaultdict(set)
    same_folder_pairs_for_uf: List[Tuple[int, int]] = []

    # 5a. Sugarcane approved folders use global t2_confirmed_duplicates.csv
    approved_sc_keys = {k for k in TRACK2_INGEST_MAP if k[0] in ("sugarcane_7class", "sugarcane_assam")}
    for _, r in t2_confirmed_df.iterrows():
        mt = str(r["match_type"])
        sa, pa, la = str(r["source_a"]), str(r["path_a"]), str(r["label_a"])
        sb, pb, lb = str(r["source_b"]), str(r["path_b"]), str(r["label_b"])
        in_a = (sa, la) in approved_sc_keys and (sa, pa) in cand_index_by_key
        in_b = (sb, lb) in approved_sc_keys and (sb, pb) in cand_index_by_key

        if not (in_a or in_b):
            continue

        if mt == "vs_existing":
            if in_a:
                idx = cand_index_by_key[(sa, pa)]
                dropped_indices.add(idx)
                drop_reasons_by_idx[idx].add("vs_existing")
            if in_b:
                idx = cand_index_by_key[(sb, pb)]
                dropped_indices.add(idx)
                drop_reasons_by_idx[idx].add("vs_existing")
        elif mt in ("internal_cross_folder", "cross_new_dataset"):
            if in_a:
                idx = cand_index_by_key[(sa, pa)]
                dropped_indices.add(idx)
                drop_reasons_by_idx[idx].add(mt)
            if in_b:
                idx = cand_index_by_key[(sb, pb)]
                dropped_indices.add(idx)
                drop_reasons_by_idx[idx].add(mt)
        elif mt == "internal_same_folder":
            if in_a and in_b:
                same_folder_pairs_for_uf.append(
                    (cand_index_by_key[(sa, pa)], cand_index_by_key[(sb, pb)])
                )

    # 5b. Approved rice_rifat_full folders use foreground-SSIM-confirmed pairs (fg_ssim >= 0.80)
    if not rice_recheck_df.empty:
        fg_conf = rice_recheck_df[rice_recheck_df["fg_confirmed"]]
        for _, r in fg_conf.iterrows():
            mt = str(r["match_type"])
            sa, pa, la = str(r["source_a"]), str(r["path_a"]), str(r["label_a"])
            sb, pb, lb = str(r["source_b"]), str(r["path_b"]), str(r["label_b"])
            in_a = (sa, la) in APPROVED_RICE_SUBFOLDERS and (sa, pa) in cand_index_by_key
            in_b = (sb, lb) in APPROVED_RICE_SUBFOLDERS and (sb, pb) in cand_index_by_key
            if mt == "vs_existing":
                if in_a:
                    idx = cand_index_by_key[(sa, pa)]
                    dropped_indices.add(idx)
                    drop_reasons_by_idx[idx].add("fg_vs_existing")
                if in_b:
                    idx = cand_index_by_key[(sb, pb)]
                    dropped_indices.add(idx)
                    drop_reasons_by_idx[idx].add("fg_vs_existing")
            elif mt == "internal_cross_folder":
                if in_a:
                    idx = cand_index_by_key[(sa, pa)]
                    dropped_indices.add(idx)
                    drop_reasons_by_idx[idx].add("fg_internal_cross_folder")
                if in_b:
                    idx = cand_index_by_key[(sb, pb)]
                    dropped_indices.add(idx)
                    drop_reasons_by_idx[idx].add("fg_internal_cross_folder")
            elif mt == "internal_same_folder":
                if in_a and in_b:
                    same_folder_pairs_for_uf.append(
                        (cand_index_by_key[(sa, pa)], cand_index_by_key[(sb, pb)])
                    )

    # Build Track 2 Union-Find over retained candidates (same-folder duplicates share cluster ID)
    uf = UnionFind(len(cand_records))
    for i, j in same_folder_pairs_for_uf:
        if i not in dropped_indices and j not in dropped_indices:
            uf.union(i, j)

    # Archive retained clean Track 2 images to v4_additions.tar & verify readability with PIL.Image.verify()
    v4_tar_path.parent.mkdir(parents=True, exist_ok=True)
    max_v3_cid = int(clean_v3_df["dedup_cluster_id"].max()) if not clean_v3_df.empty else -1
    max_v3_gid = int(clean_v3_df["orig_group_id"].max()) if not clean_v3_df.empty else -1

    next_cid = max_v3_cid + 1
    next_gid = max_v3_gid + 1
    root_to_cid: Dict[int, int] = {}

    retained_t2_rows: List[Dict[str, Any]] = []
    dropped_summary: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "reasons": defaultdict(int), "paths": []})

    print(f"[build_v4] Verifying and archiving clean Track 2 images -> {v4_tar_path}...", flush=True)
    t2_tar_count = 0
    unreadable_retained = 0
    used_tar_paths: Set[str] = set()

    with tarfile.open(v4_tar_path, "w") as tf:
        for idx, rec in enumerate(cand_records):
            key = f"{rec['orig_dataset']}::{rec['orig_subfolder']}"
            if idx in dropped_indices:
                dropped_summary[key]["count"] += 1
                dropped_summary[key]["paths"].append(rec["rel_path"])
                for rsn in sorted(drop_reasons_by_idx[idx]):
                    dropped_summary[key]["reasons"][rsn] += 1
                continue

            abs_p = Path(rec["abs_path"])
            try:
                with Image.open(abs_p) as im:
                    im.verify()
            except Exception as exc:
                unreadable_retained += 1
                raise RuntimeError(f"Unreadable Track 2 image {abs_p}: {exc}")

            root = uf.find(idx)
            if root not in root_to_cid:
                root_to_cid[root] = next_cid
                next_cid += 1
            cid = root_to_cid[root]

            san_base = _sanitize_filename(abs_p.name)
            tar_rel = f"v4_additions/{rec['source_dataset']}/{rec['label']}/{t2_tar_count:06d}_{san_base}"
            assert tar_rel not in used_tar_paths, f"Duplicate tar member path: {tar_rel}"
            used_tar_paths.add(tar_rel)
            tf.add(abs_p, arcname=tar_rel)

            retained_t2_rows.append({
                "path": tar_rel,
                "label": rec["label"],
                "source_dataset": rec["source_dataset"],
                "orig_folder": rec["orig_folder"],
                "orig_group_id": next_gid,
                "dedup_cluster_id": cid,
                "storage_root": "v4_additions",
            })
            next_gid += 1
            t2_tar_count += 1

    t2_tar_bytes = int(v4_tar_path.stat().st_size)
    t2_clean_df = pd.DataFrame(retained_t2_rows)

    # Combine clean V3 + clean Track 2 into unified v4_all_images.csv
    v4_df = pd.concat([clean_v3_df, t2_clean_df], ignore_index=True)
    v4_df["cluster_size"] = v4_df.groupby("dedup_cluster_id")["dedup_cluster_id"].transform("count").astype(int)
    v4_df = v4_df[[
        "path", "label", "source_dataset", "orig_folder", "orig_group_id",
        "dedup_cluster_id", "cluster_size", "storage_root",
    ]]

    # Hard sanity assertions on v4_all_images.csv
    assert len(v4_df) == len(clean_v3_df) + len(t2_clean_df)
    assert int(v4_df["path"].nunique()) == len(v4_df), "Duplicate path detected in v4_all_images.csv!"
    lbl_per_cid = v4_df.groupby("dedup_cluster_id")["label"].nunique()
    conflict_count = int((lbl_per_cid > 1).sum())
    assert conflict_count == 0, f"Found {conflict_count} conflicting clusters (>1 label) in V4!"
    src_per_t2_cid = t2_clean_df.groupby("dedup_cluster_id")["source_dataset"].nunique() if not t2_clean_df.empty else pd.Series([], dtype=int)
    if not src_per_t2_cid.empty:
        assert int((src_per_t2_cid > 1).sum()) == 0, "Track 2 cluster spans >1 source_dataset!"

    v4_all_csv = output_dir / "v4_all_images.csv"
    v4_df.to_csv(v4_all_csv, index=False)

    # 6. L6 source matrix on V4
    matrix_df, bridge_df = build_source_matrix(clusters_df=v4_df, confirmed_df=None)
    v4_l6_csv = output_dir / "v4_l6_source_matrix.csv"
    matrix_df.to_csv(v4_l6_csv, index=False)
    print("\n=== V4 L6 SOURCE MATRIX ===", flush=True)
    print_source_matrix_report(matrix_df, bridge_df)

    # 7. L2 LOSO folds on V4 (runs all 5 hard isolation assertions)
    v4_folds_dir = output_dir / "v4_folds"
    loso_manifest = generate_loso_folds(
        clusters_csv=v4_all_csv,
        output_dir=v4_folds_dir,
        val_frac=val_frac,
        seed=seed,
        drop_label_conflicts=True,
    )

    # Extra explicit assertion: zero cross-source clusters in Track 2 additions & verify fold cluster isolation
    for rec in loso_manifest["folds"]:
        k = rec["fold"]
        tr_df = pd.read_csv(v4_folds_dir / f"fold_{k}" / "train.csv")
        va_df = pd.read_csv(v4_folds_dir / f"fold_{k}" / "val.csv")
        te_df = pd.read_csv(v4_folds_dir / f"fold_{k}" / "test_loso.csv")
        assert set(tr_df["dedup_cluster_id"]).isdisjoint(set(va_df["dedup_cluster_id"]))
        assert set(tr_df["dedup_cluster_id"]).isdisjoint(set(te_df["dedup_cluster_id"]))
        assert set(va_df["dedup_cluster_id"]).isdisjoint(set(te_df["dedup_cluster_id"]))

    per_addition_summary = []
    for (orig_ds, sub), spec in sorted(TRACK2_INGEST_MAP.items()):
        sub_raw = sum(1 for r in cand_records if r["orig_dataset"] == orig_ds and r["orig_subfolder"] == sub)
        sub_df = t2_clean_df[
            (t2_clean_df["source_dataset"] == spec["source_dataset"])
            & (t2_clean_df["orig_folder"] == sub)
        ] if not t2_clean_df.empty else pd.DataFrame()
        key = f"{orig_ds}::{sub}"
        d_info = dropped_summary.get(key, {"count": 0, "reasons": {}, "paths": []})
        per_addition_summary.append({
            "orig_dataset": orig_ds,
            "subfolder": sub,
            "target_label": spec["label"],
            "source_dataset": spec["source_dataset"],
            "raw_images": sub_raw,
            "dropped_images": int(d_info["count"]),
            "drop_reasons": dict(d_info["reasons"]),
            "retained_images": int(len(sub_df)),
            "retained_unique_clusters": int(sub_df["dedup_cluster_id"].nunique()) if not sub_df.empty else 0,
        })

    n_testable = int((matrix_df["loso_status"] == "LOSO_TESTABLE").sum())
    n_untested = int((matrix_df["loso_status"] == "UNTESTED").sum())

    summary = {
        "elapsed_seconds": round(time.time() - t_start, 2),
        "v3_clean_rows": int(len(clean_v3_df)),
        "v3_clean_clusters": int(clean_v3_df["dedup_cluster_id"].nunique()),
        "track2_candidate_rows_in_approved_folders": int(len(cand_records)),
        "track2_dropped_rows": int(len(dropped_indices)),
        "track2_retained_rows": int(len(t2_clean_df)),
        "track2_retained_clusters": int(t2_clean_df["dedup_cluster_id"].nunique()) if not t2_clean_df.empty else 0,
        "unreadable_retained_images": unreadable_retained,
        "v4_total_rows": int(len(v4_df)),
        "v4_total_clusters": int(v4_df["dedup_cluster_id"].nunique()),
        "v4_additions_tar_path": str(v4_tar_path),
        "v4_additions_tar_bytes": t2_tar_bytes,
        "v4_additions_tar_files": t2_tar_count,
        "ingestion_decisions_subfolders": int(len(decisions_df)),
        "ingested_subfolders": int((decisions_df["decision"] == "INGEST").sum()),
        "rejected_subfolders": int((decisions_df["decision"] == "REJECT").sum()),
        "rice_fg_ssim_summary": {
            k: v for k, v in rice_fg_report.items() if k != "confirmed_vs_existing_and_cross_folder_pairs"
        },
        "per_approved_folder_summary": per_addition_summary,
        "v4_l6_summary": {
            "total_classes": int(len(matrix_df)),
            "loso_testable_classes": n_testable,
            "untested_classes": n_untested,
            "sum_per_class_clusters": int(matrix_df["unique_clusters"].sum()),
        },
        "v4_loso_folds": {
            "num_folds": int(loso_manifest["num_folds"]),
            "conflicting_cluster_count": int(loso_manifest["conflicting_cluster_count"]),
            "expected_test_class_source_pairs": int(loso_manifest["expected_test_class_source_pairs"]),
            "folds": loso_manifest["folds"],
        },
    }
    summary_path = output_dir / "v4_build_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== V4 BUILD SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build V4 dataset archive, manifest, L6 matrix, and L2 LOSO folds.")
    parser.add_argument("--v3_packaged_csv", type=str, default=str(ROOT / "splits_v3_packaged" / "all_images.csv"))
    parser.add_argument("--v3_dedup_clusters_csv", type=str, default=str(ROOT / "artifacts" / "audit" / "loso" / "dedup_clusters.csv"))
    parser.add_argument("--v3_root", type=str, required=True)
    parser.add_argument("--t2_inventory_csv", type=str, default=str(ROOT / "artifacts" / "audit" / "track2" / "t2_folder_inventory.csv"))
    parser.add_argument("--t2_confirmed_csv", type=str, default=str(ROOT / "artifacts" / "audit" / "track2" / "t2_confirmed_duplicates.csv"))
    parser.add_argument("--raw_tars_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "artifacts" / "audit" / "track2_v4"))
    parser.add_argument("--v4_tar_path", type=str, default="")
    parser.add_argument("--extract_dir", type=str, default="")
    parser.add_argument("--white_thresh", type=int, default=235)
    parser.add_argument("--pad_frac", type=float, default=0.05)
    parser.add_argument("--ssim_threshold", type=float, default=0.80)
    parser.add_argument("--ssim_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    v4_tar = Path(args.v4_tar_path) if args.v4_tar_path else (out_dir / "v4_additions.tar")
    ext_dir = Path(args.extract_dir) if args.extract_dir else (out_dir / "_tmp_extract")

    build_v4_dataset(
        v3_packaged_csv=Path(args.v3_packaged_csv),
        v3_dedup_clusters_csv=Path(args.v3_dedup_clusters_csv),
        v3_root=Path(args.v3_root),
        t2_inventory_csv=Path(args.t2_inventory_csv),
        t2_confirmed_csv=Path(args.t2_confirmed_csv),
        raw_tars_dir=Path(args.raw_tars_dir),
        output_dir=out_dir,
        v4_tar_path=v4_tar,
        extract_dir=ext_dir,
        white_thresh=args.white_thresh,
        pad_frac=args.pad_frac,
        ssim_threshold=args.ssim_threshold,
        ssim_size=args.ssim_size,
        workers=args.workers,
        val_frac=args.val_frac,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
