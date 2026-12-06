#!/usr/bin/env python3
"""Generate 30-image cross-source E2 leaf mask verification sheets and 10-per-source benchmark stats.

Runs strictly on local `data/packaged_min/` images (deterministic seed=42, zero downloads).
Timing output is explicitly labelled MAC_CPU_ONLY_NOT_JETSON_NANO_AND_NOT_KAGGLE_T4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.train_config import IMAGE_SIZE
from train.leaf_mask import composite_leaf_on_background, segment_leaf_mask

PRIORITY_CLASSES: Sequence[str] = (
    "rice__bacterial_leaf_blight",
    "rice__brown_spot",
    "rice__blast",
    "rice__tungro",
    "sugarcane__red_rot",
    "sugarcane__rust",
    "sugarcane__mosaic",
    "sugarcane__dried_leaf",
    "wheat__brown_rust",
    "wheat__yellow_rust",
    "wheat__septoria",
    "wheat__powdery_mildew",
)


def _full_frame_resize_224(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Match build_e2_mask_cache full-frame resize (no center crop)."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def _resolve_local_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    cand = ROOT / p
    if cand.exists():
        return cand
    cand2 = ROOT / "data" / "packaged_min" / p
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"Cannot resolve local image path: {raw_path}")


def _select_30_diverse_rows(crop_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Select 30 diverse images spanning all local crop sources, prioritizing key disease classes."""
    sources = sorted(crop_df["source_dataset"].astype(str).unique().tolist())
    chosen_indices: List[int] = []
    used_idx = set()
    used_classes: Dict[str, int] = {}

    def _pick_from_source(src: str) -> Optional[int]:
        sub = crop_df[(crop_df["source_dataset"].astype(str) == src) & (~crop_df.index.isin(used_idx))]
        if sub.empty:
            return None
        # Prefer priority classes that have fewer picks so far
        prio_sub = sub[sub["label"].isin(PRIORITY_CLASSES)]
        cand_df = prio_sub if not prio_sub.empty else sub
        # Pick label with lowest count in used_classes for maximum diversity
        cand_df = cand_df.copy()
        cand_df["_prio_score"] = [
            (used_classes.get(str(lbl), 0), 0 if str(lbl) in PRIORITY_CLASSES else 1)
            for lbl in cand_df["label"].astype(str)
        ]
        min_score = cand_df["_prio_score"].min()
        top_cands = cand_df[cand_df["_prio_score"] == min_score]
        pick_pos = int(rng.integers(0, len(top_cands)))
        return int(top_cands.index[pick_pos])

    # Round 1 & 2: 2 per source across all crop sources
    for _round in range(2):
        for src in sources:
            if len(chosen_indices) >= 30:
                break
            idx = _pick_from_source(src)
            if idx is not None:
                chosen_indices.append(idx)
                used_idx.add(idx)
                lbl = str(crop_df.loc[idx, "label"])
                used_classes[lbl] = used_classes.get(lbl, 0) + 1

    # Round 3: fill up to 30 from highest-volume priority-disease sources
    for src in sorted(sources, key=lambda s: -len(crop_df[crop_df["source_dataset"] == s])):
        if len(chosen_indices) >= 30:
            break
        idx = _pick_from_source(src)
        if idx is not None:
            chosen_indices.append(idx)
            used_idx.add(idx)
            lbl = str(crop_df.loc[idx, "label"])
            used_classes[lbl] = used_classes.get(lbl, 0) + 1

    return crop_df.loc[chosen_indices].reset_index(drop=True)


def _render_mask_overlay(rgb: np.ndarray, mask_uint8: np.ndarray) -> np.ndarray:
    """Green tint on foreground + bright yellow contour along mask boundary."""
    out = rgb.astype(np.float32).copy()
    fg = mask_uint8 > 0
    bg = ~fg
    # Dim background slightly and add subtle green tint to foreground
    out[bg] = out[bg] * 0.35
    out[fg] = np.clip(out[fg] * 0.85 + np.array([0.0, 42.0, 0.0], dtype=np.float32), 0.0, 255.0)
    res = out.astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(res, contours, -1, (255, 225, 0), 2)
    return res


def _render_sheet(rows_data: List[Dict[str, Any]], out_path: Path) -> None:
    """Render 15 rows x 4 columns (Original | Mask Overlay | Foreground Only | Random-BG Composite)."""
    tile = 224
    pad = 8
    header_h = 26
    row_h = header_h + tile + pad
    col_w = tile + pad
    top_banner = 34
    canvas_w = pad + 4 * col_w
    canvas_h = top_banner + len(rows_data) * row_h + pad

    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
    col_titles = ["Original (224x224)", "Mask Overlay", "Foreground Only", "Random-BG Composite"]
    for c_i, title in enumerate(col_titles):
        cx = pad + c_i * col_w + 6
        cv2.putText(canvas, title, (cx, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)

    for r_i, item in enumerate(rows_data):
        y0 = top_banner + r_i * row_h
        status = "usable" if item["usable_for_composite"] else f"skip:{item['skip_reason']}"
        hdr = (
            f"#{item['index']:02d} {item['source_dataset']} | {item['label']} | "
            f"{item['method']} | fg={item['fg_fraction'] * 100:.1f}% | {status} | {item['bg_mode']}"
        )
        cv2.putText(canvas, hdr, (pad + 2, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 235, 160), 1, cv2.LINE_AA)

        tiles = [item["orig"], item["overlay"], item["fg_only"], item["composite"]]
        ty = y0 + header_h
        for c_i, t_rgb in enumerate(tiles):
            tx = pad + c_i * col_w
            canvas[ty : ty + tile, tx : tx + tile] = t_rgb

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError(f"Failed to write sheet PNG: {out_path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Verify E2 leaf masks on local packaged_min dataset.")
    parser.add_argument("--all_csv", type=str, default="data/packaged_min/splits_v3/all_images.csv")
    parser.add_argument("--train_csv", type=str, default="data/packaged_min/splits_v3/train.csv")
    parser.add_argument("--output_dir", type=str, default="artifacts/audit/track3/e2_masks")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    all_df = pd.read_csv(_resolve_local_path(args.all_csv))
    train_df = pd.read_csv(_resolve_local_path(args.train_csv))

    crop_df = all_df[all_df["label"].astype(str) != "not_crop"].reset_index(drop=True)
    bg_pool_paths = [
        _resolve_local_path(p)
        for p in train_df.loc[train_df["label"].astype(str) == "not_crop", "path"].astype(str).tolist()
    ]
    if not bg_pool_paths:
        raise RuntimeError("No not_crop images found in splits_v3/train.csv")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Select & process 30 diverse images across all crop sources
    sel30 = _select_30_diverse_rows(crop_df, rng=rng)
    manifest_rows: List[Dict[str, Any]] = []
    sheet_items: List[Dict[str, Any]] = []

    for i, row in sel30.iterrows():
        abs_p = _resolve_local_path(str(row["path"]))
        bgr = cv2.imread(str(abs_p))
        if bgr is None:
            raise RuntimeError(f"Unreadable image: {abs_p}")
        rgb_224 = _full_frame_resize_224(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        mask_u8, meta = segment_leaf_mask(rgb_224)
        comp_rgb, bg_mode = composite_leaf_on_background(
            rgb_uint8=rgb_224,
            mask_uint8=mask_u8,
            rng=rng,
            bg_pool_paths=bg_pool_paths,
        )

        overlay = _render_mask_overlay(rgb_224, mask_u8)
        fg_only = np.zeros_like(rgb_224)
        fg_only[mask_u8 > 0] = rgb_224[mask_u8 > 0]

        rec = {
            "index": i + 1,
            "path": str(row["path"]),
            "source_dataset": str(row["source_dataset"]),
            "label": str(row["label"]),
            "method": meta["method"],
            "border_uniform_frac": meta["border_uniform_frac"],
            "fg_fraction": meta["fg_fraction"],
            "usable_for_composite": meta["usable_for_composite"],
            "skip_reason": meta["skip_reason"] if meta["skip_reason"] is not None else "",
            "bg_mode": bg_mode,
        }
        manifest_rows.append(rec)
        sheet_items.append({
            **rec,
            "orig": rgb_224,
            "overlay": overlay,
            "fg_only": fg_only,
            "composite": comp_rgb,
        })

    _render_sheet(sheet_items[:15], out_dir / "e2_30_masks_part1.png")
    _render_sheet(sheet_items[15:30], out_dir / "e2_30_masks_part2.png")
    fix_indices = [0, 8, 11, 12, 24]  # 1-based rows #1, #9, #12, #13, #25
    fix_items = [sheet_items[idx] for idx in fix_indices if idx < len(sheet_items)]
    _render_sheet(fix_items, out_dir / "e2_fix_check_5rows.png")
    pd.DataFrame(manifest_rows).to_csv(out_dir / "e2_30_masks_manifest.csv", index=False)

    # 2. Larger stratified benchmark: 10 images per crop source
    sources = sorted(crop_df["source_dataset"].astype(str).unique().tolist())
    per_source_stats: Dict[str, Any] = {}
    all_fg_fracs: List[float] = []
    all_usable: List[bool] = []
    total_methods: Dict[str, int] = {"studio_lab": 0, "field_grabcut": 0, "field_fallback": 0}
    skip_reasons: Dict[str, int] = {
        "fg_too_small": 0,
        "fg_too_large": 0,
        "full_frame_perim": 0,
        "interior_lesion_channel": 0,
    }
    total_ms = 0.0
    total_imgs = 0

    for src in sources:
        sub = crop_df[crop_df["source_dataset"].astype(str) == src]
        n_pick = min(10, len(sub))
        pick_pos = rng.choice(len(sub), size=n_pick, replace=False)
        sample_df = sub.iloc[pick_pos]

        m_counts = {"studio_lab": 0, "field_grabcut": 0, "field_fallback": 0}
        fg_list: List[float] = []
        usable_cnt = 0
        src_ms = 0.0

        for _, r in sample_df.iterrows():
            bgr = cv2.imread(str(_resolve_local_path(str(r["path"]))))
            rgb_224 = _full_frame_resize_224(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            _, m = segment_leaf_mask(rgb_224)
            src_ms += (time.perf_counter() - t0) * 1000.0

            meth = m["method"]
            m_counts[meth] = m_counts.get(meth, 0) + 1
            total_methods[meth] = total_methods.get(meth, 0) + 1
            fg_list.append(float(m["fg_fraction"]))
            all_fg_fracs.append(float(m["fg_fraction"]))
            if m["usable_for_composite"]:
                usable_cnt += 1
            else:
                sr = str(m["skip_reason"])
                skip_reasons[sr] = skip_reasons.get(sr, 0) + 1
            all_usable.append(bool(m["usable_for_composite"]))

        total_ms += src_ms
        total_imgs += n_pick
        per_source_stats[src] = {
            "n_images": n_pick,
            "methods": m_counts,
            "usable_count": usable_cnt,
            "usable_rate": round(usable_cnt / max(1, n_pick), 4),
            "mean_fg_fraction": round(float(np.mean(fg_list)), 4),
            "median_fg_fraction": round(float(statistics.median(fg_list)), 4),
            "ms_per_image": round(src_ms / max(1, n_pick), 3),
        }

    stats_payload = {
        "seed": args.seed,
        "n_crop_sources": len(sources),
        "total_benchmark_images": total_imgs,
        "timing_label": "MAC_CPU_ONLY_NOT_JETSON_NANO_AND_NOT_KAGGLE_T4",
        "overall": {
            "methods": total_methods,
            "skip_reasons": skip_reasons,
            "usable_count": int(sum(all_usable)),
            "usable_rate": round(float(np.mean(all_usable)), 4),
            "mean_fg_fraction": round(float(np.mean(all_fg_fracs)), 4),
            "median_fg_fraction": round(float(statistics.median(all_fg_fracs)), 4),
            "ms_per_image": round(total_ms / max(1, total_imgs), 3),
        },
        "per_source": per_source_stats,
    }
    with open(out_dir / "e2_mask_stats.json", "w") as fp:
        json.dump(stats_payload, fp, indent=2)

    print(f"[verify_e2_masks] Saved 30-image sheets + manifest + {total_imgs}-image stats -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
