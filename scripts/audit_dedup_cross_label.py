#!/usr/bin/env python3
"""Cross-label 4-orientation pHash + SSIM >= 0.80 deduplication audit (L1b).

Operates on splits_v3/all_images.csv across all labels and all source datasets:
1. Loads every image with EXIF orientation normalization (ImageOps.exif_transpose).
2. Computes 64-bit pHash (hash_size=8) at 0, 90, 180, 270 degrees.
3. Finds all candidate pairs (i < j) with min_hamming <= 6 via vectorized uint64 XOR.
4. Verifies candidate pairs using 256x256 grayscale SSIM across 4 orientations of B,
   confirming duplicates with max_ssim >= 0.80.
5. Builds deterministic Union-Find connected components and writes:
   - confirmed_duplicates.csv
   - dedup_clusters.csv
   - duplicate_contact_sheet_40.png
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ROTATIONS: Tuple[int, ...] = (0, 90, 180, 270)


def resolve_image_path(path_str: str, root_dir: Path = ROOT) -> Path:
    """Resolve a manifest image path against root_dir unless already absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else root_dir / p


def load_rgb_exif(abs_path: Path) -> Image.Image:
    """Load an image with EXIF orientation applied and convert to RGB."""
    with Image.open(abs_path) as raw_img:
        transposed = ImageOps.exif_transpose(raw_img)
        img = transposed if transposed is not None else raw_img
        return img.convert("RGB")


def _phash_uint64(img: Image.Image) -> int:
    ph = imagehash.phash(img, hash_size=8)
    return int.from_bytes(np.packbits(ph.hash.flatten()).tobytes(), "big")


def compute_4rot_phash_single(abs_path_str: str) -> Optional[Tuple[int, int, int, int]]:
    """Compute 64-bit pHashes at 0, 90, 180, and 270 degrees for one image."""
    abs_path = Path(abs_path_str)
    if not abs_path.exists():
        return None
    try:
        img = load_rgb_exif(abs_path)
        h0 = _phash_uint64(img)
        h90 = _phash_uint64(img.rotate(90, expand=True))
        h180 = _phash_uint64(img.rotate(180, expand=True))
        h270 = _phash_uint64(img.rotate(270, expand=True))
        return (h0, h90, h180, h270)
    except Exception:
        return None


def compute_4rot_phashes(
    paths: Sequence[str],
    root_dir: Path = ROOT,
    workers: int = 8,
    log_every: int = 5000,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Compute 4-orientation pHashes for all paths using multiprocessing."""
    n_total = len(paths)
    abs_paths = [str(resolve_image_path(p, root_dir)) for p in paths]
    hashes = np.zeros((n_total, 4), dtype=np.uint64)
    valid_mask = np.zeros(n_total, dtype=bool)
    unreadable: List[str] = []

    t0 = time.time()
    print(f"[dedup_audit] Computing 4-orientation pHashes for {n_total:,} images (workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(compute_4rot_phash_single, abs_paths, chunksize=200)):
            if res is None:
                unreadable.append(paths[idx])
            else:
                hashes[idx] = res
                valid_mask[idx] = True
            done = idx + 1
            if done % log_every == 0 or done == n_total:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                print(
                    f"[dedup_audit]   pHash progress: {done:,}/{n_total:,} "
                    f"({done / n_total * 100:.1f}%, {rate:.0f} imgs/s, unreadable={len(unreadable)})",
                    flush=True,
                )

    return hashes, valid_mask, unreadable


def find_phash_candidates(
    hashes: np.ndarray,
    valid_mask: np.ndarray,
    threshold: int = 6,
    batch_size: int = 256,
) -> List[Tuple[int, int, int]]:
    """Find all pairs (i < j) with min 4-orientation Hamming distance <= threshold."""
    valid_indices = np.flatnonzero(valid_mask)
    n_valid = len(valid_indices)
    if n_valid < 2:
        return []

    h_valid = hashes[valid_indices]
    candidates: List[Tuple[int, int, int]] = []
    t0 = time.time()
    n_batches = (n_valid + batch_size - 1) // batch_size

    print(
        f"[dedup_audit] Vectorized 4x4 pHash candidate search across {n_valid:,} valid images "
        f"(threshold <= {threshold}, batches={n_batches})...",
        flush=True,
    )

    for b_idx, start in enumerate(range(0, n_valid - 1, batch_size)):
        end = min(start + batch_size, n_valid - 1)
        bsz = end - start
        tail_start = start + 1
        tail_len = n_valid - tail_start

        min_dist = np.full((bsz, tail_len), 65, dtype=np.uint8)
        block_a = h_valid[start:end]
        block_b = h_valid[tail_start:]

        for r_a in range(4):
            a_col = block_a[:, r_a : r_a + 1]
            for r_b in range(4):
                dist = np.bitwise_count(a_col ^ block_b[None, :, r_b])
                np.minimum(min_dist, dist, out=min_dist)

        # Keep strictly upper triangle: j_abs > i_abs <=> tail_rel >= row_local
        upper_mask = np.arange(tail_len)[None, :] >= np.arange(bsz)[:, None]
        hit_mask = (min_dist <= threshold) & upper_mask

        if np.any(hit_mask):
            hit_r, hit_c = np.where(hit_mask)
            for r, c in zip(hit_r.tolist(), hit_c.tolist()):
                idx_a = int(valid_indices[start + r])
                idx_b = int(valid_indices[tail_start + c])
                candidates.append((idx_a, idx_b, int(min_dist[r, c])))

        if (b_idx + 1) % max(1, n_batches // 10) == 0 or (end == n_valid - 1):
            elapsed = time.time() - t0
            print(
                f"[dedup_audit]   Candidate search batch {b_idx + 1}/{n_batches} "
                f"({end:,}/{n_valid:,} rows, candidates_so_far={len(candidates):,}, {elapsed:.1f}s)",
                flush=True,
            )

    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates


@lru_cache(maxsize=2048)
def _cached_gray_0(abs_path_str: str, size: int) -> np.ndarray:
    img = load_rgb_exif(Path(abs_path_str))
    resized = img.resize((size, size), Image.Resampling.BILINEAR).convert("L")
    return np.asarray(resized, dtype=np.uint8)


@lru_cache(maxsize=2048)
def _cached_gray_4rot(abs_path_str: str, size: int) -> Tuple[np.ndarray, ...]:
    img = load_rgb_exif(Path(abs_path_str))
    out: List[np.ndarray] = []
    for deg in ROTATIONS:
        rot_img = img if deg == 0 else img.rotate(deg, expand=True)
        resized = rot_img.resize((size, size), Image.Resampling.BILINEAR).convert("L")
        out.append(np.asarray(resized, dtype=np.uint8))
    return tuple(out)


def compute_best_rot_ssim(
    path_a: Path,
    path_b: Path,
    size: int = 256,
) -> Tuple[int, float]:
    """Compute max grayscale SSIM at 256x256 across 4 rotations of path_b vs path_a."""
    gray_a = _cached_gray_0(str(path_a), size)
    grays_b = _cached_gray_4rot(str(path_b), size)
    best_deg = 0
    best_ssim = -1.0
    for deg, gray_b in zip(ROTATIONS, grays_b):
        score = float(structural_similarity(gray_a, gray_b, data_range=255))
        if score > best_ssim:
            best_ssim = score
            best_deg = deg
    return best_deg, best_ssim


def _ssim_worker(task: Tuple[int, int, int, str, str, int]) -> Tuple[int, int, int, int, float]:
    idx_a, idx_b, min_hamming, abs_a, abs_b, ssim_size = task
    best_deg, max_ssim = compute_best_rot_ssim(Path(abs_a), Path(abs_b), size=ssim_size)
    return idx_a, idx_b, min_hamming, best_deg, max_ssim


def verify_candidates_ssim(
    candidates: Sequence[Tuple[int, int, int]],
    paths: Sequence[str],
    root_dir: Path = ROOT,
    ssim_threshold: float = 0.80,
    ssim_size: int = 256,
    workers: int = 8,
) -> List[Tuple[int, int, int, int, float]]:
    """Verify candidate pairs with 4-orientation 256x256 grayscale SSIM >= ssim_threshold."""
    n_cand = len(candidates)
    if n_cand == 0:
        return []

    abs_paths = [str(resolve_image_path(p, root_dir)) for p in paths]
    tasks = [
        (idx_a, idx_b, min_ham, abs_paths[idx_a], abs_paths[idx_b], ssim_size)
        for idx_a, idx_b, min_ham in candidates
    ]

    confirmed: List[Tuple[int, int, int, int, float]] = []
    t0 = time.time()
    log_step = max(1, n_cand // 10)
    print(
        f"[dedup_audit] Verifying {n_cand:,} candidate pairs with {ssim_size}x{ssim_size} 4-rot SSIM "
        f"(threshold >= {ssim_threshold:.2f}, workers={workers})...",
        flush=True,
    )

    if workers <= 1 or n_cand < 64:
        iterator = map(_ssim_worker, tasks)
        for done_idx, (idx_a, idx_b, min_ham, best_deg, max_ssim) in enumerate(iterator, start=1):
            if max_ssim >= ssim_threshold:
                confirmed.append((idx_a, idx_b, min_ham, best_deg, max_ssim))
            if done_idx % log_step == 0 or done_idx == n_cand:
                elapsed = time.time() - t0
                print(
                    f"[dedup_audit]   SSIM progress: {done_idx:,}/{n_cand:,} "
                    f"({done_idx / n_cand * 100:.1f}%, confirmed={len(confirmed):,}, {elapsed:.1f}s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for done_idx, (idx_a, idx_b, min_ham, best_deg, max_ssim) in enumerate(
                ex.map(_ssim_worker, tasks, chunksize=64), start=1
            ):
                if max_ssim >= ssim_threshold:
                    confirmed.append((idx_a, idx_b, min_ham, best_deg, max_ssim))
                if done_idx % log_step == 0 or done_idx == n_cand:
                    elapsed = time.time() - t0
                    print(
                        f"[dedup_audit]   SSIM progress: {done_idx:,}/{n_cand:,} "
                        f"({done_idx / n_cand * 100:.1f}%, confirmed={len(confirmed):,}, {elapsed:.1f}s)",
                        flush=True,
                    )

    confirmed.sort(key=lambda x: (x[0], x[1]))
    return confirmed


class UnionFind:
    """Disjoint-set structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def build_dedup_clusters(
    n_items: int,
    confirmed_pairs: Sequence[Tuple[int, int]],
) -> Tuple[List[int], List[int]]:
    """Build deterministic cluster IDs and sizes from confirmed duplicate pairs."""
    uf = UnionFind(n_items)
    for idx_a, idx_b in confirmed_pairs:
        uf.union(idx_a, idx_b)

    root_to_cid: Dict[int, int] = {}
    cluster_ids: List[int] = []
    counts: Dict[int, int] = {}

    for i in range(n_items):
        root = uf.find(i)
        cid = root_to_cid.get(root)
        if cid is None:
            cid = len(root_to_cid)
            root_to_cid[root] = cid
        cluster_ids.append(cid)
        counts[cid] = counts.get(cid, 0) + 1

    cluster_sizes = [counts[cid] for cid in cluster_ids]
    return cluster_ids, cluster_sizes


def save_contact_sheet(
    confirmed_df: pd.DataFrame,
    output_png: Path,
    root_dir: Path = ROOT,
    max_pairs: int = 40,
    seed: int = 42,
) -> Path:
    """Render up to max_pairs random confirmed duplicate pairs side-by-side."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    if confirmed_df.empty:
        sheet = Image.new("RGB", (600, 120), color=(24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 48), "No confirmed duplicate pairs found.", fill=(230, 230, 230))
        sheet.save(str(output_png))
        return output_png

    n_sample = min(max_pairs, len(confirmed_df))
    sample_df = confirmed_df.sample(n=n_sample, random_state=seed).reset_index(drop=True)

    cols = 2 if n_sample <= 8 else 4
    rows = (n_sample + cols - 1) // cols
    thumb = 170
    header_h = 54
    pad = 10
    gap = 8
    cell_w = pad * 2 + thumb * 2 + gap
    cell_h = header_h + thumb + pad

    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), color=(24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    for idx, row in sample_df.iterrows():
        c = idx % cols
        r = idx // cols
        x0 = c * cell_w
        y0 = r * cell_h

        # Subtle cell border
        draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(60, 60, 60), width=1)

        line1 = f"SSIM={row['max_ssim']:.3f} | Ham={int(row['min_hamming'])} | rot={int(row['best_rot_deg'])}deg"
        line2 = f"{row['label_a']} vs {row['label_b']}"
        line3 = f"{row['source_a']} vs {row['source_b']}"

        lbl_color = (255, 110, 110) if bool(row["is_cross_label"]) else (160, 235, 160)
        src_color = (255, 200, 100) if bool(row["is_cross_source"]) else (190, 205, 225)

        draw.text((x0 + pad, y0 + 6), line1[:48], fill=(235, 235, 235))
        draw.text((x0 + pad, y0 + 21), line2[:48], fill=lbl_color)
        draw.text((x0 + pad, y0 + 36), line3[:48], fill=src_color)

        try:
            img_a = load_rgb_exif(resolve_image_path(row["path_a"], root_dir)).resize((thumb, thumb), Image.Resampling.BILINEAR)
            img_b = load_rgb_exif(resolve_image_path(row["path_b"], root_dir)).resize((thumb, thumb), Image.Resampling.BILINEAR)
            sheet.paste(img_a, (x0 + pad, y0 + header_h))
            sheet.paste(img_b, (x0 + pad + thumb + gap, y0 + header_h))
        except Exception as exc:
            draw.text((x0 + pad, y0 + header_h + 20), f"Load error: {exc}", fill=(255, 90, 90))

    sheet.save(str(output_png))
    return output_png


def run_audit(
    manifest_path: Path,
    output_dir: Path,
    root_dir: Path = ROOT,
    hamming_threshold: int = 6,
    ssim_threshold: float = 0.80,
    ssim_size: int = 256,
    workers: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
    """Run the full 4-orientation pHash + SSIM cross-label deduplication audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_path)
    required_cols = {"path", "label", "source_dataset", "orig_folder", "group_id"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Manifest {manifest_path} missing required columns: {sorted(missing_cols)}")

    paths = df["path"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()
    sources = df["source_dataset"].astype(str).tolist()
    orig_folders = df["orig_folder"].astype(str).tolist()
    orig_group_ids = df["group_id"].tolist()

    hashes, valid_mask, unreadable = compute_4rot_phashes(
        paths=paths,
        root_dir=root_dir,
        workers=workers,
    )
    candidates = find_phash_candidates(
        hashes=hashes,
        valid_mask=valid_mask,
        threshold=hamming_threshold,
    )
    confirmed = verify_candidates_ssim(
        candidates=candidates,
        paths=paths,
        root_dir=root_dir,
        ssim_threshold=ssim_threshold,
        ssim_size=ssim_size,
        workers=workers,
    )

    confirmed_rows = []
    for idx_a, idx_b, min_ham, best_deg, max_ssim in confirmed:
        lbl_a, lbl_b = labels[idx_a], labels[idx_b]
        src_a, src_b = sources[idx_a], sources[idx_b]
        confirmed_rows.append({
            "path_a": paths[idx_a],
            "label_a": lbl_a,
            "source_a": src_a,
            "path_b": paths[idx_b],
            "label_b": lbl_b,
            "source_b": src_b,
            "min_hamming": int(min_ham),
            "best_rot_deg": int(best_deg),
            "max_ssim": round(float(max_ssim), 6),
            "is_cross_label": bool(lbl_a != lbl_b),
            "is_cross_source": bool(src_a != src_b),
        })

    confirmed_cols = [
        "path_a", "label_a", "source_a",
        "path_b", "label_b", "source_b",
        "min_hamming", "best_rot_deg", "max_ssim",
        "is_cross_label", "is_cross_source",
    ]
    confirmed_df = pd.DataFrame(confirmed_rows, columns=confirmed_cols)
    confirmed_csv = output_dir / "confirmed_duplicates.csv"
    confirmed_df.to_csv(confirmed_csv, index=False)

    cluster_ids, cluster_sizes = build_dedup_clusters(
        n_items=len(df),
        confirmed_pairs=[(c[0], c[1]) for c in confirmed],
    )
    clusters_df = pd.DataFrame({
        "path": paths,
        "label": labels,
        "source_dataset": sources,
        "orig_folder": orig_folders,
        "orig_group_id": orig_group_ids,
        "dedup_cluster_id": cluster_ids,
        "cluster_size": cluster_sizes,
    })
    clusters_csv = output_dir / "dedup_clusters.csv"
    clusters_df.to_csv(clusters_csv, index=False)

    contact_png = output_dir / "duplicate_contact_sheet_40.png"
    save_contact_sheet(
        confirmed_df=confirmed_df,
        output_png=contact_png,
        root_dir=root_dir,
        max_pairs=40,
        seed=seed,
    )

    n_clusters = int(clusters_df["dedup_cluster_id"].nunique())
    cluster_size_series = clusters_df.groupby("dedup_cluster_id")["cluster_size"].first()
    n_multi_clusters = int((cluster_size_series >= 2).sum())
    n_cross_label = int(confirmed_df["is_cross_label"].sum()) if not confirmed_df.empty else 0
    n_cross_source = int(confirmed_df["is_cross_source"].sum()) if not confirmed_df.empty else 0

    print("\n=== L1b CROSS-LABEL 4-ORIENTATION DEDUP SUMMARY ===", flush=True)
    print(f"Total images processed         : {len(df):,}", flush=True)
    print(f"Unreadable images              : {len(unreadable):,}", flush=True)
    if unreadable:
        for bad_path in unreadable:
            print(f"  UNREADABLE: {bad_path}", flush=True)
    print(f"Candidate pHash pairs (<= {hamming_threshold})   : {len(candidates):,}", flush=True)
    print(f"SSIM-confirmed duplicate pairs : {len(confirmed_df):,}", flush=True)
    print(f"Cross-label confirmed pairs    : {n_cross_label:,}", flush=True)
    print(f"Cross-source confirmed pairs   : {n_cross_source:,}", flush=True)
    print(f"Total clusters                 : {n_clusters:,}", flush=True)
    print(f"Clusters with size >= 2        : {n_multi_clusters:,}", flush=True)
    print(f"Saved confirmed duplicates CSV : {confirmed_csv}", flush=True)
    print(f"Saved dedup clusters CSV       : {clusters_csv}", flush=True)
    print(f"Saved contact sheet PNG        : {contact_png}", flush=True)

    if n_cross_label > 0:
        print("\n=== TOP 15 CROSS-LABEL CONFIRMED PAIRS ===", flush=True)
        top_cl = (
            confirmed_df[confirmed_df["is_cross_label"]]
            .sort_values(by=["max_ssim", "min_hamming"], ascending=[False, True])
            .head(15)
        )
        for rank, (_, r) in enumerate(top_cl.iterrows(), start=1):
            print(
                f"  {rank:2d}. SSIM={r['max_ssim']:.4f} Ham={int(r['min_hamming'])} rot={int(r['best_rot_deg']):3d} | "
                f"{r['label_a']} ({r['source_a']}) <-> {r['label_b']} ({r['source_b']}) | "
                f"{r['path_a']} <-> {r['path_b']}",
                flush=True,
            )
    else:
        print("\n=== TOP 15 CROSS-LABEL CONFIRMED PAIRS ===\n  (none)", flush=True)

    if n_cross_source > 0:
        print("\n=== TOP 15 CROSS-SOURCE CONFIRMED PAIRS ===", flush=True)
        top_cs = (
            confirmed_df[confirmed_df["is_cross_source"]]
            .sort_values(by=["max_ssim", "min_hamming"], ascending=[False, True])
            .head(15)
        )
        for rank, (_, r) in enumerate(top_cs.iterrows(), start=1):
            print(
                f"  {rank:2d}. SSIM={r['max_ssim']:.4f} Ham={int(r['min_hamming'])} rot={int(r['best_rot_deg']):3d} | "
                f"{r['source_a']} ({r['label_a']}) <-> {r['source_b']} ({r['label_b']}) | "
                f"{r['path_a']} <-> {r['path_b']}",
                flush=True,
            )
    else:
        print("\n=== TOP 15 CROSS-SOURCE CONFIRMED PAIRS ===\n  (none)", flush=True)

    return {
        "total_images": len(df),
        "unreadable_images": unreadable,
        "candidate_pairs": len(candidates),
        "confirmed_pairs": len(confirmed_df),
        "cross_label_pairs": n_cross_label,
        "cross_source_pairs": n_cross_source,
        "total_clusters": n_clusters,
        "clusters_ge_2": n_multi_clusters,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-label 4-orientation pHash + SSIM deduplication audit.")
    parser.add_argument("--manifest", type=str, default=str(ROOT / "splits_v3" / "all_images.csv"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "artifacts" / "audit" / "loso"))
    parser.add_argument("--root_dir", type=str, default=str(ROOT))
    parser.add_argument("--hamming_threshold", type=int, default=6)
    parser.add_argument("--ssim_threshold", type=float, default=0.80)
    parser.add_argument("--ssim_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    run_audit(
        manifest_path=Path(args.manifest),
        output_dir=Path(args.output_dir),
        root_dir=Path(args.root_dir),
        hamming_threshold=args.hamming_threshold,
        ssim_threshold=args.ssim_threshold,
        ssim_size=args.ssim_size,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
