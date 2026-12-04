#!/usr/bin/env python3
"""Track 2 Deliverable 1: Mendeley ingestion, V3 Kaggle coverage, folder inventory,
and 4-orientation EXIF-transposed pHash + SSIM >= 0.80 deduplication audit.

Designed to run both in local synthetic unit tests (zero network) and on Kaggle CPU.
Reuses exact hashing/SSIM helpers from scripts/audit_dedup_cross_label.py.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_dedup_cross_label import (
    UnionFind,
    compute_4rot_phashes,
    find_phash_candidates,
    load_rgb_exif,
    verify_candidates_ssim,
)

IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
UNSUPPORTED_ARCHIVE_EXTS: Set[str] = {".rar", ".7z", ".tar", ".gz", ".bz2", ".xz"}
DEFAULT_TARGETS: Tuple[Tuple[str, str, int], ...] = (
    ("sugarcane_7class", "7fbnxcbnhp", 2),
    ("sugarcane_assam", "x98kpjvxxg", 2),
    ("rice_rifat_full", "vwv3nry3wr", 1),
)

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Fast uint64 popcount compatible with both NumPy 1.x and NumPy 2.x."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr)
    u8 = np.ascontiguousarray(arr, dtype=np.uint64).view(np.uint8)
    return _POPCOUNT_LUT[u8].reshape(arr.shape + (8,)).sum(axis=-1, dtype=np.uint8)


def _fetch_json(url: str, timeout: int = 60) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _download_file(url: str, dest: Path, expected_size: Optional[int] = None, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        return
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out_f:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if expected_size is not None and dest.stat().st_size != expected_size:
                raise IOError(
                    f"Size mismatch for {dest.name}: got {dest.stat().st_size}, expected {expected_size}"
                )
            return
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url} -> {dest}: {last_err}")


def _extract_zip_recursive(zip_path: Path, target_dir: Path) -> None:
    """Extract zip safely (handling nested zips, failing loudly on .rar/.7z)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            if not parts or parts[0] == "__MACOSX" or parts[-1].startswith("._"):
                continue
            rel_member = Path(*[p for p in parts if p not in ("", ".", "..")])
            if not rel_member.parts:
                continue
            ext = rel_member.suffix.lower()
            if ext in UNSUPPORTED_ARCHIVE_EXTS:
                raise RuntimeError(
                    f"Unsupported nested archive inside {zip_path.name}: {member.filename}"
                )
            out_path = target_dir / rel_member
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

            if ext == ".zip":
                nested_dir = out_path.parent / out_path.stem
                _extract_zip_recursive(out_path, nested_dir)
                out_path.unlink()


def _resolve_folder_paths(folders_raw: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Resolve Mendeley folder IDs into relative paths via parent_id chain."""
    by_id = {str(f["id"]): f for f in folders_raw}
    cache: Dict[str, str] = {}

    def _build(fid: str) -> str:
        if fid in cache:
            return cache[fid]
        info = by_id[fid]
        name = str(info.get("name", fid)).strip().replace("/", "_")
        parent_id = info.get("parent_id")
        if parent_id and str(parent_id) in by_id:
            res = f"{_build(str(parent_id))}/{name}"
        else:
            res = name
        cache[fid] = res
        return res

    for fid in by_id:
        _build(fid)
    return cache


def _collect_mendeley_files(dataset_id: str, version: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, str]]:
    """Query Mendeley public API for metadata, folders, and full file list."""
    meta_latest = _fetch_json(f"https://data.mendeley.com/public-api/datasets/{dataset_id}")
    meta_ver = _fetch_json(f"https://data.mendeley.com/public-api/datasets/{dataset_id}?version={version}")
    folders_raw = _fetch_json(f"https://data.mendeley.com/public-api/datasets/{dataset_id}/folders/{version}")
    folder_paths = _resolve_folder_paths(folders_raw if isinstance(folders_raw, list) else [])

    files: List[Dict[str, Any]] = []
    # Prefer version-specific files if available via root/folder endpoints, else latest metadata if version matches
    if int(meta_latest.get("version", -1)) == int(version) and meta_latest.get("files"):
        files = list(meta_latest["files"])
    else:
        seen_ids: Set[str] = set()
        folder_ids_to_query = ["root"] + list(folder_paths.keys())
        for fid in folder_ids_to_query:
            start = 0
            while True:
                batch = _fetch_json(
                    f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files"
                    f"?folder_id={fid}&version={version}&$start={start}&$limit=1000"
                )
                if not isinstance(batch, list) or not batch:
                    break
                for item in batch:
                    item_id = str(item.get("id", item.get("filename")))
                    if item_id not in seen_ids:
                        seen_ids.add(item_id)
                        files.append(item)
                if len(batch) < 1000:
                    break
                start += 1000

    return meta_ver, files, folder_paths


def extract_licence_summary(meta: Dict[str, Any]) -> Dict[str, str]:
    """Extract normalized licence fields from Mendeley API metadata."""
    lic = meta.get("data_licence") or meta.get("license") or {}
    if isinstance(lic, dict):
        short_name = str(lic.get("short_name", "")).strip()
        full_name = str(lic.get("full_name", "")).strip()
        url = str(lic.get("url", "")).strip()
    else:
        short_name = str(lic).strip()
        full_name = short_name
        url = ""
    combined = f"{short_name} ({full_name}) [{url}]".strip() if full_name or url else (short_name or "UNKNOWN")
    return {
        "short_name": short_name or "UNKNOWN",
        "full_name": full_name or "UNKNOWN",
        "url": url,
        "display": combined,
    }


def download_mendeley_dataset(
    dataset_name: str,
    dataset_id: str,
    version: int,
    tmp_dl_dir: Path,
    raw_out_dir: Path,
    max_workers: int = 16,
) -> Dict[str, Any]:
    """Download and extract one Mendeley dataset into raw_out_dir, cleaning temp archives."""
    print(f"[mendeley] Querying API metadata for {dataset_name} ({dataset_id} v{version})...", flush=True)
    meta, files, folder_paths = _collect_mendeley_files(dataset_id, version)
    lic_info = extract_licence_summary(meta)
    authors = [
        f"{a.get('first_name', '').strip()} {a.get('last_name', '').strip()}".strip()
        for a in meta.get("contributors", [])
    ]
    doi_obj = meta.get("doi") or {}
    doi_str = str(doi_obj.get("id", "")) if isinstance(doi_obj, dict) else str(doi_obj)

    existing_imgs = [
        p for p in raw_out_dir.rglob("*")
        if raw_out_dir.exists() and p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if existing_imgs:
        print(
            f"[mendeley] Skipping download for {dataset_name}: {len(existing_imgs):,} images already in {raw_out_dir}",
            flush=True,
        )
    else:
        ds_tmp = tmp_dl_dir / dataset_name
        ds_tmp.mkdir(parents=True, exist_ok=True)
        raw_out_dir.mkdir(parents=True, exist_ok=True)

        # Check unsupported archive extensions upfront
        for f in files:
            ext = Path(str(f.get("filename", ""))).suffix.lower()
            if ext in UNSUPPORTED_ARCHIVE_EXTS:
                raise RuntimeError(f"Unsupported archive format in {dataset_name}: {f.get('filename')}")

        dl_tasks: List[Tuple[str, Path, Optional[int], bool]] = []
        for f in files:
            fname = str(f["filename"])
            fid = f.get("folder_id")
            dl_url = str(f["content_details"]["download_url"])
            size = int(f["size"]) if f.get("size") is not None else None
            is_zip = Path(fname).suffix.lower() == ".zip"
            if is_zip:
                dest = ds_tmp / fname
            else:
                rel_fld = folder_paths.get(str(fid), "") if fid else ""
                dest = (raw_out_dir / rel_fld / fname) if rel_fld else (raw_out_dir / fname)
            dl_tasks.append((dl_url, dest, size, is_zip))

        print(
            f"[mendeley] Downloading {len(dl_tasks):,} file(s) for {dataset_name} "
            f"({sum(x[2] or 0 for x in dl_tasks) / (1024**2):.1f} MB)...",
            flush=True,
        )
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_download_file, url, dst, sz) for url, dst, sz, _ in dl_tasks]
            done = 0
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 500 == 0 or done == len(dl_tasks):
                    print(f"[mendeley]   {dataset_name}: downloaded {done}/{len(dl_tasks)} ({time.time()-t0:.1f}s)", flush=True)

        for _, dst, _, is_zip in dl_tasks:
            if is_zip:
                extract_target = raw_out_dir / dst.stem
                print(f"[mendeley] Extracting {dst.name} -> {extract_target}...", flush=True)
                _extract_zip_recursive(dst, extract_target)
                dst.unlink()

        if ds_tmp.exists():
            shutil.rmtree(ds_tmp, ignore_errors=True)

    return {
        "dataset_name": dataset_name,
        "dataset_id": dataset_id,
        "version": int(meta.get("version", version)),
        "title": str(meta.get("name", "")),
        "doi": doi_str,
        "url": f"https://data.mendeley.com/datasets/{dataset_id}/{version}",
        "licence": lic_info,
        "authors": authors,
        "api_folder_count": len(folder_paths),
        "api_folders": folder_paths,
        "api_file_count": len(files),
        "api_total_bytes": int(sum(int(f.get("size") or 0) for f in files)),
        "files_summary": [
            {
                "filename": str(f.get("filename")),
                "size": int(f.get("size") or 0),
                "folder": folder_paths.get(str(f.get("folder_id")), "root") if f.get("folder_id") else "root",
            }
            for f in files[:50]
        ],
    }


def resolve_v3_image_path(rel_path: str, v3_root: Path) -> Optional[Path]:
    """Resolve a splits_v3_packaged path against v3_root (stripping data/packaged_min/ if needed)."""
    p = Path(rel_path)
    if p.is_absolute():
        return p if p.exists() else None
    direct = v3_root / p
    if direct.exists():
        return direct
    prefix = "data/packaged_min/"
    if rel_path.startswith(prefix):
        stripped = v3_root / rel_path[len(prefix):]
        if stripped.exists():
            return stripped
    return None


def verify_v3_coverage(
    v3_csv_path: Path,
    v3_root: Path,
    output_json_path: Path,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Verify all splits_v3_packaged/all_images.csv paths resolve under v3_root."""
    df = pd.read_csv(v3_csv_path)
    resolved_paths: List[str] = []
    found_mask: List[bool] = []
    per_source: Dict[str, Dict[str, int]] = defaultdict(lambda: {"found": 0, "missing": 0})
    sample_missing: List[str] = []

    for _, row in df.iterrows():
        rel_p = str(row["path"])
        src = str(row["source_dataset"])
        abs_p = resolve_v3_image_path(rel_p, v3_root)
        if abs_p is not None:
            resolved_paths.append(str(abs_p))
            found_mask.append(True)
            per_source[src]["found"] += 1
        else:
            found_mask.append(False)
            per_source[src]["missing"] += 1
            if len(sample_missing) < 20:
                sample_missing.append(rel_p)

    found_df = df[found_mask].reset_index(drop=True)
    coverage = {
        "v3_csv_path": str(v3_csv_path),
        "v3_root": str(v3_root),
        "total_v3_rows": int(len(df)),
        "found_on_kaggle": int(len(found_df)),
        "missing_on_kaggle": int(len(df) - len(found_df)),
        "per_source": dict(sorted(per_source.items())),
        "sample_missing_paths": sample_missing,
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w") as f:
        json.dump(coverage, f, indent=2)
    return found_df, resolved_paths, coverage


def build_folder_inventory(
    dataset_dirs: Dict[str, Path],
    metadata_by_dataset: Dict[str, Dict[str, Any]],
    output_csv_path: Path,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Scan all subfolders of each candidate dataset for counts, dimensions, EXIF tags, and licence."""
    inv_rows: List[Dict[str, Any]] = []
    readable_records: List[Dict[str, Any]] = []

    for ds_name, ds_root in dataset_dirs.items():
        lic_str = str(
            metadata_by_dataset.get(ds_name, {}).get("licence", {}).get("display", "UNKNOWN")
        )
        if not ds_root.exists():
            continue

        # Group direct files by containing directory
        dir_to_files: Dict[Path, List[Path]] = defaultdict(list)
        for p in sorted(ds_root.rglob("*")):
            if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts:
                dir_to_files[p.parent].append(p)

        for folder_path in sorted(dir_to_files.keys(), key=lambda x: x.as_posix()):
            files = dir_to_files[folder_path]
            rel_sub = folder_path.relative_to(ds_root).as_posix()
            total_files = len(files)
            readable = 0
            unreadable = 0
            exif_non1 = 0
            widths: List[int] = []
            heights: List[int] = []

            for fp in files:
                if fp.suffix.lower() not in IMAGE_EXTS:
                    continue
                try:
                    with Image.open(fp) as raw_img:
                        exif = raw_img.getexif()
                        orient = int(exif.get(0x0112, 1)) if exif else 1
                        if orient != 1:
                            exif_non1 += 1
                        transposed = ImageOps.exif_transpose(raw_img)
                        img = transposed if transposed is not None else raw_img
                        rgb = img.convert("RGB")
                        w, h = rgb.size
                    widths.append(w)
                    heights.append(h)
                    readable += 1
                    readable_records.append({
                        "abs_path": str(fp),
                        "rel_path": fp.relative_to(ds_root).as_posix(),
                        "dataset_name": ds_name,
                        "subfolder": rel_sub,
                    })
                except Exception:
                    unreadable += 1

            if widths:
                min_wh = f"{min(widths)}x{min(heights)}"
                med_wh = f"{int(round(float(np.median(widths))))}x{int(round(float(np.median(heights))))}"
                max_wh = f"{max(widths)}x{max(heights)}"
            else:
                min_wh = med_wh = max_wh = "0x0"

            inv_rows.append({
                "dataset_name": ds_name,
                "subfolder": rel_sub,
                "total_files": total_files,
                "readable_images": readable,
                "unreadable_images": unreadable,
                "min_wh": min_wh,
                "median_wh": med_wh,
                "max_wh": max_wh,
                "exif_non1_count": exif_non1,
                "licence": lic_str,
            })

    inv_df = pd.DataFrame(
        inv_rows,
        columns=[
            "dataset_name", "subfolder", "total_files", "readable_images",
            "unreadable_images", "min_wh", "median_wh", "max_wh",
            "exif_non1_count", "licence",
        ],
    )
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_df.to_csv(output_csv_path, index=False)
    return inv_df, readable_records


def find_bipartite_phash_candidates(
    hashes_a: np.ndarray,
    valid_a: np.ndarray,
    hashes_b: np.ndarray,
    valid_b: np.ndarray,
    threshold: int = 6,
    batch_size: int = 256,
) -> List[Tuple[int, int, int]]:
    """Find all pairs (i in A, j in B) with min 4-rot Hamming distance <= threshold."""
    idx_a_valid = np.flatnonzero(valid_a)
    idx_b_valid = np.flatnonzero(valid_b)
    if len(idx_a_valid) == 0 or len(idx_b_valid) == 0:
        return []

    ha = hashes_a[idx_a_valid]
    hb = hashes_b[idx_b_valid]
    n_a = len(ha)
    n_b = len(hb)
    candidates: List[Tuple[int, int, int]] = []
    n_batches = (n_a + batch_size - 1) // batch_size

    print(
        f"[track2_dedup] Bipartite 4x4 pHash search ({n_a:,} candidate x {n_b:,} existing, <= {threshold})...",
        flush=True,
    )
    t0 = time.time()
    for b_idx, start in enumerate(range(0, n_a, batch_size)):
        end = min(start + batch_size, n_a)
        bsz = end - start
        min_dist = np.full((bsz, n_b), 65, dtype=np.uint8)
        block_a = ha[start:end]
        for r_a in range(4):
            a_col = block_a[:, r_a : r_a + 1]
            for r_b in range(4):
                dist = _popcount_u64(a_col ^ hb[None, :, r_b])
                np.minimum(min_dist, dist, out=min_dist)
        hit_r, hit_c = np.where(min_dist <= threshold)
        for r, c in zip(hit_r.tolist(), hit_c.tolist()):
            candidates.append((int(idx_a_valid[start + r]), int(idx_b_valid[c]), int(min_dist[r, c])))
        if (b_idx + 1) % max(1, n_batches // 5) == 0 or end == n_a:
            print(
                f"[track2_dedup]   Bipartite batch {b_idx + 1}/{n_batches} "
                f"(candidates={len(candidates):,}, {time.time()-t0:.1f}s)",
                flush=True,
            )

    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates


def _save_track2_contact_sheet(
    confirmed_df: pd.DataFrame,
    output_png: Path,
    max_pairs: int = 40,
    seed: int = 42,
) -> Path:
    """Render up to 40 pairs prioritizing cross-source/cross-folder/cross-new matches."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    if confirmed_df.empty:
        sheet = Image.new("RGB", (600, 120), color=(24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 48), "No confirmed duplicate pairs found.", fill=(230, 230, 230))
        sheet.save(str(output_png))
        return output_png

    priority_types = ["vs_existing", "cross_new_dataset", "internal_cross_folder"]
    prio_df = confirmed_df[confirmed_df["match_type"].isin(priority_types)]
    other_df = confirmed_df[~confirmed_df["match_type"].isin(priority_types)]

    if len(prio_df) >= max_pairs:
        sample_df = prio_df.sample(n=max_pairs, random_state=seed).reset_index(drop=True)
    elif not prio_df.empty:
        need = min(max_pairs - len(prio_df), len(other_df))
        extra = other_df.sample(n=need, random_state=seed) if need > 0 else other_df.iloc[0:0]
        sample_df = pd.concat([prio_df, extra], ignore_index=True)
    else:
        sample_df = confirmed_df.sample(n=min(max_pairs, len(confirmed_df)), random_state=seed).reset_index(drop=True)

    cols = 2 if len(sample_df) <= 8 else 4
    rows = (len(sample_df) + cols - 1) // cols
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
        draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(60, 60, 60), width=1)
        line1 = f"{row['match_type']} | SSIM={float(row['max_ssim']):.3f} Ham={int(row['min_hamming'])}"
        line2 = f"{row['source_a']}:{row['label_a']}"
        line3 = f"{row['source_b']}:{row['label_b']}"
        draw.text((x0 + pad, y0 + 6), line1[:48], fill=(235, 235, 235))
        draw.text((x0 + pad, y0 + 21), line2[:48], fill=(255, 195, 105))
        draw.text((x0 + pad, y0 + 36), line3[:48], fill=(160, 230, 170))
        try:
            img_a = load_rgb_exif(Path(str(row["abs_path_a"]))).resize((thumb, thumb), Image.Resampling.BILINEAR)
            img_b = load_rgb_exif(Path(str(row["abs_path_b"]))).resize((thumb, thumb), Image.Resampling.BILINEAR)
            sheet.paste(img_a, (x0 + pad, y0 + header_h))
            sheet.paste(img_b, (x0 + pad + thumb + gap, y0 + header_h))
        except Exception as exc:
            draw.text((x0 + pad, y0 + header_h + 20), f"Err: {exc}", fill=(255, 90, 90))

    sheet.save(str(output_png))
    return output_png


def run_track2_dedup(
    readable_records: Sequence[Dict[str, Any]],
    v3_df: pd.DataFrame,
    v3_abs_paths: Sequence[str],
    output_dir: Path,
    hamming_threshold: int = 6,
    ssim_threshold: float = 0.80,
    ssim_size: int = 256,
    workers: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run exact 4-rot EXIF-transposed pHash + 256x256 SSIM >= 0.80 dedup vs V3 and across new datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Ensure NumPy 1.x compatibility inside scripts.audit_dedup_cross_label.find_phash_candidates
    if not hasattr(np, "bitwise_count"):
        np.bitwise_count = _popcount_u64  # type: ignore[attr-defined]

    n_cand = len(readable_records)
    n_v3 = len(v3_abs_paths)
    cand_abs = [r["abs_path"] for r in readable_records]

    h_cand, valid_cand, unread_cand = compute_4rot_phashes(cand_abs, root_dir=Path("/"), workers=workers)
    h_v3, valid_v3, unread_v3 = compute_4rot_phashes(list(v3_abs_paths), root_dir=Path("/"), workers=workers)

    # (a) Candidate vs Existing V3
    bipartite_cands = find_bipartite_phash_candidates(
        hashes_a=h_cand,
        valid_a=valid_cand,
        hashes_b=h_v3,
        valid_b=valid_v3,
        threshold=hamming_threshold,
    )
    combined_paths = cand_abs + list(v3_abs_paths)
    shifted_bipartite = [(i, n_cand + j, h) for i, j, h in bipartite_cands]
    confirmed_vs_v3_raw = verify_candidates_ssim(
        candidates=shifted_bipartite,
        paths=combined_paths,
        root_dir=Path("/"),
        ssim_threshold=ssim_threshold,
        ssim_size=ssim_size,
        workers=workers,
    )
    confirmed_vs_v3 = [(i, j_shifted - n_cand, min_h, rot, ssim) for i, j_shifted, min_h, rot, ssim in confirmed_vs_v3_raw]

    # (b) Candidate vs Candidate (all-pairs within/across the 3 new datasets)
    internal_cands = find_phash_candidates(
        hashes=h_cand,
        valid_mask=valid_cand,
        threshold=hamming_threshold,
    )
    confirmed_cand_cand = verify_candidates_ssim(
        candidates=internal_cands,
        paths=cand_abs,
        root_dir=Path("/"),
        ssim_threshold=ssim_threshold,
        ssim_size=ssim_size,
        workers=workers,
    )

    confirmed_rows: List[Dict[str, Any]] = []
    vs_existing_hits: Dict[int, Set[str]] = defaultdict(set)
    internal_same_pairs: List[Tuple[int, int]] = []
    internal_cross_folder_imgs: Set[int] = set()
    cross_new_dataset_imgs: Set[int] = set()

    v3_labels = v3_df["label"].astype(str).tolist()
    v3_sources = v3_df["source_dataset"].astype(str).tolist()
    v3_rel_paths = v3_df["path"].astype(str).tolist()

    for i_cand, j_v3, min_h, best_rot, max_ssim in confirmed_vs_v3:
        rec = readable_records[i_cand]
        v3_src = v3_sources[j_v3]
        vs_existing_hits[i_cand].add(v3_src)
        confirmed_rows.append({
            "match_type": "vs_existing",
            "path_a": rec["rel_path"],
            "abs_path_a": rec["abs_path"],
            "label_a": rec["subfolder"],
            "source_a": rec["dataset_name"],
            "path_b": v3_rel_paths[j_v3],
            "abs_path_b": v3_abs_paths[j_v3],
            "label_b": v3_labels[j_v3],
            "source_b": v3_src,
            "min_hamming": int(min_h),
            "best_rot_deg": int(best_rot),
            "max_ssim": round(float(max_ssim), 6),
        })

    for i, j, min_h, best_rot, max_ssim in confirmed_cand_cand:
        rec_a = readable_records[i]
        rec_b = readable_records[j]
        if rec_a["dataset_name"] != rec_b["dataset_name"]:
            mtype = "cross_new_dataset"
            cross_new_dataset_imgs.add(i)
            cross_new_dataset_imgs.add(j)
        elif rec_a["subfolder"] != rec_b["subfolder"]:
            mtype = "internal_cross_folder"
            internal_cross_folder_imgs.add(i)
            internal_cross_folder_imgs.add(j)
        else:
            mtype = "internal_same_folder"
            internal_same_pairs.append((i, j))

        confirmed_rows.append({
            "match_type": mtype,
            "path_a": rec_a["rel_path"],
            "abs_path_a": rec_a["abs_path"],
            "label_a": rec_a["subfolder"],
            "source_a": rec_a["dataset_name"],
            "path_b": rec_b["rel_path"],
            "abs_path_b": rec_b["abs_path"],
            "label_b": rec_b["subfolder"],
            "source_b": rec_b["dataset_name"],
            "min_hamming": int(min_h),
            "best_rot_deg": int(best_rot),
            "max_ssim": round(float(max_ssim), 6),
        })

    confirmed_cols = [
        "match_type", "path_a", "label_a", "source_a",
        "path_b", "label_b", "source_b", "min_hamming", "best_rot_deg", "max_ssim",
    ]
    confirmed_full_df = pd.DataFrame(confirmed_rows)
    if confirmed_full_df.empty:
        confirmed_export_df = pd.DataFrame(columns=confirmed_cols)
    else:
        confirmed_export_df = confirmed_full_df[confirmed_cols]
    confirmed_csv = output_dir / "t2_confirmed_duplicates.csv"
    confirmed_export_df.to_csv(confirmed_csv, index=False)

    # Union-Find over internal_same_folder pairs for cluster counts
    uf = UnionFind(n_cand)
    for i, j in internal_same_pairs:
        uf.union(i, j)

    # Group indices by (dataset_name, subfolder)
    group_indices: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, rec in enumerate(readable_records):
        group_indices[(rec["dataset_name"], rec["subfolder"])].append(idx)

    audit_rows: List[Dict[str, Any]] = []
    for (ds_name, subfolder) in sorted(group_indices.keys()):
        idxs = group_indices[(ds_name, subfolder)]
        tot = len(idxs)
        unique_roots = {uf.find(i) for i in idxs}
        src_counter: Counter[str] = Counter()
        dup_vs_ex = 0
        int_cross_cnt = 0
        cross_new_cnt = 0
        clean_idxs: List[int] = []

        for i in idxs:
            has_ex = i in vs_existing_hits
            has_int_cross = i in internal_cross_folder_imgs
            has_cross_new = i in cross_new_dataset_imgs
            if has_ex:
                dup_vs_ex += 1
                for s in vs_existing_hits[i]:
                    src_counter[s] += 1
            if has_int_cross:
                int_cross_cnt += 1
            if has_cross_new:
                cross_new_cnt += 1
            if not (has_ex or has_int_cross or has_cross_new):
                clean_idxs.append(i)

        dup_pct = round(100.0 * dup_vs_ex / tot, 4) if tot > 0 else 0.0
        top_sources = ", ".join(
            f"{s}:{cnt}" for s, cnt in sorted(src_counter.items(), key=lambda x: (-x[1], x[0]))[:5]
        )
        clean_roots = {uf.find(i) for i in clean_idxs}
        scrape_flag = "FAIL_GT_2PCT" if dup_pct > 2.0 else "PASS"

        audit_rows.append({
            "dataset_name": ds_name,
            "subfolder": subfolder,
            "total_images": tot,
            "internal_unique_clusters": len(unique_roots),
            "dup_vs_existing_count": dup_vs_ex,
            "dup_vs_existing_pct": dup_pct,
            "top_matched_existing_sources": top_sources,
            "internal_cross_folder_dup_count": int_cross_cnt,
            "cross_new_dataset_dup_count": cross_new_cnt,
            "clean_new_images": len(clean_idxs),
            "clean_unique_clusters": len(clean_roots),
            "scrape_flag": scrape_flag,
        })

    audit_cols = [
        "dataset_name", "subfolder", "total_images", "internal_unique_clusters",
        "dup_vs_existing_count", "dup_vs_existing_pct", "top_matched_existing_sources",
        "internal_cross_folder_dup_count", "cross_new_dataset_dup_count",
        "clean_new_images", "clean_unique_clusters", "scrape_flag",
    ]
    audit_df = pd.DataFrame(audit_rows, columns=audit_cols)
    audit_csv = output_dir / "t2_candidate_audit.csv"
    audit_df.to_csv(audit_csv, index=False)

    contact_png = output_dir / "t2_duplicate_contact_sheet_40.png"
    _save_track2_contact_sheet(confirmed_full_df, contact_png, max_pairs=40, seed=seed)

    summary = {
        "candidate_images_total": n_cand,
        "v3_images_checked": n_v3,
        "unreadable_candidate_phashes": len(unread_cand),
        "unreadable_v3_phashes": len(unread_v3),
        "bipartite_phash_candidates": len(bipartite_cands),
        "confirmed_vs_existing_pairs": len(confirmed_vs_v3),
        "internal_phash_candidates": len(internal_cands),
        "confirmed_internal_same_folder_pairs": len(internal_same_pairs),
        "confirmed_internal_cross_folder_pairs": int(
            sum(1 for r in confirmed_rows if r["match_type"] == "internal_cross_folder")
        ),
        "confirmed_cross_new_dataset_pairs": int(
            sum(1 for r in confirmed_rows if r["match_type"] == "cross_new_dataset")
        ),
        "subfolders_audited": int(len(audit_df)),
        "subfolders_flagged_gt_2pct": int((audit_df["scrape_flag"] == "FAIL_GT_2PCT").sum()) if not audit_df.empty else 0,
        "total_clean_new_images": int(audit_df["clean_new_images"].sum()) if not audit_df.empty else 0,
        "total_clean_unique_clusters": int(audit_df["clean_unique_clusters"].sum()) if not audit_df.empty else 0,
    }
    return summary


def archive_raw_sources(
    dataset_dirs: Dict[str, Path],
    readable_records: Sequence[Dict[str, Any]],
    tar_output_dir: Path,
    max_total_bytes: int = 16 * (1024 ** 3),
) -> Dict[str, Any]:
    """Pack readable images per source into uncompressed .tar archives under 16 GiB cap."""
    tar_output_dir.mkdir(parents=True, exist_ok=True)
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in readable_records:
        by_ds[str(rec["dataset_name"])].append(rec)

    ds_sizes: Dict[str, int] = {}
    for ds_name, recs in by_ds.items():
        ds_sizes[ds_name] = sum(Path(r["abs_path"]).stat().st_size for r in recs)

    total_bytes = sum(ds_sizes.values())
    archived: Dict[str, Any] = {}
    cumulative = 0

    for ds_name in sorted(by_ds.keys()):
        est_size = ds_sizes[ds_name]
        if cumulative + est_size > max_total_bytes:
            archived[ds_name] = {
                "status": "SKIPPED_OVER_16GIB_CAP",
                "estimated_bytes": est_size,
            }
            continue
        tar_path = tar_output_dir / f"{ds_name}.tar"
        with tarfile.open(tar_path, "w") as tf:
            for rec in sorted(by_ds[ds_name], key=lambda x: x["rel_path"]):
                tf.add(rec["abs_path"], arcname=f"{ds_name}/{rec['rel_path']}")
        actual_bytes = tar_path.stat().st_size
        cumulative += actual_bytes
        archived[ds_name] = {
            "status": "ARCHIVED",
            "tar_path": str(tar_path),
            "bytes": actual_bytes,
            "file_count": len(by_ds[ds_name]),
        }

    return {
        "max_total_bytes": max_total_bytes,
        "total_readable_bytes": total_bytes,
        "total_tar_bytes": cumulative,
        "datasets": archived,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Track 2 Deliverable 1 Mendeley ingest & dedup audit.")
    parser.add_argument("--v3_csv", type=str, required=True, help="Path to splits_v3_packaged/all_images.csv")
    parser.add_argument("--v3_root", type=str, required=True, help="Root of V3 packaged images (e.g. /kaggle/input/sih-smart-farming-dataset)")
    parser.add_argument("--tmp_dl_dir", type=str, default="/tmp/track2_downloads")
    parser.add_argument("--raw_dir", type=str, default="/tmp/track2_raw")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working")
    parser.add_argument("--tar_dir", type=str, default="/kaggle/working/raw_tars")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--skip_download", action="store_true", default=False)
    parser.add_argument("--skip_tar", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl_dir = Path(args.tmp_dl_dir)
    raw_dir = Path(args.raw_dir)

    metadata_by_dataset: Dict[str, Dict[str, Any]] = {}
    dataset_dirs: Dict[str, Path] = {}

    if not args.skip_download:
        for ds_name, ds_id, ver in DEFAULT_TARGETS:
            ds_out = raw_dir / ds_name
            meta_rec = download_mendeley_dataset(
                dataset_name=ds_name,
                dataset_id=ds_id,
                version=ver,
                tmp_dl_dir=tmp_dl_dir,
                raw_out_dir=ds_out,
            )
            metadata_by_dataset[ds_name] = meta_rec
            dataset_dirs[ds_name] = ds_out
        with open(out_dir / "mendeley_metadata.json", "w") as f:
            json.dump(metadata_by_dataset, f, indent=2)
    else:
        meta_path = out_dir / "mendeley_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                metadata_by_dataset = json.load(f)
        for ds_name, _, _ in DEFAULT_TARGETS:
            dataset_dirs[ds_name] = raw_dir / ds_name

    v3_df, v3_abs, coverage = verify_v3_coverage(
        v3_csv_path=Path(args.v3_csv),
        v3_root=Path(args.v3_root),
        output_json_path=out_dir / "v3_kaggle_coverage.json",
    )
    print(
        f"[track2] V3 coverage: {coverage['found_on_kaggle']}/{coverage['total_v3_rows']} found "
        f"(missing={coverage['missing_on_kaggle']})",
        flush=True,
    )

    inv_df, readable_records = build_folder_inventory(
        dataset_dirs=dataset_dirs,
        metadata_by_dataset=metadata_by_dataset,
        output_csv_path=out_dir / "t2_folder_inventory.csv",
    )
    print("\n=== TRACK 2 FOLDER INVENTORY ===", flush=True)
    print(inv_df.to_string(index=False), flush=True)

    dedup_summary = run_track2_dedup(
        readable_records=readable_records,
        v3_df=v3_df,
        v3_abs_paths=v3_abs,
        output_dir=out_dir,
        workers=args.workers,
        seed=args.seed,
    )

    audit_df = pd.read_csv(out_dir / "t2_candidate_audit.csv")
    print("\n=== TRACK 2 CANDIDATE DEDUP AUDIT TABLE ===", flush=True)
    print(audit_df.to_string(index=False), flush=True)

    tar_summary: Dict[str, Any] = {}
    if not args.skip_tar:
        tar_summary = archive_raw_sources(
            dataset_dirs=dataset_dirs,
            readable_records=readable_records,
            tar_output_dir=Path(args.tar_dir),
        )

    full_summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "licences": {k: v.get("licence", {}) for k, v in metadata_by_dataset.items()},
        "v3_coverage": coverage,
        "dedup_summary": dedup_summary,
        "tar_archival": tar_summary,
    }
    with open(out_dir / "t2_summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)
    print("\n=== T2 SUMMARY JSON ===", flush=True)
    print(json.dumps(full_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
