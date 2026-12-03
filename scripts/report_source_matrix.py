#!/usr/bin/env python3
"""Per-class x per-source audit matrix (L6) from deduplicated clusters.

Reads artifacts/audit/loso/dedup_clusters.csv and confirmed_duplicates.csv,
prints a complete table for all 29 classes in configs/classes.py, prints
cross-source duplicate bridges, and saves artifacts/audit/loso/l6_source_matrix.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES


def build_source_matrix(
    clusters_df: pd.DataFrame,
    confirmed_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-class x per-source matrix and cross-source bridge summary."""
    rows: List[Dict[str, object]] = []

    for cls in CLASS_NAMES:
        sub = clusters_df[clusters_df["label"] == cls]
        raw_images = int(len(sub))
        unique_clusters = int(sub["dedup_cluster_id"].nunique()) if raw_images > 0 else 0
        num_sources = int(sub["source_dataset"].nunique()) if raw_images > 0 else 0
        loso_status = "LOSO_TESTABLE" if num_sources >= 2 else "UNTESTED"

        src_stats: List[Tuple[str, int, int]] = []
        if raw_images > 0:
            for src, sgrp in sub.groupby("source_dataset"):
                src_raw = int(len(sgrp))
                src_clusters = int(sgrp["dedup_cluster_id"].nunique())
                src_stats.append((str(src), src_raw, src_clusters))
            src_stats.sort(key=lambda x: (-x[1], -x[2], x[0]))

        per_source_breakdown = ", ".join(
            f"{src}:{raw}({clu})" for src, raw, clu in src_stats
        )

        rows.append({
            "class_name": cls,
            "raw_images": raw_images,
            "unique_clusters": unique_clusters,
            "num_sources": num_sources,
            "loso_status": loso_status,
            "per_source_breakdown": per_source_breakdown,
        })

    matrix_df = pd.DataFrame(rows)

    bridge_rows: List[Dict[str, object]] = []
    if confirmed_df is not None and not confirmed_df.empty and "is_cross_source" in confirmed_df.columns:
        cs = confirmed_df[confirmed_df["is_cross_source"].astype(bool)]
        if not cs.empty:
            pair_counts: Dict[Tuple[str, str], Dict[str, object]] = {}
            for _, r in cs.iterrows():
                s1, s2 = sorted((str(r["source_a"]), str(r["source_b"])))
                key = (s1, s2)
                if key not in pair_counts:
                    pair_counts[key] = {"source_1": s1, "source_2": s2, "pair_count": 0, "cross_label_count": 0}
                pair_counts[key]["pair_count"] = int(pair_counts[key]["pair_count"]) + 1
                if bool(r.get("is_cross_label", False)):
                    pair_counts[key]["cross_label_count"] = int(pair_counts[key]["cross_label_count"]) + 1
            bridge_rows = sorted(
                pair_counts.values(),
                key=lambda x: (-int(x["pair_count"]), str(x["source_1"]), str(x["source_2"])),
            )

    bridge_df = pd.DataFrame(
        bridge_rows,
        columns=["source_1", "source_2", "pair_count", "cross_label_count"],
    )
    return matrix_df, bridge_df


def print_source_matrix_report(matrix_df: pd.DataFrame, bridge_df: pd.DataFrame) -> None:
    """Print formatted L6 source matrix table and cross-source bridges."""
    print("=== L6 PER-CLASS x PER-SOURCE AUDIT MATRIX (29 CLASSES) ===")
    header = (
        f"{'class_name':<32} | {'raw':>6} | {'clusters':>8} | {'srcs':>4} | "
        f"{'loso_status':<13} | {'per_source_breakdown'}"
    )
    print(header)
    print("-" * max(len(header), 100))
    for _, r in matrix_df.iterrows():
        print(
            f"{r['class_name']:<32} | {int(r['raw_images']):>6} | {int(r['unique_clusters']):>8} | "
            f"{int(r['num_sources']):>4} | {r['loso_status']:<13} | {r['per_source_breakdown']}"
        )

    n_testable = int((matrix_df["loso_status"] == "LOSO_TESTABLE").sum())
    n_untested = int((matrix_df["loso_status"] == "UNTESTED").sum())
    print("-" * max(len(header), 100))
    print(
        f"Summary: classes={len(matrix_df)} | LOSO_TESTABLE={n_testable} | "
        f"UNTESTED={n_untested} | total_raw={int(matrix_df['raw_images'].sum()):,} | "
        f"sum_per_class_clusters={int(matrix_df['unique_clusters'].sum()):,}"
    )

    print("\n=== CROSS-SOURCE DUPLICATE BRIDGES ===")
    if bridge_df.empty:
        print("  No cross-source confirmed duplicate pairs bridge any source datasets.")
    else:
        for _, br in bridge_df.iterrows():
            print(
                f"  {br['source_1']} <-> {br['source_2']}: "
                f"{int(br['pair_count'])} confirmed pairs "
                f"(cross-label: {int(br['cross_label_count'])})"
            )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate L6 per-class x per-source audit matrix.")
    parser.add_argument(
        "--clusters_csv",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso" / "dedup_clusters.csv"),
    )
    parser.add_argument(
        "--confirmed_csv",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso" / "confirmed_duplicates.csv"),
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso" / "l6_source_matrix.csv"),
    )
    args = parser.parse_args(argv)

    clusters_df = pd.read_csv(args.clusters_csv)
    confirmed_path = Path(args.confirmed_csv)
    confirmed_df = pd.read_csv(confirmed_path) if confirmed_path.exists() else None

    matrix_df, bridge_df = build_source_matrix(clusters_df=clusters_df, confirmed_df=confirmed_df)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    matrix_df.to_csv(output_csv, index=False)

    print_source_matrix_report(matrix_df, bridge_df)
    print(f"\n[report_source_matrix] Saved CSV to: {output_csv}")


if __name__ == "__main__":
    main()
