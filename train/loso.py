#!/usr/bin/env python3
"""Leakage-free, source-isolated Leave-One-Source-Out (LOSO) fold generator (L2).

Reads artifacts/audit/loso/dedup_clusters.csv, resolves cross-label cluster
conflicts, packs LOSO-testable sources into the minimal number of valid folds,
enforces strict source and cluster isolation per fold, runs 5 hard assertions,
and writes fold_0..fold_{F-1}/{train,val,test_loso}.csv + folds_manifest.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES


def get_crop_prefix(label: str) -> str:
    """Return crop prefix ('rice', 'sugarcane', 'wheat', 'not_crop', etc.)."""
    return label.split("__")[0] if "__" in label else label


def _connected_components(
    sources: Sequence[str],
    class_sources: Dict[str, Set[str]],
) -> List[List[str]]:
    """Decompose testable sources into connected components over class co-occurrence."""
    adj: Dict[str, Set[str]] = {s: set() for s in sources}
    for srcs in class_sources.values():
        src_list = sorted(srcs)
        for i in range(len(src_list)):
            for j in range(i + 1, len(src_list)):
                adj[src_list[i]].add(src_list[j])
                adj[src_list[j]].add(src_list[i])

    visited: Set[str] = set()
    components: List[List[str]] = []
    for s in sorted(sources):
        if s in visited:
            continue
        comp: List[str] = []
        queue = deque([s])
        visited.add(s)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(sorted(comp))
    return components


def _solve_component_exact(
    comp_sources: List[str],
    comp_classes: Dict[str, Set[str]],
    source_weights: Dict[str, int],
    max_states: int = 100_000,
) -> Optional[List[Set[str]]]:
    """Find a minimal-fold valid partition for one connected component of sources."""
    # Order constrained sources first (2-source constraints first, then total degree)
    two_src_deg: Dict[str, int] = defaultdict(int)
    tot_deg: Dict[str, int] = defaultdict(int)
    for srcs in comp_classes.values():
        for s in srcs:
            tot_deg[s] += 1
            if len(srcs) == 2:
                two_src_deg[s] += 1

    ordered = sorted(
        comp_sources,
        key=lambda s: (-two_src_deg[s], -tot_deg[s], -source_weights.get(s, 0), s),
    )
    src_to_classes: Dict[str, List[str]] = defaultdict(list)
    for cls, srcs in comp_classes.items():
        for s in srcs:
            src_to_classes[s].append(cls)

    n = len(ordered)
    min_f = 2 if comp_classes else 1
    for num_folds in range(min_f, n + 1):
        folds: List[Set[str]] = [set() for _ in range(num_folds)]
        fold_weights = [0] * num_folds
        best_assignment: Optional[List[Set[str]]] = None
        best_spread = 10**18
        states = 0

        def backtrack(idx: int, max_used: int) -> None:
            nonlocal best_assignment, best_spread, states
            if states >= max_states:
                return
            states += 1
            if idx == n:
                spread = max(fold_weights) - min(fold_weights)
                if spread < best_spread:
                    best_spread = spread
                    best_assignment = [set(f) for f in folds]
                return

            s = ordered[idx]
            limit = min(num_folds - 1, max_used + 1)
            # Try lighter folds first to encourage balanced fold sizes
            candidate_folds = sorted(range(limit + 1), key=lambda f: (fold_weights[f], f))
            for f in candidate_folds:
                folds[f].add(s)
                # Ensure no testable class has all its sources placed into fold f
                valid = True
                for cls in src_to_classes[s]:
                    if comp_classes[cls].issubset(folds[f]):
                        valid = False
                        break
                if valid:
                    fold_weights[f] += source_weights.get(s, 1)
                    backtrack(idx + 1, max(max_used, f))
                    fold_weights[f] -= source_weights.get(s, 1)
                folds[f].remove(s)

        backtrack(0, -1)
        if best_assignment is not None:
            return [f for f in best_assignment if f]
    return None


def _solve_component_greedy(
    comp_sources: List[str],
    comp_classes: Dict[str, Set[str]],
    source_weights: Dict[str, int],
) -> List[Set[str]]:
    """Fallback greedy packing for large components (>18 sources)."""
    ordered = sorted(
        comp_sources,
        key=lambda s: (-sum(1 for srcs in comp_classes.values() if s in srcs), s),
    )
    src_to_classes: Dict[str, List[str]] = defaultdict(list)
    for cls, srcs in comp_classes.items():
        for s in srcs:
            src_to_classes[s].append(cls)

    folds: List[Set[str]] = []
    fold_weights: List[int] = []
    for s in ordered:
        placed = False
        for f in sorted(range(len(folds)), key=lambda idx: (fold_weights[idx], idx)):
            folds[f].add(s)
            if all(not comp_classes[cls].issubset(folds[f]) for cls in src_to_classes[s]):
                fold_weights[f] += source_weights.get(s, 1)
                placed = True
                break
            folds[f].remove(s)
        if not placed:
            folds.append({s})
            fold_weights.append(source_weights.get(s, 1))
    return folds


def pack_testable_sources_into_folds(
    clean_df: pd.DataFrame,
    testable_classes: Sequence[str],
) -> List[List[str]]:
    """Pack all LOSO-testable sources into minimal valid folds across all classes."""
    class_sources: Dict[str, Set[str]] = {}
    testable_sources: Set[str] = set()
    for cls in testable_classes:
        srcs = set(clean_df[clean_df["label"] == cls]["source_dataset"].astype(str).unique())
        class_sources[cls] = srcs
        testable_sources.update(srcs)

    if not testable_sources:
        return []

    source_weights = (
        clean_df[clean_df["label"].isin(testable_classes)]
        .groupby("source_dataset")
        .size()
        .to_dict()
    )
    source_weights_int = {str(k): int(v) for k, v in source_weights.items()}

    components = _connected_components(sorted(testable_sources), class_sources)
    comp_partitions: List[List[Set[str]]] = []
    for comp in components:
        comp_set = set(comp)
        comp_classes = {
            cls: srcs for cls, srcs in class_sources.items() if srcs & comp_set
        }
        if len(comp) <= 18:
            part = _solve_component_exact(comp, comp_classes, source_weights_int)
        else:
            part = None
        if part is None:
            part = _solve_component_greedy(comp, comp_classes, source_weights_int)
        comp_partitions.append(part)

    total_folds = max(len(p) for p in comp_partitions)
    combined: List[Set[str]] = [set() for _ in range(total_folds)]
    for part in comp_partitions:
        # Sort component folds by size descending so fold_0/fold_1 balance smoothly
        sorted_part = sorted(
            part,
            key=lambda fs: (-sum(source_weights_int.get(s, 0) for s in fs), sorted(fs)),
        )
        for k, fs in enumerate(sorted_part):
            combined[k].update(fs)

    return [sorted(f) for f in combined if f]


def _split_train_val_clusters(
    train_pool_df: pd.DataFrame,
    val_frac: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/val split at dedup_cluster_id level keeping >=1 cluster per label in train."""
    if train_pool_df.empty:
        return train_pool_df.copy(), train_pool_df.iloc[0:0].copy()

    cluster_meta = (
        train_pool_df.groupby("dedup_cluster_id", sort=True)["label"]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
    )
    rng = random.Random(seed)
    val_cids: Set[int] = set()

    for cls in sorted(cluster_meta["label"].unique()):
        cids = sorted(cluster_meta[cluster_meta["label"] == cls]["dedup_cluster_id"].tolist())
        rng.shuffle(cids)
        if len(cids) >= 2 and val_frac > 0.0:
            n_val = int(round(len(cids) * val_frac))
            n_val = max(0, min(len(cids) - 1, n_val))
        else:
            n_val = 0
        val_cids.update(cids[:n_val])

    val_mask = train_pool_df["dedup_cluster_id"].isin(val_cids)
    val_df = train_pool_df[val_mask].reset_index(drop=True)
    train_df = train_pool_df[~val_mask].reset_index(drop=True)
    return train_df, val_df


def _validate_fold(
    fold_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Enforce hard source, cluster, path, and class-support assertions on a single fold."""
    train_sources = set(train_df["source_dataset"].astype(str))
    val_sources = set(val_df["source_dataset"].astype(str))
    test_sources = set(test_df["source_dataset"].astype(str))

    assert train_sources.isdisjoint(test_sources), (
        f"Fold {fold_idx}: train and test_loso share sources: {train_sources & test_sources}"
    )
    assert val_sources.isdisjoint(test_sources), (
        f"Fold {fold_idx}: val and test_loso share sources: {val_sources & test_sources}"
    )

    tr_cids = set(train_df["dedup_cluster_id"].tolist())
    va_cids = set(val_df["dedup_cluster_id"].tolist())
    te_cids = set(test_df["dedup_cluster_id"].tolist())
    assert tr_cids.isdisjoint(va_cids), f"Fold {fold_idx}: train and val share dedup_cluster_ids"
    assert tr_cids.isdisjoint(te_cids), f"Fold {fold_idx}: train and test_loso share dedup_cluster_ids"
    assert va_cids.isdisjoint(te_cids), f"Fold {fold_idx}: val and test_loso share dedup_cluster_ids"

    tr_paths = set(train_df["path"].tolist())
    va_paths = set(val_df["path"].tolist())
    te_paths = set(test_df["path"].tolist())
    assert tr_paths.isdisjoint(va_paths), f"Fold {fold_idx}: train and val share paths"
    assert tr_paths.isdisjoint(te_paths), f"Fold {fold_idx}: train and test_loso share paths"
    assert va_paths.isdisjoint(te_paths), f"Fold {fold_idx}: val and test_loso share paths"

    train_labels = set(train_df["label"].astype(str))
    test_labels = set(test_df["label"].astype(str))
    missing_in_train = test_labels - train_labels
    assert not missing_in_train, (
        f"Fold {fold_idx}: test_loso labels have 0 rows in train: {sorted(missing_in_train)}"
    )


def generate_loso_folds(
    clusters_csv: Path,
    output_dir: Path,
    val_frac: float = 0.10,
    seed: int = 42,
    drop_label_conflicts: bool = True,
) -> Dict[str, object]:
    """Generate leakage-free, source-isolated LOSO folds and write manifest + CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(clusters_csv)
    required_cols = {"path", "label", "source_dataset", "orig_folder", "orig_group_id", "dedup_cluster_id", "cluster_size"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Clusters CSV {clusters_csv} missing columns: {sorted(missing)}")

    # 1. Identify and optionally drop cross-label conflicting clusters
    lbl_counts = df.groupby("dedup_cluster_id")["label"].nunique()
    conflict_cids = set(lbl_counts[lbl_counts > 1].index.tolist())
    conflict_df = df[df["dedup_cluster_id"].isin(conflict_cids)]

    print("=== L2 LOSO FOLD GENERATOR ===", flush=True)
    print(f"Input rows: {len(df):,} | Unique dedup_cluster_ids: {df['dedup_cluster_id'].nunique():,}", flush=True)
    print(f"Conflicting clusters (>1 label): {len(conflict_cids):,} ({len(conflict_df):,} rows)", flush=True)

    excluded_per_class: Dict[str, Dict[str, int]] = {}
    if drop_label_conflicts and conflict_cids:
        for cls, grp in conflict_df.groupby("label"):
            excluded_per_class[str(cls)] = {
                "rows": int(len(grp)),
                "clusters": int(grp["dedup_cluster_id"].nunique()),
            }
        print("Excluded rows/clusters per class (drop_label_conflicts=True):", flush=True)
        for cls in sorted(excluded_per_class):
            info = excluded_per_class[cls]
            print(f"  {cls:<32}: {info['rows']:>4} rows ({info['clusters']} clusters)", flush=True)
        work_df = df[~df["dedup_cluster_id"].isin(conflict_cids)].reset_index(drop=True)
    else:
        work_df = df.copy().reset_index(drop=True)

    print(f"Working rows after conflict handling: {len(work_df):,} ({work_df['dedup_cluster_id'].nunique():,} clusters)", flush=True)

    # 2. Identify LOSO_TESTABLE classes (>= 2 sources) and pack testable sources into folds
    src_counts = work_df.groupby("label")["source_dataset"].nunique()
    # Order deterministically (canonical CLASS_NAMES first, then sorted extras if any)
    all_labels = sorted(work_df["label"].astype(str).unique())
    canonical_order = [c for c in CLASS_NAMES if c in set(all_labels)] + [c for c in all_labels if c not in set(CLASS_NAMES)]
    testable_classes = [c for c in canonical_order if int(src_counts.get(c, 0)) >= 2]
    untested_classes = [c for c in canonical_order if int(src_counts.get(c, 0)) < 2]

    crop_groups: Dict[str, List[str]] = defaultdict(list)
    for c in testable_classes:
        crop_groups[get_crop_prefix(c)].append(c)

    print(f"\nLOSO_TESTABLE classes ({len(testable_classes)}): {testable_classes}", flush=True)
    print(f"Single-source / UNTESTED classes ({len(untested_classes)}): {untested_classes}", flush=True)
    print(f"Crop prefixes with testable classes: {dict(crop_groups)}", flush=True)

    fold_sources_list = pack_testable_sources_into_folds(work_df, testable_classes)
    if not fold_sources_list:
        raise RuntimeError("No LOSO_TESTABLE classes/sources found to form folds.")

    print(f"\nPacked {sum(len(x) for x in fold_sources_list)} testable sources into {len(fold_sources_list)} folds:", flush=True)
    for k, srcs in enumerate(fold_sources_list):
        print(f"  Fold {k}: held-out sources = {srcs}", flush=True)

    # 3. Build each fold with strict source and cluster isolation
    fold_records: List[Dict[str, object]] = []
    observed_test_pairs: List[Tuple[str, str]] = []
    testable_set = set(testable_classes)

    for k, held_sources in enumerate(fold_sources_list):
        held_set = set(held_sources)
        in_held_mask = work_df["source_dataset"].astype(str).isin(held_set)

        # Single-source / UNTESTED classes from held-out sources are omitted completely
        test_df = work_df[in_held_mask & work_df["label"].isin(testable_set)].copy().reset_index(drop=True)
        train_pool_df = work_df[~in_held_mask].copy().reset_index(drop=True)

        # Strict cluster isolation across held-out and training sources
        held_cids = set(work_df[in_held_mask]["dedup_cluster_id"].tolist())
        train_cids = set(train_pool_df["dedup_cluster_id"].tolist())
        cross_cids = sorted(held_cids & train_cids)

        if cross_cids:
            cross_set = set(cross_cids)
            train_pool_df = train_pool_df[~train_pool_df["dedup_cluster_id"].isin(cross_set)].reset_index(drop=True)
            if not drop_label_conflicts:
                # If cross-label cluster spans held-out and train, drop from test_loso too
                cross_conflict_cids = cross_set & conflict_cids
                if cross_conflict_cids:
                    test_df = test_df[~test_df["dedup_cluster_id"].isin(cross_conflict_cids)].reset_index(drop=True)
            print(f"  [Fold {k}] Strict cluster isolation dropped cross-source dedup_cluster_ids from train/val: {cross_cids}", flush=True)
        else:
            print(f"  [Fold {k}] Cross-source boundary clusters dropped from train/val: []", flush=True)

        train_df, val_df = _split_train_val_clusters(train_pool_df, val_frac=val_frac, seed=seed + k)

        # Hard per-fold assertions
        _validate_fold(k, train_df, val_df, test_df)

        fold_dir = output_dir / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(fold_dir / "train.csv", index=False)
        val_df.to_csv(fold_dir / "val.csv", index=False)
        test_df.to_csv(fold_dir / "test_loso.csv", index=False)

        test_support = {
            str(cls): int(cnt)
            for cls, cnt in test_df["label"].value_counts().sort_index().items()
        }
        for cls, src in (
            test_df[["label", "source_dataset"]].drop_duplicates().itertuples(index=False, name=None)
        ):
            observed_test_pairs.append((str(cls), str(src)))

        fold_records.append({
            "fold": k,
            "held_out_sources": held_sources,
            "dropped_cross_source_cluster_ids": cross_cids,
            "train_rows": int(len(train_df)),
            "train_clusters": int(train_df["dedup_cluster_id"].nunique()),
            "val_rows": int(len(val_df)),
            "val_clusters": int(val_df["dedup_cluster_id"].nunique()),
            "test_loso_rows": int(len(test_df)),
            "test_loso_clusters": int(test_df["dedup_cluster_id"].nunique()),
            "test_loso_class_support": test_support,
        })

    # 4. Hard global assertion: every (class, source) pair of every LOSO_TESTABLE class appears in test_loso exactly once
    expected_pairs: Set[Tuple[str, str]] = set()
    for cls in testable_classes:
        for src in work_df[work_df["label"] == cls]["source_dataset"].astype(str).unique():
            expected_pairs.add((str(cls), str(src)))

    assert len(observed_test_pairs) == len(set(observed_test_pairs)), (
        "Duplicate (class, source) pair appeared in test_loso across folds!"
    )
    assert set(observed_test_pairs) == expected_pairs, (
        f"Mismatch in tested (class, source) pairs! "
        f"Missing={expected_pairs - set(observed_test_pairs)}, "
        f"Unexpected={set(observed_test_pairs) - expected_pairs}"
    )

    manifest = {
        "clusters_csv": str(clusters_csv),
        "output_dir": str(output_dir),
        "val_frac": val_frac,
        "seed": seed,
        "drop_label_conflicts": drop_label_conflicts,
        "conflicting_cluster_count": len(conflict_cids),
        "conflicting_row_count": int(len(conflict_df)),
        "excluded_per_class": excluded_per_class,
        "testable_classes": testable_classes,
        "untested_classes": untested_classes,
        "num_folds": len(fold_records),
        "expected_test_class_source_pairs": len(expected_pairs),
        "folds": fold_records,
    }
    manifest_path = output_dir / "folds_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== LOSO FOLD SUMMARY TABLE ===", flush=True)
    header = (
        f"{'Fold':<4} | {'Train Rows (Clu)':<18} | {'Val Rows (Clu)':<16} | "
        f"{'Test Rows (Clu)':<17} | {'Held-Out Sources'}"
    )
    print(header, flush=True)
    print("-" * max(len(header), 100), flush=True)
    for rec in fold_records:
        tr_s = f"{rec['train_rows']} ({rec['train_clusters']})"
        va_s = f"{rec['val_rows']} ({rec['val_clusters']})"
        te_s = f"{rec['test_loso_rows']} ({rec['test_loso_clusters']})"
        print(
            f"{rec['fold']:<4} | {tr_s:<18} | {va_s:<16} | {te_s:<17} | {', '.join(rec['held_out_sources'])}",
            flush=True,
        )

    print("\n=== PER-FOLD TEST_LOSO CLASS SUPPORT ===", flush=True)
    for rec in fold_records:
        print(f"\nFold {rec['fold']} (total test_loso={rec['test_loso_rows']:,} rows, {len(rec['test_loso_class_support'])} classes):", flush=True)
        for cls in canonical_order:
            if cls in rec["test_loso_class_support"]:
                print(f"  {cls:<32}: {rec['test_loso_class_support'][cls]:>5}", flush=True)

    print(
        f"\n[loso.py] All 5 hard assertions PASSED. "
        f"Verified {len(observed_test_pairs)}/{len(expected_pairs)} (class, source) pairs tested exactly once.",
        flush=True,
    )
    print(f"[loso.py] Saved manifest to: {manifest_path}", flush=True)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free LOSO folds from dedup_clusters.csv.")
    parser.add_argument(
        "--clusters_csv",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso" / "dedup_clusters.csv"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso" / "folds"),
    )
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drop_label_conflicts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop dedup_cluster_ids spanning >1 distinct label (default: True)",
    )
    args = parser.parse_args(argv)

    generate_loso_folds(
        clusters_csv=Path(args.clusters_csv),
        output_dir=Path(args.output_dir),
        val_frac=args.val_frac,
        seed=args.seed,
        drop_label_conflicts=args.drop_label_conflicts,
    )


if __name__ == "__main__":
    main()
