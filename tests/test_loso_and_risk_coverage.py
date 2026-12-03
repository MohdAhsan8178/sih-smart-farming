"""Unit tests for L2 LOSO fold generator (train/loso.py) and L5 risk-coverage audit (scripts/risk_coverage.py)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.rejection import softmax
from scripts.risk_coverage import compute_nll_and_ece, compute_risk_coverage_table
from train.loso import generate_loso_folds


def test_loso_fold_generator_assertions_and_isolation(tmp_path: Path):
    """Verify all 5 hard assertions, single-source exclusion, conflict removal, and exact coverage."""
    rows = []
    cid = 0
    # 2 testable classes across 3 sources (2 clean clusters each per (class, source))
    for cls in ["rice__blast", "rice__normal"]:
        for src in ["src_a", "src_b", "src_c"]:
            for k in range(2):
                rows.append({
                    "path": f"data/{src}/{cls}_{k}.jpg",
                    "label": cls,
                    "source_dataset": src,
                    "orig_folder": cls,
                    "orig_group_id": cid,
                    "dedup_cluster_id": cid,
                    "cluster_size": 1,
                })
                cid += 1

    # 1 single-source class (only in src_a)
    for k in range(2):
        rows.append({
            "path": f"data/src_a/rice__downy_mildew_{k}.jpg",
            "label": "rice__downy_mildew",
            "source_dataset": "src_a",
            "orig_folder": "rice__downy_mildew",
            "orig_group_id": cid,
            "dedup_cluster_id": cid,
            "cluster_size": 1,
        })
        cid += 1

    # 1 cross-source duplicate cluster (cluster 100) spanning src_a and src_b for rice__blast
    cross_source_cid = 100
    rows.append({
        "path": "data/src_a/shared_blast.jpg",
        "label": "rice__blast",
        "source_dataset": "src_a",
        "orig_folder": "rice__blast",
        "orig_group_id": 100,
        "dedup_cluster_id": cross_source_cid,
        "cluster_size": 2,
    })
    rows.append({
        "path": "data/src_b/shared_blast.jpg",
        "label": "rice__blast",
        "source_dataset": "src_b",
        "orig_folder": "rice__blast",
        "orig_group_id": 101,
        "dedup_cluster_id": cross_source_cid,
        "cluster_size": 2,
    })

    # 1 cross-label duplicate cluster (cluster 200) in src_c
    cross_label_cid = 200
    conflict_paths = {
        "data/src_c/conflict_blast.jpg",
        "data/src_c/conflict_normal.jpg",
    }
    rows.append({
        "path": "data/src_c/conflict_blast.jpg",
        "label": "rice__blast",
        "source_dataset": "src_c",
        "orig_folder": "rice__blast",
        "orig_group_id": 200,
        "dedup_cluster_id": cross_label_cid,
        "cluster_size": 2,
    })
    rows.append({
        "path": "data/src_c/conflict_normal.jpg",
        "label": "rice__normal",
        "source_dataset": "src_c",
        "orig_folder": "rice__normal",
        "orig_group_id": 201,
        "dedup_cluster_id": cross_label_cid,
        "cluster_size": 2,
    })

    clusters_csv = tmp_path / "dedup_clusters.csv"
    pd.DataFrame(rows).to_csv(clusters_csv, index=False)

    folds_dir = tmp_path / "folds"
    manifest = generate_loso_folds(
        clusters_csv=clusters_csv,
        output_dir=folds_dir,
        val_frac=0.25,
        seed=42,
        drop_label_conflicts=True,
    )

    assert manifest["conflicting_cluster_count"] == 1
    assert manifest["conflicting_row_count"] == 2
    assert manifest["testable_classes"] == ["rice__normal", "rice__blast"]
    assert manifest["untested_classes"] == ["rice__downy_mildew"]
    assert manifest["expected_test_class_source_pairs"] == 6

    total_test_rows = 0
    seen_test_paths = []
    seen_test_pairs = set()

    for f_rec in manifest["folds"]:
        k = f_rec["fold"]
        fold_dir = folds_dir / f"fold_{k}"
        tr = pd.read_csv(fold_dir / "train.csv")
        va = pd.read_csv(fold_dir / "val.csv")
        te = pd.read_csv(fold_dir / "test_loso.csv")

        # Hard assertions 1 & 2: source disjointness
        assert set(tr["source_dataset"]).isdisjoint(set(te["source_dataset"]))
        assert set(va["source_dataset"]).isdisjoint(set(te["source_dataset"]))

        # Hard assertion 3: cluster and path pairwise disjointness
        assert set(tr["dedup_cluster_id"]).isdisjoint(set(va["dedup_cluster_id"]))
        assert set(tr["dedup_cluster_id"]).isdisjoint(set(te["dedup_cluster_id"]))
        assert set(va["dedup_cluster_id"]).isdisjoint(set(te["dedup_cluster_id"]))
        assert set(tr["path"]).isdisjoint(set(va["path"]))
        assert set(tr["path"]).isdisjoint(set(te["path"]))
        assert set(va["path"]).isdisjoint(set(te["path"]))

        # Hard assertion 4: every test label has >= 1 row in train
        assert set(te["label"]).issubset(set(tr["label"]))

        # Cross-label cluster 200 is completely dropped
        all_fold_paths = set(tr["path"]) | set(va["path"]) | set(te["path"])
        assert all_fold_paths.isdisjoint(conflict_paths)
        assert cross_label_cid not in set(tr["dedup_cluster_id"])
        assert cross_label_cid not in set(va["dedup_cluster_id"])
        assert cross_label_cid not in set(te["dedup_cluster_id"])

        # Single-source class (src_a only) is excluded from train/val/test when src_a is held out
        held = set(f_rec["held_out_sources"])
        if "src_a" in held:
            assert "rice__downy_mildew" not in set(tr["label"])
            assert "rice__downy_mildew" not in set(va["label"])
            assert "rice__downy_mildew" not in set(te["label"])
        else:
            assert "rice__downy_mildew" in (set(tr["label"]) | set(va["label"]))
            assert "rice__downy_mildew" not in set(te["label"])

        # Cross-source cluster 100 never appears in train/val when either src_a or src_b is held out
        if ("src_a" in held or "src_b" in held) and not ({"src_a", "src_b"} <= held):
            assert cross_source_cid not in set(tr["dedup_cluster_id"])
            assert cross_source_cid not in set(va["dedup_cluster_id"])

        total_test_rows += len(te)
        seen_test_paths.extend(te["path"].tolist())
        for cls, src in te[["label", "source_dataset"]].drop_duplicates().itertuples(index=False, name=None):
            assert (cls, src) not in seen_test_pairs
            seen_test_pairs.add((cls, src))

    # 14 clean testable rows (6+1 blast + 6+1 normal) appear in test_loso exactly once
    assert total_test_rows == 14
    assert len(seen_test_paths) == 14
    assert len(set(seen_test_paths)) == 14
    assert len(seen_test_pairs) == 6


def test_risk_coverage_and_ece_exact_4_sample_synthetic():
    """Verify exact selective risk at 100%/50%, exact 15-bin ECE, and T > 1.0 calibration monotonicity."""
    # Distinct MSP values strictly inside separate 1/15 bins:
    # 0.90 (bin 13), 0.57 (bin 8), 0.77 (bin 11), 0.43 (bin 6)
    target_msps = [0.90, 0.57, 0.77, 0.43]
    logits = np.array(
        [[np.log(p), np.log((1.0 - p) / 2.0), np.log((1.0 - p) / 2.0)] for p in target_msps],
        dtype=np.float64,
    )
    y_true = np.array([0, 1, 0, 2], dtype=np.int64)  # predictions are all class 0 -> [T, F, T, F]

    probs_t1 = softmax(logits, T=1.0)
    msp_t1 = np.max(probs_t1, axis=1)
    preds_t1 = np.argmax(probs_t1, axis=1)
    correct = preds_t1 == y_true

    assert msp_t1 == pytest.approx(np.array(target_msps), abs=1e-12)
    assert preds_t1.tolist() == [0, 0, 0, 0]
    assert correct.tolist() == [True, False, True, False]

    rc_rows = compute_risk_coverage_table(msp_t1, correct, coverages_pct=(100, 50))
    row_100 = rc_rows[0]
    row_50 = rc_rows[1]

    assert row_100["target_coverage_pct"] == 100
    assert row_100["n_accepted"] == 4
    assert row_100["selective_risk"] == pytest.approx(0.50, abs=1e-12)
    assert row_100["accepted_accuracy"] == pytest.approx(0.50, abs=1e-12)
    assert row_100["score_threshold"] == pytest.approx(0.43, abs=1e-12)

    assert row_50["target_coverage_pct"] == 50
    assert row_50["n_accepted"] == 2
    assert row_50["selective_risk"] == pytest.approx(0.0, abs=1e-12)
    assert row_50["accepted_accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert row_50["score_threshold"] == pytest.approx(0.77, abs=1e-12)

    # Exact hand-computed 15-bin ECE: (|1-0.90| + |0-0.57| + |1-0.77| + |0-0.43|) / 4 = 1.33 / 4 = 0.3325
    _, ece_t1, _ = compute_nll_and_ece(logits, y_true, temperature=1.0, n_bins=15)
    assert ece_t1 == pytest.approx(0.3325, abs=1e-12)

    # T > 1.0 strictly decreases max softmax probability for non-uniform logits while keeping argmax identical
    probs_t2 = softmax(logits, T=2.0)
    msp_t2 = np.max(probs_t2, axis=1)
    preds_t2 = np.argmax(probs_t2, axis=1)
    assert np.all(msp_t2 < msp_t1)
    assert np.array_equal(preds_t2, preds_t1)
