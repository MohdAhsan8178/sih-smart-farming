"""Unit tests for L4 shortcut probes (scripts/run_shortcut_probes.py) and train/bias_audit.py."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, NUM_CLASSES
from scripts.run_shortcut_probes import (
    apply_center_blackout_rgb,
    evaluate_shortcut_gates,
    fit_source_linear_probe,
)
from train.bias_audit import run_bias_audit


def test_bias_audit_runs_without_nameerror(tmp_path: Path):
    """Verify train/bias_audit.py runs cleanly on a tiny synthetic set without NameError."""
    classes = ["rice__normal", "rice__blast", "not_crop"]
    rng = np.random.default_rng(7)
    train_rows = []
    test_rows = []

    for split_name, bucket, n_per_cls in [("train", train_rows, 4), ("test", test_rows, 2)]:
        for c_idx, cls in enumerate(classes):
            for i in range(n_per_cls):
                rel_p = f"imgs/{split_name}_{cls}_{i}.png"
                abs_p = tmp_path / rel_p
                abs_p.parent.mkdir(parents=True, exist_ok=True)
                img = np.full((32, 32, 3), fill_value=40 + 60 * c_idx, dtype=np.uint8)
                noise = rng.integers(0, 10, size=(32, 32, 3), dtype=np.uint8)
                cv2.imwrite(str(abs_p), img + noise)
                bucket.append({"path": rel_p, "label": cls})

    pd.DataFrame(train_rows).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(test_rows).to_csv(tmp_path / "test_indist.csv", index=False)

    out_json = tmp_path / "bias_audit.json"
    res = run_bias_audit(
        splits_dir=tmp_path,
        output_json=out_json,
        root_dir=tmp_path,
        workers=1,
    )

    assert out_json.exists()
    acc_all = res["background_only_accuracy_including_not_crop"]
    acc_crop = res["background_only_accuracy_excluding_not_crop"]
    assert np.isfinite(acc_all) and 0.0 <= acc_all <= 1.0
    assert np.isfinite(acc_crop) and 0.0 <= acc_crop <= 1.0


def test_center_60_blackout_mask_geometry():
    """Verify apply_center_blackout_rgb zeroes [45:179, 45:179] and leaves borders unchanged."""
    rng = np.random.default_rng(123)
    img = rng.integers(10, 250, size=(224, 224, 3), dtype=np.uint8)

    masked, sl = apply_center_blackout_rgb(img, frac=0.60)
    assert sl == (45, 179, 45, 179)

    # Central 60% rectangle is strictly zero
    assert np.all(masked[45:179, 45:179, :] == 0)

    # All four border strips are completely unchanged
    assert np.array_equal(masked[:45, :, :], img[:45, :, :])
    assert np.array_equal(masked[179:, :, :], img[179:, :, :])
    assert np.array_equal(masked[:, :45, :], img[:, :45, :])
    assert np.array_equal(masked[:, 179:, :], img[:, 179:, :])


def test_source_linear_probe_separates_synthetic_features():
    """Verify source linear probe gets 1.0 on separable features and rejects cluster overlap."""
    rng = np.random.default_rng(42)
    n_per_src = 20
    # 3 sources with linearly separable means along dims 0, 1, 2
    x_tr_list, y_tr_list, c_tr_list = [], [], []
    x_te_list, y_te_list, c_te_list = [], [], []

    for s_idx, src in enumerate(["src_a", "src_b", "src_c"]):
        mean = np.zeros(8)
        mean[s_idx] = 8.0
        x_tr_list.append(rng.normal(loc=mean, scale=0.3, size=(n_per_src, 8)))
        y_tr_list.extend([src] * n_per_src)
        c_tr_list.extend(range(s_idx * 100, s_idx * 100 + n_per_src))

        x_te_list.append(rng.normal(loc=mean, scale=0.3, size=(n_per_src, 8)))
        y_te_list.extend([src] * n_per_src)
        c_te_list.extend(range(1000 + s_idx * 100, 1000 + s_idx * 100 + n_per_src))

    X_tr = np.vstack(x_tr_list)
    X_te = np.vstack(x_te_list)

    res = fit_source_linear_probe(
        X_train=X_tr,
        y_train=y_tr_list,
        cids_train=c_tr_list,
        X_test=X_te,
        y_test=y_te_list,
        cids_test=c_te_list,
        seed=42,
    )
    assert res["num_sources"] == 3
    assert res["probe_top1_accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert res["probe_macro_f1"] == pytest.approx(1.0, abs=1e-12)
    assert res["chance_accuracy"] == pytest.approx(1.0 / 3.0, abs=1e-12)

    # Leaking a shared cluster ID across train/test must raise ValueError
    c_te_leaked = list(c_te_list)
    c_te_leaked[0] = c_tr_list[0]
    with pytest.raises(ValueError, match="Cluster leakage"):
        fit_source_linear_probe(
            X_train=X_tr,
            y_train=y_tr_list,
            cids_train=c_tr_list,
            X_test=X_te,
            y_test=y_te_list,
            cids_test=c_te_leaked,
            seed=42,
        )


def test_shortcut_gate_checker_passes_and_fails_strictly():
    """Verify gate checker passes strictly below thresholds and fails with exact reasons above."""
    clean_per_class = {c: 0.04 for c in CLASS_NAMES}
    res_pass = evaluate_shortcut_gates(
        bg_overall_acc=0.04,
        per_class_acc=clean_per_class,
        border_acc_incl=0.05,
        border_acc_excl=0.05,
        num_classes=NUM_CLASSES,
    )
    assert res_pass["passed"] is True
    assert res_pass["failures"] == []

    # Fail on max per-class > 10.0%
    bad_per_class = dict(clean_per_class)
    bad_per_class["rice__leaf_roller"] = 0.25
    res_fail_cls = evaluate_shortcut_gates(
        bg_overall_acc=0.04,
        per_class_acc=bad_per_class,
        border_acc_incl=0.05,
        border_acc_excl=0.05,
        num_classes=NUM_CLASSES,
    )
    assert res_fail_cls["passed"] is False
    assert any("rice__leaf_roller" in msg and "10.00%" in msg for msg in res_fail_cls["failures"])

    # Fail on bg_overall >= 2x chance and border >= 2x chance
    res_fail_all = evaluate_shortcut_gates(
        bg_overall_acc=0.10,
        per_class_acc=clean_per_class,
        border_acc_incl=0.15,
        border_acc_excl=0.14,
        num_classes=NUM_CLASSES,
    )
    assert res_fail_all["passed"] is False
    assert any("bg_only_overall" in msg for msg in res_fail_all["failures"])
    assert any("border_audit_incl_not_crop" in msg for msg in res_fail_all["failures"])
    assert any("border_audit_excl_not_crop" in msg for msg in res_fail_all["failures"])
