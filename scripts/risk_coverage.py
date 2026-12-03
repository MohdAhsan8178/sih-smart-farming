#!/usr/bin/env python3
"""L5 Risk-Coverage & Temperature Calibration Audit on baseline_v3 logits.

Evaluates baseline_v3 pre-softmax logits on test_sourceheldout and test_indist
across three temperatures:
  - T_CAL (current production temperature from configs/train_config.py)
  - T = 1.0 (uncalibrated)
  - T_ood_diag (DIAGNOSTIC_ONLY_FITTED_ON_HELDOUT via L-BFGS NLL on test_sourceheldout)

Computes Top-1, Macro-F1 (present classes), NLL, 15-bin ECE, risk-coverage tables
at 100%, 80%, 50%, 30%, 10% ranked by MSP and negative open-set energy (-E(x)),
and the dual-gate operating point report at (TAU_CONF, TAU_ENERGY).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.classes import CLASS_NAMES, CROP_COLS, IDX
from configs.train_config import T_CAL, TAU_CONF, TAU_ENERGY
from core.rejection import open_set_energy, softmax, stable_logsumexp

COVERAGE_LEVELS: Tuple[int, ...] = (100, 80, 50, 30, 10)


def compute_nll_and_ece(
    logits: np.ndarray,
    y_true: np.ndarray,
    temperature: float,
    n_bins: int = 15,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Compute NLL and equal-width 15-bin ECE at a given temperature."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    lse = stable_logsumexp(scaled, axis=1, keepdims=True)
    log_probs = scaled - lse
    nll = float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))

    probs = softmax(logits, T=float(temperature))
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)

    n = len(y_true)
    ece = 0.0
    bin_rows: List[Dict[str, Any]] = []
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        if b == 0:
            mask = (confs >= low) & (confs <= high)
        else:
            mask = (confs > low) & (confs <= high)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_acc = float(np.mean(accs[mask]))
            mean_conf = float(np.mean(confs[mask]))
            ece += (cnt / n) * abs(mean_acc - mean_conf)
        else:
            mean_acc = None
            mean_conf = None
        bin_rows.append({
            "bin": b,
            "low": low,
            "high": high,
            "count": cnt,
            "accuracy": mean_acc,
            "confidence": mean_conf,
        })
    return nll, float(ece), bin_rows


def compute_macro_f1_present(preds: np.ndarray, y_true: np.ndarray) -> float:
    """Compute unweighted Macro-F1 across classes present in y_true."""
    present = np.unique(y_true)
    f1s: List[float] = []
    for c in present:
        tp = int(np.sum((preds == c) & (y_true == c)))
        fp = int(np.sum((preds == c) & (y_true != c)))
        fn = int(np.sum((preds != c) & (y_true == c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def fit_temperature_lbfgs(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive scalar temperature via L-BFGS minimizing NLL (diagnostic only)."""
    logits_t = torch.tensor(np.asarray(logits, dtype=np.float64), dtype=torch.float64)
    targets_t = torch.tensor(np.asarray(y_true, dtype=np.int64), dtype=torch.long)
    log_temp = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS(
        [log_temp],
        lr=0.1,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp)
        loss = criterion(logits_t / temp, targets_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).item())


def compute_risk_coverage_table(
    scores: np.ndarray,
    correct: np.ndarray,
    coverages_pct: Sequence[int] = COVERAGE_LEVELS,
) -> List[Dict[str, Any]]:
    """Compute selective risk and accepted accuracy at exact target coverages."""
    n = len(scores)
    order = np.argsort(-scores, kind="mergesort")
    rows: List[Dict[str, Any]] = []
    for cov_pct in coverages_pct:
        if cov_pct == 100:
            n_acc = n
        else:
            n_acc = max(1, int(round(n * (cov_pct / 100.0))))
        acc_idx = order[:n_acc]
        acc_accuracy = float(np.mean(correct[acc_idx]))
        sel_risk = float(1.0 - acc_accuracy)
        threshold = float(scores[acc_idx[-1]])
        rows.append({
            "target_coverage_pct": int(cov_pct),
            "coverage": float(n_acc / n),
            "n_accepted": int(n_acc),
            "n_total": int(n),
            "selective_risk": sel_risk,
            "accepted_accuracy": acc_accuracy,
            "score_threshold": threshold,
        })
    return rows


def compute_dual_gate_operating_point(
    logits: np.ndarray,
    y_true: np.ndarray,
    temperature: float,
    tau_conf: float = TAU_CONF,
    tau_energy: float = TAU_ENERGY,
) -> Dict[str, Any]:
    """Evaluate production dual-gate rejection (TAU_CONF, TAU_ENERGY) at temperature T."""
    probs = softmax(logits, T=float(temperature))
    msp = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = preds == y_true

    # Energy is computed on RAW logits (T=1.0), matching core/rejection.py::decide()
    energy = open_set_energy(logits, CROP_COLS, T=1.0)

    rej_conf = msp < tau_conf
    rej_energy = energy > tau_energy
    rej_either = rej_conf | rej_energy
    accepted = ~rej_either

    n = len(y_true)
    n_acc = int(np.sum(accepted))
    acc_wrong = accepted & (~correct)
    all_wrong = ~correct

    return {
        "temperature": float(temperature),
        "tau_conf": float(tau_conf),
        "tau_energy": float(tau_energy),
        "n_total": int(n),
        "pct_rejected_conf": float(100.0 * np.mean(rej_conf)),
        "pct_rejected_energy": float(100.0 * np.mean(rej_energy)),
        "pct_rejected_either": float(100.0 * np.mean(rej_either)),
        "pct_accepted": float(100.0 * np.mean(accepted)),
        "n_accepted": n_acc,
        "error_rate_among_accepted": float(1.0 - np.mean(correct[accepted])) if n_acc > 0 else None,
        "accepted_accuracy": float(np.mean(correct[accepted])) if n_acc > 0 else None,
        "mean_conf_accepted_wrong": float(np.mean(msp[acc_wrong])) if np.any(acc_wrong) else None,
        "n_accepted_wrong": int(np.sum(acc_wrong)),
        "median_conf_all_wrong": float(np.median(msp[all_wrong])) if np.any(all_wrong) else None,
        "n_all_wrong": int(np.sum(all_wrong)),
    }


def _load_split_logits_and_labels(
    logits_dir: Path,
    splits_dir: Path,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    logits = np.load(logits_dir / f"{split_name}_logits.npy")
    with open(logits_dir / f"{split_name}_paths.json", "r") as f:
        paths_meta = json.load(f)
    split_df = pd.read_csv(splits_dir / f"{split_name}.csv")
    if [x["path"] for x in paths_meta] != split_df["path"].tolist():
        raise ValueError(f"Path alignment mismatch between {split_name}_paths.json and {split_name}.csv")
    y_true = np.array([IDX[lbl] for lbl in split_df["label"].tolist()], dtype=np.int64)
    if len(logits) != len(y_true):
        raise ValueError(f"Row count mismatch for {split_name}: logits={len(logits)} vs labels={len(y_true)}")
    return logits, y_true


def _save_plot(
    summary_data: Dict[str, Any],
    output_png: Path,
) -> None:
    """Plot risk-coverage curves (MSP & -E(x)) and 15-bin reliability diagrams."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    ax_rc, ax_rel = axes

    # Panel 1: Risk-Coverage curves on test_sourceheldout vs test_indist
    plot_specs = [
        ("test_sourceheldout", "T_CAL", "msp", "-", "o", "#d62728", "Held-out MSP (T_CAL=0.6162)"),
        ("test_sourceheldout", "T_1.0", "msp", "--", "s", "#ff7f0e", "Held-out MSP (T=1.0)"),
        ("test_sourceheldout", "T_ood_diag", "msp", ":", "^", "#9467bd", "Held-out MSP (T_ood_diag)"),
        ("test_sourceheldout", "T_1.0", "neg_energy", "-.", "d", "#8c564b", "Held-out -E(x)"),
        ("test_indist", "T_CAL", "msp", "-", "o", "#1f77b4", "In-Dist MSP (T_CAL=0.6162)"),
        ("test_indist", "T_1.0", "neg_energy", "-.", "d", "#2ca02c", "In-Dist -E(x)"),
    ]
    for split_name, temp_tag, rank_key, ls, marker, color, label in plot_specs:
        rows = summary_data["splits"][split_name]["temperatures"][temp_tag]["risk_coverage"][rank_key]
        covs = [r["target_coverage_pct"] for r in rows]
        risks = [r["selective_risk"] * 100.0 for r in rows]
        ax_rc.plot(covs, risks, linestyle=ls, marker=marker, color=color, linewidth=1.8, label=label)

    ax_rc.set_title("Risk-Coverage Curves (Selective Risk % vs Coverage %)", fontweight="bold")
    ax_rc.set_xlabel("Coverage (%)")
    ax_rc.set_ylabel("Selective Risk / Error Rate (%)")
    ax_rc.set_xlim(5, 105)
    ax_rc.set_ylim(-2, 80)
    ax_rc.grid(True, alpha=0.3)
    ax_rc.legend(fontsize=8, loc="best")

    # Panel 2: 15-bin Reliability Diagram on test_sourceheldout
    ax_rel.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    rel_specs = [
        ("T_CAL", "o-", "#d62728", f"T_CAL={summary_data['temperatures']['T_CAL']:.4f}"),
        ("T_1.0", "s--", "#ff7f0e", "T=1.0000"),
        ("T_ood_diag", "^:", "#9467bd", f"T_ood_diag={summary_data['temperatures']['T_ood_diag']:.4f} (DIAGNOSTIC ONLY)"),
    ]
    for temp_tag, fmt, color, lbl in rel_specs:
        rec = summary_data["splits"]["test_sourceheldout"]["temperatures"][temp_tag]
        bins = rec["ece_bins"]
        xs = [b["confidence"] for b in bins if b["count"] > 0]
        ys = [b["accuracy"] for b in bins if b["count"] > 0]
        ax_rel.plot(xs, ys, fmt, color=color, linewidth=1.8, label=f"{lbl} (ECE={rec['ece_15bin']:.4f})")

    ax_rel.set_title("test_sourceheldout 15-Bin Reliability Diagram", fontweight="bold")
    ax_rel.set_xlabel("Mean Predicted Confidence")
    ax_rel.set_ylabel("Empirical Accuracy")
    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.0)
    ax_rel.grid(True, alpha=0.3)
    ax_rel.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close()


def run_risk_coverage_audit(
    logits_dir: Path,
    splits_dir: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """Run full L5 risk-coverage & calibration audit and write JSON/CSV/PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sh_logits, sh_y = _load_split_logits_and_labels(logits_dir, splits_dir, "test_sourceheldout")
    id_logits, id_y = _load_split_logits_and_labels(logits_dir, splits_dir, "test_indist")

    t_ood_diag = fit_temperature_lbfgs(sh_logits, sh_y)
    temps: List[Tuple[str, float, str]] = [
        ("T_CAL", float(T_CAL), "PRODUCTION_CONFIG"),
        ("T_1.0", 1.0, "UNCALIBRATED"),
        ("T_ood_diag", float(t_ood_diag), "DIAGNOSTIC_ONLY_FITTED_ON_HELDOUT"),
    ]

    split_inputs = {
        "test_sourceheldout": (sh_logits, sh_y),
        "test_indist": (id_logits, id_y),
    }

    summary: Dict[str, Any] = {
        "logits_dir": str(logits_dir),
        "splits_dir": str(splits_dir),
        "temperatures": {
            "T_CAL": float(T_CAL),
            "T_1.0": 1.0,
            "T_ood_diag": float(t_ood_diag),
            "T_ood_diag_label": "DIAGNOSTIC_ONLY_FITTED_ON_HELDOUT",
        },
        "production_gates": {
            "TAU_CONF": float(TAU_CONF),
            "TAU_ENERGY": float(TAU_ENERGY),
        },
        "splits": {},
    }

    csv_rows: List[Dict[str, Any]] = []

    print("=== L5 RISK-COVERAGE & CALIBRATION AUDIT ===", flush=True)
    print(
        f"Temperatures: T_CAL={T_CAL:.4f} (production) | T=1.0000 (uncalibrated) | "
        f"T_ood_diag={t_ood_diag:.4f} [DIAGNOSTIC_ONLY_FITTED_ON_HELDOUT]",
        flush=True,
    )

    for split_name, (logits, y_true) in split_inputs.items():
        neg_energy = -open_set_energy(logits, CROP_COLS, T=1.0)
        preds = np.argmax(logits, axis=1)
        correct = preds == y_true
        top1 = float(np.mean(correct))
        macro_f1 = compute_macro_f1_present(preds, y_true)

        split_payload: Dict[str, Any] = {
            "n_samples": int(len(y_true)),
            "top1_accuracy": top1,
            "macro_f1_present": macro_f1,
            "temperatures": {},
            "dual_gate_operating_points": {},
        }

        print(
            f"\n--- SPLIT: {split_name} (N={len(y_true):,}, Top-1={top1*100:.2f}%, Macro-F1={macro_f1*100:.2f}%) ---",
            flush=True,
        )

        for temp_tag, temp_val, temp_role in temps:
            nll, ece, bin_rows = compute_nll_and_ece(logits, y_true, temperature=temp_val, n_bins=15)
            probs = softmax(logits, T=temp_val)
            msp = np.max(probs, axis=1)

            rc_msp = compute_risk_coverage_table(msp, correct, COVERAGE_LEVELS)
            rc_energy = compute_risk_coverage_table(neg_energy, correct, COVERAGE_LEVELS)

            split_payload["temperatures"][temp_tag] = {
                "temperature": float(temp_val),
                "role": temp_role,
                "top1_accuracy": top1,
                "macro_f1_present": macro_f1,
                "nll": nll,
                "ece_15bin": ece,
                "ece_bins": bin_rows,
                "risk_coverage": {
                    "msp": rc_msp,
                    "neg_energy": rc_energy,
                },
            }

            print(
                f"\n  [{temp_tag}: T={temp_val:.4f} | {temp_role}] "
                f"Top-1={top1*100:.2f}% | Macro-F1={macro_f1*100:.2f}% | NLL={nll:.4f} | 15-bin ECE={ece:.4f}",
                flush=True,
            )
            for rank_name, rc_rows in [("MSP", rc_msp), ("-E(x)", rc_energy)]:
                print(f"    Ranking: {rank_name}", flush=True)
                print(
                    f"      {'Cov%':>4} | {'n_acc':>6} | {'SelRisk':>8} | {'AccAcc':>8} | {'Threshold':>10}",
                    flush=True,
                )
                for r in rc_rows:
                    print(
                        f"      {r['target_coverage_pct']:>4}% | {r['n_accepted']:>6} | "
                        f"{r['selective_risk']*100:>7.2f}% | {r['accepted_accuracy']*100:>7.2f}% | "
                        f"{r['score_threshold']:>10.4f}",
                        flush=True,
                    )
                    csv_rows.append({
                        "split": split_name,
                        "temp_tag": temp_tag,
                        "temperature": float(temp_val),
                        "temp_role": temp_role,
                        "top1_accuracy": top1,
                        "macro_f1_present": macro_f1,
                        "nll": nll,
                        "ece_15bin": ece,
                        "ranking": rank_name,
                        "target_coverage_pct": r["target_coverage_pct"],
                        "coverage": r["coverage"],
                        "n_accepted": r["n_accepted"],
                        "selective_risk": r["selective_risk"],
                        "accepted_accuracy": r["accepted_accuracy"],
                        "score_threshold": r["score_threshold"],
                    })

        print(f"\n  Dual-Gate Operating Point (TAU_CONF={TAU_CONF}, TAU_ENERGY={TAU_ENERGY}) on {split_name}:", flush=True)
        for temp_tag, temp_val in [("T_CAL", float(T_CAL)), ("T_1.0", 1.0)]:
            dg = compute_dual_gate_operating_point(
                logits=logits,
                y_true=y_true,
                temperature=temp_val,
                tau_conf=float(TAU_CONF),
                tau_energy=float(TAU_ENERGY),
            )
            split_payload["dual_gate_operating_points"][temp_tag] = dg
            err_acc_str = f"{dg['error_rate_among_accepted']*100:.2f}%" if dg["error_rate_among_accepted"] is not None else "N/A"
            mean_aw_str = f"{dg['mean_conf_accepted_wrong']:.4f}" if dg["mean_conf_accepted_wrong"] is not None else "N/A"
            med_w_str = f"{dg['median_conf_all_wrong']:.4f}" if dg["median_conf_all_wrong"] is not None else "N/A"
            print(
                f"    [{temp_tag} T={temp_val:.4f}] rej_conf={dg['pct_rejected_conf']:.2f}% | "
                f"rej_energy={dg['pct_rejected_energy']:.2f}% | rej_either={dg['pct_rejected_either']:.2f}% | "
                f"accepted={dg['pct_accepted']:.2f}% ({dg['n_accepted']}/{dg['n_total']}) | "
                f"err_accepted={err_acc_str} | mean_conf_acc_wrong={mean_aw_str} (n={dg['n_accepted_wrong']}) | "
                f"median_conf_wrong={med_w_str} (n={dg['n_all_wrong']})",
                flush=True,
            )

        summary["splits"][split_name] = split_payload

    json_path = output_dir / "l5_risk_coverage.json"
    csv_path = output_dir / "l5_risk_coverage.csv"
    png_path = output_dir / "l5_risk_coverage.png"

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    _save_plot(summary, png_path)

    print(f"\n[risk_coverage] Saved JSON to: {json_path}", flush=True)
    print(f"[risk_coverage] Saved CSV  to: {csv_path}", flush=True)
    print(f"[risk_coverage] Saved PNG  to: {png_path}", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run L5 risk-coverage and calibration audit.")
    parser.add_argument(
        "--logits_dir",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso" / "baseline_v3_eval" / "logits"),
    )
    parser.add_argument(
        "--splits_dir",
        type=str,
        default=str(ROOT / "splits_v3"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(ROOT / "artifacts" / "audit" / "loso"),
    )
    args = parser.parse_args(argv)

    run_risk_coverage_audit(
        logits_dir=Path(args.logits_dir),
        splits_dir=Path(args.splits_dir),
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
