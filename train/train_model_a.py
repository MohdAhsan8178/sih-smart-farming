"""
Training script for Model A (Stage 1 Baseline & Stage 2 Full Model).
Reference: ULTIMATE_IMPLEMENTATION_PLAN_1.md STEP 12.
"""

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid
import warnings

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    wandb = None  # type: ignore
    HAS_WANDB = False

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from timm.utils import ModelEmaV2

import configs.train_config as train_cfg
from configs.classes import CLASS_NAMES
from configs.paths import CKPT, REPORTS, ROOT, SPLITS
from configs.train_config import (
    BATCH_SIZE,
    EMA_DECAY,
    EPOCHS,
    GRAD_CLIP,
    IMAGE_SIZE,
    LABEL_SMOOTH,
    LR_BACKBONE,
    LR_HEAD,
    SEED,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from train.dataset import DEFAULT_NUM_WORKERS, PlantDataset, build_loaders, seed_worker
from train.model import build_model, get_parameter_groups
from train.transforms import eval_transform


def set_seed(seed: int = SEED, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_git_commit_hash() -> Optional[str]:
    """Attempts to retrieve the current git commit hash, returning None on failure."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def generate_wandb_id() -> str:
    """Generates an alphanumeric run ID for W&B tracking."""
    try:
        if HAS_WANDB and wandb is not None and hasattr(wandb, "util") and hasattr(wandb.util, "generate_id"):
            return str(wandb.util.generate_id())
    except Exception:
        pass
    return uuid.uuid4().hex[:8]


def get_checkpoint_wandb_id(checkpoint_path: Union[str, Path]) -> Optional[str]:
    """Retrieves wandb_run_id from checkpoint state dict if present."""
    path = Path(checkpoint_path)
    if not path.exists():
        return None
    try:
        ckpt = torch.load(path, map_location="cpu")
        return ckpt.get("wandb_run_id")
    except Exception:
        return None


def init_wandb(
    args: argparse.Namespace,
    config: Dict[str, Any],
    run_id: Optional[str] = None,
) -> Optional[str]:
    """
    Initializes W&B with graceful degradation.
    Returns active wandb run ID if successfully initialized, or None if disabled/failed.
    """
    if getattr(args, "no_wandb", False):
        print("[train_model_a] W&B disabled via --no_wandb.")
        return None

    if not HAS_WANDB or wandb is None:
        print("[train_model_a] wandb package not installed; proceeding with W&B disabled.")
        return None

    try:
        init_kwargs: Dict[str, Any] = {
            "entity": getattr(args, "wandb_entity", "prism-team"),
            "project": getattr(args, "wandb_project", "SIH"),
            "config": config,
            "resume": "allow",
        }
        if run_id is not None:
            init_kwargs["id"] = run_id

        wandb_name = getattr(args, "wandb_name", None)
        if wandb_name:
            init_kwargs["name"] = str(wandb_name)

        wandb_group = getattr(args, "wandb_group", None)
        if wandb_group:
            init_kwargs["group"] = str(wandb_group)

        raw_tags = getattr(args, "wandb_tags", "") or ""
        tags_list = [t.strip() for t in str(raw_tags).split(",") if t.strip()]
        if tags_list:
            init_kwargs["tags"] = tags_list

        run = wandb.init(**init_kwargs)
        if hasattr(wandb, "define_metric"):
            try:
                wandb.define_metric("global_step")
                wandb.define_metric("epoch")
                for prefix in ("train", "val", "gap", "lr", "sys", "recall"):
                    wandb.define_metric(f"{prefix}/*", step_metric="epoch")
                wandb.define_metric("train/step_*", step_metric="global_step")
            except Exception as e:
                print(f"[train_model_a] W&B define_metric error ignored: {e}")

        active_id = getattr(run, "id", None) if run is not None else run_id
        return active_id or run_id
    except Exception as e:
        print(f"[train_model_a] W&B init failed ({e}); proceeding with W&B disabled.")
        return None


def safe_wandb_log(data: Dict[str, Any], step: Optional[int] = None) -> None:
    """Safely logs data to W&B without interrupting training on failure."""
    try:
        if HAS_WANDB and wandb is not None and getattr(wandb, "run", None) is not None:
            if step is not None:
                wandb.log(data, step=step)
            else:
                wandb.log(data)
    except Exception as e:
        print(f"[train_model_a] W&B log error ignored: {e}")


def safe_wandb_summary(data: Dict[str, Any]) -> None:
    """Safely updates W&B summary metrics without interrupting training on failure."""
    try:
        if HAS_WANDB and wandb is not None and getattr(wandb, "run", None) is not None:
            for k, v in data.items():
                wandb.run.summary[k] = v
    except Exception as e:
        print(f"[train_model_a] W&B summary update error ignored: {e}")


def safe_wandb_finish() -> None:
    """Safely finalizes W&B run."""
    try:
        if HAS_WANDB and wandb is not None and getattr(wandb, "run", None) is not None:
            wandb.finish()
    except Exception as e:
        print(f"[train_model_a] W&B finish error ignored: {e}")


def _compute_total_grad_norm(parameters) -> float:
    """Compute total L2 gradient norm cleanly without clipping."""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.norm(torch.stack([torch.norm(g, 2.0) for g in grads]), 2.0)
    return float(total.item())


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    ema: Optional[ModelEmaV2],
    device: torch.device,
    use_amp: bool = False,
    max_steps: Optional[int] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    global_step_start: int = 0,
    base_decay: float = EMA_DECAY,
    use_ema_warmup: bool = True,
    stats_out: Optional[Dict[str, float]] = None,
    groupdro_q: Optional[torch.Tensor] = None,
    groupdro_eta: float = 0.01,
    criterion_per_sample: Optional[nn.Module] = None,
) -> Tuple[float, List[float]]:
    model.train()
    total_loss = 0.0
    step_losses: List[float] = []
    all_preds: List[int] = []
    all_targets: List[int] = []
    raw_grad_norms: List[float] = []
    n_samples = 0
    t_epoch_start = time.time()

    if scaler is None:
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break

        if len(batch) == 3:
            images, targets, group_ids = batch
        else:
            images, targets = batch
            group_ids = None

        batch_n = int(targets.shape[0])
        n_samples += batch_n

        images_dev = images.to(device, non_blocking=True)
        targets_dev = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(images_dev)
            if groupdro_q is not None and group_ids is not None and criterion_per_sample is not None:
                group_ids_dev = group_ids.to(device, non_blocking=True)
                sample_losses = criterion_per_sample(outputs, targets_dev)
                unique_groups = torch.unique(group_ids_dev)
                group_losses = torch.stack([
                    sample_losses[group_ids_dev == g].mean() for g in unique_groups
                ])
                with torch.no_grad():
                    groupdro_q[unique_groups] = groupdro_q[unique_groups] * torch.exp(
                        float(groupdro_eta) * group_losses.detach().float()
                    )
                    groupdro_q.div_(groupdro_q.sum().clamp_min(1e-12))
                q_present = groupdro_q[unique_groups]
                q_present = q_present / q_present.sum().clamp_min(1e-12)
                loss = (q_present.to(group_losses.dtype) * group_losses).sum()
            else:
                loss = criterion(outputs, targets_dev)

        scaler.scale(loss).backward()
        if GRAD_CLIP > 0.0:
            scaler.unscale_(optimizer)
            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP).item())
        else:
            if use_amp:
                scaler.unscale_(optimizer)
            grad_norm_val = _compute_total_grad_norm(model.parameters())
        raw_grad_norms.append(grad_norm_val)

        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        if ema is not None:
            if use_ema_warmup:
                current_step = global_step_start + step
                # EMA warmup: smoothly ramp decay up so initial random weights are rapidly flushed
                ema.decay = min(base_decay, (1.0 + current_step) / (10.0 + current_step))
            else:
                ema.decay = base_decay
            ema.update(model)

        loss_val = float(loss.item())
        total_loss += loss_val
        step_losses.append(loss_val)

        preds = torch.argmax(outputs.detach(), dim=1).cpu().numpy().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.numpy().tolist())

        lr_head = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else float(optimizer.param_groups[0]["lr"])
        safe_wandb_log({
            "global_step": int(global_step_start + step + 1),
            "train/step_loss": loss_val,
            "train/step_grad_norm": grad_norm_val if math.isfinite(grad_norm_val) else 0.0,
            "train/lr": float(optimizer.param_groups[0]["lr"]),
            "train/lr_head": lr_head,
        })

    epoch_train_seconds = time.time() - t_epoch_start
    n_steps = max(1, len(step_losses))

    if stats_out is not None:
        if all_targets:
            train_top1 = float(accuracy_score(all_targets, all_preds))
            present_labels = sorted(set(all_targets))
            train_macro_f1 = float(
                f1_score(
                    all_targets,
                    all_preds,
                    labels=present_labels,
                    average="macro",
                    zero_division=0,
                )
            )
        else:
            train_top1 = 0.0
            train_macro_f1 = 0.0

        finite_norms = [g for g in raw_grad_norms if math.isfinite(g)]
        grad_norm_mean = float(np.mean(finite_norms)) if finite_norms else 0.0
        grad_norm_max = float(np.max(finite_norms)) if finite_norms else 0.0
        clipped_cnt = sum(
            1 for g in raw_grad_norms
            if (not math.isfinite(g)) or (GRAD_CLIP > 0.0 and g > GRAD_CLIP)
        )
        grad_clip_frac = float(clipped_cnt / len(raw_grad_norms)) if raw_grad_norms else 0.0
        amp_scale = float(scaler.get_scale()) if use_amp else 1.0
        train_imgs_per_sec = float(n_samples / max(epoch_train_seconds, 1e-6))

        stats_out.clear()
        stats_out.update({
            "train_top1": train_top1,
            "train_macro_f1": train_macro_f1,
            "grad_norm_mean": grad_norm_mean,
            "grad_norm_max": grad_norm_max,
            "grad_clip_frac": grad_clip_frac,
            "amp_scale": amp_scale,
            "epoch_train_seconds": float(epoch_train_seconds),
            "n_samples": float(n_samples),
            "train_imgs_per_sec": train_imgs_per_sec,
        })

    return total_loss / n_steps, step_losses


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: List[str],
    max_steps: Optional[int] = None,
    criterion: Optional[nn.Module] = None,
    stats_out: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, Dict[str, float]]:
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    crit_loss_sum = 0.0
    ce_unweighted_sum = 0.0
    n_samples = 0

    for step, (images, targets) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break

        batch_n = int(targets.shape[0])
        n_samples += batch_n

        images_dev = images.to(device, non_blocking=True)
        targets_dev = targets.to(device, non_blocking=True)
        outputs = model(images_dev)
        outputs_f = outputs.float()

        if stats_out is not None:
            ce_unweighted_sum += float(F.cross_entropy(outputs_f, targets_dev, reduction="sum").item())
            if criterion is not None:
                crit_loss_sum += float(criterion(outputs_f, targets_dev).item()) * batch_n

        preds = torch.argmax(outputs, dim=1).cpu().numpy().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.numpy().tolist())

    if not all_targets:
        if stats_out is not None:
            stats_out.clear()
            stats_out.update({
                "val_loss": 0.0,
                "val_ce_unweighted": 0.0,
                "val_macro_f1_present": 0.0,
                "min_present_recall": 0.0,
                "worst5_mean_recall": 0.0,
                "n_samples": 0.0,
            })
        return 0.0, 0.0, {c: 0.0 for c in class_names}

    top1 = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average='macro', zero_division=0))

    # Per-class recall mapped dynamically
    num_classes = len(class_names)
    recalls = recall_score(
        all_targets,
        all_preds,
        labels=list(range(num_classes)),
        average=None,
        zero_division=0,
    )
    per_class_recall = {
        class_names[i]: float(recalls[i]) for i in range(num_classes)
    }

    if stats_out is not None:
        val_ce_unweighted = float(ce_unweighted_sum / max(1, n_samples))
        val_loss = float(crit_loss_sum / max(1, n_samples)) if criterion is not None else val_ce_unweighted
        present_labels = sorted(set(all_targets))
        val_macro_f1_present = float(
            f1_score(
                all_targets,
                all_preds,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        )
        present_recalls = sorted(float(recalls[i]) for i in present_labels)
        min_present_recall = float(present_recalls[0]) if present_recalls else 0.0
        worst5_mean_recall = float(np.mean(present_recalls[: min(5, len(present_recalls))])) if present_recalls else 0.0

        stats_out.clear()
        stats_out.update({
            "val_loss": val_loss,
            "val_ce_unweighted": val_ce_unweighted,
            "val_macro_f1_present": val_macro_f1_present,
            "min_present_recall": min_present_recall,
            "worst5_mean_recall": worst5_mean_recall,
            "n_samples": float(n_samples),
        })

    return macro_f1, top1, per_class_recall


def get_train_config_dict(args: Optional[argparse.Namespace] = None) -> Dict[str, object]:
    """
    Extracts all hyperparameters from configs/train_config.py, updated with any
    active CLI overrides passed via args.
    """
    cfg_dict = {
        k: getattr(train_cfg, k)
        for k in dir(train_cfg)
        if k.isupper() and not k.startswith("__")
    }
    if args is not None:
        cli_keys = {
            "stage": args.stage,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_head": args.lr_head,
            "lr_backbone": args.lr_backbone,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "data_dir": args.data_dir,
            "pretrained": args.pretrained,
            "deterministic": getattr(args, "deterministic", False),
            "transform_preset": getattr(args, "transform_preset", "auto"),
            "compute_weights_from_train": getattr(args, "compute_weights_from_train", False),
            "num_workers": getattr(args, "num_workers", DEFAULT_NUM_WORKERS),
            "slicing_factor": getattr(args, "slicing_factor", 0),
            "e3_tile_view": getattr(args, "e3_tile_view", False),
            "e3_min_veg_frac": getattr(args, "e3_min_veg_frac", train_cfg.TILE_MIN_VEG_FRACTION),
            "e4_source_balanced": getattr(args, "e4_source_balanced", False),
            "e4_groupdro": getattr(args, "e4_groupdro", False),
            "groupdro_eta": getattr(args, "groupdro_eta", 0.01),
        }
        cfg_dict.update({k.upper(): v for k, v in cli_keys.items()})
    return cfg_dict


def save_checkpoint_atomic(state: dict, filepath: Union[str, Path]) -> None:
    """
    Atomically saves a checkpoint dictionary.
    Writes to a unique temporary file in the same directory, flushes and syncs to disk,
    then atomically replaces the destination path. If interrupted or an exception is raised,
    the target destination file is untouched.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = filepath.parent / f".tmp_{filepath.name}_{os.getpid()}_{random.randint(100000, 999999)}"
    try:
        with open(tmp_path, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, filepath)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def resume_from_checkpoint(
    checkpoint_path: Union[str, Path],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[ModelEmaV2] = None,
    expected_total_steps: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, float]:
    """
    Resumes training state from a checkpoint.
    Validates total_steps if expected_total_steps is provided.
    Restores model, optimizer, scheduler, scaler, and ema state dicts.

    Returns:
        Tuple of (start_epoch, best_macro_f1).
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint for resume not found at: {path}")

    map_loc = device if device is not None else torch.device("cpu")
    ckpt = torch.load(path, map_location=map_loc)

    ckpt_total_steps = ckpt.get("total_steps")
    if expected_total_steps is not None and ckpt_total_steps is not None:
        if ckpt_total_steps != expected_total_steps:
            raise ValueError(
                f"Mismatched total_steps between checkpoint ({ckpt_total_steps}) and current run ({expected_total_steps}). "
                f"Cannot resume OneCycleLR schedule with mismatched total steps."
            )

    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    if ema is not None and ckpt.get("ema_state_dict") is not None:
        ema.load_state_dict(ckpt["ema_state_dict"])

    start_epoch = int(ckpt["epoch"]) + 1
    best_macro_f1 = float(ckpt.get("best_macro_f1", ckpt.get("val_macro_f1", -1.0)))

    return start_epoch, best_macro_f1


def load_class_weights(
    weights_path: Union[str, Path] = SPLITS / "class_weights.json",
    class_names: List[str] = CLASS_NAMES,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Loads raw inverse-frequency class weights from splits/class_weights.json,
    validates that the file contains exactly the requested class_names (raising
    descriptive ValueError if any keys are missing or unexpected), validates that
    no weights are zero, negative, infinite or NaN, reorders the weights to match
    class_names exactly (never relying on file order), applies the square-root
    transform:
        w_c = sqrt(raw_inverse_weight_c)
    and normalises the resulting vector so that mean(w) == 1.0.
    Returns the weight tensor on the specified device.
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Class weights file not found at: {path}")

    with open(path, "r") as f:
        data = json.load(f)

    # Extract class-to-weight dictionary (strictly expecting split.py output schema)
    if "raw_inverse_weights" not in data:
        raise KeyError(
            f"Malformed class weights file at {path}: expected 'raw_inverse_weights' top-level key."
        )
    raw_map = data["raw_inverse_weights"]

    # Strict key set validation: missing keys and extra keys both fail loudly
    expected_set = set(class_names)
    actual_set = set(raw_map.keys())
    missing_keys = expected_set - actual_set
    extra_keys = actual_set - expected_set

    if missing_keys or extra_keys:
        err_msg = []
        if missing_keys:
            err_msg.append(f"Missing classes: {sorted(missing_keys)}")
        if extra_keys:
            err_msg.append(f"Extra unexpected classes: {sorted(extra_keys)}")
        raise ValueError(f"Class weights key mismatch in {path}! {'; '.join(err_msg)}")

    # Extract values strictly in class_names order and validate numerical sanity
    raw_vals = []
    for c in class_names:
        v = raw_map[c]
        if isinstance(v, dict):
            v = v.get("raw_inverse_weight", v.get("weight"))
        if v is None or not np.isfinite(v) or v <= 0:
            raise ValueError(f"Class '{c}' has invalid or zero/infinite raw weight: {v}")
        raw_vals.append(float(v))

    raw_arr = np.array(raw_vals, dtype=np.float32)

    # Apply policy: sqrt transform and mean normalisation
    sqrt_arr = np.sqrt(raw_arr)
    mean_sqrt = np.mean(sqrt_arr)
    norm_arr = sqrt_arr / mean_sqrt

    weight_tensor = torch.tensor(norm_arr, dtype=torch.float32, device=device)
    return weight_tensor


def parse_storage_root_map(spec: str) -> Optional[Dict[str, str]]:
    """Parse comma-separated key=path pairs into a storage_root_map dict."""
    if not spec or not spec.strip():
        return None
    mapping: Dict[str, str] = {}
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(
                f"Invalid --storage_root_map entry '{tok}': expected key=path format."
            )
        k, v = tok.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not key or not val:
            raise ValueError(f"Empty key or path in --storage_root_map entry '{tok}'.")
        mapping[key] = val
    return mapping or None


def compute_fold_class_weights(
    train_csv_or_df: Union[str, Path, pd.DataFrame],
    class_names: List[str] = CLASS_NAMES,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Compute fold-aware sqrt inverse-frequency weights allowing 0-count absent classes.

    For present classes (count > 0): raw[i] = sqrt(N_total / (len(present) * counts[i])),
    then normalized so mean(weights[present]) == 1.0.
    For absent classes (count == 0): weight[i] = 0.0 (strictly finite).
    """
    if isinstance(train_csv_or_df, pd.DataFrame):
        df = train_csv_or_df
    else:
        df = pd.read_csv(Path(train_csv_or_df))

    if "label" not in df.columns:
        raise ValueError(f"Training manifest must contain 'label' column. Found: {list(df.columns)}")

    labels_series = df["label"].astype(str)
    unknown = set(labels_series.unique()) - set(class_names)
    if unknown:
        raise ValueError(f"Manifest contains classes outside taxonomy: {sorted(unknown)}")

    vc = labels_series.value_counts().to_dict()
    counts = [int(vc.get(c, 0)) for c in class_names]
    present = [i for i, cnt in enumerate(counts) if cnt > 0]
    if not present:
        raise ValueError("Cannot compute fold class weights: 0 classes have positive sample counts.")

    n_total = sum(counts)
    n_present = len(present)
    weights = np.zeros(len(class_names), dtype=np.float32)
    for i in present:
        weights[i] = float(np.sqrt(n_total / (n_present * counts[i])))

    present_mean = float(np.mean(weights[present]))
    weights[present] = weights[present] / present_mean
    dev = torch.device(device) if isinstance(device, str) else device
    return torch.tensor(weights, dtype=torch.float32, device=dev)


def format_lowest_recall_classes(per_class_recall: Dict[str, float], n: int = 5) -> str:
    """
    Formats the n lowest-recall classes and their values into a compact single line.
    """
    sorted_items = sorted(per_class_recall.items(), key=lambda x: (x[1], x[0]))
    worst_n = sorted_items[:n]
    return " | ".join(f"{cls}={rec:.4f}" for cls, rec in worst_n)


def compute_split_metrics(
    all_targets: List[int],
    all_preds: List[int],
    class_names: List[str],
) -> Tuple[float, float, float, Dict[str, Dict[str, Optional[float]]], np.ndarray]:
    """
    Computes top-1 accuracy, macro-F1 (across classes with support > 0),
    micro-F1, per-class metrics (precision, recall, f1, support) for all classes,
    and the 29x29 confusion matrix.

    Classes with zero support in a split report null (None in Python) for
    precision, recall, and f1, never 0.0.
    """
    num_classes = len(class_names)
    targets_arr = np.array(all_targets, dtype=np.int64)
    preds_arr = np.array(all_preds, dtype=np.int64)

    if len(targets_arr) == 0:
        per_class_empty = {
            c: {"precision": None, "recall": None, "f1": None, "support": 0}
            for c in class_names
        }
        cm_empty = np.zeros((num_classes, num_classes), dtype=np.int64)
        return 0.0, 0.0, 0.0, per_class_empty, cm_empty

    top1 = float(accuracy_score(targets_arr, preds_arr))
    micro_f1 = float(f1_score(targets_arr, preds_arr, average='micro', zero_division=0))

    cm = confusion_matrix(targets_arr, preds_arr, labels=list(range(num_classes)))

    p, r, f, s = precision_recall_fscore_support(
        targets_arr,
        preds_arr,
        labels=list(range(num_classes)),
        zero_division=0,
    )

    per_class_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    present_f1s: List[float] = []

    for i, c in enumerate(class_names):
        supp = int(s[i])
        if supp == 0:
            per_class_metrics[c] = {
                "precision": None,
                "recall": None,
                "f1": None,
                "support": 0,
            }
        else:
            prec_val = float(p[i])
            rec_val = float(r[i])
            f1_val = float(f[i])
            per_class_metrics[c] = {
                "precision": prec_val,
                "recall": rec_val,
                "f1": f1_val,
                "support": supp,
            }
            present_f1s.append(f1_val)

    macro_f1 = float(np.mean(present_f1s)) if present_f1s else 0.0

    return top1, macro_f1, micro_f1, per_class_metrics, cm


def build_test_loader(
    csv_path: Union[str, Path],
    class_to_idx: Dict[str, int],
    batch_size: int = BATCH_SIZE,
    root_dir: Optional[Union[str, Path]] = None,
    path_prefix_strip: str = "",
    num_workers: int = 0,
    seed: int = SEED,
    storage_root_map: Optional[Dict[str, Union[str, Path]]] = None,
) -> DataLoader:
    """
    Builds DataLoader for evaluation on test splits using eval_transform identical to validation.
    """
    tf = eval_transform(size=IMAGE_SIZE)
    dataset = PlantDataset(
        data_source=csv_path,
        transform=tf,
        class_to_idx=class_to_idx,
        is_train=False,
        slicing_factor=0,
        enforce_manifest_agreement=False,
        root_dir=root_dir,
        path_prefix_strip=path_prefix_strip,
        storage_root_map=storage_root_map,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def load_checkpoint_for_eval(
    checkpoint_path: Union[str, Path],
    model: nn.Module,
    eval_weights: str = "auto",
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, str]:
    """
    Loads weights from checkpoint for evaluation.
    eval_weights: 'auto', 'ema', or 'model'.
    Returns (model, weights_used).
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    map_loc = device if device is not None else torch.device("cpu")
    ckpt = torch.load(path, map_location=map_loc)

    has_ema = ckpt.get("ema_state_dict") is not None
    if eval_weights == "ema" and not has_ema:
        raise ValueError(f"Requested eval_weights='ema' but checkpoint {path} does not contain 'ema_state_dict'.")

    use_ema = (eval_weights == "ema") or (eval_weights == "auto" and has_ema)

    if use_ema:
        ema_sd = ckpt["ema_state_dict"]
        cleaned_sd = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in ema_sd.items()
        }
        model.load_state_dict(cleaned_sd)
        weights_used = "ema"
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        weights_used = "model_state_dict"

    model.eval()
    return model, weights_used


@torch.no_grad()
def evaluate_test_splits(
    model: nn.Module,
    checkpoint_path: Union[str, Path],
    class_names: List[str],
    splits_dict: Optional[Dict[str, Union[str, Path]]] = None,
    splits_dir: Optional[Union[str, Path]] = None,
    output_report_path: Union[str, Path] = REPORTS / "stage1_test_metrics.json",
    reports_dir: Union[str, Path] = REPORTS,
    logits_dir: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    path_prefix_strip: str = "",
    batch_size: int = BATCH_SIZE,
    device: Optional[torch.device] = None,
    weights_used: str = "unknown",
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluates each test split separately (never averaged or concatenated).
    Computes top-1, macro-F1, micro-F1, per-class precision/recall/F1/support for all classes.
    Saves 29x29 confusion matrices to disk.
    Saves raw float32 pre-softmax logits and parallel paths JSON to artifacts/logits/.
    Writes full evaluation summary to stage1_test_metrics.json.
    """
    splits_dir_supplied = (splits_dir is not None)
    base_splits = Path(splits_dir) if splits_dir_supplied else SPLITS

    if splits_dict is None:
        splits_dict = {
            "val": base_splits / "val.csv",
            "test_indist": base_splits / "test_indist.csv",
        }
        if (base_splits / "test_sourceheldout.csv").exists():
            splits_dict["test_sourceheldout"] = base_splits / "test_sourceheldout.csv"
        if (base_splits / "test_crossdomain.csv").exists():
            splits_dict["test_crossdomain"] = base_splits / "test_crossdomain.csv"
        if "test_sourceheldout" not in splits_dict and "test_crossdomain" not in splits_dict:
            if "v3" in str(base_splits).lower():
                splits_dict["test_sourceheldout"] = base_splits / "test_sourceheldout.csv"
            else:
                splits_dict["test_crossdomain"] = base_splits / "test_crossdomain.csv"
        splits_dict["test_external_riceblast"] = base_splits / "test_external_riceblast.csv"

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(output_report_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if logits_dir is None:
        resolved_logits_dir = reports_dir.parent / "logits"
    else:
        resolved_logits_dir = Path(logits_dir)
    resolved_logits_dir.mkdir(parents=True, exist_ok=True)

    dev = device if device is not None else torch.device("cpu")
    model.eval()

    results: Dict[str, Any] = {}

    for split_key, split_path in splits_dict.items():
        path = Path(split_path)
        if not path.exists():
            if splits_dir_supplied:
                raise FileNotFoundError(
                    f"[evaluate_test_splits] Explicit splits_dir was provided ('{splits_dir}'), "
                    f"but named split file for '{split_key}' does not exist at: {path}"
                )
            print(f"[evaluate_test_splits] Skipping {split_key}: file not found at {path}")
            continue

        loader = build_test_loader(
            csv_path=path,
            class_to_idx=class_to_idx,
            batch_size=batch_size,
            root_dir=data_dir,
            path_prefix_strip=path_prefix_strip,
        )

        all_logits: List[np.ndarray] = []
        all_preds: List[int] = []
        all_targets: List[int] = []

        for step, (images, targets) in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            images = images.to(dev, non_blocking=True)
            outputs = model(images)  # Raw float32 pre-softmax logits
            logits_batch = outputs.detach().cpu().to(torch.float32).numpy()
            preds = np.argmax(logits_batch, axis=1).tolist()

            all_logits.append(logits_batch)
            all_preds.extend(preds)
            all_targets.extend(targets.numpy().tolist())

        top1, macro_f1, micro_f1, per_class, cm = compute_split_metrics(
            all_targets=all_targets,
            all_preds=all_preds,
            class_names=class_names,
        )

        cm_path = reports_dir / f"confusion_matrix_{split_key}.npy"
        np.save(cm_path, cm)

        num_classes = len(class_names)
        if all_logits:
            split_logits = np.concatenate(all_logits, axis=0).astype(np.float32)
        else:
            split_logits = np.zeros((0, num_classes), dtype=np.float32)

        # 5a: Save raw float32 pre-softmax logits and parallel paths
        logits_file = resolved_logits_dir / f"{split_key}_logits.npy"
        paths_file = resolved_logits_dir / f"{split_key}_paths.json"

        np.save(logits_file, split_logits)

        row_count = len(loader.dataset)
        rows_evaluated = len(all_targets)
        evaluated_paths = loader.dataset.image_paths[:rows_evaluated]

        paths_payload = [
            {
                "row": i,
                "path": evaluated_paths[i],
                "label": int(all_targets[i]),
                "class_name": class_names[all_targets[i]] if (0 <= all_targets[i] < num_classes) else str(all_targets[i]),
            }
            for i in range(rows_evaluated)
        ]
        with open(paths_file, "w") as f:
            json.dump(paths_payload, f, indent=2)

        assert split_logits.shape[0] == len(paths_payload) == rows_evaluated
        assert split_logits.shape[1] == num_classes

        split_record = {
            "split_name": split_key,
            "split_file": str(path),
            "row_count": row_count,
            "rows_evaluated": rows_evaluated,
            "checkpoint_path": str(checkpoint_path),
            "weights_used": weights_used,
            "top1_accuracy": top1,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "confusion_matrix_path": str(cm_path),
            "logits_path": str(logits_file),
            "paths_path": str(paths_file),
            "per_class": per_class,
        }

        # C8: If max_steps truncated evaluation, flag partial_evaluation
        if rows_evaluated != row_count:
            split_record["partial_evaluation"] = True

        results[split_key] = split_record

        partial_str = " [PARTIAL]" if rows_evaluated != row_count else ""
        print(
            f"[{split_key}]{partial_str} Evaluated: {rows_evaluated}/{row_count} | "
            f"Top-1: {top1 * 100:.2f}% | "
            f"Macro-F1: {macro_f1:.4f} | "
            f"Micro-F1: {micro_f1:.4f}"
        )

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[evaluate_test_splits] Saved test metrics to {out_json}")
    return results


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Model A (Plant Disease Classifier)")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2], help="Training stage (1: baseline, 2: full)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr_head", type=float, default=LR_HEAD, help="Classifier head learning rate")
    parser.add_argument("--lr_backbone", type=float, default=LR_BACKBONE, help="Backbone learning rate")
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY, help="Weight decay")
    parser.add_argument("--out", type=str, default=str(CKPT / "stage1.pt"), help="Output checkpoint path")
    parser.add_argument("--metrics_out", type=str, default=str(REPORTS / "stage1_metrics.json"), help="Output metrics JSON path")
    parser.add_argument("--train_csv", type=str, default=None, help="Path to train split CSV")
    parser.add_argument("--val_csv", type=str, default=None, help="Path to val split CSV")
    parser.add_argument("--max_steps", type=int, default=None, help="Cap steps per epoch (for smoke testing)")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained backbone weights")
    parser.add_argument("--no_pretrained", dest="pretrained", action="store_false", help="Do not download pretrained weights")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, mps, cpu)")
    parser.add_argument("--data_dir", type=str, default=str(ROOT), help="Root directory for resolving relative image paths in manifest (default: repo ROOT)")
    parser.add_argument("--path_prefix_strip", type=str, default="", help="Prefix to strip from every path in split CSVs at dataset construction (e.g. 'data/packaged_min/')")
    parser.add_argument("--splits_dir", type=str, default=None, help="Directory containing split CSVs (val.csv, test_indist.csv, etc.) for evaluation")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume training from")
    parser.add_argument("--class_weights_path", type=str, default=str(SPLITS / "class_weights.json"), help="Path to splits/class_weights.json")
    parser.add_argument("--compute_weights_from_train", action="store_true", default=False, help="Compute fold-aware class weights directly from train CSV (allows 0-count classes)")
    parser.add_argument("--storage_root_map", type=str, default="", help="Comma-separated key=path pairs for multi-root manifests (e.g. v3=/kaggle/...,v4_additions=/tmp/...)")
    parser.add_argument("--transform_preset", type=str, default="auto", choices=["auto", "baseline", "stage2", "e1_color_illum"], help="Training augmentation preset (default: auto)")
    parser.add_argument("--e2_bg_rand", action="store_true", default=False, help="Enable E2 leaf-masking & background randomisation on train loader only")
    parser.add_argument("--e2_bg_prob", type=float, default=0.5, help="Probability of applying E2 bg randomisation per training crop image")
    parser.add_argument("--e2_mask_cache", type=str, default=None, help="Optional path to precomputed packed-bitmask .npz cache")
    parser.add_argument("--slicing_factor", type=int, default=0, help="Number of tile crops per training image (0 disables slicing)")
    parser.add_argument("--e3_tile_view", action="store_true", default=False, help="Enable E3 native 320x320 tile crops with ExG not_crop relabelling")
    parser.add_argument("--e3_min_veg_frac", type=float, default=train_cfg.TILE_MIN_VEG_FRACTION, help="Minimum ExG vegetation fraction for E3 tile crops before relabelling to not_crop")
    parser.add_argument("--e4_source_balanced", action="store_true", default=False, help="Enable E4 (label, source_dataset) balanced training sampler")
    parser.add_argument("--e4_groupdro", action="store_true", default=False, help="Enable E4 Sagawa et al. (2020) GroupDRO over source_dataset groups")
    parser.add_argument("--groupdro_eta", type=float, default=0.01, help="GroupDRO adversary step size eta")
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS, help="DataLoader num_workers")
    parser.add_argument("--eval_splits", action="store_true", default=True, help="Evaluate test splits on best checkpoint after training")
    parser.add_argument("--no_eval_splits", dest="eval_splits", action="store_false", help="Skip test split evaluation")
    parser.add_argument("--eval_checkpoint", type=str, default=str(CKPT / "stage1.pt"), help="Path to checkpoint (.pt) to evaluate")
    parser.add_argument("--eval_weights", type=str, default="auto", choices=["auto", "ema", "model"], help="Weights to evaluate: auto, ema, or model")
    parser.add_argument("--test_metrics_out", type=str, default=str(REPORTS / "stage1_test_metrics.json"), help="Output path for test metrics JSON")
    parser.add_argument("--eval_only", action="store_true", default=False, help="Run test-split evaluation only without training")
    parser.add_argument("--deterministic", action="store_true", default=False, help="Enable cuDNN deterministic mode (default: False to preserve throughput)")
    parser.add_argument("--no_wandb", action="store_true", default=False, help="Disable W&B tracking")
    parser.add_argument("--wandb_entity", type=str, default="prism-team", help="W&B entity/team")
    parser.add_argument("--wandb_project", type=str, default="SIH", help="W&B project name")
    parser.add_argument("--wandb_run_id", type=str, default=None, help="Explicit W&B run ID override")
    parser.add_argument("--wandb_name", type=str, default=None, help="Explicit W&B run display name")
    parser.add_argument("--wandb_group", type=str, default=None, help="W&B run group name")
    parser.add_argument("--wandb_tags", type=str, default="", help="Comma-separated W&B tags")
    parser.add_argument("--deadline_epoch_ts", type=float, default=None, help="Unix timestamp deadline; saves checkpoint and exits cleanly if reached")
    args = parser.parse_args(argv)

    set_seed(args.seed, deterministic=args.deterministic)

    # 1. Device resolution
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    use_amp = (device.type == "cuda")
    storage_root_map = parse_storage_root_map(args.storage_root_map)
    print(
        f"[train_model_a] Stage: {args.stage} | Preset: {args.transform_preset} | Device: {device} | "
        f"AMP: {use_amp} | e2_bg_rand: {args.e2_bg_rand} (p={args.e2_bg_prob}) | "
        f"slicing_factor: {args.slicing_factor} | e3_tile_view: {args.e3_tile_view} (min_veg={args.e3_min_veg_frac}) | "
        f"e4_source_balanced: {args.e4_source_balanced} | e4_groupdro: {args.e4_groupdro} (eta={args.groupdro_eta}) | "
        f"Data Dir: {args.data_dir} | num_workers: {args.num_workers} | Deterministic: {args.deterministic}"
    )

    # 2. Build DataLoaders (reads CSV manifests)
    train_loader, val_loader = build_loaders(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage=args.stage,
        slicing_factor=args.slicing_factor,
        enforce_manifest_agreement=(not args.compute_weights_from_train),
        root_dir=args.data_dir,
        seed=args.seed,
        path_prefix_strip=args.path_prefix_strip,
        storage_root_map=storage_root_map,
        transform_preset=args.transform_preset,
        e2_bg_rand=bool(args.e2_bg_rand),
        e2_bg_prob=float(args.e2_bg_prob),
        e2_mask_cache_path=args.e2_mask_cache,
        e3_tile_view=bool(args.e3_tile_view),
        e3_min_veg_frac=float(args.e3_min_veg_frac),
        e4_source_balanced=bool(args.e4_source_balanced),
        return_group=bool(args.e4_groupdro),
    )

    # Dynamic class taxonomy from loader's dataset
    class_to_idx = train_loader.dataset.class_to_idx
    num_classes = len(class_to_idx)
    # Reconstruct class_names in index order
    class_names = [None] * num_classes
    for name, idx in class_to_idx.items():
        class_names[idx] = name

    if args.compute_weights_from_train:
        taxonomy_set = set(class_to_idx.keys())
        unknown_train = set(train_loader.dataset.labels) - taxonomy_set
        unknown_val = set(val_loader.dataset.labels) - taxonomy_set
        if unknown_train or unknown_val:
            raise ValueError(
                f"Manifest labels outside taxonomy! train unknown={sorted(unknown_train)}, val unknown={sorted(unknown_val)}"
            )
    print(f"[train_model_a] Resolved {num_classes} taxonomy classes from manifest.")

    # 3. Build Model
    model = build_model(
        num_classes=num_classes,
        pretrained=args.pretrained,
    )
    model = model.to(device)

    if args.eval_only:
        ckpt_eval_path = Path(args.eval_checkpoint)
        if not ckpt_eval_path.exists():
            raise FileNotFoundError(f"Evaluation checkpoint not found at: {ckpt_eval_path}")
        eval_model, weights_used = load_checkpoint_for_eval(
            checkpoint_path=ckpt_eval_path,
            model=model,
            eval_weights=args.eval_weights,
            device=device,
        )
        evaluate_test_splits(
            model=eval_model,
            checkpoint_path=ckpt_eval_path,
            class_names=class_names,
            splits_dir=args.splits_dir,
            output_report_path=args.test_metrics_out,
            reports_dir=Path(args.test_metrics_out).parent,
            data_dir=args.data_dir,
            path_prefix_strip=args.path_prefix_strip,
            batch_size=args.batch_size,
            device=device,
            weights_used=weights_used,
            max_steps=args.max_steps,
        )
        return

    # Discriminative parameter groups
    param_groups = get_parameter_groups(
        model,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
    )
    optimizer = AdamW(param_groups)

    # Load or compute fold-aware class weights reordered strictly to class_names
    if args.compute_weights_from_train:
        if args.e4_source_balanced:
            present_labels = set(train_loader.dataset.df['label'].astype(str).tolist())
            class_weights = torch.tensor(
                [1.0 if cname in present_labels else 0.0 for cname in class_names],
                dtype=torch.float32,
                device=device,
            )
            print(
                "[train_model_a] e4_source_balanced=True: using uniform present-class loss weights "
                "(1.0 present / 0.0 absent) to avoid double-correcting class imbalance."
            )
        else:
            class_weights = compute_fold_class_weights(
                train_csv_or_df=train_loader.dataset.df,
                class_names=class_names,
                device=device,
            )
    else:
        class_weights = load_class_weights(
            weights_path=args.class_weights_path,
            class_names=class_names,
            device=device,
        )
    pos = class_weights[class_weights > 0]
    zero_count_classes = int((class_weights == 0).sum().item())
    min_pos = float(pos.min().item()) if len(pos) > 0 else 0.0
    max_pos = float(pos.max().item()) if len(pos) > 0 else 0.0
    dyn_range = float((pos.max() / pos.min()).item()) if len(pos) > 0 and min_pos > 0.0 else 0.0
    print(
        f"[train_model_a] Class weights on {device} (from_train={args.compute_weights_from_train}): "
        f"mean={class_weights.mean().item():.4f}, "
        f"min_pos={min_pos:.4f}, "
        f"max_pos={max_pos:.4f}, "
        f"dynamic_range={dyn_range:.4f}, "
        f"zero_count_classes={zero_count_classes}"
    )

    # Criterion: weighted CrossEntropy with label smoothing (LABEL_SMOOTH from configs/train_config.py)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTH)
    groupdro_q: Optional[torch.Tensor] = None
    criterion_per_sample: Optional[nn.Module] = None
    if args.e4_groupdro:
        num_groups = max(1, int(getattr(train_loader.dataset, "num_groups", 0)))
        groupdro_q = torch.full((num_groups,), 1.0 / float(num_groups), dtype=torch.float32, device=device)
        criterion_per_sample = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=LABEL_SMOOTH,
            reduction="none",
        )

    # Steps per epoch
    steps_per_epoch = len(train_loader) if args.max_steps is None else min(len(train_loader), args.max_steps)
    total_steps = max(1, steps_per_epoch * args.epochs)

    scheduler = OneCycleLR(
        optimizer,
        max_lr=[args.lr_backbone, args.lr_head],
        total_steps=total_steps,
        pct_start=min(0.3, WARMUP_EPOCHS / max(1, args.epochs)),
        div_factor=25.0,
        final_div_factor=1000.0,
    )

    ema = ModelEmaV2(model, decay=EMA_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_epoch = 1
    best_macro_f1 = -1.0
    best_metrics = {}

    if args.resume is not None:
        print(f"[train_model_a] Resuming from checkpoint: {args.resume}")
        start_epoch, best_macro_f1 = resume_from_checkpoint(
            checkpoint_path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            expected_total_steps=total_steps,
            device=device,
        )
        print(f"[train_model_a] Resumed successfully. Next epoch: {start_epoch}, prior best val_macro_f1: {best_macro_f1:.4f}")
        if args.e4_groupdro and groupdro_q is not None:
            resume_ckpt_obj = torch.load(args.resume, map_location=device)
            saved_q = resume_ckpt_obj.get("groupdro_q")
            if saved_q is not None:
                saved_q_t = torch.as_tensor(saved_q, dtype=torch.float32, device=device)
                if saved_q_t.shape == groupdro_q.shape:
                    groupdro_q.copy_(saved_q_t)
                    print(f"[train_model_a] Restored groupdro_q from checkpoint: {groupdro_q.detach().cpu().tolist()}")

        if start_epoch > args.epochs:
            print(f"[train_model_a] Checkpoint completed epoch {start_epoch - 1} >= requested epochs {args.epochs}. Nothing to train.")
            return

    # 6.2 W&B Run ID resolution
    resume_wandb_run_id = None
    if args.resume is not None:
        saved_id = get_checkpoint_wandb_id(args.resume)
        if saved_id is not None:
            resume_wandb_run_id = saved_id
            print(f"[train_model_a] Reusing W&B run ID from checkpoint: {resume_wandb_run_id}")
        else:
            print("[train_model_a] WARNING: No wandb_run_id found in checkpoint; starting fresh W&B run.")
            resume_wandb_run_id = generate_wandb_id()
    else:
        resume_wandb_run_id = generate_wandb_id()

    if args.wandb_run_id is not None:
        resume_wandb_run_id = args.wandb_run_id

    # 6.1 W&B full config preparation
    wandb_cfg = dict(get_train_config_dict(args))
    wandb_cfg.update({
        "seed": args.seed,
        "total_steps": total_steps,
        "deterministic": args.deterministic,
        "git_commit": get_git_commit_hash(),
        "class_weights": [round(float(w), 5) for w in class_weights.detach().cpu().tolist()],
        "dataset_rows": {
            "train": len(train_loader.dataset),
            "val": len(val_loader.dataset),
        },
    })
    splits_base_for_cfg = Path(args.splits_dir) if args.splits_dir is not None else SPLITS
    for s_name, s_file in [
        ("test_indist", splits_base_for_cfg / "test_indist.csv"),
        ("test_sourceheldout", splits_base_for_cfg / "test_sourceheldout.csv"),
        ("test_crossdomain", splits_base_for_cfg / "test_crossdomain.csv"),
        ("test_external_riceblast", splits_base_for_cfg / "test_external_riceblast.csv"),
    ]:
        if s_file.exists():
            try:
                wandb_cfg["dataset_rows"][s_name] = len(pd.read_csv(s_file))
            except Exception:
                pass

    active_wandb_run_id = init_wandb(
        args=args,
        config=wandb_cfg,
        run_id=resume_wandb_run_id,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = out_path.parent / "last.pt"
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[train_model_a] Starting training (epochs {start_epoch} to {args.epochs}, {steps_per_epoch} steps/epoch)...")
    metrics_history: List[Dict[str, Any]] = []
    global_step = (start_epoch - 1) * steps_per_epoch
    epochs_since_best = 0
    stopped_early_time_budget = False
    last_completed_epoch = start_epoch - 1

    for epoch in range(start_epoch, args.epochs + 1):
        t_wall_epoch_start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_stats: Dict[str, float] = {}
        epoch_loss, step_losses = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            ema=ema,
            device=device,
            use_amp=use_amp,
            max_steps=args.max_steps,
            scaler=scaler,
            global_step_start=global_step,
            base_decay=EMA_DECAY,
            stats_out=train_stats,
            groupdro_q=groupdro_q,
            groupdro_eta=float(args.groupdro_eta),
            criterion_per_sample=criterion_per_sample,
        )
        global_step += len(step_losses)

        # 1. Evaluate RAW model (the ground truth optimization signal)
        raw_eval_stats: Dict[str, float] = {}
        eval_sig_params = inspect.signature(evaluate).parameters
        if "criterion" in eval_sig_params and "stats_out" in eval_sig_params:
            raw_val_macro_f1, raw_val_top1, raw_per_class_rec = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                class_names=class_names,
                max_steps=args.max_steps,
                criterion=criterion,
                stats_out=raw_eval_stats,
            )
        else:
            raw_val_macro_f1, raw_val_top1, raw_per_class_rec = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                class_names=class_names,
                max_steps=args.max_steps,
            )

        # 2. Evaluate EMA model if present
        ema_val_macro_f1, ema_val_top1, ema_per_class_rec = None, None, None
        ema_eval_stats: Dict[str, float] = {}
        if ema is not None:
            if "criterion" in eval_sig_params and "stats_out" in eval_sig_params:
                ema_val_macro_f1, ema_val_top1, ema_per_class_rec = evaluate(
                    model=ema.module,
                    loader=val_loader,
                    device=device,
                    class_names=class_names,
                    max_steps=args.max_steps,
                    criterion=criterion,
                    stats_out=ema_eval_stats,
                )
            else:
                ema_val_macro_f1, ema_val_top1, ema_per_class_rec = evaluate(
                    model=ema.module,
                    loader=val_loader,
                    device=device,
                    class_names=class_names,
                    max_steps=args.max_steps,
                )

        epoch_seconds = float(time.time() - t_wall_epoch_start)
        gpu_max_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

        is_new_best = raw_val_macro_f1 > best_macro_f1
        projected_best = float(raw_val_macro_f1) if is_new_best else float(best_macro_f1)
        epochs_since_best = 0 if is_new_best else (epochs_since_best + 1)
        last_completed_epoch = int(epoch)

        # Clearly labelled console logging for raw and EMA models
        if ema is not None and ema_val_top1 is not None and ema_val_macro_f1 is not None:
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train Loss: {epoch_loss:.4f} | "
                f"Train Top-1: {train_stats.get('train_top1', 0.0) * 100:.2f}% | "
                f"Raw Val Top-1: {raw_val_top1 * 100:.2f}% | "
                f"Raw Val Macro-F1: {raw_val_macro_f1:.4f} | "
                f"EMA Val Top-1: {ema_val_top1 * 100:.2f}% | "
                f"EMA Val Macro-F1: {ema_val_macro_f1:.4f} | "
                f"{epoch_seconds:.1f}s"
            )
        else:
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train Loss: {epoch_loss:.4f} | "
                f"Train Top-1: {train_stats.get('train_top1', 0.0) * 100:.2f}% | "
                f"Raw Val Top-1: {raw_val_top1 * 100:.2f}% | "
                f"Raw Val Macro-F1: {raw_val_macro_f1:.4f} | "
                f"{epoch_seconds:.1f}s"
            )

        if step_losses:
            print(f"  Step Losses: initial={step_losses[0]:.4f} -> final={step_losses[-1]:.4f}")

        # Per-class visibility: compact single line for 5 lowest-recall classes
        worst_5_raw_str = format_lowest_recall_classes(raw_per_class_rec, n=5)
        print(f"  Lowest Recall (Raw): {worst_5_raw_str}")
        if ema is not None and ema_per_class_rec is not None:
            worst_5_ema_str = format_lowest_recall_classes(ema_per_class_rec, n=5)
            print(f"  Lowest Recall (EMA): {worst_5_ema_str}")

        train_top1_val = float(train_stats.get("train_top1", 0.0))
        train_mf1_val = float(train_stats.get("train_macro_f1", 0.0))
        raw_val_loss_v = float(raw_eval_stats.get("val_loss", 0.0))
        ema_val_loss_v = float(ema_eval_stats.get("val_loss", 0.0)) if ema is not None else None
        grad_norm_mean_v = float(train_stats.get("grad_norm_mean", 0.0))
        grad_norm_max_v = float(train_stats.get("grad_norm_max", 0.0))
        grad_clip_frac_v = float(train_stats.get("grad_clip_frac", 0.0))
        amp_scale_v = float(train_stats.get("amp_scale", 1.0))
        train_ips_v = float(train_stats.get("train_imgs_per_sec", 0.0))

        epoch_record = {
            'epoch': epoch,
            'train_loss': float(epoch_loss),
            'train_top1': train_top1_val,
            'train_macro_f1': train_mf1_val,
            'raw_val_loss': raw_val_loss_v,
            'raw_val_ce_unweighted': float(raw_eval_stats.get('val_ce_unweighted', 0.0)),
            'raw_val_top1': float(raw_val_top1),
            'raw_val_macro_f1': float(raw_val_macro_f1),
            'raw_val_macro_f1_present': float(raw_eval_stats.get('val_macro_f1_present', raw_val_macro_f1)),
            'raw_per_class_recall': raw_per_class_rec,
            'grad_norm_mean': grad_norm_mean_v,
            'grad_norm_max': grad_norm_max_v,
            'grad_clip_frac': grad_clip_frac_v,
            'epochs_since_best': int(epochs_since_best),
            'epoch_seconds': epoch_seconds,
            # Legacy metrics mirror the raw model metrics
            'val_top1': float(raw_val_top1),
            'val_macro_f1': float(raw_val_macro_f1),
            'per_class_recall': raw_per_class_rec,
        }
        if ema is not None and ema_val_top1 is not None and ema_val_macro_f1 is not None:
            epoch_record['ema_val_loss'] = ema_val_loss_v
            epoch_record['ema_val_ce_unweighted'] = float(ema_eval_stats.get('val_ce_unweighted', 0.0))
            epoch_record['ema_val_top1'] = float(ema_val_top1)
            epoch_record['ema_val_macro_f1'] = float(ema_val_macro_f1)
            epoch_record['ema_val_macro_f1_present'] = float(ema_eval_stats.get('val_macro_f1_present', ema_val_macro_f1))
            epoch_record['ema_per_class_recall'] = ema_per_class_rec
        metrics_history.append(epoch_record)

        # 6.1 Log full per-epoch telemetry to W&B
        lr_head = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else float(optimizer.param_groups[0]["lr"])
        wandb_epoch_payload: Dict[str, Any] = {
            "epoch": int(epoch),
            "train/loss": float(epoch_loss),
            "train/top1_accuracy": train_top1_val,
            "train/macro_f1": train_mf1_val,
            "train/grad_norm_mean": grad_norm_mean_v,
            "train/grad_norm_max": grad_norm_max_v,
            "train/grad_clip_frac": grad_clip_frac_v,
            "train/amp_scale": amp_scale_v,
            "val/raw_loss": raw_val_loss_v,
            "val/raw_ce_unweighted": float(raw_eval_stats.get("val_ce_unweighted", 0.0)),
            "val/raw_top1_accuracy": float(raw_val_top1),
            "val/raw_macro_f1": float(raw_val_macro_f1),
            "val/raw_macro_f1_present": float(raw_eval_stats.get("val_macro_f1_present", raw_val_macro_f1)),
            "val/raw_worst5_mean_recall": float(raw_eval_stats.get("worst5_mean_recall", 0.0)),
            "val/raw_min_present_recall": float(raw_eval_stats.get("min_present_recall", 0.0)),
            "val/best_raw_macro_f1": projected_best,
            "val/epochs_since_best": int(epochs_since_best),
            "val/top1_accuracy": float(raw_val_top1),
            "val/macro_f1": float(raw_val_macro_f1),
            "gap/loss_val_minus_train": float(raw_val_loss_v - float(epoch_loss)),
            "gap/top1_train_minus_val": float(train_top1_val - float(raw_val_top1)),
            "gap/macro_f1_train_minus_val": float(train_mf1_val - float(raw_val_macro_f1)),
            "lr/backbone": float(optimizer.param_groups[0]["lr"]),
            "lr/head": lr_head,
            "sys/epoch_seconds": epoch_seconds,
            "sys/train_imgs_per_sec": train_ips_v,
            "sys/gpu_max_mem_mb": gpu_max_mem_mb,
            "per_class_recall": raw_per_class_rec,
        }
        if ema is not None and ema_val_top1 is not None and ema_val_macro_f1 is not None:
            wandb_epoch_payload.update({
                "val/ema_loss": float(ema_val_loss_v or 0.0),
                "val/ema_ce_unweighted": float(ema_eval_stats.get("val_ce_unweighted", 0.0)),
                "val/ema_top1_accuracy": float(ema_val_top1),
                "val/ema_macro_f1": float(ema_val_macro_f1),
                "val/ema_macro_f1_present": float(ema_eval_stats.get("val_macro_f1_present", ema_val_macro_f1)),
                "val/ema_worst5_mean_recall": float(ema_eval_stats.get("worst5_mean_recall", 0.0)),
                "val/ema_min_present_recall": float(ema_eval_stats.get("min_present_recall", 0.0)),
                "val/ema_minus_raw_macro_f1": float(float(ema_val_macro_f1) - float(raw_val_macro_f1)),
            })

        for cls_name, rec in raw_per_class_rec.items():
            wandb_epoch_payload[f"recall/{cls_name}"] = float(rec)
            wandb_epoch_payload[f"recall/raw_{cls_name}"] = float(rec)
        if ema is not None and ema_per_class_rec is not None:
            for cls_name, rec in ema_per_class_rec.items():
                wandb_epoch_payload[f"recall/ema_{cls_name}"] = float(rec)
        safe_wandb_log(wandb_epoch_payload)

        # Full checkpoint state dictionary preserving complete execution state
        checkpoint_state = {
            'epoch': epoch,
            'stage': args.stage,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
            'ema_state_dict': ema.state_dict() if ema is not None else None,
            'raw_val_macro_f1': raw_val_macro_f1,
            'raw_val_top1': raw_val_top1,
            'ema_val_macro_f1': ema_val_macro_f1,
            'ema_val_top1': ema_val_top1,
            'val_macro_f1': raw_val_macro_f1,  # driven strictly by raw model
            'val_top1': raw_val_top1,          # driven strictly by raw model
            'class_names': class_names,
            'num_classes': num_classes,
            'config': get_train_config_dict(args),
            'total_steps': total_steps,
            'best_macro_f1': best_macro_f1,
            'class_weights': class_weights.detach().cpu(),
            'groupdro_q': groupdro_q.detach().cpu() if (args.e4_groupdro and groupdro_q is not None) else None,
            'wandb_run_id': active_wandb_run_id if active_wandb_run_id is not None else resume_wandb_run_id,
        }

        # 1. last.pt is saved every single epoch, unconditionally and atomically
        save_checkpoint_atomic(checkpoint_state, last_path)

        # 2. Macro-F1 checkpoint selection for best model (stage1.pt) - DRIVEN STRICTLY BY RAW MODEL
        if raw_val_macro_f1 > best_macro_f1:
            best_macro_f1 = raw_val_macro_f1
            checkpoint_state['best_macro_f1'] = best_macro_f1
            save_checkpoint_atomic(checkpoint_state, out_path)

            best_metrics = {
                'stage': args.stage,
                'epoch': epoch,
                'val_macro_f1': float(raw_val_macro_f1),
                'val_top1': float(raw_val_top1),
                'raw_val_macro_f1': float(raw_val_macro_f1),
                'raw_val_top1': float(raw_val_top1),
                'ema_val_macro_f1': float(ema_val_macro_f1) if ema_val_macro_f1 is not None else None,
                'ema_val_top1': float(ema_val_top1) if ema_val_top1 is not None else None,
                'per_class_recall': raw_per_class_rec,
                'num_classes': num_classes,
            }

        # Check wall-clock time-budget deadline AFTER saving last.pt and best.pt
        if args.deadline_epoch_ts is not None and time.time() >= args.deadline_epoch_ts and epoch < args.epochs:
            stopped_early_time_budget = True

        # 4.4 Full per-class table goes to JSON every epoch, not just on improvement
        metrics_payload = {
            'stage': args.stage,
            'best_epoch': best_metrics.get('epoch', epoch),
            'best_macro_f1': float(best_macro_f1),
            'best_val_top1': float(best_metrics.get('raw_val_top1', raw_val_top1)),
            'val_macro_f1': float(raw_val_macro_f1),
            'val_top1': float(raw_val_top1),
            'raw_val_macro_f1': float(raw_val_macro_f1),
            'raw_val_top1': float(raw_val_top1),
            'ema_val_macro_f1': float(ema_val_macro_f1) if ema_val_macro_f1 is not None else None,
            'ema_val_top1': float(ema_val_top1) if ema_val_top1 is not None else None,
            'per_class_recall': raw_per_class_rec,
            'num_classes': num_classes,
            'stopped_early_time_budget': stopped_early_time_budget,
            'last_completed_epoch': last_completed_epoch,
            'slicing_factor': int(args.slicing_factor),
            'e3_tile_view': bool(args.e3_tile_view),
            'e3_min_veg_frac': float(args.e3_min_veg_frac),
            'e4_source_balanced': bool(args.e4_source_balanced),
            'e4_groupdro': bool(args.e4_groupdro),
            'groupdro_eta': float(args.groupdro_eta),
            'groupdro_q_final': (
                {
                    name: round(float(groupdro_q[i].item()), 6)
                    for i, name in enumerate(train_loader.dataset.group_names)
                }
                if (args.e4_groupdro and groupdro_q is not None)
                else None
            ),
            'best_metrics': best_metrics,
            'history': metrics_history,
        }
        with open(metrics_path, 'w') as f:
            json.dump(metrics_payload, f, indent=2)

        if stopped_early_time_budget:
            print(
                f"[train_model_a] TIME_BUDGET_REACHED at epoch {epoch}/{args.epochs}; "
                f"saved {last_path} for clean resume.",
                flush=True,
            )
            safe_wandb_summary({
                "stopped_early_time_budget": True,
                "last_completed_epoch": int(epoch),
            })
            safe_wandb_finish()
            return

    print(f"[train_model_a] Finished. Best Val Macro-F1: {best_macro_f1:.4f}")
    print(f"[train_model_a] Checkpoint saved: {out_path} (exists: {out_path.exists()})")
    print(f"[train_model_a] Last checkpoint saved: {last_path} (exists: {last_path.exists()})")
    print(f"[train_model_a] Metrics saved: {metrics_path} (exists: {metrics_path.exists()})")

    # 4. Evaluate test splits on best checkpoint
    if args.eval_splits and out_path.exists():
        print(f"\n[train_model_a] Evaluating test splits on best checkpoint: {out_path}")
        eval_model, weights_used = load_checkpoint_for_eval(
            checkpoint_path=out_path,
            model=model,
            eval_weights=args.eval_weights,
            device=device,
        )
        test_results = evaluate_test_splits(
            model=eval_model,
            checkpoint_path=out_path,
            class_names=class_names,
            splits_dir=args.splits_dir,
            output_report_path=args.test_metrics_out,
            reports_dir=Path(args.test_metrics_out).parent,
            data_dir=args.data_dir,
            path_prefix_strip=args.path_prefix_strip,
            batch_size=args.batch_size,
            device=device,
            weights_used=weights_used,
            max_steps=args.max_steps,
        )

        # 6.1 Log test metrics per split as separate summary entries in W&B (never merged)
        wandb_test_summary = {}
        for split_key, s_data in test_results.items():
            wandb_test_summary[f"{split_key}/top1_accuracy"] = float(s_data["top1_accuracy"])
            wandb_test_summary[f"{split_key}/macro_f1"] = float(s_data["macro_f1"])
            wandb_test_summary[f"{split_key}/micro_f1"] = float(s_data["micro_f1"])
            wandb_test_summary[f"{split_key}/rows_evaluated"] = int(s_data["rows_evaluated"])
            wandb_test_summary[f"{split_key}_summary"] = s_data
        safe_wandb_summary(wandb_test_summary)

    safe_wandb_finish()


if __name__ == "__main__":
    main()
