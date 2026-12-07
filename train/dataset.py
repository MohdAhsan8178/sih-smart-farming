"""
PyTorch Dataset and DataLoader constructors for aerial crop disease training.
Reference: ULTIMATE_IMPLEMENTATION_PLAN_1.md STEP 11 and AI_Handbook_4.md §6.6.
"""

import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from configs.paths import ROOT, SPLITS, REPORTS
from configs.train_config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    TILE_GRID,
    TILE_MIN_VEG_FRACTION,
    TILE_OVERLAP,
    TILE_SIZE,
)
from core.indices import PROVISIONAL_EXG_VEG_THRESHOLD, rgb_to_bandmap, vegetation_mask
from train.leaf_mask import (
    E2MaskCache,
    composite_leaf_on_background,
    segment_leaf_mask,
)
from train.transforms import (
    baseline_train_transform,
    e1_color_illum_transform,
    eval_transform,
    train_transform,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

# Sourced constants
DEFAULT_NUM_WORKERS: int = 0
DEFAULT_TILE_SIZE: int = TILE_SIZE  # 320


class PlantDataset(Dataset):
    """
    Dataset for plant leaf imagery.
    Loads images in RGB format and applies Albumentations transformations.
    Class mappings and dataset sizes are dynamically resolved from the input
    manifest or configs/classes.py at runtime.
    """

    def __init__(
        self,
        data_source: Union[str, Path, pd.DataFrame],
        transform: Optional[object] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        is_train: bool = False,
        slicing_factor: int = 0,
        tile_size: int = DEFAULT_TILE_SIZE,
        enforce_manifest_agreement: bool = False,
        root_dir: Optional[Union[str, Path]] = None,
        path_prefix_strip: str = "",
        storage_root_map: Optional[Dict[str, Union[str, Path]]] = None,
        e2_bg_rand: bool = False,
        e2_bg_prob: float = 0.5,
        e2_mask_cache_path: Optional[Union[str, Path]] = None,
        e2_bg_pool_paths: Optional[Sequence[Path]] = None,
        e3_tile_view: bool = False,
        e3_min_veg_frac: float = TILE_MIN_VEG_FRACTION,
        return_group: bool = False,
    ):
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT
        self.transform = transform
        self.is_train = is_train
        self.slicing_factor = max(0, int(slicing_factor))
        self.tile_size = int(tile_size)
        self.e2_bg_rand = bool(e2_bg_rand) and bool(is_train)
        self.e2_bg_prob = float(e2_bg_prob)
        self.e3_tile_view = bool(e3_tile_view) and bool(is_train)
        self.e3_min_veg_frac = float(e3_min_veg_frac)
        self.return_group = bool(return_group)
        self.e2_mask_cache_path: Optional[Path] = (
            Path(e2_mask_cache_path) if (self.e2_bg_rand and e2_mask_cache_path is not None) else None
        )
        self.e2_bg_pool_paths: Optional[List[Path]] = (
            [Path(p) for p in e2_bg_pool_paths] if (self.e2_bg_rand and e2_bg_pool_paths is not None) else None
        )
        self._e2_mask_cache: Optional[E2MaskCache] = None
        self.storage_root_map: Optional[Dict[str, Path]] = (
            {str(k): Path(v) for k, v in storage_root_map.items()}
            if storage_root_map is not None
            else None
        )

        # 1. Load DataFrame
        if isinstance(data_source, pd.DataFrame):
            self.df = data_source.copy().reset_index(drop=True)
        else:
            path = Path(data_source)
            if not path.is_absolute():
                path = self.root_dir / path
            if not path.exists():
                raise FileNotFoundError(f"Dataset split CSV not found: {path}")
            self.df = pd.read_csv(path).reset_index(drop=True)

        if 'path' not in self.df.columns or 'label' not in self.df.columns:
            raise ValueError(f"Split CSV must contain 'path' and 'label' columns. Found: {list(self.df.columns)}")

        # 1b. Strip path prefix if provided (vectorised, once at construction)
        if path_prefix_strip:
            mask = ~self.df['path'].str.startswith(path_prefix_strip)
            n_offenders = int(mask.sum())
            if n_offenders > 0:
                first_offender = self.df.loc[mask, 'path'].iloc[0]
                raise ValueError(
                    f"path_prefix_strip='{path_prefix_strip}' but {n_offenders} path(s) "
                    f"do not start with it. First offending path: '{first_offender}'"
                )
            self.df['path'] = self.df['path'].str[len(path_prefix_strip):]

        # 2. Resolve Class Taxonomy Dynamically
        if class_to_idx is None:
            # Read from single source of truth at runtime
            from configs.classes import IDX
            self.class_to_idx = dict(IDX)
        else:
            self.class_to_idx = dict(class_to_idx)

        # 3. Upfront Manifest vs Taxonomy Config Agreement Guard
        if enforce_manifest_agreement:
            manifest_classes = set(self.df['label'].unique())
            taxonomy_classes = set(self.class_to_idx.keys())
            if manifest_classes != taxonomy_classes:
                unknown = manifest_classes - taxonomy_classes
                missing = taxonomy_classes - manifest_classes
                raise ValueError(
                    f"Taxonomy agreement failure between manifest and configs/classes.py! "
                    f"Unknown in config: {unknown} | Missing from manifest: {missing}"
                )

        # Pre-filter or validate labels
        self.labels = self.df['label'].astype(str).tolist()
        self.image_paths = self.df['path'].astype(str).tolist()
        if 'source_dataset' in self.df.columns:
            self.sources: List[str] = self.df['source_dataset'].astype(str).tolist()
            self.group_names: List[str] = sorted(set(self.sources))
            self.group_to_idx: Dict[str, int] = {g: i for i, g in enumerate(self.group_names)}
            self.group_ids: List[int] = [self.group_to_idx[s] for s in self.sources]
            self.num_groups: int = len(self.group_names)
        else:
            if self.return_group:
                raise ValueError(
                    "return_group=True requires a 'source_dataset' column in the manifest."
                )
            self.sources = ["unknown"] * len(self.labels)
            self.group_names = []
            self.group_to_idx = {}
            self.group_ids = [0] * len(self.labels)
            self.num_groups = 0

        self.storage_roots: Optional[List[str]] = None
        if self.storage_root_map is not None:
            if 'storage_root' not in self.df.columns:
                raise ValueError(
                    "storage_root_map was provided, but manifest is missing 'storage_root' column."
                )
            self.storage_roots = self.df['storage_root'].astype(str).tolist()
            unknown_roots = sorted(set(self.storage_roots) - set(self.storage_root_map.keys()))
            if unknown_roots:
                raise ValueError(
                    f"Unknown storage_root value(s) in manifest: {unknown_roots}. "
                    f"Known storage_root_map keys: {sorted(self.storage_root_map.keys())}"
                )

            # Upfront existence sanity check on up to 10 paths per distinct storage_root
            checked_per_root: Dict[str, int] = {}
            for idx, (sr, raw_rel) in enumerate(zip(self.storage_roots, self.image_paths)):
                cnt = checked_per_root.get(sr, 0)
                if cnt >= 10:
                    continue
                resolved = self._resolve_image_path(idx)
                if not resolved.exists():
                    raise RuntimeError(
                        f"storage_root_map sanity check failed at construction for storage_root='{sr}'. "
                        f"root='{self.storage_root_map[sr]}', path='{raw_rel}', resolved='{resolved}' does not exist."
                    )
                checked_per_root[sr] = cnt + 1

        # 1c. Early path-existence check on first 20 stripped paths (fires at
        # construction, never inside a DataLoader worker).
        if path_prefix_strip and self.storage_root_map is None:
            check_count = min(20, len(self.image_paths))
            for i in range(check_count):
                raw_csv_value = self.image_paths[i]
                resolved = self.root_dir / raw_csv_value if not Path(raw_csv_value).is_absolute() else Path(raw_csv_value)
                if not resolved.exists():
                    raise RuntimeError(
                        f"path_prefix_strip sanity check failed at construction. "
                        f"root_dir='{self.root_dir}', "
                        f"raw CSV value (after strip)='{raw_csv_value}', "
                        f"original CSV value='{path_prefix_strip}{raw_csv_value}', "
                        f"joined result='{resolved}' does not exist on disk."
                    )

        # Build index mapping: if slicing_factor > 0 in training, each image emits
        # (1 + slicing_factor) samples (original + random tile crops).
        self.samples: List[Tuple[int, bool]] = []
        for i in range(len(self.image_paths)):
            self.samples.append((i, False))  # Whole image
            if self.is_train and self.slicing_factor > 0:
                for _ in range(self.slicing_factor):
                    self.samples.append((i, True))  # Sliced tile crop

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, img_idx: int) -> Path:
        path_str = self.image_paths[img_idx]
        img_path = Path(path_str)
        if img_path.is_absolute():
            return img_path
        if self.storage_root_map is not None and self.storage_roots is not None:
            base_root = self.storage_root_map[self.storage_roots[img_idx]]
            cand = base_root / img_path
            if not cand.exists() and path_str.startswith("data/packaged_min/"):
                stripped = base_root / path_str[len("data/packaged_min/"):]
                if stripped.exists():
                    return stripped
            return cand
        return self.root_dir / img_path

    def _load_rgb_image(self, path_or_idx: Union[str, int]) -> np.ndarray:
        if isinstance(path_or_idx, int):
            img_path = self._resolve_image_path(path_or_idx)
        else:
            img_path = Path(path_or_idx)
            if not img_path.is_absolute():
                img_path = self.root_dir / img_path

        if not img_path.exists():
            raise FileNotFoundError(f"Image path does not exist on disk: {img_path}")

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError(f"Corrupted or unreadable image: {img_path}")

        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _extract_tile_crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        crop_h = min(self.tile_size, h)
        crop_w = min(self.tile_size, w)
        if h <= crop_h and w <= crop_w:
            return img

        y = np.random.randint(0, h - crop_h + 1) if h > crop_h else 0
        x = np.random.randint(0, w - crop_w + 1) if w > crop_w else 0
        return img[y:y + crop_h, x:x + crop_w]

    def _extract_e3_tile_crop(self, img: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Extract a native tile_size crop matching edge/tiler.py 3x3 grid (50%) or random window (50%)."""
        h, w = img.shape[:2]
        crop_h = min(self.tile_size, h)
        crop_w = min(self.tile_size, w)
        did_crop = (h > crop_h or w > crop_w)
        if not did_crop:
            return img, False

        if float(np.random.random()) < 0.5:
            # 3x3 TILE_OVERLAP=0.20 grid coordinates (matches edge/tiler.py on 832x832, scales cleanly to h/w)
            step = int(self.tile_size * (1.0 - TILE_OVERLAP))
            footprint = self.tile_size + (TILE_GRID - 1) * step
            denom = max(1, footprint - self.tile_size)
            y_opts = [
                min(h - crop_h, int(round((i * step) * (h - crop_h) / float(denom)))) if h > crop_h else 0
                for i in range(TILE_GRID)
            ]
            x_opts = [
                min(w - crop_w, int(round((i * step) * (w - crop_w) / float(denom)))) if w > crop_w else 0
                for i in range(TILE_GRID)
            ]
            y = int(y_opts[int(np.random.randint(0, TILE_GRID))])
            x = int(x_opts[int(np.random.randint(0, TILE_GRID))])
        else:
            y = int(np.random.randint(0, h - crop_h + 1)) if h > crop_h else 0
            x = int(np.random.randint(0, w - crop_w + 1)) if w > crop_w else 0

        return img[y:y + crop_h, x:x + crop_w], True

    def _get_e2_mask_cache(self) -> Optional[E2MaskCache]:
        if self._e2_mask_cache is None and self.e2_mask_cache_path is not None:
            self._e2_mask_cache = E2MaskCache(self.e2_mask_cache_path)
        return self._e2_mask_cache

    def _apply_e2_if_enabled(self, img: np.ndarray, img_idx: int, label_str: str) -> np.ndarray:
        if not self.e2_bg_rand or not self.is_train or label_str == "not_crop":
            return img
        if float(np.random.random()) >= self.e2_bg_prob:
            return img

        h, w = img.shape[:2]
        if min(h, w) > 384:
            scale = 384.0 / float(min(h, w))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        cache = self._get_e2_mask_cache()
        if cache is not None:
            sr = self.storage_roots[img_idx] if self.storage_roots is not None else None
            mask_small = cache.get_mask(sr, self.image_paths[img_idx])
        else:
            resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            m_u8, meta = segment_leaf_mask(resized)
            mask_small = m_u8 if meta["usable_for_composite"] else None

        if mask_small is None:
            return img

        mask_resized = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        comp_img, _ = composite_leaf_on_background(
            rgb_uint8=img,
            mask_uint8=mask_resized,
            rng=rng,
            bg_pool_paths=self.e2_bg_pool_paths,
        )
        return comp_img

    def __getitem__(self, index: int) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, int]]:
        img_idx, is_slice = self.samples[index]
        label_str = self.labels[img_idx]

        if label_str not in self.class_to_idx:
            raise KeyError(
                f"Label '{label_str}' not present in class_to_idx taxonomy mapping. "
                f"Known classes ({len(self.class_to_idx)}): {list(self.class_to_idx.keys())}"
            )
        target = int(self.class_to_idx[label_str])

        img = self._load_rgb_image(img_idx)
        img = self._apply_e2_if_enabled(img, img_idx, label_str)

        if is_slice:
            if self.is_train and self.e3_tile_view:
                img, did_crop = self._extract_e3_tile_crop(img)
                if did_crop and label_str != "not_crop" and "not_crop" in self.class_to_idx:
                    _, veg_fraction = vegetation_mask(
                        rgb_to_bandmap(img),
                        thresh=PROVISIONAL_EXG_VEG_THRESHOLD,
                    )
                    if veg_fraction < self.e3_min_veg_frac:
                        target = int(self.class_to_idx["not_crop"])
            else:
                img = self._extract_tile_crop(img)

        if self.transform is not None:
            augmented = self.transform(image=img)
            tensor = augmented['image']
        else:
            # Fallback if no transform passed
            tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        if self.return_group:
            return tensor, target, int(self.group_ids[img_idx])
        return tensor, target


def build_source_balanced_sampler(
    train_ds: PlantDataset,
    seed: int = 42,
) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that balances sampling probability across
    (label, source_dataset) pairs: each present class receives equal total mass,
    split equally across the sources containing that class.
    """
    if len(train_ds.samples) == 0:
        raise ValueError("Cannot build source-balanced sampler for an empty dataset.")

    sources_per_class: Dict[str, set] = {}
    pair_counts: Dict[Tuple[str, str], int] = {}
    sample_pairs: List[Tuple[str, str]] = []

    for img_idx, _ in train_ds.samples:
        lbl = train_ds.labels[img_idx]
        src = train_ds.sources[img_idx]
        pair = (lbl, src)
        sample_pairs.append(pair)
        sources_per_class.setdefault(lbl, set()).add(src)
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

    num_present_classes = len(sources_per_class)
    weights = [
        1.0 / (num_present_classes * len(sources_per_class[lbl]) * pair_counts[(lbl, src)])
        for lbl, src in sample_pairs
    ]
    weights_t = torch.as_tensor(weights, dtype=torch.double)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=weights_t,
        num_samples=len(train_ds),
        replacement=True,
        generator=gen,
    )


def seed_worker(worker_id: int) -> None:
    """
    Seeds DataLoader worker processes distinctly and reproducibly.
    Combines torch.initial_seed() % (2**32) with worker_id so that each worker
    receives an independent, deterministic random stream for NumPy and Python random.
    """
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loaders(
    train_csv: Optional[Union[str, Path]] = None,
    val_csv: Optional[Union[str, Path]] = None,
    batch_size: Optional[int] = None,
    num_workers: int = DEFAULT_NUM_WORKERS,
    stage: int = 1,
    class_to_idx: Optional[Dict[str, int]] = None,
    slicing_factor: int = 0,
    enforce_manifest_agreement: bool = True,
    root_dir: Optional[Union[str, Path]] = None,
    seed: int = 42,
    path_prefix_strip: str = "",
    storage_root_map: Optional[Dict[str, Union[str, Path]]] = None,
    transform_preset: str = "auto",
    e2_bg_rand: bool = False,
    e2_bg_prob: float = 0.5,
    e2_mask_cache_path: Optional[Union[str, Path]] = None,
    e2_bg_pool_paths: Optional[Sequence[Path]] = None,
    e3_tile_view: bool = False,
    e3_min_veg_frac: float = TILE_MIN_VEG_FRACTION,
    e4_source_balanced: bool = False,
    return_group: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Constructs train and validation DataLoaders.
    Stage 1 / baseline: mild resize + flip + normalize + anti-source transforms.
    Stage 2: full field-conditioned augmentation.
    e1_color_illum: E1 color/illumination invariance preset.
    """
    train_path = Path(train_csv) if train_csv is not None else (SPLITS / 'train.csv')
    val_path = Path(val_csv) if val_csv is not None else (SPLITS / 'val.csv')
    bs = int(batch_size) if batch_size is not None else BATCH_SIZE

    if transform_preset == "auto":
        preset = "baseline" if stage == 1 else "stage2"
    else:
        preset = transform_preset

    if preset == "baseline":
        train_tf = baseline_train_transform(size=IMAGE_SIZE)
    elif preset == "stage2":
        train_tf = train_transform(size=IMAGE_SIZE)
    elif preset == "e1_color_illum":
        train_tf = e1_color_illum_transform(size=IMAGE_SIZE)
    else:
        raise ValueError(
            f"Unknown transform_preset '{transform_preset}'. "
            f"Expected one of: auto, baseline, stage2, e1_color_illum."
        )

    val_tf = eval_transform(size=IMAGE_SIZE)

    train_ds = PlantDataset(
        data_source=train_path,
        transform=train_tf,
        class_to_idx=class_to_idx,
        is_train=True,
        slicing_factor=slicing_factor,
        enforce_manifest_agreement=enforce_manifest_agreement,
        root_dir=root_dir,
        path_prefix_strip=path_prefix_strip,
        storage_root_map=storage_root_map,
        e2_bg_rand=e2_bg_rand,
        e2_bg_prob=e2_bg_prob,
        e2_mask_cache_path=e2_mask_cache_path,
        e2_bg_pool_paths=e2_bg_pool_paths,
        e3_tile_view=e3_tile_view,
        e3_min_veg_frac=e3_min_veg_frac,
        return_group=return_group,
    )

    val_ds = PlantDataset(
        data_source=val_path,
        transform=val_tf,
        class_to_idx=class_to_idx,
        is_train=False,
        slicing_factor=0,
        enforce_manifest_agreement=enforce_manifest_agreement,
        root_dir=root_dir,
        path_prefix_strip=path_prefix_strip,
        storage_root_map=storage_root_map,
        e2_bg_rand=False,
    )

    if e2_bg_rand and train_ds.e2_bg_pool_paths is None:
        val_resolved = {
            str(val_ds._resolve_image_path(i).resolve())
            for i in range(len(val_ds.image_paths))
        }
        train_nc_paths = [
            train_ds._resolve_image_path(i)
            for i, lbl in enumerate(train_ds.labels)
            if lbl == "not_crop"
        ]
        leaked = [p for p in train_nc_paths if str(p.resolve()) in val_resolved]
        if leaked:
            raise RuntimeError(
                f"Strict fold isolation violated: {len(leaked)} val path(s) in train not_crop bg pool"
            )
        train_ds.e2_bg_pool_paths = train_nc_paths

    generator = torch.Generator()
    generator.manual_seed(seed)

    if e4_source_balanced:
        train_sampler = build_source_balanced_sampler(train_ds, seed=seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=bs,
            sampler=train_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    return train_loader, val_loader


get_dataloaders = build_loaders


def save_augmentation_grid(
    train_csv: Optional[Union[str, Path]] = None,
    out_path: Optional[Union[str, Path]] = None,
    n_samples: int = 16,
    seed: int = 42,
) -> Path:
    """
    Saves a 4x4 visual verification grid of field-augmented samples
    to artifacts/reports/aug_samples.png as required by STEP 11.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    save_path = Path(out_path) if out_path is not None else (REPORTS / 'aug_samples.png')
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tf = train_transform(size=IMAGE_SIZE)
    ds = PlantDataset(
        data_source=train_csv or (SPLITS / 'train.csv'),
        transform=tf,
        is_train=True,
    )

    indices = np.random.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    tensors = [ds[i][0] for i in indices]

    # Unnormalize: img * std + mean -> [0, 255]
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)

    grid_images = []
    for t in tensors:
        arr = t.numpy() * std + mean
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        # Convert RGB to BGR for cv2 saving
        bgr = cv2.cvtColor(arr.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
        grid_images.append(bgr)

    # Pad if fewer than 16
    while len(grid_images) < 16:
        grid_images.append(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))

    rows = []
    for r in range(4):
        row = np.hstack(grid_images[r * 4:(r + 1) * 4])
        rows.append(row)
    grid = np.vstack(rows)

    cv2.imwrite(str(save_path), grid)
    return save_path
