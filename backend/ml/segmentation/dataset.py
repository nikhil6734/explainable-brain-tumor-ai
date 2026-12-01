"""Patient-level split dataset loader for 2D Brain Tumor MRI segmentation."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset

from backend.ml.preprocessing.segmentation import load_segmentation_pair


class BrainTumorSegmentationDataset(Dataset):
    """Aligned 2D MRI slice + binary tumor mask dataset."""

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.pairs = pairs
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]
        return load_segmentation_pair(
            image_path=img_path,
            mask_path=mask_path,
            image_size=self.image_size,
            augment=self.augment,
        )


def load_segmentation_datasets(
    data_dir: Path,
    image_size: int = 256,
    seed: int = 42,
    max_samples: Optional[int] = None,
) -> Tuple[Dataset, Dataset, Dataset, Dict[str, int]]:
    """Load image-mask pairs with patient-level GroupShuffleSplit (70/15/15)."""
    images_dir = data_dir / "images"
    masks_dir = data_dir / "masks"
    meta_path = data_dir / "metadata.csv"

    if not meta_path.exists():
        raise FileNotFoundError(f"Expected segmentation metadata at {meta_path}")

    df = pd.read_csv(meta_path)
    df = df[df["tumor_pixels"] > 0].reset_index(drop=True)

    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    groups = df["patient_id"].astype(str).values
    indices = np.arange(len(df))

    # 70% train, 30% temp
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(indices, groups=groups))

    # Split temp 50/50 -> 15% val, 15% test
    temp_groups = groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel_idx, test_rel_idx = next(gss2.split(temp_idx, groups=temp_groups))
    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    def build_pairs(idxs: np.ndarray) -> List[Tuple[Path, Path]]:
        pairs: List[Tuple[Path, Path]] = []
        for i in idxs:
            fname = str(df.iloc[int(i)]["filename"])
            img_p = images_dir / fname
            mask_p = masks_dir / fname
            if img_p.exists() and mask_p.exists():
                pairs.append((img_p, mask_p))
        return pairs

    train_pairs = build_pairs(train_idx)
    val_pairs = build_pairs(val_idx)
    test_pairs = build_pairs(test_idx)

    train_ds = BrainTumorSegmentationDataset(train_pairs, image_size=image_size, augment=True)
    val_ds = BrainTumorSegmentationDataset(val_pairs, image_size=image_size, augment=False)
    test_ds = BrainTumorSegmentationDataset(test_pairs, image_size=image_size, augment=False)

    stats = {
        "train": len(train_pairs),
        "val": len(val_pairs),
        "test": len(test_pairs),
        "unique_patients": int(df["patient_id"].nunique()),
    }
    return train_ds, val_ds, test_ds, stats


def create_segmentation_loaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    batch_size: int = 16,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for segmentation train/val/test."""
    pin = torch.cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=pin),
    )
