"""Dataset loading, stratified splitting, and inspection utilities for Brain MRI classification."""

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from backend.ml.preprocessing.classification import get_classification_transforms


DISPLAY_NAME_MAP: Dict[str, str] = {
    "glioma": "Glioma",
    "glioma_tumor": "Glioma",
    "meningioma": "Meningioma",
    "meningioma_tumor": "Meningioma",
    "notumor": "No Tumor",
    "no_tumor": "No Tumor",
    "none": "No Tumor",
    "pituitary": "Pituitary",
    "pituitary_tumor": "Pituitary",
    "pitutary": "Pituitary",
}


def format_class_name(raw_name: str) -> str:
    """Convert raw folder class name to clean display name."""
    key = raw_name.strip().lower()
    return DISPLAY_NAME_MAP.get(key, raw_name.replace("_", " ").title())


class SubsetWithTransform(Dataset):
    """Wrap image paths and integer labels with a specific torchvision transform."""

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        transform=None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            raise ValueError("Transform must be provided for SubsetWithTransform.")
        return tensor, label


def _cap_samples_per_class(
    samples: List[Tuple[str, int]],
    max_per_class: Optional[int],
    seed: int,
) -> List[Tuple[str, int]]:
    """Deterministically cap samples per class when running lightweight dev mode."""
    if max_per_class is None or max_per_class <= 0:
        return samples

    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[Tuple[str, int]]] = {}
    for path, label in samples:
        by_class.setdefault(label, []).append((path, label))

    capped: List[Tuple[str, int]] = []
    for label in sorted(by_class.keys()):
        items = by_class[label]
        if len(items) > max_per_class:
            indices = rng.choice(len(items), size=max_per_class, replace=False)
            capped.extend(items[i] for i in sorted(indices))
        else:
            capped.extend(items)
    return capped


def load_classification_datasets(
    data_dir: Path,
    image_size: int = 224,
    val_ratio: float = 0.15,
    seed: int = 42,
    max_train_per_class: Optional[int] = None,
    max_test_per_class: Optional[int] = None,
) -> Tuple[Dataset, Dataset, Dataset, List[str], Dict[str, Dict[str, int]]]:
    """Load Training/Testing folders and create stratified train/val/test datasets."""
    train_dir = data_dir / "Training"
    test_dir = data_dir / "Testing"
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected 'Training' and 'Testing' directories under {data_dir}"
        )

    train_folder = ImageFolder(root=str(train_dir))
    test_folder = ImageFolder(root=str(test_dir))

    if train_folder.classes != test_folder.classes:
        raise ValueError(
            f"Class mismatch between Training ({train_folder.classes}) and Testing ({test_folder.classes})"
        )

    class_names = [format_class_name(c) for c in train_folder.classes]
    all_train_samples = list(train_folder.samples)
    test_samples = list(test_folder.samples)

    labels = [label for _, label in all_train_samples]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))

    train_samples = [all_train_samples[i] for i in train_idx]
    val_samples = [all_train_samples[i] for i in val_idx]

    train_samples = _cap_samples_per_class(train_samples, max_train_per_class, seed)
    if max_train_per_class is not None:
        val_cap = max(1, int(round(max_train_per_class * val_ratio / (1.0 - val_ratio))))
        val_samples = _cap_samples_per_class(val_samples, val_cap, seed + 1)
    test_samples = _cap_samples_per_class(test_samples, max_test_per_class, seed + 2)

    train_ds = SubsetWithTransform(
        train_samples,
        transform=get_classification_transforms(image_size=image_size, is_train=True),
    )
    val_ds = SubsetWithTransform(
        val_samples,
        transform=get_classification_transforms(image_size=image_size, is_train=False),
    )
    test_ds = SubsetWithTransform(
        test_samples,
        transform=get_classification_transforms(image_size=image_size, is_train=False),
    )

    def count_classes(items: List[Tuple[str, int]]) -> Dict[str, int]:
        counts = Counter(label for _, label in items)
        return {class_names[i]: int(counts.get(i, 0)) for i in range(len(class_names))}

    stats = {
        "train": count_classes(train_samples),
        "val": count_classes(val_samples),
        "test": count_classes(test_samples),
    }
    return train_ds, val_ds, test_ds, class_names, stats


def create_dataloaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train, validation, and test splits."""
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
