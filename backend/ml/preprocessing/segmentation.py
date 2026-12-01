"""Preprocessing and synchronized image-mask utilities for Brain MRI tumor segmentation."""

from io import BytesIO
from pathlib import Path
import random
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch


def normalize_intensity(image_gray: np.ndarray) -> np.ndarray:
    """Normalize 2D MRI grayscale intensity to float32 [0.0, 1.0]."""
    arr = image_gray.astype(np.float32)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val > min_val:
        return (arr - min_val) / (max_val - min_val)
    return np.zeros_like(arr, dtype=np.float32)


def load_segmentation_pair(
    image_path: Path,
    mask_path: Path,
    image_size: int = 256,
    augment: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load an aligned MRI slice and binary tumor mask, preserving spatial alignment."""
    with Image.open(image_path) as img_f:
        img = np.array(img_f.convert("L"), dtype=np.uint8)
    with Image.open(mask_path) as mask_f:
        mask = np.array(mask_f.convert("L"), dtype=np.uint8)

    img_resized = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    mask_bin = (mask_resized > 127).astype(np.float32)

    if augment:
        if random.random() < 0.5:
            img_resized = np.fliplr(img_resized).copy()
            mask_bin = np.fliplr(mask_bin).copy()
        angle = random.uniform(-12.0, 12.0)
        center = (image_size / 2.0, image_size / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        img_resized = cv2.warpAffine(
            img_resized, rot_mat, (image_size, image_size), flags=cv2.INTER_LINEAR
        )
        mask_bin = cv2.warpAffine(
            mask_bin, rot_mat, (image_size, image_size), flags=cv2.INTER_NEAREST
        )
        mask_bin = (mask_bin > 0.5).astype(np.float32)

    img_norm = normalize_intensity(img_resized)
    img_tensor = torch.from_numpy(img_norm).unsqueeze(0)     # (1, H, W)
    mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0)    # (1, H, W)
    return img_tensor, mask_tensor


def preprocess_mri_for_segmentation(
    image_bytes: bytes,
    image_size: int = 256,
) -> Tuple[Image.Image, torch.Tensor]:
    """Load uploaded MRI bytes and return (original_rgb_pil, tensor_1x1xHxW)."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb_pil = img.convert("RGB")
            gray = np.array(rgb_pil.convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid or unreadable MRI image file.") from exc

    resized = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    norm = normalize_intensity(resized)
    tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return rgb_pil, tensor
