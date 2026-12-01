"""Inference helper for 2D U-Net Brain Tumor segmentation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image
import torch

from backend.ml.preprocessing.segmentation import preprocess_mri_for_segmentation
from backend.ml.segmentation.unet import load_unet_checkpoint


@dataclass
class SegmentationResult:
    original_image: Image.Image
    mask_image: Image.Image
    overlay_image: Image.Image
    tumor_area_pixels: int
    mask_width: int
    mask_height: int
    metrics: Dict[str, float]


class SegmentationService:
    """Loads a trained U-Net checkpoint and predicts binary tumor masks + overlays."""

    def __init__(self, checkpoint_path: Path, device: Optional[torch.device] = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Segmentation checkpoint not found at {self.checkpoint_path}")

        self.model, self.image_size, self.metrics = load_unet_checkpoint(
            str(self.checkpoint_path), self.device
        )

    @torch.no_grad()
    def predict(self, image_bytes: bytes, threshold: float = 0.5) -> SegmentationResult:
        """Predict binary tumor mask, pixel area, and red-tinted MRI overlay."""
        orig_rgb, tensor = preprocess_mri_for_segmentation(
            image_bytes=image_bytes,
            image_size=self.image_size,
        )
        tensor = tensor.to(self.device)
        logits = self.model(tensor)
        prob_map = torch.sigmoid(logits)[0, 0].cpu().numpy()

        orig_w, orig_h = orig_rgb.size
        prob_resized = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        binary_mask = (prob_resized >= threshold).astype(np.uint8)
        tumor_area_pixels = int(binary_mask.sum())

        mask_img = Image.fromarray(binary_mask * 255, mode="L")

        # Build red overlay with semi-transparent fill and contour outline
        orig_np = np.array(orig_rgb, dtype=np.float32)
        overlay_np = orig_np.copy()
        tumor_bool = binary_mask > 0
        if tumor_bool.any():
            tint = np.array([239.0, 68.0, 68.0], dtype=np.float32)
            overlay_np[tumor_bool] = 0.55 * orig_np[tumor_bool] + 0.45 * tint
            contours, _ = cv2.findContours(
                binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            overlay_u8 = np.clip(overlay_np, 0, 255).astype(np.uint8)
            cv2.drawContours(overlay_u8, contours, -1, (250, 204, 21), thickness=2)
        else:
            overlay_u8 = np.clip(overlay_np, 0, 255).astype(np.uint8)

        overlay_img = Image.fromarray(overlay_u8, mode="RGB")

        return SegmentationResult(
            original_image=orig_rgb,
            mask_image=mask_img,
            overlay_image=overlay_img,
            tumor_area_pixels=tumor_area_pixels,
            mask_width=orig_w,
            mask_height=orig_h,
            metrics=self.metrics,
        )
