"""Grad-CAM explainability implementation using PyTorch activation and gradient hooks."""

from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.ml.classification.model import get_gradcam_target_layer


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._forward_handle = self.target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _module: nn.Module, _inputs, output: torch.Tensor) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._on_gradient)

    def _on_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove_hooks(self) -> None:
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Compute normalized 2D Grad-CAM heatmap in [0, 1] for input_tensor (1, C, H, W)."""
        self.model.eval()
        self._activations = None
        self._gradients = None

        # Ensure gradients flow through the target layer even if backbone weights were frozen
        tensor = input_tensor.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
            if target_class is None:
                target_class = int(torch.argmax(probs, dim=1).item())

            self.model.zero_grad(set_to_none=True)
            score = logits[0, target_class]
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

        activations = self._activations.detach()[0]  # (K, h, w)
        gradients = self._gradients.detach()[0]      # (K, h, w)

        # Global average pooling over spatial dimensions gives channel importance weights
        weights = gradients.mean(dim=(1, 2), keepdim=True)  # (K, 1, 1)
        cam = (weights * activations).sum(dim=0)            # (h, w)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), target_class, probs.detach()[0]


def overlay_gradcam_on_image(
    pil_image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.42,
) -> Image.Image:
    """Resize Grad-CAM heatmap to original MRI size and blend as RGB overlay."""
    rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]

    cam_resized = cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * cam_resized)

    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def compute_gradcam_overlay(
    model: nn.Module,
    arch: str,
    pil_image: Image.Image,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[Image.Image, np.ndarray]:
    """Convenience helper to compute Grad-CAM overlay using the architecture's target conv layer."""
    target_layer = get_gradcam_target_layer(model, arch)
    gradcam = GradCAM(model=model, target_layer=target_layer)
    try:
        cam, _, _ = gradcam.generate(input_tensor=input_tensor, target_class=target_class)
    finally:
        gradcam.remove_hooks()
    overlay = overlay_gradcam_on_image(pil_image=pil_image, cam=cam)
    return overlay, cam
