"""Inference helper for Brain MRI classification + Grad-CAM explainability."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
import torch

from backend.ml.classification.gradcam import compute_gradcam_overlay
from backend.ml.classification.model import load_classifier_checkpoint
from backend.ml.preprocessing.classification import preprocess_mri_for_classification


NO_TUMOR_ALIASES = {"no tumor", "notumor", "no_tumor", "none"}


@dataclass
class ClassificationResult:
    predicted_class: str
    confidence: float
    tumor_detected: bool
    probabilities: Dict[str, float]
    model_name: str
    gradcam_overlay: Image.Image
    original_image: Image.Image


class ClassifierService:
    """Loads a trained classifier checkpoint and performs inference + Grad-CAM."""

    def __init__(self, checkpoint_path: Path, device: Optional[torch.device] = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Classifier checkpoint not found at {self.checkpoint_path}")

        self.model, self.arch, self.class_names, self.image_size, self.metrics = (
            load_classifier_checkpoint(str(self.checkpoint_path), self.device)
        )

    def predict(self, image_bytes: bytes) -> ClassificationResult:
        """Classify an uploaded MRI scan and generate its Grad-CAM overlay."""
        pil_image, tensor = preprocess_mri_for_classification(
            image_bytes=image_bytes,
            image_size=self.image_size,
        )
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]

        pred_idx = int(torch.argmax(probs).item())
        predicted_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx].item())
        probabilities = {
            name: float(probs[i].item()) for i, name in enumerate(self.class_names)
        }
        tumor_detected = predicted_class.strip().lower() not in NO_TUMOR_ALIASES

        gradcam_overlay, _ = compute_gradcam_overlay(
            model=self.model,
            arch=self.arch,
            pil_image=pil_image,
            input_tensor=tensor,
            target_class=pred_idx,
        )

        return ClassificationResult(
            predicted_class=predicted_class,
            confidence=confidence,
            tumor_detected=tumor_detected,
            probabilities=probabilities,
            model_name=self.arch,
            gradcam_overlay=gradcam_overlay,
            original_image=pil_image,
        )
