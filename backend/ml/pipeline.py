"""Unified MRI analysis pipeline combining Classification, Grad-CAM, and U-Net Segmentation."""

from pathlib import Path
from typing import Dict, Optional

import torch

from backend.ml.classification.predict import ClassifierService
from backend.ml.segmentation.predict import SegmentationService
from backend.utils.image_encoding import pil_to_base64_png


DISCLAIMER_TEXT = (
    "This system is an AI research/educational tool and is not a substitute for "
    "professional medical diagnosis."
)
GRADCAM_NOTE = (
    "Grad-CAM highlights image regions that contributed most strongly to the model's "
    "prediction. It should not be interpreted as a definitive clinical tumor boundary."
)


class ModelUnavailableError(RuntimeError):
    """Raised when a required trained model checkpoint is unavailable."""


class BrainMRIAnalysisPipeline:
    """Coordinates classification, Grad-CAM explainability, and U-Net segmentation."""

    def __init__(
        self,
        classifier_path: Path,
        segmentation_path: Path,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier_path = Path(classifier_path)
        self.segmentation_path = Path(segmentation_path)

        self.classifier: Optional[ClassifierService] = None
        self.segmentation: Optional[SegmentationService] = None
        self.classifier_error: Optional[str] = None
        self.segmentation_error: Optional[str] = None

        self.reload_models()

    def reload_models(self) -> None:
        """Attempt to load available checkpoints without crashing if one is missing."""
        if self.classifier_path.exists():
            try:
                self.classifier = ClassifierService(self.classifier_path, device=self.device)
                self.classifier_error = None
            except Exception as exc:
                self.classifier = None
                self.classifier_error = str(exc)
        else:
            self.classifier = None
            self.classifier_error = f"Classifier model not found at {self.classifier_path.name}"

        if self.segmentation_path.exists():
            try:
                self.segmentation = SegmentationService(self.segmentation_path, device=self.device)
                self.segmentation_error = None
            except Exception as exc:
                self.segmentation = None
                self.segmentation_error = str(exc)
        else:
            self.segmentation = None
            self.segmentation_error = (
                f"Segmentation model not found at {self.segmentation_path.name}"
            )

    def health_status(self) -> Dict[str, object]:
        return {
            "status": "ok" if (self.classifier and self.segmentation) else "degraded",
            "device": str(self.device),
            "classifier_available": self.classifier is not None,
            "segmentation_available": self.segmentation is not None,
            "classifier_model": self.classifier.arch if self.classifier else None,
            "classifier_classes": self.classifier.class_names if self.classifier else [],
            "classifier_error": self.classifier_error,
            "segmentation_error": self.segmentation_error,
        }

    def classify(self, image_bytes: bytes) -> Dict[str, object]:
        if self.classifier is None:
            raise ModelUnavailableError(
                self.classifier_error or "Classification model is currently unavailable."
            )
        cls_res = self.classifier.predict(image_bytes)
        return {
            "prediction": cls_res.predicted_class,
            "confidence": round(cls_res.confidence, 4),
            "tumor_detected": cls_res.tumor_detected,
            "probabilities": {k: round(v, 4) for k, v in cls_res.probabilities.items()},
            "original_image": pil_to_base64_png(cls_res.original_image),
            "gradcam_image": pil_to_base64_png(cls_res.gradcam_overlay),
            "model": cls_res.model_name,
            "gradcam_note": GRADCAM_NOTE,
            "disclaimer": DISCLAIMER_TEXT,
        }

    def segment(self, image_bytes: bytes) -> Dict[str, object]:
        if self.segmentation is None:
            raise ModelUnavailableError(
                self.segmentation_error or "Segmentation model is currently unavailable."
            )
        seg_res = self.segmentation.predict(image_bytes)
        return {
            "original_image": pil_to_base64_png(seg_res.original_image),
            "segmentation_mask": pil_to_base64_png(seg_res.mask_image),
            "overlay_image": pil_to_base64_png(seg_res.overlay_image),
            "tumor_area_pixels": seg_res.tumor_area_pixels,
            "image_width": seg_res.mask_width,
            "image_height": seg_res.mask_height,
            "segmentation_model": "UNet",
            "disclaimer": DISCLAIMER_TEXT,
        }

    def analyze(self, image_bytes: bytes) -> Dict[str, object]:
        """Run complete classification + Grad-CAM + U-Net segmentation pipeline."""
        if self.classifier is None:
            raise ModelUnavailableError(
                self.classifier_error or "Classification model is currently unavailable."
            )
        if self.segmentation is None:
            raise ModelUnavailableError(
                self.segmentation_error or "Segmentation model is currently unavailable."
            )

        cls_res = self.classifier.predict(image_bytes)
        seg_res = self.segmentation.predict(image_bytes)

        return {
            "prediction": cls_res.predicted_class,
            "confidence": round(cls_res.confidence, 4),
            "tumor_detected": cls_res.tumor_detected,
            "probabilities": {k: round(v, 4) for k, v in cls_res.probabilities.items()},
            "original_image": pil_to_base64_png(cls_res.original_image),
            "gradcam_image": pil_to_base64_png(cls_res.gradcam_overlay),
            "segmentation_mask": pil_to_base64_png(seg_res.mask_image),
            "overlay_image": pil_to_base64_png(seg_res.overlay_image),
            "tumor_area_pixels": seg_res.tumor_area_pixels,
            "image_width": seg_res.mask_width,
            "image_height": seg_res.mask_height,
            "model": cls_res.model_name,
            "segmentation_model": "UNet",
            "gradcam_note": GRADCAM_NOTE,
            "disclaimer": DISCLAIMER_TEXT,
        }
