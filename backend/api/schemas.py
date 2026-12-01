"""Pydantic response schemas for the Brain Tumor AI FastAPI backend."""

from typing import Dict, List, Optional
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    device: str
    classifier_available: bool
    segmentation_available: bool
    classifier_model: Optional[str] = None
    classifier_classes: List[str] = []
    classifier_error: Optional[str] = None
    segmentation_error: Optional[str] = None


class ClassificationResponse(BaseModel):
    prediction: str
    confidence: float
    tumor_detected: bool
    probabilities: Dict[str, float]
    original_image: str
    gradcam_image: str
    model: str
    gradcam_note: str
    disclaimer: str


class SegmentationResponse(BaseModel):
    original_image: str
    segmentation_mask: str
    overlay_image: str
    tumor_area_pixels: int
    image_width: int
    image_height: int
    segmentation_model: str
    disclaimer: str


class AnalyzeResponse(BaseModel):
    prediction: str
    confidence: float
    tumor_detected: bool
    probabilities: Dict[str, float]
    original_image: str
    gradcam_image: str
    segmentation_mask: str
    overlay_image: str
    tumor_area_pixels: int
    image_width: int
    image_height: int
    model: str
    segmentation_model: str
    gradcam_note: str
    disclaimer: str
