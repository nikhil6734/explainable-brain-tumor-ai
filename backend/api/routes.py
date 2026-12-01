"""FastAPI route definitions calling the modular Brain MRI analysis pipeline."""

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.api.schemas import (
    AnalyzeResponse,
    ClassificationResponse,
    HealthResponse,
    SegmentationResponse,
)
from backend.ml.pipeline import BrainMRIAnalysisPipeline, ModelUnavailableError

router = APIRouter()

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB


def _get_pipeline(request: Request) -> BrainMRIAnalysisPipeline:
    return request.app.state.pipeline


async def _read_validated_image(file: UploadFile) -> bytes:
    if file is None or not file.filename:
        raise HTTPException(status_code=400, detail="Please upload a valid MRI image.")

    suffix = ""
    if "." in file.filename:
        suffix = "." + file.filename.rsplit(".", 1)[1].lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a valid MRI image (PNG, JPG, BMP, or TIF).",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded MRI file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 16 MB size limit.")
    return content


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    pipeline = _get_pipeline(request)
    return HealthResponse(**pipeline.health_status())


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_mri(request: Request, file: UploadFile = File(...)) -> AnalyzeResponse:
    image_bytes = await _read_validated_image(file)
    pipeline = _get_pipeline(request)
    try:
        result = pipeline.analyze(image_bytes)
        return AnalyzeResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/classify", response_model=ClassificationResponse)
async def classify_mri(
    request: Request, file: UploadFile = File(...)
) -> ClassificationResponse:
    image_bytes = await _read_validated_image(file)
    pipeline = _get_pipeline(request)
    try:
        result = pipeline.classify(image_bytes)
        return ClassificationResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/segment", response_model=SegmentationResponse)
async def segment_mri(request: Request, file: UploadFile = File(...)) -> SegmentationResponse:
    image_bytes = await _read_validated_image(file)
    pipeline = _get_pipeline(request)
    try:
        result = pipeline.segment(image_bytes)
        return SegmentationResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
