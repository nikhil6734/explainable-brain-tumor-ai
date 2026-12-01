"""FastAPI application entrypoint for Explainable Brain Tumor Analysis."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config import settings
from backend.ml.pipeline import BrainMRIAnalysisPipeline


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = BrainMRIAnalysisPipeline(
            classifier_path=settings.resolve_path(settings.classifier_model_path),
            segmentation_path=settings.resolve_path(settings.segmentation_model_path),
        )
        yield

    app = FastAPI(
        title="Explainable Brain Tumor AI API",
        description=(
            "Research/educational brain MRI classification, Grad-CAM explainability, "
            "and U-Net tumor segmentation API."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()
