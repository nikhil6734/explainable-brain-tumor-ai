"""FastAPI endpoint and error-handling tests."""

from io import BytesIO
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

from backend.config import PROJECT_ROOT
from backend.main import create_app


def _sample_image_bytes() -> bytes:
    samples = sorted((PROJECT_ROOT / "data" / "samples").glob("*.jpg"))
    if samples:
        return samples[0].read_bytes()
    img = Image.new("RGB", (256, 256), color=(120, 120, 120))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health_endpoint():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in ("ok", "degraded")
        assert "classifier_available" in data
        assert "segmentation_available" in data


def test_analyze_missing_image_returns_422():
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/analyze")
        assert resp.status_code == 422


def test_analyze_invalid_extension_returns_400():
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/analyze",
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 400


def test_analyze_corrupt_image_returns_400_or_503():
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health").json()
        resp = client.post(
            "/analyze",
            files={"file": ("broken.jpg", b"corrupted-bytes", "image/jpeg")},
        )
        if health["classifier_available"] and health["segmentation_available"]:
            assert resp.status_code == 400
        else:
            assert resp.status_code == 503


def test_analyze_valid_mri_when_models_loaded():
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health").json()
        img_bytes = _sample_image_bytes()
        resp = client.post(
            "/analyze",
            files={"file": ("mri.jpg", img_bytes, "image/jpeg")},
        )

        if not (health["classifier_available"] and health["segmentation_available"]):
            assert resp.status_code == 503
            return

        assert resp.status_code == 200
        payload = resp.json()
        assert payload["prediction"] in health["classifier_classes"]
        assert 0.0 <= payload["confidence"] <= 1.0
        assert isinstance(payload["tumor_detected"], bool)
        assert payload["tumor_area_pixels"] >= 0
        assert payload["gradcam_image"].startswith("data:image/png;base64,")
        assert payload["segmentation_mask"].startswith("data:image/png;base64,")
        assert payload["overlay_image"].startswith("data:image/png;base64,")
        assert "not a substitute" in payload["disclaimer"].lower()
