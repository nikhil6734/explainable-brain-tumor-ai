"""Image encoding helpers for API JSON responses."""

import base64
from io import BytesIO
from PIL import Image


def pil_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image into a base64 data URI (PNG)."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
