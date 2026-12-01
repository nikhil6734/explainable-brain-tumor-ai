"""Unit tests for ML preprocessing, model architectures, Grad-CAM, and U-Net."""

from io import BytesIO
import numpy as np
from PIL import Image
import torch

from backend.ml.classification.gradcam import GradCAM, overlay_gradcam_on_image
from backend.ml.classification.model import build_classifier, get_gradcam_target_layer
from backend.ml.preprocessing.classification import preprocess_mri_for_classification
from backend.ml.preprocessing.segmentation import preprocess_mri_for_segmentation
from backend.ml.segmentation.unet import UNet, compute_dice_iou


def _make_dummy_png_bytes(width: int = 128, height: int = 128) -> bytes:
    arr = np.random.randint(0, 255, size=(height, width), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_classification_preprocessing_handles_grayscale_and_rgb():
    raw = _make_dummy_png_bytes(160, 120)
    pil_img, tensor = preprocess_mri_for_classification(raw, image_size=224)
    assert pil_img.mode == "RGB"
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_classifier_architectures_output_shape():
    x = torch.randn(2, 3, 224, 224)
    for arch in ("resnet50", "densenet121"):
        model = build_classifier(arch=arch, num_classes=4, pretrained=False)
        model.eval()
        logits = model(x)
        assert logits.shape == (2, 4)


def test_gradcam_generates_valid_heatmap_and_overlay():
    model = build_classifier(arch="resnet50", num_classes=4, pretrained=False)
    target_layer = get_gradcam_target_layer(model, "resnet50")
    gradcam = GradCAM(model=model, target_layer=target_layer)

    raw = _make_dummy_png_bytes(128, 128)
    pil_img, tensor = preprocess_mri_for_classification(raw, image_size=224)
    cam, pred_idx, probs = gradcam.generate(tensor)
    gradcam.remove_hooks()

    assert 0 <= pred_idx < 4
    assert probs.shape == (4,)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-4)
    assert cam.ndim == 2
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0

    overlay = overlay_gradcam_on_image(pil_img, cam)
    assert overlay.size == pil_img.size
    assert overlay.mode == "RGB"


def test_unet_forward_and_metrics():
    raw = _make_dummy_png_bytes(200, 180)
    orig_rgb, tensor = preprocess_mri_for_segmentation(raw, image_size=128)
    assert orig_rgb.size == (200, 180)
    assert tensor.shape == (1, 1, 128, 128)

    unet = UNet(in_channels=1, out_channels=1, base_channels=16)
    logits = unet(tensor)
    assert logits.shape == (1, 1, 128, 128)

    target = torch.zeros_like(logits)
    target[:, :, 30:60, 30:60] = 1.0
    dice, iou = compute_dice_iou(logits, target)
    assert 0.0 <= dice <= 1.0
    assert 0.0 <= iou <= 1.0
