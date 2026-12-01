"""Reusable preprocessing and augmentation pipelines for MRI classification."""

from io import BytesIO
from typing import Tuple

from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_classification_transforms(
    image_size: int = 224,
    is_train: bool = False,
) -> transforms.Compose:
    """Build deterministic or training-augmented transforms for MRI images.

    Avoids unrealistic medical-image transforms (e.g., hue shifts, heavy distortion,
    or vertical flips that invert superior/inferior anatomical orientation).
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_pil_rgb(image_bytes: bytes) -> Image.Image:
    """Decode raw image bytes into an RGB PIL Image."""
    try:
        image = Image.open(BytesIO(image_bytes))
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid or unreadable MRI image file.") from exc


def preprocess_mri_for_classification(
    image_bytes: bytes,
    image_size: int = 224,
) -> Tuple[Image.Image, torch.Tensor]:
    """Load uploaded MRI bytes and return both RGB PIL image and normalized batch tensor."""
    pil_image = load_pil_rgb(image_bytes)
    transform = get_classification_transforms(image_size=image_size, is_train=False)
    tensor = transform(pil_image).unsqueeze(0)
    return pil_image, tensor
