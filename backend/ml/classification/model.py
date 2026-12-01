"""Transfer-learning model builders for Brain MRI classification."""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_ARCHS = ("resnet50", "densenet121", "efficientnet_b0")


def build_classifier(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.4,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Create a transfer-learning CNN classifier with a custom head.

    Args:
        arch: Model architecture name ('resnet50', 'densenet121', 'efficientnet_b0').
        num_classes: Number of target MRI classes (derived from dataset).
        pretrained: Whether to initialize with ImageNet pretrained weights.
        dropout: Dropout probability in the custom classification head.
        freeze_backbone: If True, freeze backbone parameters and train only the head.
    """
    arch = arch.lower()
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHS}.")

    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
        return model

    if arch == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
        return model

    # efficientnet_b0
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(512, num_classes),
    )
    return model


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final convolutional layer used for Grad-CAM."""
    arch = arch.lower()
    if arch == "resnet50":
        return model.layer4[-1]
    if arch == "densenet121":
        return model.features.norm5
    if arch == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported architecture '{arch}' for Grad-CAM.")


def save_classifier_checkpoint(
    path: str,
    model: nn.Module,
    arch: str,
    class_names: List[str],
    image_size: int,
    metrics: Optional[Dict[str, float]] = None,
) -> None:
    """Save model weights together with architecture and class metadata."""
    checkpoint = {
        "arch": arch,
        "class_names": class_names,
        "image_size": image_size,
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
    }
    torch.save(checkpoint, path)


def load_classifier_checkpoint(
    path: str,
    device: torch.device,
) -> Tuple[nn.Module, str, List[str], int, Dict[str, float]]:
    """Load a trained classifier checkpoint and reconstruct the exact architecture."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    arch = checkpoint["arch"]
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint.get("image_size", 224))
    metrics = checkpoint.get("metrics", {})

    model = build_classifier(
        arch=arch,
        num_classes=len(class_names),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, arch, class_names, image_size, metrics
