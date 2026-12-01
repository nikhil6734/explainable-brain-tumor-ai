"""2D U-Net architecture, Dice+BCE loss, and segmentation metrics (Dice, IoU)."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Standard 4-level encoder-decoder U-Net for 2D binary tumor segmentation."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = DoubleConv(c4, c5)

        # Decoder with transposed convolutions + skip connections
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c5, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c4, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    @staticmethod
    def _pad_and_concat(upsampled: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if upsampled.shape[2:] != skip.shape[2:]:
            upsampled = F.interpolate(
                upsampled, size=skip.shape[2:], mode="bilinear", align_corners=False
            )
        return torch.cat([skip, upsampled], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(self._pad_and_concat(self.up4(b), e4))
        d3 = self.dec3(self._pad_and_concat(self.up3(d4), e3))
        d2 = self.dec2(self._pad_and_concat(self.up2(d3), e2))
        d1 = self.dec1(self._pad_and_concat(self.up1(d2), e1))
        return self.out_conv(d1)


class DiceBCELoss(nn.Module):
    """Combined Binary Cross-Entropy + Soft Dice loss for imbalanced segmentation masks."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_score.mean()
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


@torch.no_grad()
def compute_dice_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Tuple[float, float]:
    """Compute batch-averaged binary Dice coefficient and IoU (Jaccard index)."""
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = (targets >= 0.5).float().view(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    pred_sum = preds_flat.sum(dim=1)
    target_sum = targets_flat.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    union = pred_sum + target_sum - intersection
    iou = (intersection + smooth) / (union + smooth)
    return float(dice.mean().item()), float(iou.mean().item())


def save_unet_checkpoint(
    path: str,
    model: UNet,
    image_size: int,
    base_channels: int,
    metrics: Dict[str, float],
) -> None:
    """Save U-Net weights and configuration metadata."""
    torch.save(
        {
            "image_size": image_size,
            "base_channels": base_channels,
            "state_dict": model.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_unet_checkpoint(
    path: str,
    device: torch.device,
) -> Tuple[UNet, int, Dict[str, float]]:
    """Load U-Net checkpoint and restore architecture."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    image_size = int(ckpt.get("image_size", 256))
    base_channels = int(ckpt.get("base_channels", 32))
    metrics = ckpt.get("metrics", {})

    model = UNet(in_channels=1, out_channels=1, base_channels=base_channels)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, image_size, metrics
