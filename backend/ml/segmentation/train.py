"""Training and evaluation script for 2D U-Net Brain Tumor segmentation."""

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from backend.config import PROJECT_ROOT
from backend.ml.segmentation.dataset import (
    create_segmentation_loaders,
    load_segmentation_datasets,
)
from backend.ml.segmentation.unet import (
    DiceBCELoss,
    UNet,
    compute_dice_iou,
    save_unet_checkpoint,
)
from backend.utils.seed import set_seed


def save_segmentation_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    """Plot training/validation Dice+BCE loss and Dice coefficient curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("U-Net Loss (Dice + BCE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_dice"], marker="o", label="Train Dice")
    axes[1].plot(epochs, history["val_dice"], marker="s", label="Val Dice")
    axes[1].plot(epochs, history["val_iou"], marker="^", label="Val IoU")
    axes[1].set_title("U-Net Dice & IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def save_sample_predictions(
    model: UNet,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    output_path: Path,
    num_samples: int = 4,
) -> None:
    """Save qualitative Original / Ground-Truth Mask / Predicted Mask / Overlay grid."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    images_batch, masks_batch = next(iter(loader))
    n = min(num_samples, images_batch.size(0))
    images_batch = images_batch[:n].to(device)
    logits = model(images_batch)
    preds = (torch.sigmoid(logits) >= 0.5).float().cpu().numpy()
    imgs_np = images_batch.cpu().numpy()
    masks_np = masks_batch[:n].numpy()

    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Input MRI", "Ground Truth Mask", "Predicted Mask", "Overlay"]
    for i in range(n):
        img = imgs_np[i, 0]
        gt = masks_np[i, 0]
        pred = preds[i, 0]

        rgb = np.stack([img, img, img], axis=-1)
        overlay = rgb.copy()
        overlay[pred > 0.5] = [0.95, 0.25, 0.25]
        blended = 0.6 * rgb + 0.4 * overlay

        panels = [img, gt, pred, blended]
        cmaps = ["gray", "gray", "gray", None]
        for j in range(4):
            axes[i, j].imshow(panels[j], cmap=cmaps[j])
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(col_titles[j])

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_segmentation(
    model: UNet,
    loader: torch.utils.data.DataLoader,
    criterion: DiceBCELoss,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate loss, Dice coefficient, and IoU over a segmentation loader."""
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        dice, iou = compute_dice_iou(logits, masks)

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_dice += dice * bs
        total_iou += iou * bs
        total_samples += bs

    denom = max(total_samples, 1)
    return {
        "loss": total_loss / denom,
        "dice": total_dice / denom,
        "iou": total_iou / denom,
        "num_samples": total_samples,
    }


def train_unet(
    data_dir: Path,
    artifacts_dir: Path,
    checkpoint_path: Path,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    image_size: int = 256,
    base_channels: int = 32,
    seed: int = 42,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Train 2D U-Net, evaluate on held-out patient split, and save artifacts."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds, split_stats = load_segmentation_datasets(
        data_dir=data_dir,
        image_size=image_size,
        seed=seed,
        max_samples=max_samples,
    )
    train_loader, val_loader, test_loader = create_segmentation_loaders(
        train_ds, val_ds, test_ds, batch_size=batch_size
    )

    model = UNet(in_channels=1, out_channels=1, base_channels=base_channels).to(device)
    criterion = DiceBCELoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "val_iou": [],
    }

    best_val_dice = -1.0
    best_state = None
    start_time = time.perf_counter()

    print(
        f"[U-Net] Training on {device} | train={len(train_ds)}, val={len(val_ds)}, "
        f"test={len(test_ds)}, patients={split_stats['unique_patients']}, epochs={epochs}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_dice = 0.0
        seen = 0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            dice, _ = compute_dice_iou(logits.detach(), masks)
            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            running_dice += dice * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        train_dice = running_dice / max(seen, 1)
        val_stats = evaluate_segmentation(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["loss"])
        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_stats["dice"])
        history["val_iou"].append(val_stats["iou"])

        if val_stats["dice"] > best_val_dice:
            best_val_dice = val_stats["dice"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.perf_counter() - ep_start
        print(
            f"[U-Net] Epoch {epoch}/{epochs} ({elapsed:.1f}s) - "
            f"train_loss: {train_loss:.4f}, train_dice: {train_dice:.4f}, "
            f"val_loss: {val_stats['loss']:.4f}, val_dice: {val_stats['dice']:.4f}, "
            f"val_iou: {val_stats['iou']:.4f}",
            flush=True,
        )

    total_time = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_stats = evaluate_segmentation(model, test_loader, criterion, device)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    save_unet_checkpoint(
        path=str(checkpoint_path),
        model=model,
        image_size=image_size,
        base_channels=base_channels,
        metrics={
            "dice": round(test_stats["dice"], 4),
            "iou": round(test_stats["iou"], 4),
        },
    )
    save_segmentation_curves(history, artifacts_dir / "training_curves.png")
    save_sample_predictions(
        model, test_loader, device, artifacts_dir / "sample_predictions.png"
    )

    result_payload = {
        "model": "UNet",
        "base_channels": base_channels,
        "image_size": image_size,
        "epochs": epochs,
        "training_seconds": round(total_time, 2),
        "split_stats": split_stats,
        "test_loss": round(test_stats["loss"], 4),
        "dice_score": round(test_stats["dice"], 4),
        "iou_score": round(test_stats["iou"], 4),
    }
    with open(artifacts_dir / "segmentation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    print(
        f"[U-Net] Test Results -> Dice: {test_stats['dice']:.4f}, "
        f"IoU: {test_stats['iou']:.4f}, Loss: {test_stats['loss']:.4f}"
    )
    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2D U-Net for Brain Tumor Segmentation.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "segmentation",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "segmentation",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models" / "segmentation.pth",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    train_unet(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        checkpoint_path=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        base_channels=args.base_channels,
        seed=args.seed,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
