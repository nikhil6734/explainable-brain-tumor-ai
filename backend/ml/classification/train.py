"""Training and comparison script for Brain MRI transfer-learning classifiers."""

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from backend.config import PROJECT_ROOT
from backend.ml.classification.dataset import create_dataloaders, load_classification_datasets
from backend.ml.classification.evaluate import (
    collect_predictions,
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_roc_curve_plot,
    save_training_curves_plot,
)
from backend.ml.classification.model import (
    SUPPORTED_ARCHS,
    build_classifier,
    save_classifier_checkpoint,
)
from backend.utils.seed import set_seed


def _unfreeze_top_layers(model: nn.Module, arch: str) -> None:
    """Keep early ImageNet layers frozen and unfreeze top block + classifier head for efficient fine-tuning."""
    for param in model.parameters():
        param.requires_grad = False

    if arch == "resnet50":
        for module in (model.layer4, model.fc):
            for param in module.parameters():
                param.requires_grad = True
    elif arch == "densenet121":
        for module in (model.features.denseblock4, model.features.norm5, model.classifier):
            for param in module.parameters():
                param.requires_grad = True
    elif arch == "efficientnet_b0":
        for module in (model.features[-2:], model.classifier):
            for param in module.parameters():
                param.requires_grad = True


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> tuple[float, float]:
    """Train for one epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    use_amp = scaler is not None and device.type == "cuda"
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate average validation loss and collect predictions in a single pass."""
    model.eval()
    running_loss = 0.0
    total = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        running_loss / max(total, 1),
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_probs, axis=0),
    )


def train_and_evaluate(
    arch: str,
    data_dir: Path,
    artifacts_dir: Path,
    checkpoint_path: Path,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 3e-4,
    image_size: int = 224,
    seed: int = 42,
    fine_tune_mode: str = "top_block",
    max_train_per_class: Optional[int] = None,
    max_test_per_class: Optional[int] = None,
    num_workers: int = 0,
) -> Dict[str, object]:
    """Train a transfer-learning classifier, evaluate on the test set, and save artifacts."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds, class_names, split_stats = load_classification_datasets(
        data_dir=data_dir,
        image_size=image_size,
        seed=seed,
        max_train_per_class=max_train_per_class,
        max_test_per_class=max_test_per_class,
    )
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=batch_size, num_workers=num_workers
    )

    model = build_classifier(
        arch=arch,
        num_classes=len(class_names),
        pretrained=True,
        freeze_backbone=(fine_tune_mode == "head_only"),
    )
    if fine_tune_mode == "top_block":
        _unfreeze_top_layers(model, arch)
    elif fine_tune_mode == "full":
        for param in model.parameters():
            param.requires_grad = True

    model.to(device)

    # Class-weighted cross-entropy helps handle mild class imbalance across tumor types
    train_counts = [split_stats["train"][name] for name in class_names]
    total_train = sum(train_counts)
    class_weights = torch.tensor(
        [total_train / (len(class_names) * max(c, 1)) for c in train_counts],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_f1 = -1.0
    best_state = None
    start_time = time.perf_counter()

    print(
        f"[{arch}] Starting training on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, epochs={epochs}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler=scaler
        )
        val_loss, y_val_true, y_val_pred, y_val_probs = evaluate_validation(
            model, val_loader, criterion, device
        )
        val_metrics = compute_classification_metrics(
            y_val_true, y_val_pred, y_val_probs, class_names
        )
        val_acc = float(val_metrics["accuracy"])
        val_f1 = float(val_metrics["f1_macro"])
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.perf_counter() - ep_start
        print(
            f"[{arch}] Epoch {epoch}/{epochs} ({elapsed:.1f}s) - "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}, val_macro_f1: {val_f1:.4f}",
            flush=True,
        )

    total_time = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    y_true, y_pred, y_probs = collect_predictions(model, test_loader, device)
    test_metrics = compute_classification_metrics(y_true, y_pred, y_probs, class_names)
    test_metrics["arch"] = arch
    test_metrics["class_names"] = class_names
    test_metrics["split_stats"] = split_stats
    test_metrics["training_seconds"] = round(total_time, 2)
    test_metrics["epochs"] = epochs
    test_metrics["fine_tune_mode"] = fine_tune_mode

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    save_classifier_checkpoint(
        path=str(checkpoint_path),
        model=model,
        arch=arch,
        class_names=class_names,
        image_size=image_size,
        metrics={
            "accuracy": test_metrics["accuracy"],
            "precision_macro": test_metrics["precision_macro"],
            "recall_macro": test_metrics["recall_macro"],
            "f1_macro": test_metrics["f1_macro"],
            "roc_auc_ovr": test_metrics["roc_auc_ovr"],
        },
    )

    save_training_curves_plot(
        history=history,
        output_path=artifacts_dir / f"{arch}_training_curves.png",
        title_prefix=arch.upper(),
    )
    save_confusion_matrix_plot(
        cm=np.array(test_metrics["confusion_matrix"]),
        class_names=class_names,
        output_path=artifacts_dir / f"{arch}_confusion_matrix.png",
        title=f"{arch.upper()} Confusion Matrix (Test Set)",
    )
    save_roc_curve_plot(
        y_true=y_true,
        y_probs=y_probs,
        class_names=class_names,
        output_path=artifacts_dir / f"{arch}_roc_curve.png",
        title=f"{arch.upper()} OvR ROC Curves (Test Set)",
    )

    with open(artifacts_dir / f"{arch}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    print(
        f"[{arch}] Test Results -> Acc: {test_metrics['accuracy']:.4f}, "
        f"Prec: {test_metrics['precision_macro']:.4f}, "
        f"Rec: {test_metrics['recall_macro']:.4f}, "
        f"F1: {test_metrics['f1_macro']:.4f}, "
        f"ROC-AUC: {test_metrics['roc_auc_ovr']}"
    )
    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Brain MRI classifier.")
    parser.add_argument("--arch", type=str, default="resnet50", choices=SUPPORTED_ARCHS)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "classification",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "classification",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fine-tune-mode",
        type=str,
        default="top_block",
        choices=("head_only", "top_block", "full"),
    )
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--max-test-per-class", type=int, default=None)
    args = parser.parse_args()

    ckpt = args.checkpoint or (PROJECT_ROOT / "backend" / "models" / f"{args.arch}.pth")
    train_and_evaluate(
        arch=args.arch,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        checkpoint_path=ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        seed=args.seed,
        fine_tune_mode=args.fine_tune_mode,
        max_train_per_class=args.max_train_per_class,
        max_test_per_class=args.max_test_per_class,
    )


if __name__ == "__main__":
    main()
