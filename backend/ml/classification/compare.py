"""Model comparison script for Brain MRI classification (ResNet50 vs DenseNet121)."""

import argparse
import json
from pathlib import Path
import shutil
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.config import PROJECT_ROOT
from backend.ml.classification.train import train_and_evaluate


def save_comparison_chart(results: List[Dict[str, object]], output_path: Path) -> None:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, and F1 across models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = [str(r["arch"]) for r in results]
    metrics_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]

    x = np.arange(len(models))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (key, label) in enumerate(zip(metrics_keys, metric_labels)):
        values = [float(r[key]) for r in results]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=label)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in models])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Classification Model Comparison (Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def select_best_model(results: List[Dict[str, object]]) -> Dict[str, object]:
    """Select the best medical classifier using Macro F1, breaking ties with Macro Recall."""
    return max(
        results,
        key=lambda r: (float(r["f1_macro"]), float(r["recall_macro"]), float(r["accuracy"])),
    )


def run_comparison(
    archs: List[str],
    data_dir: Path,
    artifacts_dir: Path,
    models_dir: Path,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 3e-4,
    image_size: int = 224,
    seed: int = 42,
    fine_tune_mode: str = "top_block",
    max_train_per_class: Optional[int] = None,
    max_test_per_class: Optional[int] = None,
    from_existing: bool = False,
) -> Dict[str, object]:
    """Train/evaluate (or load existing metrics for) multiple architectures and select the winner."""
    results: List[Dict[str, object]] = []
    for arch in archs:
        metrics_file = artifacts_dir / f"{arch}_metrics.json"
        ckpt_path = models_dir / f"{arch}.pth"
        if from_existing:
            if not metrics_file.exists() or not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Missing metrics or checkpoint for '{arch}' in {artifacts_dir} / {models_dir}"
                )
            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        else:
            metrics = train_and_evaluate(
                arch=arch,
                data_dir=data_dir,
                artifacts_dir=artifacts_dir,
                checkpoint_path=ckpt_path,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                image_size=image_size,
                seed=seed,
                fine_tune_mode=fine_tune_mode,
                max_train_per_class=max_train_per_class,
                max_test_per_class=max_test_per_class,
            )
        results.append(metrics)

    best = select_best_model(results)
    best_arch = str(best["arch"])
    best_ckpt = models_dir / f"{best_arch}.pth"
    final_ckpt = models_dir / "classifier.pth"
    shutil.copy2(best_ckpt, final_ckpt)

    # Copy winning model plots to canonical artifact filenames
    for suffix in ("training_curves.png", "confusion_matrix.png", "roc_curve.png"):
        src = artifacts_dir / f"{best_arch}_{suffix}"
        if src.exists():
            shutil.copy2(src, artifacts_dir / suffix)

    save_comparison_chart(results, artifacts_dir / "model_comparison.png")

    summary_rows = [
        {
            "model": str(r["arch"]),
            "accuracy": round(float(r["accuracy"]), 4),
            "precision_macro": round(float(r["precision_macro"]), 4),
            "recall_macro": round(float(r["recall_macro"]), 4),
            "f1_macro": round(float(r["f1_macro"]), 4),
            "roc_auc_ovr": (
                round(float(r["roc_auc_ovr"]), 4)
                if r.get("roc_auc_ovr") is not None
                else None
            ),
            "training_seconds": r.get("training_seconds"),
        }
        for r in results
    ]

    comparison_payload = {
        "selection_criterion": "Macro F1-score (tie-breaker: Macro Recall)",
        "selected_model": best_arch,
        "results": summary_rows,
    }
    with open(artifacts_dir / "comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)

    print("\n=== Classification Model Comparison ===")
    print(f"{'Model':<16}{'Accuracy':<11}{'Precision':<11}{'Recall':<11}{'F1':<11}{'ROC-AUC':<10}")
    print("-" * 70)
    for row in summary_rows:
        roc_str = f"{row['roc_auc_ovr']:.4f}" if row["roc_auc_ovr"] is not None else "N/A"
        print(
            f"{row['model']:<16}{row['accuracy']:<11.4f}{row['precision_macro']:<11.4f}"
            f"{row['recall_macro']:<11.4f}{row['f1_macro']:<11.4f}{roc_str:<10}"
        )
    print(f"\nSelected best model: {best_arch} -> {final_ckpt}")
    return comparison_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Brain MRI classification architectures.")
    parser.add_argument(
        "--archs",
        type=str,
        nargs="+",
        default=["resnet50", "densenet121"],
    )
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
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "backend" / "models",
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
    parser.add_argument(
        "--from-existing",
        action="store_true",
        help="Aggregate and select best model from existing metrics JSON and checkpoints.",
    )
    args = parser.parse_args()

    run_comparison(
        archs=args.archs,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        seed=args.seed,
        fine_tune_mode=args.fine_tune_mode,
        max_train_per_class=args.max_train_per_class,
        max_test_per_class=args.max_test_per_class,
        from_existing=args.from_existing,
    )


if __name__ == "__main__":
    main()
