# Model Checkpoints

Trained PyTorch checkpoints (`.pth`) are excluded from git due to file size.

Expected runtime checkpoints:
- `classifier.pth`: Best-performing transfer-learning classification checkpoint (selected by Macro F1 / Macro Recall).
- `segmentation.pth`: Trained 2D U-Net binary tumor segmentation checkpoint.

To regenerate these checkpoints locally, run:
```bash
python -m backend.ml.classification.compare --archs resnet50 densenet121
python -m backend.ml.segmentation.train
```
