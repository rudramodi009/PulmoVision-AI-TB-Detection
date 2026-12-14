"""
Training & Evaluation Script for Real TB Chest Radiography Database.
Trains CustomTBNet (Baseline) and DenseNet-121 (Transfer Learning) with class weighting
for the 3,500 Normal vs 700 Tuberculosis imbalance, evaluates best checkpoints on the test set,
and saves benchmark metrics and plots.
"""

import sys
from pathlib import Path
import torch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEVICE,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    CUSTOM_CNN_CHECKPOINT,
    DENSENET_CHECKPOINT,
)
from src.data_loader import build_classification_dataloaders
from src.train_classifier import train_classifier, evaluate_model
from src.models import CustomTBNet, get_densenet121
from src.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_history,
)


def collect_split(split_name: str):
    d = PROCESSED_DATA_DIR / split_name
    normals = sorted((d / "normal").glob("*.png"))
    tbs = sorted((d / "tb").glob("*.png"))
    return normals + tbs, [0] * len(normals) + [1] * len(tbs)


def main():
    print(f"Running real-dataset training on device: {DEVICE}", flush=True)

    tr_paths, tr_labels = collect_split("train")
    va_paths, va_labels = collect_split("val")
    te_paths, te_labels = collect_split("test")

    n_norm = tr_labels.count(0)
    n_tb = tr_labels.count(1)
    n_total = len(tr_labels)
    class_weights = torch.tensor([n_total / (2.0 * n_norm), n_total / (2.0 * n_tb)], dtype=torch.float32)

    print(f"Train: {n_total} ({n_norm} Normal, {n_tb} TB) | Val: {len(va_labels)} | Test: {len(te_labels)}", flush=True)
    print(f"Class weights (Normal, TB): {class_weights.tolist()}", flush=True)

    train_loader, val_loader, test_loader = build_classification_dataloaders(
        tr_paths, tr_labels, va_paths, va_labels, te_paths, te_labels, batch_size=32
    )

    epochs = 10

    # 1. Train Baseline Custom CNN
    custom_res = train_classifier(
        model_type="custom_cnn",
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=3e-4,
        class_weights=class_weights,
    )

    # 2. Train DenseNet-121 Transfer Learning
    densenet_res = train_classifier(
        model_type="densenet121",
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=1e-4,
        class_weights=class_weights,
    )

    # 3. Load best checkpoints and evaluate on Test Set
    crit = torch.nn.CrossEntropyLoss()

    best_custom = CustomTBNet(num_classes=2).to(DEVICE)
    best_custom.load_state_dict(torch.load(CUSTOM_CNN_CHECKPOINT, map_location=DEVICE)["model_state_dict"])
    _, _, _, c_true, c_pred, c_prob = evaluate_model(best_custom, test_loader, crit)
    custom_metrics = compute_classification_metrics(c_true, c_pred, c_prob)

    best_densenet = get_densenet121(num_classes=2, pretrained=False).to(DEVICE)
    best_densenet.load_state_dict(torch.load(DENSENET_CHECKPOINT, map_location=DEVICE)["model_state_dict"])
    _, _, _, d_true, d_pred, d_prob = evaluate_model(best_densenet, test_loader, crit)
    densenet_metrics = compute_classification_metrics(d_true, d_pred, d_prob)

    comparison_df = pd.DataFrame([custom_metrics, densenet_metrics], index=["Custom CNN Baseline", "DenseNet-121"])
    print("\n================ TEST SET BENCHMARK ================", flush=True)
    print(comparison_df.to_string(), flush=True)

    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv")

    plot_confusion_matrix(
        d_true, d_pred,
        save_path=REPORTS_DIR / "densenet_confusion_matrix.png",
        title="DenseNet-121 Test Confusion Matrix (Real CXR Dataset)"
    )
    plot_roc_curve(
        d_true, d_prob,
        save_path=REPORTS_DIR / "densenet_roc_curve.png",
        title="DenseNet-121 ROC Curve (Real CXR Dataset)"
    )
    plot_training_history(
        densenet_res["history"],
        save_path=REPORTS_DIR / "densenet_training_curves.png",
        model_name="DenseNet-121"
    )
    plot_training_history(
        custom_res["history"],
        save_path=REPORTS_DIR / "custom_cnn_training_curves.png",
        model_name="Custom CNN Baseline"
    )
    print("\nAll checkpoints, metrics, and plots updated successfully!", flush=True)


if __name__ == "__main__":
    main()
