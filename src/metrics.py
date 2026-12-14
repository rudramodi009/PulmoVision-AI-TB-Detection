"""
Evaluation Metrics and Visualization Utilities for Classification and Segmentation.
Computes ROC-AUC, Sensitivity, Specificity, Confusion Matrices, and Loss Curves.
"""

from typing import Dict, List, Tuple, Optional
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Computes key clinical evaluation metrics:
    - Accuracy
    - Sensitivity / Recall (Detection rate of actual TB cases)
    - Specificity (Correct identification of Normal cases)
    - Precision / PPV
    - F1-Score
    - ROC-AUC
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    sens = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Compute Specificity from confusion matrix: TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "Accuracy": float(acc),
        "Sensitivity (Recall)": float(sens),
        "Specificity": float(spec),
        "Precision": float(prec),
        "F1-Score": float(f1),
    }

    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
            metrics["ROC-AUC"] = float(auc)
        except Exception:
            metrics["ROC-AUC"] = 0.0

    return metrics


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str] = ["Normal", "Tuberculosis"],
    save_path: Optional[Path] = None,
    title: str = "Tuberculosis Screening Confusion Matrix",
) -> plt.Figure:
    """Generates and optionally saves a publication-quality confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title(title, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=10)
    ax.set_ylabel("Ground Truth Label", fontsize=11, labelpad=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_roc_curve(
    y_true: List[int],
    y_prob: List[float],
    save_path: Optional[Path] = None,
    title: str = "Receiver Operating Characteristic (ROC)",
) -> Tuple[plt.Figure, float]:
    """Plots the ROC curve and reports the AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#0052cc", lw=2.5, label=f"DenseNet-121 (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], color="#888888", lw=1.5, linestyle="--", label="Random Classifier")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title(title, fontsize=13, weight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, float(auc_score)


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[Path] = None,
    model_name: str = "DenseNet-121",
) -> plt.Figure:
    """Plots training and validation loss and accuracy curves across epochs."""
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss Curve
    ax1.plot(epochs, history.get("train_loss", []), "o-", color="#d93025", label="Train Loss")
    ax1.plot(epochs, history.get("val_loss", []), "s-", color="#1a73e8", label="Val Loss")
    ax1.set_title(f"{model_name} - Cross-Entropy Loss", fontsize=12, weight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    # Accuracy Curve
    ax2.plot(epochs, history.get("train_acc", []), "o-", color="#188038", label="Train Accuracy")
    ax2.plot(epochs, history.get("val_acc", []), "s-", color="#f2994a", label="Val Accuracy")
    ax2.set_title(f"{model_name} - Classification Accuracy", fontsize=12, weight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Accuracy", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
