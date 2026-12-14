"""
Training Engine for Tuberculosis Classification (Custom CNN vs DenseNet-121).
Includes Automatic Mixed Precision (AMP), LR scheduling, early stopping, and metric tracking.
"""

from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import json
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score

from src.config import (
    DEVICE,
    USE_AMP,
    LEARNING_RATE,
    WEIGHT_DECAY,
    CLASSIFIER_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.models import CustomTBNet, get_densenet121


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device = DEVICE,
) -> Tuple[float, float]:
    """Runs one training epoch."""
    model.train()
    running_loss = 0.0
    all_preds, all_targets = [], []

    for images, targets, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()

        if scaler is not None and USE_AMP:
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_targets, all_preds)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device = DEVICE,
) -> Tuple[float, float, float, list, list, list]:
    """Evaluates the model on validation or test sets."""
    model.eval()
    running_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []

    for images, targets, _ in loader:
        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * images.size(0)

        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())
        all_probs.extend(probs)

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_targets, all_preds)
    try:
        epoch_auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        epoch_auc = 0.5

    return epoch_loss, epoch_acc, float(epoch_auc), all_targets, all_preds, all_probs


def train_classifier(
    model_type: str = "densenet121",
    train_loader: DataLoader = None,
    val_loader: DataLoader = None,
    epochs: int = CLASSIFIER_EPOCHS,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    save_path: Optional[Path] = None,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Full training routine for classification.
    model_type: 'custom_cnn' or 'densenet121'
    """
    print(f"\n================ Starting Training: {model_type.upper()} on {DEVICE} ================")
    
    # 1. Instantiate model
    if model_type.lower() == "custom_cnn":
        model = CustomTBNet(num_classes=2).to(DEVICE)
        default_save = MODELS_DIR / "custom_cnn_tb.pth"
    else:
        model = get_densenet121(num_classes=2, pretrained=True).to(DEVICE)
        default_save = MODELS_DIR / "densenet121_tb.pth"

    checkpoint_path = save_path or default_save
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda") if USE_AMP and DEVICE.type == "cuda" else None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
    }

    best_val_loss = float("inf")
    patience_counter = 0

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc, val_auc, _, _, _ = evaluate_model(model, val_loader, criterion)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% AUC: {val_auc:.3f}"
        )

        # Checkpoint if best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_auc": val_auc,
                "model_type": model_type,
            }, checkpoint_path)
            print(f"  --> Saved new best checkpoint to {checkpoint_path.name}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    total_time = time.time() - start_time
    print(f"Training completed in {total_time:.1f} seconds. Best Val Loss: {best_val_loss:.4f}")

    # Save training history JSON
    history_file = REPORTS_DIR / f"{model_type}_history.json"
    with open(history_file, "w") as f:
        json.dump(history, f, indent=4)

    return {"model": model, "history": history, "best_val_loss": best_val_loss}
