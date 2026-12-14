"""
Training Routine for U-Net Cavity and Lesion Segmentation.
Optimizes hybrid BCE + Dice Loss and computes Dice and IoU coefficients per epoch.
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

from src.config import (
    DEVICE,
    USE_AMP,
    SEG_LEARNING_RATE,
    SEG_EPOCHS,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.models.unet import UNet, CombinedBCEDiceLoss, calculate_segmentation_metrics


def train_unet_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device = DEVICE,
) -> Tuple[float, float, float]:
    """Runs one training epoch for U-Net segmentation."""
    model.train()
    running_loss = 0.0
    total_dice, total_iou = 0.0, 0.0

    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()

        if scaler is not None and USE_AMP:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        dice, iou = calculate_segmentation_metrics(logits.detach(), masks)
        total_dice += dice * images.size(0)
        total_iou += iou * images.size(0)

    n = len(loader.dataset)
    return running_loss / n, total_dice / n, total_iou / n


@torch.no_grad()
def evaluate_unet(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device = DEVICE,
) -> Tuple[float, float, float]:
    """Evaluates U-Net validation loss, Dice score, and IoU."""
    model.eval()
    running_loss = 0.0
    total_dice, total_iou = 0.0, 0.0

    for images, masks, _ in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        running_loss += loss.item() * images.size(0)
        dice, iou = calculate_segmentation_metrics(logits, masks)
        total_dice += dice * images.size(0)
        total_iou += iou * images.size(0)

    n = len(loader.dataset)
    return running_loss / n, total_dice / n, total_iou / n


def train_segmentation(
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = SEG_EPOCHS,
    lr: float = SEG_LEARNING_RATE,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full training pipeline for U-Net Cavity Segmentation."""
    print(f"\n================ Starting U-Net Cavity Training on {DEVICE} ================")
    
    model = UNet(in_channels=3, num_classes=1, bilinear=True).to(DEVICE)
    checkpoint_path = save_path or (MODELS_DIR / "unet_cavity.pth")
    
    criterion = CombinedBCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda") if USE_AMP and DEVICE.type == "cuda" else None

    history = {
        "train_loss": [], "train_dice": [], "train_iou": [],
        "val_loss": [], "val_dice": [], "val_iou": [],
    }

    best_val_dice = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_dice, tr_iou = train_unet_one_epoch(model, train_loader, criterion, optimizer, scaler)
        v_loss, v_dice, v_iou = evaluate_unet(model, val_loader, criterion)
        scheduler.step(v_loss)
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["train_dice"].append(tr_dice)
        history["train_iou"].append(tr_iou)
        history["val_loss"].append(v_loss)
        history["val_dice"].append(v_dice)
        history["val_iou"].append(v_iou)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {tr_loss:.4f} Dice: {tr_dice:.3f} | "
            f"Val Loss: {v_loss:.4f} Dice: {v_dice:.3f} IoU: {v_iou:.3f}"
        )

        if v_dice > best_val_dice:
            best_val_dice = v_dice
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_dice": v_dice,
                "val_iou": v_iou,
                "val_loss": v_loss,
            }, checkpoint_path)
            print(f"  --> Saved new best U-Net checkpoint (Dice: {v_dice:.3f})")

    total_time = time.time() - start_time
    print(f"U-Net training finished in {total_time:.1f}s. Best Val Dice: {best_val_dice:.3f}")

    history_file = REPORTS_DIR / "unet_history.json"
    with open(history_file, "w") as f:
        json.dump(history, f, indent=4)

    return {"model": model, "history": history, "best_val_dice": best_val_dice}
