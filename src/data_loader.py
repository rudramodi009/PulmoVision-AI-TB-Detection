"""
PyTorch Datasets and DataLoader Generators for Classification and Segmentation.
Handles dataset splits, synchronized spatial transformations, and caching.
"""

from typing import Tuple, List, Optional
from pathlib import Path
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from src.config import (
    BATCH_SIZE,
    SEG_BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    CLASSIFICATION_IMG_SIZE,
    SEGMENTATION_IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.preprocessing import apply_clahe


class TuberculosisClassificationDataset(Dataset):
    """
    Dataset class for TB screening classification.
    Loads chest radiographs, applies CLAHE enhancement, and converts to normalized tensors.
    """
    def __init__(
        self,
        image_paths: List[Path],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
        use_clahe: bool = True,
    ):
        self.image_paths = [Path(p) for p in image_paths]
        self.labels = labels
        self.transform = transform
        self.use_clahe = use_clahe

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path = self.image_paths[idx]
        label = self.labels[idx]

        # Read image
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Failed to load image: {path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Apply CLAHE
        if self.use_clahe:
            img_rgb = apply_clahe(img_rgb)

        pil_img = Image.fromarray(img_rgb)

        if self.transform:
            tensor = self.transform(pil_img)
        else:
            default_tf = transforms.Compose([
                transforms.Resize(CLASSIFICATION_IMG_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            tensor = default_tf(pil_img)

        return tensor, label, str(path)


class CavitySegmentationDataset(Dataset):
    """
    Dataset class for Pulmonary Cavity & Lesion Segmentation.
    Pairs Chest X-rays with binary lesion/cavity masks.
    """
    def __init__(
        self,
        image_paths: List[Path],
        mask_paths: List[Path],
        target_size: Tuple[int, int] = SEGMENTATION_IMG_SIZE,
        is_training: bool = False,
    ):
        self.image_paths = [Path(p) for p in image_paths]
        self.mask_paths = [Path(p) for p in mask_paths]
        self.target_size = target_size
        self.is_training = is_training

        self.img_norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Load X-ray image
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = apply_clahe(img_rgb)
        img_resized = cv2.resize(img_rgb, self.target_size, interpolation=cv2.INTER_AREA)

        # Load binary mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            # If missing mask, initialize blank zero mask
            mask_resized = np.zeros(self.target_size, dtype=np.uint8)
        else:
            mask_resized = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)

        # Convert mask to binary [0, 1] float tensor of shape [1, H, W]
        mask_binary = (mask_resized > 127).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_binary).unsqueeze(0)

        # Convert image to [3, H, W] normalized float tensor
        img_tensor = torch.from_numpy(img_resized.transpose((2, 0, 1))).float() / 255.0
        img_tensor = self.img_norm(img_tensor)

        return img_tensor, mask_tensor, str(img_path)


def build_classification_dataloaders(
    train_paths: List[Path],
    train_labels: List[int],
    val_paths: List[Path],
    val_labels: List[int],
    test_paths: Optional[List[Path]] = None,
    test_labels: Optional[List[int]] = None,
    batch_size: int = BATCH_SIZE,
    image_size: Tuple[int, int] = CLASSIFICATION_IMG_SIZE,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Builds PyTorch DataLoaders with appropriate augmentations."""
    from src.preprocessing import get_training_transforms

    train_tf, val_tf = get_training_transforms(image_size)

    train_ds = TuberculosisClassificationDataset(train_paths, train_labels, transform=train_tf)
    val_ds = TuberculosisClassificationDataset(val_paths, val_labels, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    test_loader = None
    if test_paths and test_labels:
        test_ds = TuberculosisClassificationDataset(test_paths, test_labels, transform=val_tf)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

    return train_loader, val_loader, test_loader
