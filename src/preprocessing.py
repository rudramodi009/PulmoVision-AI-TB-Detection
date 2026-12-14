"""
Image Preprocessing and Enhancement Pipeline for Chest X-Rays.
Includes CLAHE (Contrast Limited Adaptive Histogram Equalization),
border removal, resizing, and PyTorch tensor preparation.
"""

from typing import Union, Tuple, Optional
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

from src.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    CLASSIFICATION_IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).
    For grayscale images, directly equalizes the histogram.
    For color/RGB images, converts to LAB color space, equalizes the L-channel,
    and converts back to preserve chromatic fidelity.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
        # Grayscale image
        gray = image if len(image.shape) == 2 else image[:, :, 0]
        enhanced = clahe.apply(gray.astype(np.uint8))
        return enhanced
    elif len(image.shape) == 3 and image.shape[2] == 3:
        # RGB image: operate on Luminance (L) channel in LAB space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_enhanced = clahe.apply(l)
        enhanced_lab = cv2.merge((l_enhanced, a, b))
        enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        return enhanced_rgb
    else:
        raise ValueError(f"Unsupported image shape for CLAHE: {image.shape}")


def remove_black_borders(image: np.ndarray, tol: int = 15) -> np.ndarray:
    """
    Crops out extreme black scan borders often present around digitized chest radiographs.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    mask = gray > tol
    if not np.any(mask):
        return image

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Ensure crop area is at least 50% of the original image
    h, w = gray.shape
    if (rmax - rmin) > 0.5 * h and (cmax - cmin) > 0.5 * w:
        if len(image.shape) == 3:
            return image[rmin:rmax + 1, cmin:cmax + 1, :]
        return image[rmin:rmax + 1, cmin:cmax + 1]
    return image


def load_and_preprocess_cxr(
    source: Union[str, Path, np.ndarray, Image.Image],
    target_size: Tuple[int, int] = CLASSIFICATION_IMG_SIZE,
    enable_clahe: bool = True,
    enable_crop_border: bool = False,
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Loads, cleans, enhances and converts an X-ray into both:
    1. A visualization-friendly RGB uint8 array (target_size)
    2. A normalized PyTorch tensor ready for model forward pass [1, 3, H, W]
    """
    # 1. Load into RGB array
    if isinstance(source, (str, Path)):
        path = str(source)
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Could not load image at path: {path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(source, Image.Image):
        img_rgb = np.array(source.convert("RGB"))
    elif isinstance(source, np.ndarray):
        if len(source.shape) == 2:
            img_rgb = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        elif len(source.shape) == 3 and source.shape[2] == 1:
            img_rgb = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        elif len(source.shape) == 3 and source.shape[2] == 4:
            img_rgb = cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
        else:
            img_rgb = source.copy()
    else:
        raise TypeError(f"Unsupported image type: {type(source)}")

    # 2. Optional border cleaning
    if enable_crop_border:
        img_rgb = remove_black_borders(img_rgb)

    # 3. CLAHE enhancement
    if enable_clahe:
        img_enhanced = apply_clahe(img_rgb)
    else:
        img_enhanced = img_rgb

    # 4. Resize
    resized_rgb = cv2.resize(img_enhanced, target_size, interpolation=cv2.INTER_AREA)

    # 5. Convert to normalized PyTorch Tensor
    transform_pipeline = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    tensor = transform_pipeline(resized_rgb).unsqueeze(0)  # Shape: [1, 3, H, W]

    return resized_rgb, tensor


def get_training_transforms(image_size: Tuple[int, int] = CLASSIFICATION_IMG_SIZE):
    """
    Data augmentation pipeline tailored for chest X-rays.
    Includes slight rotations, affine scaling, horizontal flips, and brightness/contrast adjustments.
    Avoids vertical flips (chest radiographs have strict top-down anatomical orientation).
    """
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7),
        transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_transform
