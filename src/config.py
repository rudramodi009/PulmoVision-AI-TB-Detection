"""
Project Configuration and Hyperparameters.
Automated Tuberculosis Screening and Cavity Detection Using Chest X-Ray Image Analysis.
"""

from pathlib import Path
import os
import torch

# Base project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CAVITY_DATA_DIR = DATA_DIR / "cavity_segmentation"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Ensure runtime directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CAVITY_DATA_DIR, MODELS_DIR, REPORTS_DIR, OUTPUTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Hardware & Accelerator Settings
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()  # Automatic Mixed Precision for RTX 4060
NUM_WORKERS = 0 if os.name == "nt" else 4  # Safe default on Windows to avoid spawn issues
PIN_MEMORY = torch.cuda.is_available()

# Image Preprocessing Specifications
CLASSIFICATION_IMG_SIZE = (224, 224)
SEGMENTATION_IMG_SIZE = (256, 256)

# CLAHE (Contrast Limited Adaptive Histogram Equalization) Parameters
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Normalization constants (ImageNet defaults)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Classification Hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
CLASSIFIER_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5

# Segmentation Hyperparameters
SEG_BATCH_SIZE = 8
SEG_LEARNING_RATE = 2e-4
SEG_EPOCHS = 20

# Class labels
CLASS_NAMES = ["Normal", "Tuberculosis"]
NUM_CLASSES = 2

# Model Checkpoint Filenames
CUSTOM_CNN_CHECKPOINT = MODELS_DIR / "custom_cnn_tb.pth"
DENSENET_CHECKPOINT = MODELS_DIR / "densenet121_tb.pth"
UNET_CAVITY_CHECKPOINT = MODELS_DIR / "unet_cavity.pth"
