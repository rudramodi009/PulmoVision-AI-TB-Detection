"""
Custom Baseline Convolutional Neural Network (CustomTBNet).
Designed for comparative evaluation against transfer-learning architectures (DenseNet121).
Features Batch Normalization, Dropout regularization, and Global Average Pooling.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Standard Convolutional building block:
    Conv2D -> BatchNorm2D -> ReLU -> MaxPool2D
    """
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomTBNet(nn.Module):
    """
    4-Stage Custom CNN Baseline for Chest Radiograph Screening.
    Takes (B, 3, 224, 224) input tensor and outputs (B, num_classes) logits.
    """
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.4):
        super().__init__()
        
        # Feature extractor stages
        self.stage1 = ConvBlock(in_channels=3, out_channels=32, pool=True)     # -> (32, 112, 112)
        self.stage2 = ConvBlock(in_channels=32, out_channels=64, pool=True)    # -> (64, 56, 56)
        self.stage3 = ConvBlock(in_channels=64, out_channels=128, pool=True)  # -> (128, 28, 28)
        self.stage4 = ConvBlock(in_channels=128, out_channels=256, pool=True) # -> (256, 14, 14)
        
        # Spatial pooling & Dense classification head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits

    def get_gradcam_target_layer(self) -> nn.Module:
        """Returns the final convolutional layer block for Grad-CAM activation extraction."""
        return self.stage4.block[0]
