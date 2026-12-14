"""
DenseNet-121 Transfer Learning Architecture for Tuberculosis Screening.
Leverages dense connectivity to preserve low-level radiographic features and alleviate vanishing gradients.
"""

from typing import Optional
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models


class DenseNet121Classifier(nn.Module):
    """
    DenseNet-121 wrapper adapted for binary/multi-class Chest X-Ray diagnostic classification.
    """
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        freeze_base: bool = False,
    ):
        super().__init__()

        # Load torchvision DenseNet121
        local_pretrained_path = Path(__file__).resolve().parent.parent.parent / "models" / "densenet121-a639ec97.pth"
        if pretrained and local_pretrained_path.exists():
            self.densenet = models.densenet121(weights=None)
            state_dict = torch.load(local_pretrained_path, map_location="cpu")
            # Remap legacy densenet keys (e.g. norm.1 -> norm1, conv.1 -> conv1)
            clean_state_dict = {}
            for k, v in state_dict.items():
                new_k = k.replace("norm.1", "norm1").replace("norm.2", "norm2").replace("conv.1", "conv1").replace("conv.2", "conv2")
                clean_state_dict[new_k] = v
            self.densenet.load_state_dict(clean_state_dict, strict=False)
            print("Loaded pretrained DenseNet-121 backbone from local checkpoint.")
        elif pretrained:
            try:
                weights = models.DenseNet121_Weights.DEFAULT
                self.densenet = models.densenet121(weights=weights)
            except Exception:
                # Fallback if offline/local cache only
                self.densenet = models.densenet121(weights=None)
        else:
            self.densenet = models.densenet121(weights=None)

        # Optionally freeze feature extractor for linear probing
        if freeze_base:
            for param in self.densenet.features.parameters():
                param.requires_grad = False

        # DenseNet feature dimension is 1024
        num_features = self.densenet.classifier.in_features

        # Custom high-capacity classification head
        self.densenet.classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.densenet(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Returns the final convolutional block in DenseNet-121."""
        return self.densenet.features.denseblock4.denselayer16.conv2


def get_densenet121(
    num_classes: int = 2,
    pretrained: bool = True,
    dropout_rate: float = 0.3,
    freeze_base: bool = False,
) -> DenseNet121Classifier:
    """Convenience factory function."""
    return DenseNet121Classifier(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
        freeze_base=freeze_base,
    )
