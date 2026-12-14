"""
Explainable AI: Gradient-weighted Class Activation Mapping (Grad-CAM).
Produces visual explanations for decisions made by convolutional neural networks on Chest X-Rays.
"""

from typing import Tuple, Optional
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Grad-CAM extractor for PyTorch models.
    Registers forward and backward hooks on the designated target layer.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register forward and backward hooks
        self.forward_handle = self.target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generates raw Grad-CAM activation map for the specified class.
        If target_class is None, defaults to the highest-scoring class (argmax).
        
        Returns:
            cam_map (np.ndarray): 2D float array in [0, 1] matching tensor spatial dimensions.
            class_idx (int): target class index.
            prob (float): predicted probability for that class.
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        if target_class is None:
            target_class = torch.argmax(probs, dim=1).item()

        score = logits[:, target_class]
        prob = probs[:, target_class].item()

        # Backward pass to obtain gradients
        score.backward(retain_graph=True)

        # Global Average Pooling of gradients across spatial dimensions (H, W)
        # gradients shape: [B, C, H, W]
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # [B, C, 1, 1]

        # Weighted combination of forward activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # [B, 1, H, W]

        # Pass through ReLU (only features that have a positive influence on the class score)
        cam = F.relu(cam)

        # Normalize CAM to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if np.max(cam) != np.min(cam):
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam, int(target_class), float(prob)

    def remove_hooks(self):
        """Clean up hooks to prevent memory leaks."""
        self.forward_handle.remove()
        self.backward_handle.remove()


def overlay_cam_on_image(
    image_rgb: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlays a Grad-CAM heatmap onto the original RGB Chest Radiograph.
    
    Args:
        image_rgb: uint8 array (H, W, 3) in [0, 255]
        cam_map: float array (h, w) in [0, 1]
        alpha: Blending weight for heatmap overlay (0.0 to 1.0)
        colormap: OpenCV colormap enum
    
    Returns:
        blended_rgb: uint8 array (H, W, 3)
    """
    h, w = image_rgb.shape[:2]
    # Resize CAM to match original image dimensions
    cam_resized = cv2.resize(cam_map, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(255 * cam_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend original image with heatmap
    blended = np.float32(heatmap_rgb) * alpha + np.float32(image_rgb) * (1.0 - alpha)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return blended
