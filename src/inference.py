"""
Unified Inference Pipeline for Tuberculosis Screening and Cavity Detection.
Integrates Classification (DenseNet-121 / Custom CNN), Grad-CAM Explainability,
and U-Net Cavity Segmentation into a single callable diagnostic system.
"""

from typing import Dict, Any, Union, Optional, Tuple, List
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import (
    DEVICE,
    CLASSIFICATION_IMG_SIZE,
    SEGMENTATION_IMG_SIZE,
    CUSTOM_CNN_CHECKPOINT,
    DENSENET_CHECKPOINT,
    UNET_CAVITY_CHECKPOINT,
    CLASS_NAMES,
)
from src.preprocessing import load_and_preprocess_cxr
from src.models import CustomTBNet, get_densenet121, UNet
from src.gradcam import GradCAM, overlay_cam_on_image


class TBDiagnosticSystem:
    """
    End-to-End Clinical Diagnostic Assistant for Chest Radiographs.
    """
    def __init__(
        self,
        classifier_model: str = "densenet121",
        densenet_weights: Optional[Path] = None,
        custom_cnn_weights: Optional[Path] = None,
        unet_weights: Optional[Path] = None,
        device: torch.device = DEVICE,
    ):
        self.device = device
        self.classifier_type = classifier_model.lower()

        # 1. Load Classifier
        if self.classifier_type == "custom_cnn":
            self.classifier = CustomTBNet(num_classes=2).to(self.device)
            ckpt_path = custom_cnn_weights or CUSTOM_CNN_CHECKPOINT
        else:
            self.classifier = get_densenet121(num_classes=2, pretrained=True).to(self.device)
            ckpt_path = densenet_weights or DENSENET_CHECKPOINT

        if ckpt_path and Path(ckpt_path).exists():
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.classifier.load_state_dict(state_dict, strict=False)
            print(f"Loaded classifier weights from {ckpt_path.name}")
        self.classifier.eval()

        # 2. Setup Grad-CAM
        target_layer = self.classifier.get_gradcam_target_layer()
        self.gradcam_extractor = GradCAM(self.classifier, target_layer)

        # 3. Load U-Net Cavity Segmenter
        self.unet = UNet(in_channels=3, num_classes=1, bilinear=True).to(self.device)
        u_path = unet_weights or UNET_CAVITY_CHECKPOINT
        if u_path and Path(u_path).exists():
            u_ckpt = torch.load(u_path, map_location=self.device)
            u_state = u_ckpt.get("model_state_dict", u_ckpt)
            self.unet.load_state_dict(u_state, strict=False)
            print(f"Loaded U-Net cavity weights from {u_path.name}")
        self.unet.eval()

    def predict(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        cavity_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Executes the full diagnostic workflow on a single Chest Radiograph.
        
        Returns:
            Dictionary containing:
            - classification: {label, probability, confidence_score, status}
            - gradcam: {heatmap, overlay_image}
            - cavity_detection: {detected, count, bounding_boxes, mask, overlay_image}
            - preprocessed_image: uint8 RGB
        """
        # Step 1: Preprocess image
        rgb_img, input_tensor = load_and_preprocess_cxr(
            image_input,
            target_size=CLASSIFICATION_IMG_SIZE,
            enable_clahe=True,
        )
        input_tensor = input_tensor.to(self.device)

        # Step 2: TB Screening Classification
        with torch.no_grad():
            logits = self.classifier(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        tb_probability = float(probs[1])

        # Step 3: Explainable AI - Grad-CAM
        # Target class 1 (TB) to highlight pathology regions
        cam_map, _, _ = self.gradcam_extractor.generate_cam(input_tensor, target_class=1)
        gradcam_overlay = overlay_cam_on_image(rgb_img, cam_map, alpha=0.45)

        # Step 4: Cavity Segmentation & Localization (U-Net)
        # Prepare tensor at segmentation resolution (256, 256)
        seg_rgb, seg_tensor = load_and_preprocess_cxr(
            image_input,
            target_size=SEGMENTATION_IMG_SIZE,
            enable_clahe=True,
        )
        seg_tensor = seg_tensor.to(self.device)

        with torch.no_grad():
            seg_logits = self.unet(seg_tensor)
            seg_probs = torch.sigmoid(seg_logits).squeeze().cpu().numpy()

        # Binary cavity mask
        cavity_mask_binary = (seg_probs > cavity_threshold).astype(np.uint8)

        # Extract bounding boxes for detected cavities using contour detection
        contours, _ = cv2.findContours(
            cavity_mask_binary * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        bounding_boxes: List[Dict[str, int]] = []
        cavity_overlay = seg_rgb.copy()
        
        # Color cavity overlay: blend cyan/green mask
        color_mask = np.zeros_like(seg_rgb)
        color_mask[cavity_mask_binary == 1] = [0, 255, 128]  # Bright neon green
        cavity_overlay = cv2.addWeighted(cavity_overlay, 0.75, color_mask, 0.4, 0)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 25:  # Filter out trivial noise specks
                x, y, w, h = cv2.boundingRect(cnt)
                bounding_boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": float(area)})
                # Draw high-visibility bounding box and label
                cv2.rectangle(cavity_overlay, (x, y), (x + w, y + h), (255, 60, 60), 2)
                cv2.putText(
                    cavity_overlay,
                    "Cavity",
                    (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 60, 60),
                    1,
                    cv2.LINE_AA,
                )

        cavity_detected = len(bounding_boxes) > 0

        return {
            "classification": {
                "label": pred_label,
                "tb_probability": tb_probability,
                "normal_probability": float(probs[0]),
                "status": "TB Suspected" if tb_probability > 0.5 else "Normal",
            },
            "gradcam": {
                "heatmap": cam_map,
                "overlay_image": gradcam_overlay,
            },
            "cavity_detection": {
                "detected": cavity_detected,
                "count": len(bounding_boxes),
                "bounding_boxes": bounding_boxes,
                "mask": cavity_mask_binary,
                "overlay_image": cavity_overlay,
            },
            "preprocessed_image": rgb_img,
        }
