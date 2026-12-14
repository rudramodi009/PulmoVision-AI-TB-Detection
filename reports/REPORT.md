# Project Report: Automated Tuberculosis Screening and Cavity Detection Using Chest X-Ray Image Analysis

**Course:** Deep Learning for Computer Vision  
**System Name:** PulmoVision AI  
**Date:** November 2026  
**Hardware Environment:** Lenovo Legion (NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM, 16 GB System RAM)  
**Framework:** PyTorch 2.6 + CUDA 12.4, FastAPI, OpenCV, Tailwind CSS  

---

## Executive Summary

Tuberculosis (TB) remains one of the deadliest infectious diseases worldwide, causing over 1.3 million deaths annually according to the World Health Organization (WHO). Posteroanterior (PA) chest radiography (CXR) is the primary front-line screening tool, yet high-burden regions face a shortage of thoracic radiologists. Furthermore, binary classification alone is insufficient for clinical triage: clinicians need **visual explainability** to verify model reasoning and **cavity localization** because cavitary TB carries higher bacillary load, higher infectivity, and elevated risk of drug resistance.

**PulmoVision AI** is an end-to-end, multi-model computer vision system built to address these challenges:
1. **Medical Preprocessing Pipeline (`src/preprocessing.py`):** Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) in LAB color space (Luminance channel), optional black-border cropping, standardized resizing (`224×224` classification / `256×256` segmentation), and ImageNet normalization.
2. **Comparative TB Classification (`src/models/`):** Benchmarks a 4-stage baseline CNN trained from scratch (**`CustomTBNet`**) against transfer learning with **DenseNet-121** on **4,200 real PA chest radiographs** (3,500 Normal, 700 TB) using inverse-frequency class weighting (`[0.600, 3.005]`).
3. **Explainable AI (`src/gradcam.py`):** Generates **Grad-CAM** heatmaps from the final dense convolutional layer (`denseblock4.denselayer16.conv2`) to highlight lung regions driving predictions.
4. **Cavity Segmentation & Localization (`src/models/unet.py`, `src/inference.py`):** Implements a biomedical **U-Net** trained with composite `0.5·BCE + 0.5·Dice` loss and OpenCV contour detection for bounding-box extraction (validated as a proof-of-concept on synthetic cavitary phantoms).
5. **Full-Stack Web Application (`backend/server.py`, `frontend/index.html`):** Delivers a FastAPI REST service and modern clinical web dashboard with drag-and-drop upload, 1-click test samples, real-time Grad-CAM opacity control, cavity bounding-box badges, and printable triage reports.

On **631 unseen real test radiographs** (525 Normal, 106 TB), **DenseNet-121** achieved **99.84% accuracy**, **100.00% sensitivity** (zero false negatives), **99.81% specificity**, **0.995 F1-score**, and **1.000 ROC-AUC**, outperforming the **Custom CNN** baseline (**97.31% accuracy**, **92.45% sensitivity**, **0.992 ROC-AUC**).

---

## 1. Introduction & Clinical Motivation

### 1.1 Background
Pulmonary Tuberculosis, caused by *Mycobacterium tuberculosis*, primarily affects the lung parenchyma. Although chest X-rays are fast and inexpensive, radiographic signs of TB—apical consolidation, patchy nodular infiltrates, pleural effusion, and cavitation—frequently overlap with bacterial pneumonia and other lung diseases.

### 1.2 Importance of Cavitation & Explainability
* **Pulmonary Cavities:** Thick-walled, gas-filled spaces within consolidated lung tissue formed by necrotic tissue expulsion. Patients with cavitary TB are far more infectious and at higher risk of multidrug-resistant TB (MDR-TB) and relapse.
* **Explainable AI (XAI):** Medical AI systems must not act as black boxes. Grad-CAM verifies that decisions rely on genuine parenchymal lesions rather than spurious shortcuts (e.g., scan borders, text markers, or clavicles).

---

## 2. Dataset & Medical Image Preprocessing

### 2.1 Dataset Curation (`TB_Chest_Radiography_Database`)
We used the publicly available **TB Chest Radiography Database** (Rahman et al., 2020), containing **4,200 real PA chest radiographs** in `.png` format:
* **Normal:** 3,500 images
* **Tuberculosis:** 700 images

Non-image metadata files (`Normal.metadata.xlsx`, `Tuberculosis.metadata.xlsx`, `README.md.txt`) were removed, and the dataset was partitioned using a **stratified 70% / 15% / 15% split**:

| Split | Normal | Tuberculosis | Total | Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Training** | 2,450 | 489 | 2,939 | 70% |
| **Validation** | 525 | 105 | 630 | 15% |
| **Testing (Unseen)** | 525 | 106 | 631 | 15% |
| **Total** | **3,500** | **700** | **4,200** | **100%** |

Because Normal cases outnumber TB cases 5:1, **inverse-frequency class weights** (`[0.5998, 3.0051]`) were passed to `nn.CrossEntropyLoss` so missed TB cases are penalized 5× more heavily during training.

### 2.2 Preprocessing & Augmentation (`src/preprocessing.py`)
1. **LAB-Space CLAHE (`apply_clahe`):** Converts RGB images to LAB color space and applies CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) strictly on the Luminance (`L`) channel before converting back to RGB. This boosts subtle lung contrast without distorting color or over-amplifying dark background noise.
2. **Optional Border Cropping (`remove_black_borders`):** Removes dark scanner margins while ensuring at least 50% of the image area is retained.
3. **Resizing & Normalization:** Resizes to `224×224` (`cv2.INTER_AREA`) for classification and `256×256` for U-Net segmentation, followed by ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
4. **Medical-Safe Data Augmentation (`get_training_transforms`):** Training images undergo random horizontal flip (`p=0.5`), rotation (`±7°`), affine shift/scale (`4%` / `0.95–1.05`), and brightness/contrast jitter (`15%`). Vertical flips are **excluded** to preserve anatomical top-down orientation.

---

## 3. System Architecture & Deep Learning Models

### 3.1 Baseline Model: `CustomTBNet` (`src/models/custom_cnn.py`)
A 4-stage CNN trained from scratch to establish an empirical baseline:
* **Feature Extractor:** 4 `ConvBlock` stages (`3 → 32 → 64 → 128 → 256` channels), each containing `Conv2d(3×3, padding=1, bias=False)` $\to$ `BatchNorm2d` $\to$ `ReLU` $\to$ `MaxPool2d(2×2)`.
* **Classification Head:** `AdaptiveAvgPool2d((1, 1))` (Global Average Pooling) $\to$ `Flatten` $\to$ `Linear(256, 128)` $\to$ `ReLU` $\to$ `Dropout(0.4)` $\to$ `Linear(128, 2)`.

### 3.2 Transfer Learning: `DenseNet-121` (`src/models/densenet.py`)
Leverages pretrained ImageNet DenseNet-121 weights (`models/densenet121-a639ec97.pth`) for dense multi-scale feature reuse. The classifier head is replaced with:
`Linear(1024, 256) → BatchNorm1d(256) → ReLU → Dropout(0.3) → Linear(256, 2)`.

### 3.3 Explainable AI: `Grad-CAM` (`src/gradcam.py`)
Registers forward and backward PyTorch hooks on the final convolutional layer (`features.denseblock4.denselayer16.conv2` in DenseNet-121; `stage4.block[0]` in `CustomTBNet`). Global-average-pooled gradients weight the forward activation maps, passed through ReLU and blended onto the radiograph using a Jet colormap (`alpha=0.45`).

### 3.4 Cavity Segmentation: `U-Net` (`src/models/unet.py`)
A 4-level encoder-decoder (`64 → 128 → 256 → 512`) with bilinear upsampling and skip connections, trained using a composite loss:
$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{BCEWithLogits}} + 0.5 \cdot (1 - \text{Dice})$$
During inference (`src/inference.py`), predicted sigmoid masks are thresholded (`τ = 0.50`) and processed with `cv2.findContours` and `cv2.boundingRect` (filtering noise `< 25 px`) to localize cavities.

---

## 4. Experimental Setup & Results

### 4.1 Training Configuration
* **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
* **Optimization:** `AdamW` (`weight_decay=1e-4`), `ReduceLROnPlateau(factor=0.5, patience=2)`, Automatic Mixed Precision (`torch.amp.autocast("cuda")` + `GradScaler`), `batch_size=32`, 10 epochs (`lr=3e-4` for Custom CNN, `lr=1e-4` for DenseNet-121).

### 4.2 Test-Set Benchmark Results (631 Unseen Real Radiographs)

| Model | Accuracy | Sensitivity (Recall) | Specificity | Precision | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN Baseline** | 97.31% | 92.45% | 98.29% | 91.59% | 0.920 | 0.992 |
| **DenseNet-121 (Proposed)** | **99.84%** | **100.00%** | **99.81%** | **99.07%** | **0.995** | **1.000** |

* **Key Findings:**
  * DenseNet-121 misclassified only **1 out of 631** unseen test images, achieving **100.00% sensitivity** (catching all 106 TB cases with 0 false negatives) and **99.81% specificity** (524/525 Normal).
  * DenseNet-121 converged immediately—reaching **99.7% validation accuracy** and **1.000 AUC** by Epoch 1 (best validation loss `0.0079` at Epoch 7, total training time `343.1s`), whereas `CustomTBNet` required 10 epochs (`379.3s`) to reach `0.0629` validation loss.
  * Because `TB_Chest_Radiography_Database` provides image-level labels without pixel-level cavity masks, the **U-Net** cavity segmentation module was trained as a proof-of-concept on synthetic cavitary radiograph phantoms, reaching **0.926 training Dice** and **0.863 training IoU** over 6 epochs.

### 4.3 Evaluation Plots
* [`reports/densenet_training_curves.png`](file:///c:/Project_Computer_Vision/reports/densenet_training_curves.png)
* [`reports/custom_cnn_training_curves.png`](file:///c:/Project_Computer_Vision/reports/custom_cnn_training_curves.png)
* [`reports/densenet_confusion_matrix.png`](file:///c:/Project_Computer_Vision/reports/densenet_confusion_matrix.png)
* [`reports/densenet_roc_curve.png`](file:///c:/Project_Computer_Vision/reports/densenet_roc_curve.png)

---

## 5. Full-Stack Web Application (`backend/server.py` & `frontend/index.html`)

* **FastAPI Backend (`backend/server.py`):** Exposes `/api/health`, `/api/models`, `/api/samples/{sample_id}`, and `POST /api/predict`, caching GPU models and returning base64-encoded visual overlays alongside JSON triage metrics.
* **Web Frontend (`frontend/index.html`):** Features drag-and-drop CXR upload, 1-click test presets (real test-set Normal & TB samples plus cavity demo), live switching between DenseNet-121 and Custom CNN, a 4-panel radiology grid (Original, CLAHE, Grad-CAM with real-time opacity slider, Cavity Localizer with bounding boxes), benchmark comparison modal, and printable clinical report mode. Launchable via [`run_frontend.bat`](file:///c:/Project_Computer_Vision/run_frontend.bat).

---

## 6. Limitations, Ethics & Future Scope

1. **Academic Prototype Disclaimer:** Not clinically validated or FDA/CE-cleared; a negative AI prediction cannot rule out TB and must be paired with microbiological assays (GeneXpert MTB/RIF, AFB smear) and radiologist review.
2. **Cavity Mask Availability:** Real clinical deployment of the U-Net cavity localizer requires training on pixel-annotated cavity datasets (e.g., TBX11K, TREAT-MMTB).
3. **External Generalization:** Future work will evaluate cross-hospital generalization (Shenzhen, Montgomery) and add native DICOM ingestion.
