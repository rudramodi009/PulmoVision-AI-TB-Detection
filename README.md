# 🫁 Automated Tuberculosis Screening and Cavity Detection Using Chest X-Ray Image Analysis

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20%7C%20CUDA%2012.4-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57-FF4B4B.svg)](https://streamlit.io/)
[![Hardware](https://img.shields.io/badge/GPU-RTX%204060%208GB%20VRAM-76B900.svg)](https://www.nvidia.com/)

A comprehensive medical computer vision system designed for **Deep Learning for Computer Vision**. The system accepts Posteroanterior (PA) Chest Radiographs (CXR) and executes an end-to-end multi-modal diagnostic pipeline:
1. **Tuberculosis Screening (Classification):** Compares a 4-stage Custom CNN against a transfer-learning **DenseNet-121** (CheXNet-inspired).
2. **Explainable AI (XAI):** Generates **Grad-CAM** (Gradient-weighted Class Activation Mapping) heatmaps highlighting pathological consolidations and apical infiltrates.
3. **Cavity Detection & Morphology (Segmentation):** Employs an encoder-decoder **U-Net** trained with hybrid **BCE + Dice Loss** to segment thick-walled cavitary lesions and extract bounding boxes.
4. **Clinical Decision Support Interface:** An interactive **Streamlit** dashboard for rapid radiograph triage and visual inspection.

---

## 🏗️ System Architecture & Pipeline Workflow

```mermaid
flowchart TD
    subgraph Input ["1. Input Acquisition"]
        CXR["Chest Radiograph (PA View)<br/>PNG / JPG / DICOM"]
    end

    subgraph Preprocessing ["2. Medical Preprocessing"]
        BORDER["Border & Artifact Removal"]
        CLAHE["CLAHE Contrast Enhancement<br/>(LAB Luminance Equalization)"]
        RESIZE["Standardized Resizing<br/>(224x224 Clf / 256x256 Seg)"]
        NORM["ImageNet Tensor Normalization"]
        CXR --> BORDER --> CLAHE --> RESIZE --> NORM
    end

    subgraph DeepLearning ["3. Deep Learning Multi-Model Engine"]
        NORM --> MODEL_CLF["DenseNet-121 / Custom CNN<br/>Feature Extraction & Classification"]
        NORM --> MODEL_SEG["U-Net Architecture<br/>Skip Connections & Mask Prediction"]
        
        MODEL_CLF --> GRADCAM["Grad-CAM Engine<br/>Target Layer Gradient Pooling"]
    end

    subgraph Outputs ["4. Clinical Diagnostic Deliverables"]
        MODEL_CLF --> PRED["TB Probability Score<br/>(Normal vs TB Suspected)"]
        GRADCAM --> HEATMAP["Grad-CAM Activation Heatmap<br/>Visual Explainability Overlay"]
        MODEL_SEG --> MASK["Cavity Segmentation Mask &<br/>Extracted Bounding Boxes"]
    end

    subgraph Interface ["5. Clinical Web Dashboard"]
        PRED --> UI["Streamlit Interactive UI"]
        HEATMAP --> UI
        MASK --> UI
    end
```

---

## 📁 Repository Structure

```text
c:\Project_Computer_Vision\
├── dataset/
│   ├── raw/                 # Downloaded raw CXR datasets (Shenzhen, Montgomery, etc.)
│   ├── processed/           # Standardized 224x224 train/val/test splits (Normal vs TB)
│   └── cavity_segmentation/ # Paired radiographs and binary cavity masks
├── models/                  # Checkpoints: custom_cnn_tb.pth, densenet121_tb.pth, unet_cavity.pth
├── notebooks/               # 5 Step-by-Step Academic Notebooks:
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Classification_CustomCNN_vs_DenseNet.ipynb
│   ├── 03_ExplainableAI_GradCAM.ipynb
│   ├── 04_Cavity_Segmentation_UNet.ipynb
│   └── 05_Inference_and_Evaluation.ipynb
├── src/                     # Core Reusable Engineering Framework:
│   ├── config.py            # Global hyperparameters, device specs & path registry
│   ├── preprocessing.py     # CLAHE, border cleanup, PyTorch transforms
│   ├── data_loader.py       # Custom PyTorch Datasets & DataLoaders
│   ├── dataset_downloader.py# Dataset generation and raw dataset ingestion
│   ├── models/              # Neural Network Architectures
│   │   ├── custom_cnn.py    # Baseline 4-stage Custom CNN
│   │   ├── densenet.py      # Pretrained DenseNet-121 classifier
│   │   └── unet.py          # Classical U-Net with Dice + BCE loss
│   ├── train_classifier.py  # Mixed Precision (AMP) classification trainer
│   ├── train_segmentation.py# U-Net cavity segmentation trainer
│   ├── gradcam.py           # Grad-CAM heatmap extraction and overlay
│   ├── metrics.py           # AUC, Sensitivity, Specificity, Confusion Matrix
│   └── inference.py         # Unified TBDiagnosticSystem inference class
├── app/
│   └── app.py               # Streamlit Diagnostic Web Application
├── scripts/
│   ├── run_pipeline.py      # Automated end-to-end execution runner
│   └── create_notebooks.py  # Notebook generation utility
├── reports/
│   ├── REPORT.md            # Comprehensive academic project report
│   └── model_comparison.csv # Quantitative benchmark results
├── requirements.txt
└── README.md
```

---

## ⚡ Hardware Acceleration & Optimization

Configured specifically for **Lenovo Legion (NVIDIA GeForce RTX 4060 Laptop GPU, 8GB VRAM)**:
- **PyTorch 2.6 with CUDA 12.4**: Native GPU tensor operations.
- **Automatic Mixed Precision (AMP)**: Uses `torch.amp.autocast(device_type="cuda")` and `GradScaler` for 2× faster training and reduced VRAM footprint.
- **Memory-Efficient DataLoader**: Pinned memory (`pin_memory=True`) with safe worker allocation on Windows.

---

## 🚀 Quick Start Guide

### 1. Launch the Modern Full-Stack Web Application (Recommended)
Launch the modern FastAPI backend and interactive clinical web frontend:
```bash
python backend/server.py
```
*(Or simply double-click **`run_frontend.bat`** to launch the server and automatically open **http://127.0.0.1:8000** in your browser)*

### 2. Launch the Streamlit Dashboard (Alternative UI)
```bash
streamlit run app/app.py
```
*(Or double-click **`run_app.bat`**)*

### 3. Run the Automated Training Pipeline
To retrain models and regenerate all plots and CSV reports:
```bash
python scripts/run_pipeline.py
```
*(Or double-click **`run_training.bat`**)*

### 4. Explore Jupyter Notebooks
Launch Jupyter to explore step-by-step experimental analysis:
```bash
jupyter notebook notebooks/
```

---

## 📊 Models & Methodology Summary

| Component | Architecture | Objective | Key Hyperparameters / Details |
| :--- | :--- | :--- | :--- |
| **Baseline Model** | `CustomTBNet` | Binary TB Classification | 4 Conv blocks (32, 64, 128, 256), BatchNorm, Dropout(0.4), Global Avg Pool |
| **Transfer Learning** | `DenseNet-121` | High-accuracy screening | Pretrained ImageNet backbone, Dense feature reuse, Custom 256-unit head |
| **Explainable AI** | `Grad-CAM` | Model interpretability | Target layer: `features.denseblock4.denselayer16.conv2`, Jet colormap overlay |
| **Localization** | `U-Net` | Cavity boundary segmentation | 4-level encoder-decoder, skip connections, BCE + Dice Loss, Dice & IoU metrics |

---

## ⚠️ Academic Disclaimer
This system is an academic research prototype developed for educational and experimental evaluation. It is not approved by the FDA or medical authorities as a clinical diagnostic tool. Model predictions should never supersede qualified radiological or medical evaluation.
