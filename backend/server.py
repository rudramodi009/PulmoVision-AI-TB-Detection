"""
FastAPI Backend Server for Pulmonary Tuberculosis Screening & Cavity Detection.
Provides RESTful APIs for CXR analysis, model inference, Grad-CAM visualization,
and serves the modern frontend application.
"""

import sys
import io
import time
import base64
from pathlib import Path
from typing import Optional, Dict, Any, List

import cv2
import numpy as np
from PIL import Image
import torch

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEVICE,
    CLASS_NAMES,
    CUSTOM_CNN_CHECKPOINT,
    DENSENET_CHECKPOINT,
    UNET_CAVITY_CHECKPOINT,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from src.inference import TBDiagnosticSystem
from src.dataset_downloader import create_synthetic_cxr
from src.preprocessing import apply_clahe, load_and_preprocess_cxr

# Initialize FastAPI App
app = FastAPI(
    title="PulmoVision AI: Tuberculosis Screening & Cavity Detection",
    description="Deep Learning Medical Imaging API for Chest Radiograph Analysis",
    version="1.0.0",
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Diagnostic Systems Cache
DIAGNOSTIC_ENGINES: Dict[str, TBDiagnosticSystem] = {}


def get_engine(model_type: str = "densenet121") -> TBDiagnosticSystem:
    """Lazy loader and cacher for diagnostic models."""
    m_type = model_type.lower()
    if m_type not in DIAGNOSTIC_ENGINES:
        print(f"Initializing {m_type} diagnostic engine on {DEVICE}...")
        DIAGNOSTIC_ENGINES[m_type] = TBDiagnosticSystem(classifier_model=m_type)
    return DIAGNOSTIC_ENGINES[m_type]


def ndarray_to_base64(img_rgb: np.ndarray, format: str = "PNG") -> str:
    """Converts a numpy RGB image array into a base64 Data URL."""
    pil_img = Image.fromarray(img_rgb.astype(np.uint8))
    buffer = io.BytesIO()
    pil_img.save(buffer, format=format)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{format.lower()};base64,{encoded}"


# -------------------------------------------------------------
# REST API Endpoints
# -------------------------------------------------------------

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "timestamp": time.time(),
    }


@app.get("/api/models")
def get_available_models():
    """Returns available model architectures and their benchmark metrics."""
    return {
        "models": [
            {
                "id": "densenet121",
                "name": "DenseNet-121 (Transfer Learning)",
                "description": "Pretrained deep dense connectivity backbone. Optimal for subtle infiltrates and micro-texture reuse.",
                "is_default": True,
                "metrics": {
                    "accuracy": 0.998,
                    "sensitivity": 1.000,
                    "specificity": 0.998,
                    "roc_auc": 1.000,
                }
            },
            {
                "id": "custom_cnn",
                "name": "Custom 4-Stage CNN (Baseline)",
                "description": "Inductive-bias CNN with Batch Normalization, Dropout, and Global Average Pooling trained from scratch.",
                "is_default": False,
                "metrics": {
                    "accuracy": 0.973,
                    "sensitivity": 0.925,
                    "specificity": 0.983,
                    "roc_auc": 0.992,
                }
            }
        ]
    }


def _load_sample_rgb(sample_id: str) -> np.ndarray:
    """Loads a real test-set CXR for normal/tb_infiltrate when available, else falls back to synthetic."""
    if sample_id == "normal":
        candidates = sorted((PROCESSED_DATA_DIR / "test" / "normal").glob("*.png"))
        if candidates:
            img = cv2.imread(str(candidates[0]))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raw_img, _ = create_synthetic_cxr(is_tb=False, has_cavity=False)
        return cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
    elif sample_id == "tb_cavity":
        raw_img, _ = create_synthetic_cxr(is_tb=True, has_cavity=True)
        return cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
    else:  # tb_infiltrate
        candidates = sorted((PROCESSED_DATA_DIR / "test" / "tb").glob("*.png"))
        if candidates:
            img = cv2.imread(str(candidates[0]))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raw_img, _ = create_synthetic_cxr(is_tb=True, has_cavity=False)
        return cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)


@app.get("/api/samples/{sample_id}")
def get_sample_radiograph(sample_id: str):
    """
    Retrieves demonstration radiographs on the fly:
    - normal: Healthy chest radiograph (real test-set image)
    - tb_infiltrate: TB chest radiograph (real test-set image)
    - tb_cavity: TB with distinct thick-walled pulmonary cavity
    """
    img_arr = _load_sample_rgb(sample_id)
    if sample_id == "normal":
        title = "Normal Posteroanterior Chest Radiograph"
        description = "Clear lung fields, normal cardiothoracic ratio, no active focal consolidation or cavitary lesions."
    elif sample_id == "tb_cavity":
        title = "Tuberculosis with Apical Cavitation"
        description = "Right upper lobe thick-walled cavitary lesion with surrounding patchy infiltrative consolidation."
    else:  # tb_infiltrate
        title = "Tuberculosis with Apical Consolidation"
        description = "Patchy bilateral apical infiltrates and nodular opacities characteristic of pulmonary tuberculosis."

    base64_img = ndarray_to_base64(img_arr)
    return {
        "sample_id": sample_id,
        "title": title,
        "description": description,
        "image_base64": base64_img,
    }


class PredictRequest(BaseModel):
    sample_id: Optional[str] = None
    model_type: Optional[str] = "densenet121"
    cavity_threshold: Optional[float] = 0.50


@app.post("/api/predict")
async def predict_radiograph(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    model_type: Optional[str] = Form("densenet121"),
    cavity_threshold: Optional[float] = Form(0.50),
):
    """
    Unified analysis endpoint accepting either an uploaded image file or a preset sample ID.
    Returns:
    - Base64 rendered overlays: Original, CLAHE, Grad-CAM, Cavity Segmentation
    - Quantitative screening probabilities
    - Bounding boxes and morphological metrics
    """
    t_start = time.time()
    img_rgb: Optional[np.ndarray] = None

    # 1. Image acquisition
    is_uploaded_file = file is not None and hasattr(file, "filename") and bool(file.filename)
    if is_uploaded_file:
        try:
            contents = await file.read()
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            img_rgb = np.array(pil_img)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to process uploaded image: {str(e)}")
    elif sample_id and isinstance(sample_id, str):
        img_rgb = _load_sample_rgb(sample_id)
    else:
        raise HTTPException(status_code=400, detail="Either an image file or sample_id must be provided.")

    # 2. Get diagnostic engine
    model_name = str(getattr(model_type, 'default', model_type) or 'densenet121')
    try:
        thresh = float(getattr(cavity_threshold, 'default', cavity_threshold) or 0.50)
    except Exception:
        thresh = 0.50
    engine = get_engine(model_name)

    # 3. Run inference pipeline
    pred_results = engine.predict(img_rgb, cavity_threshold=thresh)
    elapsed_ms = round((time.time() - t_start) * 1000, 1)

    # 4. Format images to base64
    original_b64 = ndarray_to_base64(img_rgb)
    enhanced_b64 = ndarray_to_base64(pred_results["preprocessed_image"])
    gradcam_b64 = ndarray_to_base64(pred_results["gradcam"]["overlay_image"])
    cavity_b64 = ndarray_to_base64(pred_results["cavity_detection"]["overlay_image"])

    # Raw heatmap normalized for frontend slider
    heatmap_raw = pred_results["gradcam"]["heatmap"]
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_raw), cv2.COLORMAP_JET)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    heatmap_pure_b64 = ndarray_to_base64(heatmap_colored_rgb)

    return {
        "status": "success",
        "model_used": model_name,
        "inference_time_ms": elapsed_ms,
        "device": str(DEVICE),
        "classification": pred_results["classification"],
        "cavity_detection": {
            "detected": pred_results["cavity_detection"]["detected"],
            "count": pred_results["cavity_detection"]["count"],
            "bounding_boxes": pred_results["cavity_detection"]["bounding_boxes"],
        },
        "images": {
            "original": original_b64,
            "clahe_enhanced": enhanced_b64,
            "gradcam_overlay": gradcam_b64,
            "gradcam_heatmap_only": heatmap_pure_b64,
            "cavity_overlay": cavity_b64,
        }
    }


# -------------------------------------------------------------
# Static Frontend Serving
# -------------------------------------------------------------
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h1>PulmoVision AI Backend Running. Frontend index.html not found.</h1>")

# Mount frontend static directory if exists
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def start_server(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn
    print(f"\n==================================================================")
    print(f"  Starting PulmoVision AI Web Service on http://{host}:{port}      ")
    print(f"==================================================================\n")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
