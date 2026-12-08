import uuid
import shutil
from pathlib import Path
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException
from backend.app.core.config import SAMPLES_DIR, UPLOADS_DIR
from backend.app.core.security import validate_and_extract_zip
from backend.app.core.session_store import create_session
from backend.app.engine.inspector import inspect_extracted_directory
from backend.app.models.schemas import ModelInspectionResponse

router = APIRouter()

SAMPLE_CATALOG = [
    {
        "id": "resnet18_onnx",
        "title": "ResNet-18 Vision Classifier",
        "framework": "ONNX",
        "filename": "resnet18_onnx.zip",
        "description": "Convolutional Residual network for image classification. Ideal for FP16 and ONNX graph optimization benchmarks.",
        "features": ["ONNX Graph", "Conv2d + BatchNorm", "Residual Connections"]
    },
    {
        "id": "mobilenet_pytorch",
        "title": "MobileNet-V2 Efficient Backbone",
        "framework": "PyTorch",
        "filename": "mobilenet_pytorch.zip",
        "description": "Standard PyTorch model with inverted residual blocks. Ideal for Structured & Unstructured Pruning + FP16/INT8.",
        "features": ["PyTorch State Dict", "Channel Pruning", "Dynamic INT8"]
    },
    {
        "id": "teacher_distillation_pytorch",
        "title": "Distillation NLP/Dense Classifier",
        "framework": "PyTorch",
        "filename": "teacher_distillation_pytorch.zip",
        "description": "Deep Teacher neural network bundled with 100-sample training dataset to execute genuine Teacher-Student Knowledge Distillation.",
        "features": ["Teacher Architecture", "train_data.npy included", "KD Loss Pipeline"]
    },
    {
        "id": "calibrated_vision_onnx",
        "title": "Calibrated Vision CNN",
        "framework": "ONNX",
        "filename": "calibrated_vision_onnx.zip",
        "description": "Vision CNN bundled with 30 calibration samples for Static INT8 Quantization and 40 validation samples for empirical accuracy testing.",
        "features": ["Static Quantization", "calibration.npy", "val_data.npy accuracy"]
    }
]

@router.get("/samples", response_model=List[Dict[str, Any]])
def list_sample_models():
    """
    Returns the catalog of ready-to-test sample model packages.
    """
    return SAMPLE_CATALOG

@router.post("/samples/load/{sample_id}", response_model=ModelInspectionResponse)
def load_sample_model(sample_id: str):
    """
    Loads a curated sample model archive directly into a new compression session.
    """
    entry = next((s for s in SAMPLE_CATALOG if s["id"] == sample_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Sample model not found.")

    source_zip = SAMPLES_DIR / entry["filename"]
    if not source_zip.exists():
        raise HTTPException(status_code=404, detail="Sample ZIP archive not found on disk.")

    session_id = str(uuid.uuid4())[:12]
    session_dir = UPLOADS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    dest_zip = session_dir / entry["filename"]
    shutil.copy2(source_zip, dest_zip)

    extract_dir = session_dir / "extracted"

    try:
        validate_and_extract_zip(dest_zip, extract_dir)
        inspection_result, internal_ctx = inspect_extracted_directory(
            session_id=session_id,
            extract_dir=extract_dir,
            original_zip_path=dest_zip
        )

        create_session(
            session_id=session_id,
            zip_path=dest_zip,
            extract_dir=extract_dir,
            inspection=inspection_result,
            internal_context=internal_ctx
        )

        return inspection_result

    except Exception as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to load sample: {str(e)}")

