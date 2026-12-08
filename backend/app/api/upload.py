import uuid
import shutil
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from backend.app.core.config import (
    UPLOADS_DIR,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_DATASET_SIZE_BYTES,
    MAX_DATASET_FILE_COUNT,
    ALLOWED_EXTENSIONS,
    ALLOWED_COMPANION_EXTENSIONS,
)
from backend.app.core.security import validate_and_extract_zip, audit_python_code_safety
from backend.app.core.session_store import (
    create_session,
    get_session,
    attach_dataset_to_session,
    clear_dataset_from_session,
)
from backend.app.engine.inspector import inspect_extracted_directory
from backend.app.engine.dataset_loader import inspect_and_prepare_dataset
from backend.app.models.schemas import (
    ModelInspectionResponse,
    DatasetInspectionResponse,
    PytorchArchitectureRequest,
)

router = APIRouter()


@router.post("/upload", response_model=ModelInspectionResponse)
async def upload_model_archive(
    file: UploadFile = File(...),
    architecture_preset: Optional[str] = Form(default=None),
):
    """
    Upload and inspect a pretrained ML model in ONNX (.onnx), PyTorch (.pth / .pt),
    or ZIP (.zip) archive format. Automatically detects format, graph structure,
    quantization state, and supported compression strategies.
    """
    safe_filename = Path(file.filename or "model.onnx").name
    ext = Path(safe_filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload .onnx, .pth, .pt, or .zip files."
        )

    session_id = str(uuid.uuid4())[:12]
    session_dir = UPLOADS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    saved_path = session_dir / safe_filename
    total_bytes = 0

    with open(saved_path, "wb") as buffer:
        while chunk := await file.read(65536):
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                buffer.close()
                shutil.rmtree(session_dir, ignore_errors=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds maximum allowed limit of {MAX_UPLOAD_SIZE_BYTES // (1024*1024)} MB."
                )
            buffer.write(chunk)

    extract_dir = session_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        if ext == ".zip":
            upload_type = "zip"
            validate_and_extract_zip(saved_path, extract_dir)
        elif ext == ".onnx":
            upload_type = "onnx"
            shutil.copy2(saved_path, extract_dir / safe_filename)
        else:
            upload_type = "pytorch"
            shutil.copy2(saved_path, extract_dir / safe_filename)

        inspection_result, internal_ctx = inspect_extracted_directory(
            session_id=session_id,
            extract_dir=extract_dir,
            original_zip_path=saved_path,
            upload_type=upload_type,
            architecture_preset=architecture_preset,
        )

        create_session(
            session_id=session_id,
            zip_path=saved_path,
            extract_dir=extract_dir,
            inspection=inspection_result,
            internal_context=internal_ctx,
        )

        return inspection_result

    except Exception as e:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/upload-config/{session_id}", response_model=ModelInspectionResponse)
async def upload_companion_config(session_id: str, file: UploadFile = File(...)):
    """
    Attach an optional configuration JSON, class label file (.json/.txt), external ONNX weights (.data),
    or AST-audited PyTorch model architecture definition (.py) to an active session and re-inspect.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    safe_name = Path(file.filename or "").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_COMPANION_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported config file extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_COMPANION_EXTENSIONS))}"
        )

    extract_dir = Path(session["extract_dir"])
    dest_path = extract_dir / safe_name

    content = await file.read(16 * 1024 * 1024)  # 16 MB cap for config/py companion files
    dest_path.write_bytes(content)

    if ext == ".py":
        is_safe, reason = audit_python_code_safety(dest_path)
        if not is_safe:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Security rejected Python definition: {reason}")

    try:
        prev_ctx = session["internal_context"]
        inspection_result, internal_ctx = inspect_extracted_directory(
            session_id=session_id,
            extract_dir=extract_dir,
            original_zip_path=Path(session["zip_path"]),
            upload_type=prev_ctx.get("upload_type", "zip"),
            architecture_preset=prev_ctx.get("architecture_preset"),
            num_classes_override=prev_ctx.get("num_classes_override"),
        )
        session["inspection"] = inspection_result
        session["internal_context"] = internal_ctx
        return inspection_result
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/pytorch-architecture/{session_id}", response_model=ModelInspectionResponse)
async def select_pytorch_architecture(session_id: str, req: PytorchArchitectureRequest):
    """
    Binds a supported PyTorch architecture preset (e.g. resnet18, mobilenet_v3_small, efficientnet_b0)
    to a weights-only state_dict (.pth/.pt) upload and re-runs model inspection.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    prev_ctx = session["internal_context"]
    if prev_ctx.get("framework") != "pytorch":
        raise HTTPException(status_code=400, detail="Architecture presets apply only to PyTorch checkpoints.")

    try:
        inspection_result, internal_ctx = inspect_extracted_directory(
            session_id=session_id,
            extract_dir=Path(session["extract_dir"]),
            original_zip_path=Path(session["zip_path"]),
            upload_type=prev_ctx.get("upload_type", "pytorch"),
            architecture_preset=req.architecture_preset,
            num_classes_override=req.num_classes,
        )
        if req.input_shape and len(req.input_shape) >= 2:
            internal_ctx["inputs"][0]["shape"] = req.input_shape
            inspection_result.inputs[0].shape = req.input_shape
        session["inspection"] = inspection_result
        session["internal_context"] = internal_ctx
        return inspection_result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/upload-dataset/{session_id}", response_model=DatasetInspectionResponse)
async def upload_validation_dataset(session_id: str, file: UploadFile = File(...)):
    """
    Upload a validation dataset ZIP archive containing labelled plant disease images
    or NumPy validation arrays for accuracy-aware compression and testing.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Model session not found. Please upload the original model ZIP first.")

    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip archives containing a labelled dataset are supported.")

    dataset_dir = UPLOADS_DIR / session_id / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    zip_path = dataset_dir / file.filename
    total_bytes = 0

    with open(zip_path, "wb") as buffer:
        while chunk := await file.read(65536):
            total_bytes += len(chunk)
            if total_bytes > MAX_DATASET_SIZE_BYTES:
                buffer.close()
                shutil.rmtree(dataset_dir, ignore_errors=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Dataset archive exceeds maximum limit of {MAX_DATASET_SIZE_BYTES // (1024*1024)} MB."
                )
            buffer.write(chunk)

    extract_dir = dataset_dir / "extracted"

    try:
        validate_and_extract_zip(
            zip_path,
            extract_dir,
            max_file_count=MAX_DATASET_FILE_COUNT,
            max_uncompressed_bytes=MAX_DATASET_SIZE_BYTES * 2,
        )

        dataset_inspection, dataset_ctx = inspect_and_prepare_dataset(
            session_id=session_id,
            dataset_extract_dir=extract_dir,
            dataset_zip_path=zip_path,
            model_context=session["internal_context"],
        )

        attach_dataset_to_session(session_id, dataset_inspection, dataset_ctx)
        return dataset_inspection

    except Exception as e:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/upload-dataset/{session_id}")
async def remove_validation_dataset(session_id: str):
    """Removes an attached validation dataset from the active session."""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    dataset_dir = UPLOADS_DIR / session_id / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)
    clear_dataset_from_session(session_id)
    return {"status": "removed", "session_id": session_id}

