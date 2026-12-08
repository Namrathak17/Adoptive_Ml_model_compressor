import threading
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException
from backend.app.core.session_store import get_session
from backend.app.models.schemas import (
    CompressionOptionRequest,
    CompressionResultResponse,
    ProgressUpdate,
    AdaptiveAnalysisRequest,
    AdaptiveAnalysisPlan,
)
from backend.app.engine.selector import analyze_adaptive_requirements
from backend.app.engine.pipeline import (
    run_compression_pipeline,
    get_session_progress,
    update_progress,
    RESULTS_STATE
)

router = APIRouter()

VALID_LEVELS = {"light_30", "moderate_50", "aggressive_70", "balanced", "aggressive", "auto"}


def _run_worker(
    session_id: str,
    mode: str,
    level: str,
    accuracy_target: float,
    internal_context: dict,
    zip_path,
    model_size_bytes: int,
    dataset_context: Optional[Dict[str, Any]] = None,
    device_requirements: Optional[Dict[str, Any]] = None,
    export_onnx: bool = False,
):
    try:
        run_compression_pipeline(
            session_id=session_id,
            level=level,
            mode=mode,
            accuracy_target=accuracy_target,
            internal_context=internal_context,
            original_zip_path=zip_path,
            original_model_size_bytes=model_size_bytes,
            dataset_context=dataset_context,
            device_requirements=device_requirements,
            export_onnx=export_onnx,
        )
    except Exception as e:
        update_progress(session_id, "Failed", 100, f"Compression error: {str(e)}", is_error=True, error=str(e))


@router.post("/analyze-adaptive", response_model=AdaptiveAnalysisPlan)
async def analyze_adaptive_strategy(request: AdaptiveAnalysisRequest):
    """
    Analyzes model architecture and hardware constraints (RAM, storage, processor,
    target device tier, size cap, min accuracy, and priority) to preview the adaptive plan.
    """
    session = get_session(request.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired.")

    insp = session["inspection"]
    has_dataset = session.get("dataset_context") is not None

    return analyze_adaptive_requirements(
        framework=insp.framework,
        original_model_size_mb=insp.original_model_size_mb,
        total_parameters=insp.total_parameters,
        has_calibration=insp.has_calibration_data,
        has_training=insp.has_training_data,
        device_req=request.device_requirements,
        has_dataset=has_dataset,
    )


@router.post("/compress")
async def start_compression(request: CompressionOptionRequest):
    """
    Initiates model compression in either:
    - Mode A ('auto'): Automatic Adaptive Compression driven by hardware & accuracy constraints
    - Mode B ('manual'): 30% Light, 50% Moderate (balanced), or 70% Aggressive
    """
    session = get_session(request.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired. Please upload model again.")

    if request.mode not in {"auto", "manual"}:
        raise HTTPException(status_code=400, detail="Invalid compression mode. Must be 'auto' or 'manual'.")

    if request.mode == "manual" and request.level not in VALID_LEVELS:
        raise HTTPException(
            status_code=400,
            detail="Invalid compression level. Must be 'light_30', 'moderate_50', 'aggressive_70', 'balanced', or 'aggressive'."
        )

    effective_level = "auto" if request.mode == "auto" else request.level
    mode_label = "Automatic Adaptive" if request.mode == "auto" else f"Manual ({effective_level})"

    update_progress(
        request.session_id,
        "Preparing compression",
        5,
        f"Configuring {mode_label} compression pipeline with accuracy-aware verification..."
    )

    device_req_dict = request.device_requirements.model_dump() if request.device_requirements else None

    thread = threading.Thread(
        target=_run_worker,
        args=(
            request.session_id,
            request.mode,
            effective_level,
            request.accuracy_target,
            session["internal_context"],
            session["zip_path"],
            session["inspection"].original_model_size_bytes,
            session.get("dataset_context"),
            device_req_dict,
            request.export_onnx,
        ),
        daemon=True
    )
    thread.start()

    return {"session_id": request.session_id, "status": "started", "mode": request.mode, "level": effective_level}


@router.get("/compress/{session_id}/progress", response_model=ProgressUpdate)
async def check_progress(session_id: str):
    """Returns real-time progress update for an ongoing or completed compression run."""
    prog = get_session_progress(session_id)
    return ProgressUpdate(**prog)


@router.get("/compress/{session_id}/results", response_model=CompressionResultResponse)
async def get_results(session_id: str):
    """Retrieves full metrics, size reductions, validation results, and download links."""
    res = RESULTS_STATE.get(session_id)
    if not res:
        prog = get_session_progress(session_id)
        if prog.get("is_error"):
            raise HTTPException(status_code=500, detail=prog.get("error", "Compression failed."))
        raise HTTPException(status_code=202, detail="Compression in progress. Please check back shortly.")
    return res
