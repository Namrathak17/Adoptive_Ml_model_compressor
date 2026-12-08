from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from backend.app.core.config import PROCESSED_DIR, UPLOADS_DIR, ALLOWED_EXTENSIONS
from backend.app.core.session_store import get_session

router = APIRouter()

@router.get("/download/{session_id}")
async def download_compressed_package(session_id: str):
    """
    Downloads the complete inference-ready compressed model ZIP package.
    """
    out_dir = PROCESSED_DIR / session_id
    zip_path = out_dir / f"compressed_{session_id}.zip"

    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Compressed archive not found or not yet generated.")

    return FileResponse(
        path=str(zip_path),
        filename=f"edgeplantai_compressed_{session_id}.zip",
        media_type="application/zip"
    )


@router.get("/download-original/{session_id}")
async def download_original_model(session_id: str):
    """
    Downloads the original uploaded model file (.onnx, .pth, .pt, or .zip) for the session.
    """
    if "/" in session_id or "\\" in session_id or ".." in session_id:
        raise HTTPException(status_code=400, detail="Invalid session identifier.")

    session = get_session(session_id)
    orig_path: Path | None = None
    if session and session.get("zip_path"):
        candidate = Path(session["zip_path"])
        if candidate.is_file():
            orig_path = candidate

    if orig_path is None:
        session_dir = UPLOADS_DIR / session_id
        if session_dir.is_dir():
            for item in session_dir.iterdir():
                if item.is_file() and item.suffix.lower() in ALLOWED_EXTENSIONS:
                    orig_path = item
                    break

    if orig_path is None or not orig_path.exists():
        raise HTTPException(status_code=404, detail="Original uploaded model file not found.")

    media_type = "application/zip" if orig_path.suffix.lower() == ".zip" else "application/octet-stream"
    return FileResponse(
        path=str(orig_path),
        filename=orig_path.name,
        media_type=media_type
    )

