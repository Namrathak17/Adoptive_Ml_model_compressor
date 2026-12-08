from pathlib import Path
from typing import Dict, Any, Optional

SESSIONS: Dict[str, Dict[str, Any]] = {}

def create_session(session_id: str, zip_path: Path, extract_dir: Path, inspection: Any, internal_context: Dict[str, Any]):
    SESSIONS[session_id] = {
        "session_id": session_id,
        "zip_path": zip_path,
        "extract_dir": extract_dir,
        "inspection": inspection,
        "internal_context": internal_context,
        "dataset_context": None,
        "dataset_inspection": None,
    }

def attach_dataset_to_session(session_id: str, dataset_inspection: Any, dataset_context: Dict[str, Any]) -> bool:
    session = SESSIONS.get(session_id)
    if not session:
        return False
    session["dataset_inspection"] = dataset_inspection
    session["dataset_context"] = dataset_context
    return True

def clear_dataset_from_session(session_id: str) -> bool:
    session = SESSIONS.get(session_id)
    if not session:
        return False
    session["dataset_inspection"] = None
    session["dataset_context"] = None
    return True

def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    return SESSIONS.get(session_id)

