"""
EdgePlantAI – Model Compression Studio
Unified Launcher Script
Starts the FastAPI backend and serves the compiled React frontend application.
"""
import sys
import os
from pathlib import Path

# Ensure immediate console output flushing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import uvicorn

BASE_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    print("=" * 70)
    print("  EdgePlantAI – Model Compression Studio")
    print("  Intelligent ML Model Compression Platform")
    print("=" * 70)
    print("  Serving Application at: http://localhost:8000")
    print("  Backend API Docs at:    http://localhost:8000/docs")
    print("=" * 70)
    
    # Run uvicorn server
    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )

