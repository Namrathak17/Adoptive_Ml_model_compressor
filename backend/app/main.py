from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from backend.app.api.upload import router as upload_router
from backend.app.api.compress import router as compress_router
from backend.app.api.download import router as download_router
from backend.app.api.samples import router as samples_router

app = FastAPI(
    title="EdgePlantAI – ML Model Compression Studio",
    description="Intelligent Machine Learning Model Compression Platform implementing Pruning, Quantization, Knowledge Distillation, and ONNX Graph Optimization.",
    version="1.0.0"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(upload_router, prefix="/api", tags=["Upload & Inspection"])
app.include_router(compress_router, prefix="/api", tags=["Compression Engine"])
app.include_router(download_router, prefix="/api", tags=["Download"])
app.include_router(samples_router, prefix="/api", tags=["Sample Models"])

@app.get("/api/health")
async def health_check():
    return {
        "status": "online",
        "service": "EdgePlantAI Model Compression Studio",
        "version": "1.0.0"
    }

# Mount frontend build if available
frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

