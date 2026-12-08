import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
PROCESSED_DIR = STORAGE_DIR / "processed"
SAMPLES_DIR = BASE_DIR.parent / "sample_generator" / "samples"

for d in [STORAGE_DIR, UPLOADS_DIR, PROCESSED_DIR, SAMPLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Security Limits
MAX_UPLOAD_SIZE_BYTES = 250 * 1024 * 1024  # 250 MB
MAX_DATASET_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB
MAX_UNCOMPRESSED_SIZE_BYTES = 1024 * 1024 * 1024  # 1 GB (ZIP bomb defense)
MAX_FILE_COUNT = 500
MAX_DATASET_FILE_COUNT = 15000
MAX_COMPRESSION_RATIO = 100.0
ALLOWED_EXTENSIONS = {".zip", ".onnx", ".pth", ".pt"}
ALLOWED_MODEL_EXTENSIONS = {".onnx", ".pt", ".pth"}
ALLOWED_COMPANION_EXTENSIONS = {".json", ".txt", ".py", ".yaml", ".yml", ".data"}

# Safe imports allowed in model definitions if AST validated
ALLOWED_PYTORCH_MODULES = {
    "torch", "torch.nn", "torch.nn.functional", "math", "collections", "typing"
}

