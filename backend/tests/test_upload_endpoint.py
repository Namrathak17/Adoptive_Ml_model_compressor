import sys
import os
import io
import zipfile
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import httpx
from backend.app.main import app

async def run_upload_test():
    print("Testing multipart ZIP upload endpoint...")
    
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        sample_onnx_zip = ROOT / "sample_generator" / "samples" / "resnet18_onnx.zip"
        with zipfile.ZipFile(sample_onnx_zip, "r") as sz:
            onnx_bytes = sz.read("resnet_compact.onnx")
            zf.writestr("test_upload.onnx", onnx_bytes)
            zf.writestr("config.json", '{"input_shape": [1, 3, 32, 32], "output_shape": [1, 10]}')
    
    zip_bytes = zip_buffer.getvalue()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        files = {
            "file": ("test_model_archive.zip", zip_bytes, "application/zip")
        }
        res = await client.post("/api/upload", files=files)
        print("Upload Response Status:", res.status_code)
        assert res.status_code == 200, f"Expected 200 but got {res.status_code}: {res.text}"
        data = res.json()
        print("Inspection detected framework:", data.get("framework"))
        print("Detected architecture:", data.get("architecture"))
        print("Original model size (MB):", data.get("original_model_size_mb"))
        print("Supported techniques count:", len(data.get("supported_compression_techniques", [])))
        assert data.get("framework") == "onnx"
        assert data.get("session_id") is not None
        print("Upload endpoint test passed successfully!")

if __name__ == "__main__":
    asyncio.run(run_upload_test())
