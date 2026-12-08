import os
import sys
from pathlib import Path
import json
import zipfile
import shutil
import io
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.app.engine.pipeline import run_compression_pipeline

def test_pipeline():
    print("=" * 70)
    print("TESTING FULL PIPELINE END-TO-END WITH REAL ARTIFACTS")
    print("=" * 70)

    work_dir = Path("backend/tests/pipeline_e2e_workspace")
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Package a test ZIP model archive
    test_zip = work_dir / "test_input_model.zip"
    source_onnx = Path("backend/tests/verify_artifacts/mobilenetv3_small_orig.onnx")
    assert source_onnx.exists(), "Source ONNX model does not exist from previous step!"

    with zipfile.ZipFile(test_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(source_onnx, arcname="models/original_model.onnx")
        calib_arr = np.random.randn(8, 3, 224, 224).astype(np.float32)
        calib_bytes = io.BytesIO()
        np.save(calib_bytes, calib_arr)
        zf.writestr("models/calib_data.npy", calib_bytes.getvalue())
        class_names = [f"Class_{i}" for i in range(15)]
        zf.writestr("config/class_names.json", json.dumps(class_names))
        zf.writestr("README.md", "# Sample Model Archive")

    orig_zip_size = os.path.getsize(test_zip)
    print(f"Original Input ZIP Size: {orig_zip_size / (1024*1024):.3f} MB ({orig_zip_size} bytes)")

    # 2. Extract into extract_dir
    extract_dir = work_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(test_zip, "r") as zf:
        zf.extractall(extract_dir)

    model_path = extract_dir / "models" / "original_model.onnx"
    orig_model_size_bytes = os.path.getsize(model_path)

    internal_context = {
        "model_path": str(model_path),
        "extract_dir": str(extract_dir),
        "framework": "onnx",
        "inputs": [{"name": "input", "shape": [1, 3, 224, 224], "dtype": "float32"}],
        "outputs": [{"name": "output", "shape": [1, 15], "dtype": "float32"}]
    }

    # 3. Run Pipeline in Aggressive Mode (targeting ~70% reduction)
    result = run_compression_pipeline(
        session_id="test_session_e2e_001",
        level="aggressive",
        internal_context=internal_context,
        original_zip_path=test_zip,
        original_model_size_bytes=orig_model_size_bytes,
        accuracy_target=95.0
    )

    print("\n--- Pipeline Execution Result ---")
    print(f"Status: {result.status}")
    print(f"Best Configuration: {result.best_configuration_selected}")
    print(f"Original Model Size: {result.original_model_size_mb} MB ({result.original_model_size_bytes} bytes)")
    print(f"Compressed Model Size: {result.compressed_model_size_mb} MB ({result.compressed_model_size_bytes} bytes)")
    print(f"Actual Model Reduction: {result.actual_model_reduction_percentage}%")
    print(f"Actual Size Reduction MB: {result.size_reduction_mb} MB")
    print(f"Compression Ratio: {result.compression_ratio}x")
    print(f"Original ZIP Size: {result.original_zip_size_mb} MB")
    print(f"Compressed ZIP Size: {result.compressed_zip_size_mb} MB")
    print(f"Actual ZIP Reduction: {result.actual_zip_reduction_percentage}%")
    print(f"Accuracy Retention: {result.accuracy_retention}%")
    print(f"Meets Target: {result.meets_accuracy_target}")

    # Assertions for REAL COMPRESSION
    assert result.compressed_model_size_bytes < result.original_model_size_bytes, "Compressed model size must be smaller than original!"
    assert result.actual_model_reduction_percentage > 45.0, f"Expected > 45% reduction, got {result.actual_model_reduction_percentage}%"
    assert result.compressed_zip_size_bytes < result.original_zip_size_bytes, "Compressed ZIP must be smaller than original ZIP!"
    assert result.actual_zip_reduction_percentage > 40.0, f"Expected > 40% ZIP reduction, got {result.actual_zip_reduction_percentage}%"
    assert result.compression_ratio > 1.5, f"Expected compression ratio > 1.5x, got {result.compression_ratio}x"

    # 4. Check inside the created downloadable ZIP
    proc_zip = Path(f"backend/storage/processed/test_session_e2e_001/compressed_test_session_e2e_001.zip")
    assert proc_zip.exists(), "Downloadable compressed ZIP was not created!"
    with zipfile.ZipFile(proc_zip, "r") as z:
        names = z.namelist()
        print(f"\nFiles in Downloadable Package: {names}")
        # Verify model is NOT duplicated at root
        assert names.count("models/original_model.onnx") == 1
        assert "original_model.onnx" not in names, "Model should NOT be duplicated at root!"

    print("\n" + "=" * 70)
    print("PIPELINE END-TO-END COMPRESSION TEST PASSED PERFECTLY!")
    print("=" * 70)

if __name__ == "__main__":
    test_pipeline()
