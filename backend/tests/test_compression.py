import sys
import unittest
from pathlib import Path
import numpy as np

# Ensure root directory is on PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.core.config import SAMPLES_DIR, UPLOADS_DIR, PROCESSED_DIR
from backend.app.core.security import validate_and_extract_zip
from backend.app.engine.inspector import inspect_extracted_directory
from backend.app.engine.pipeline import run_compression_pipeline

class TestModelCompressionPipeline(unittest.TestCase):
    def test_01_resnet18_onnx_balanced(self):
        print("\n--- Testing ResNet-18 ONNX Balanced (40% Target) ---")
        zip_path = SAMPLES_DIR / "resnet18_onnx.zip"
        self.assertTrue(zip_path.exists(), "Sample resnet18_onnx.zip must exist.")

        session_id = "test_res_bal"
        session_dir = UPLOADS_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        extract_dir = session_dir / "extracted"

        validate_and_extract_zip(zip_path, extract_dir)
        inspection, internal_ctx = inspect_extracted_directory(session_id, extract_dir, zip_path)

        self.assertEqual(inspection.framework, "onnx")
        self.assertGreater(inspection.original_model_size_bytes, 0)
        print(f"Original model size: {inspection.original_model_size_mb} MB")

        res = run_compression_pipeline(
            session_id=session_id,
            level="balanced",
            internal_context=internal_ctx,
            original_zip_path=zip_path,
            original_model_size_bytes=inspection.original_model_size_bytes
        )

        print(f"Compressed size: {res.compressed_model_size_mb} MB")
        print(f"Actual model reduction: {res.actual_model_reduction_percentage}%")
        print(f"Validation: loaded={res.validation.model_loaded_successfully}, specs={res.validation.input_specs_preserved}")
        self.assertTrue(res.validation.model_loaded_successfully)
        self.assertTrue(res.validation.valid_numerical_values)
        self.assertGreater(res.actual_model_reduction_percentage, 20.0)

    def test_02_resnet18_onnx_aggressive(self):
        print("\n--- Testing ResNet-18 ONNX Aggressive (70% Target) ---")
        zip_path = SAMPLES_DIR / "resnet18_onnx.zip"
        session_id = "test_res_agg"
        session_dir = UPLOADS_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        extract_dir = session_dir / "extracted"

        validate_and_extract_zip(zip_path, extract_dir)
        inspection, internal_ctx = inspect_extracted_directory(session_id, extract_dir, zip_path)

        res = run_compression_pipeline(
            session_id=session_id,
            level="aggressive",
            internal_context=internal_ctx,
            original_zip_path=zip_path,
            original_model_size_bytes=inspection.original_model_size_bytes
        )

        print(f"Aggressive compressed size: {res.compressed_model_size_mb} MB")
        print(f"Actual model reduction: {res.actual_model_reduction_percentage}%")
        self.assertTrue(res.validation.model_loaded_successfully)
        self.assertGreater(res.actual_model_reduction_percentage, 45.0)

    def test_03_mobilenet_pytorch_balanced(self):
        print("\n--- Testing MobileNet-V2 PyTorch Balanced ---")
        zip_path = SAMPLES_DIR / "mobilenet_pytorch.zip"
        session_id = "test_mob_bal"
        session_dir = UPLOADS_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        extract_dir = session_dir / "extracted"

        validate_and_extract_zip(zip_path, extract_dir)
        inspection, internal_ctx = inspect_extracted_directory(session_id, extract_dir, zip_path)

        res = run_compression_pipeline(
            session_id=session_id,
            level="balanced",
            internal_context=internal_ctx,
            original_zip_path=zip_path,
            original_model_size_bytes=inspection.original_model_size_bytes
        )

        print(f"MobileNet PyTorch actual reduction: {res.actual_model_reduction_percentage}%")
        self.assertTrue(res.validation.model_loaded_successfully)
        self.assertGreater(res.actual_model_reduction_percentage, 30.0)

    def test_04_calibrated_onnx_with_accuracy(self):
        print("\n--- Testing Calibrated Vision ONNX with Validation Accuracy ---")
        zip_path = SAMPLES_DIR / "calibrated_vision_onnx.zip"
        session_id = "test_calib_onnx"
        session_dir = UPLOADS_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        extract_dir = session_dir / "extracted"

        validate_and_extract_zip(zip_path, extract_dir)
        inspection, internal_ctx = inspect_extracted_directory(session_id, extract_dir, zip_path)

        self.assertTrue(inspection.has_calibration_data)
        self.assertTrue(inspection.has_validation_data)

        res = run_compression_pipeline(
            session_id=session_id,
            level="aggressive",
            internal_context=internal_ctx,
            original_zip_path=zip_path,
            original_model_size_bytes=inspection.original_model_size_bytes
        )

        print(f"Static quantized reduction: {res.actual_model_reduction_percentage}%")
        print(f"Original Accuracy: {res.validation.original_accuracy}%")
        print(f"Compressed Accuracy: {res.validation.compressed_accuracy}%")
        print(f"Accuracy Diff: {res.validation.accuracy_difference}%")
        self.assertIsNotNone(res.validation.original_accuracy)

    def test_05_teacher_student_distillation(self):
        print("\n--- Testing Teacher-Student Knowledge Distillation Pipeline ---")
        zip_path = SAMPLES_DIR / "teacher_distillation_pytorch.zip"
        session_id = "test_distil_py"
        session_dir = UPLOADS_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        extract_dir = session_dir / "extracted"

        validate_and_extract_zip(zip_path, extract_dir)
        inspection, internal_ctx = inspect_extracted_directory(session_id, extract_dir, zip_path)
        self.assertTrue(inspection.has_training_data)

        res = run_compression_pipeline(
            session_id=session_id,
            level="aggressive",
            internal_context=internal_ctx,
            original_zip_path=zip_path,
            original_model_size_bytes=inspection.original_model_size_bytes
        )

        print(f"Distillation result model reduction: {res.actual_model_reduction_percentage}%")
        technique_names = [t.name for t in res.techniques_applied]
        print(f"Techniques applied: {technique_names}")
        self.assertTrue(res.validation.model_loaded_successfully)
        self.assertIn("INT8 Dynamic Quantization", technique_names)


if __name__ == "__main__":
    unittest.main()
