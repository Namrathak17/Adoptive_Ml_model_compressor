import io
import os
import sys
import json
import asyncio
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import httpx
import numpy as np
from PIL import Image
import onnxruntime as ort
from backend.app.main import app


def _create_synthetic_plant_dataset_zip(dest_zip: Path, classes: list, images_per_class: int = 4, real_model_zip: Path = None):
    """Creates a labelled image-folder dataset ZIP using real sample_leaf.jpg when available."""
    rng = np.random.default_rng(42)
    real_leaf_bytes = None
    if real_model_zip and real_model_zip.exists():
        try:
            with zipfile.ZipFile(real_model_zip, "r") as mz:
                if "sample_leaf.jpg" in mz.namelist():
                    real_leaf_bytes = mz.read("sample_leaf.jpg")
        except Exception:
            pass

    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for cls_idx, cls_name in enumerate(classes):
            for img_i in range(images_per_class):
                if real_leaf_bytes and "Potato___Early_blight" in cls_name:
                    zf.writestr(f"plant_val_dataset/{cls_name}/leaf_{img_i}.jpg", real_leaf_bytes)
                else:
                    arr = np.zeros((224, 224, 3), dtype=np.uint8)
                    arr[:, :, 0] = (cls_idx * 45 + rng.integers(0, 30)) % 255
                    arr[:, :, 1] = (120 + cls_idx * 25 + rng.integers(0, 30)) % 255
                    arr[:, :, 2] = (cls_idx * 15 + rng.integers(0, 30)) % 255
                    buf = io.BytesIO()
                    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG")
                    zf.writestr(f"plant_val_dataset/{cls_name}/leaf_{img_i}.jpg", buf.getvalue())


def _create_temp_model_zip(dest_zip: Path):
    """Uses CropDiseaseML_EdgePlantAI.zip if available, otherwise packages verify_artifacts ONNX."""
    real_zip = ROOT / "backend" / "storage" / "uploads" / "20ae98fa-223" / "CropDiseaseML_EdgePlantAI.zip"
    if real_zip.exists():
        return real_zip, [
            "Pepper__bell___Bacterial_spot",
            "Potato___Early_blight",
            "Tomato_healthy",
        ]

    onnx_src = ROOT / "backend" / "tests" / "verify_artifacts" / "mobilenetv3_small_orig.onnx"
    assert onnx_src.exists(), "Test ONNX artifact not found."
    classes = [f"CropClass_{i}" for i in range(15)]
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(onnx_src, arcname="models/original_model.onnx")
        zf.writestr("config/class_names.json", json.dumps(classes))
        zf.writestr(
            "config/model_config.json",
            json.dumps({
                "architecture": "MobileNetV3-Small",
                "num_classes": 15,
                "preprocessing": {
                    "resize": [224, 224],
                    "color_mode": "RGB",
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                },
            }),
        )
    return dest_zip, classes[:3]


async def run_upgrade_tests():
    print("=" * 72)
    print("EDGEPLANTAI ADAPTIVE UPGRADE - FULL API & WORKFLOW TEST")
    print("=" * 72)

    work_dir = ROOT / "backend" / "tests" / "adaptive_e2e_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    model_zip, dataset_classes = _create_temp_model_zip(work_dir / "test_model.zip")
    dataset_zip = work_dir / "plant_dataset.zip"
    if "Potato___Early_blight" in dataset_classes:
        dataset_classes = ["Potato___Early_blight"]
    _create_synthetic_plant_dataset_zip(dataset_zip, dataset_classes, images_per_class=6, real_model_zip=model_zip)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Upload Original Model ZIP
        with open(model_zip, "rb") as f:
            res = await client.post("/api/upload", files={"file": (model_zip.name, f, "application/zip")})
        assert res.status_code == 200, f"Model upload failed: {res.text}"
        insp = res.json()
        sid = insp["session_id"]
        print(f"[1] Model Uploaded: {insp['filename']} ({insp['architecture']}), classes={insp['num_classes']}, session={sid}")
        assert insp["num_classes"] >= 3
        assert "preprocessing_config" in insp

        # 2. Test Compression WITHOUT Dataset first -> Must report Unverified Accuracy cleanly
        res = await client.post("/api/compress", json={
            "session_id": sid,
            "mode": "manual",
            "level": "light_30",
            "accuracy_target": 95.0,
        })
        assert res.status_code == 200
        for _ in range(40):
            await asyncio.sleep(0.5)
            p = (await client.get(f"/api/compress/{sid}/progress")).json()
            if p.get("is_complete") or p.get("is_error"):
                break
        assert p.get("is_complete"), f"Compression failed without dataset: {p}"
        unverified_res = (await client.get(f"/api/compress/{sid}/results")).json()
        print(f"[2] Manual 30% (No Dataset): reduction={unverified_res['actual_model_reduction_percentage']}%, verified={unverified_res['validation']['accuracy_verified']}, status='{unverified_res['validation']['validation_status']}'")
        assert unverified_res["validation"]["accuracy_verified"] is False
        assert unverified_res["validation"]["original_accuracy"] is None
        assert unverified_res["validation"]["compressed_accuracy"] is None

        # 3. Upload Labelled Validation Dataset ZIP
        with open(dataset_zip, "rb") as f:
            ds_res = await client.post(
                f"/api/upload-dataset/{sid}",
                files={"file": ("plant_dataset.zip", f, "application/zip")}
            )
        assert ds_res.status_code == 200, f"Dataset upload failed: {ds_res.text}"
        ds_info = ds_res.json()
        print(
            f"[3] Dataset Uploaded: total={ds_info['total_images']} images, classes={ds_info['num_classes_detected']}, "
            f"match={ds_info['classes_match_status']}, test={ds_info['test_samples_count']}, calib={ds_info['calibration_samples_count']}"
        )
        assert ds_info["test_samples_count"] > 0
        assert ds_info["classes_match_status"] in {"exact_match", "partial_match"}

        # 4. Mode A: Live Adaptive Strategy Analysis
        adapt_req = {
            "available_ram_gb": 2.0,
            "available_storage_gb": 1.0,
            "processor_type": "CPU",
            "target_device": "Low-end",
            "max_compressed_size_mb": 3.5,
            "min_accuracy": 85.0,
            "priority": "Balanced",
        }
        plan_res = await client.post("/api/analyze-adaptive", json={"session_id": sid, "device_requirements": adapt_req})
        assert plan_res.status_code == 200, f"Adaptive analyze failed: {plan_res.text}"
        plan = plan_res.json()
        print(f"[4] Adaptive Analysis: level={plan['recommended_level']}, precision={plan['recommended_precision']}, budget={plan['effective_size_budget_mb']}MB, exp_mem={plan['expected_memory_consumption_mb']}MB")

        # 5. Mode A: Run Automatic Adaptive Compression with Dataset Verification
        comp_res = await client.post("/api/compress", json={
            "session_id": sid,
            "mode": "auto",
            "level": "auto",
            "accuracy_target": 85.0,
            "device_requirements": adapt_req,
        })
        assert comp_res.status_code == 200
        for _ in range(60):
            await asyncio.sleep(0.5)
            p = (await client.get(f"/api/compress/{sid}/progress")).json()
            if p.get("is_complete") or p.get("is_error"):
                break
        assert p.get("is_complete"), f"Adaptive compression failed: {p}"

        auto_result = (await client.get(f"/api/compress/{sid}/results")).json()
        val = auto_result["validation"]
        print(
            f"[5] Adaptive Mode Result: mode={auto_result['compression_mode']}, profile={auto_result['best_configuration_selected']}, "
            f"reduction={auto_result['actual_model_reduction_percentage']}%, "
            f"orig_acc={val['original_accuracy']}%, comp_acc={val['compressed_accuracy']}%, "
            f"diff={val['accuracy_difference']}pp, F1={val['macro_f1']}%, mem={val['original_memory_mb']}->{val['compressed_memory_mb']}MB"
        )
        assert auto_result["compression_mode"] == "auto"
        assert val["accuracy_verified"] is True
        assert val["original_accuracy"] is not None
        assert val["compressed_accuracy"] is not None
        assert val["confusion_matrix"] is not None
        assert val["per_class_metrics"] is not None
        assert val["original_memory_mb"] is not None and val["compressed_memory_mb"] is not None

        # 6. Verify Downloadable ZIP Structure & Independent Loadability
        dl = await client.get(f"/api/download/{sid}")
        assert dl.status_code == 200
        out_zip_path = work_dir / "downloaded_compressed.zip"
        out_zip_path.write_bytes(dl.content)
        with zipfile.ZipFile(out_zip_path, "r") as zf:
            names = set(zf.namelist())
            print(f"[6] Download ZIP entries ({len(names)}): {sorted(list(names))[:12]}")
            assert "io_specs.json" in names
            assert "preprocessing_config.json" in names
            assert "compression_config.json" in names
            assert "model_metadata.json" in names
            assert ("compression_report.json" in names or "edgeplantai_validation_report.json" in names)
            assert any(n.endswith(".onnx") for n in names)

            onnx_entry = next(n for n in names if n.endswith(".onnx"))
            extracted_onnx = work_dir / "verify_loaded.onnx"
            extracted_onnx.write_bytes(zf.read(onnx_entry))
            sess = ort.InferenceSession(str(extracted_onnx), providers=["CPUExecutionProvider"])
            assert len(sess.get_inputs()) >= 1
            print(f"    Independent ONNX load check passed for {onnx_entry}")

    print("\nALL ADAPTIVE UPGRADE E2E TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(run_upgrade_tests())
