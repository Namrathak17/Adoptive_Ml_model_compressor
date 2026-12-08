import io
import os
import sys
import json
import pickle
import asyncio
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import httpx
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small
import onnxruntime as ort
from PIL import Image
from backend.app.main import app
from backend.app.core.security import audit_pytorch_pickle_safety


class _EvilPayload:
    def __reduce__(self):
        return (os.system, ("echo hacked",))


def _make_dataset_zip(dest: Path, classes: list):
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, cls in enumerate(classes):
            for i in range(4):
                arr = np.full((224, 224, 3), fill_value=(40 + idx * 60) % 255, dtype=np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG")
                zf.writestr(f"val_ds/{cls}/img_{i}.jpg", buf.getvalue())


async def run_multiformat_tests():
    print("=" * 72)
    print("EDGEPLANTAI - MULTI-FORMAT (.ONNX / .PTH / .PT / SECURITY) TEST SUITE")
    print("=" * 72)

    work_dir = ROOT / "backend" / "tests" / "multiformat_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare test standalone .onnx, .pth (state_dict), .pt (TorchScript), and malicious pickle
    onnx_src = ROOT / "backend" / "tests" / "verify_artifacts" / "mobilenetv3_small_orig.onnx"
    if not onnx_src.exists():
        m_tmp = mobilenet_v3_small(weights=None)
        m_tmp.classifier[3] = nn.Linear(m_tmp.classifier[3].in_features, 5)
        m_tmp.eval()
        torch.onnx.export(m_tmp, torch.randn(1, 3, 224, 224), str(onnx_src), input_names=["input"], output_names=["output"], opset_version=17)

    # Standalone PyTorch state_dict (.pth)
    m_pt = mobilenet_v3_small(weights=None)
    m_pt.classifier[3] = nn.Linear(m_pt.classifier[3].in_features, 5)
    m_pt.eval()
    sd_pth = work_dir / "standalone_mobilenet_sd.pth"
    torch.save(m_pt.state_dict(), str(sd_pth))

    # Standalone TorchScript (.pt)
    ts_pt = work_dir / "standalone_traced.pt"
    traced = torch.jit.trace(m_pt, torch.randn(1, 3, 224, 224))
    torch.jit.save(traced, str(ts_pt))

    # Security audit check on malicious pickle
    evil_pkl = work_dir / "evil_payload.pth"
    with open(evil_pkl, "wb") as ef:
        pickle.dump(_EvilPayload(), ef)
    is_safe, safety_msg = audit_pytorch_pickle_safety(evil_pkl)
    print(f"[Security] Malicious pickle blocked: safe={is_safe} ({safety_msg})")
    assert is_safe is False

    ds_zip = work_dir / "general_val_ds.zip"
    classes = ["Class_A", "Class_B", "Class_C", "Class_D", "Class_E"]
    _make_dataset_zip(ds_zip, classes)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # -----------------------------------------------------------------
        # TEST A: Direct Standalone .onnx Upload (No ZIP required!)
        # -----------------------------------------------------------------
        with open(onnx_src, "rb") as f:
            r = await client.post("/api/upload", files={"file": (onnx_src.name, f, "application/octet-stream")})
        assert r.status_code == 200, f"Direct ONNX upload failed: {r.text}"
        insp_onnx = r.json()
        sid_onnx = insp_onnx["session_id"]
        print(
            f"[A1] Direct ONNX Uploaded: {insp_onnx['filename']} | format={insp_onnx['detected_format']} | "
            f"upload_type={insp_onnx['upload_type']} | opset={insp_onnx['opset_version']} | quant_detected={insp_onnx['existing_quantization_detected']}"
        )
        assert insp_onnx["upload_type"] == "onnx"
        assert insp_onnx["framework"] == "onnx"
        assert len(insp_onnx["operators_summary"]) > 0
        assert insp_onnx["existing_quantization_detected"] is False

        # Compress direct ONNX (Manual 50% Moderate)
        r = await client.post("/api/compress", json={"session_id": sid_onnx, "mode": "manual", "level": "moderate_50"})
        assert r.status_code == 200
        for _ in range(40):
            await asyncio.sleep(0.4)
            p = (await client.get(f"/api/compress/{sid_onnx}/progress")).json()
            if p.get("is_complete") or p.get("is_error"):
                break
        assert p.get("is_complete"), f"Direct ONNX compression failed: {p}"
        res_onnx = (await client.get(f"/api/compress/{sid_onnx}/results")).json()
        print(f"[A2] Direct ONNX Compressed: reduction={res_onnx['actual_model_reduction_percentage']}%, precision={res_onnx['compressed_precision']}")
        assert res_onnx["actual_model_reduction_percentage"] > 40.0

        # Verify output ZIP contains functional .onnx
        dl_onnx = await client.get(f"/api/download/{sid_onnx}")
        assert dl_onnx.status_code == 200
        out_zip_a = work_dir / "out_onnx.zip"
        out_zip_a.write_bytes(dl_onnx.content)
        with zipfile.ZipFile(out_zip_a, "r") as zf:
            names_a = zf.namelist()
            onnx_entry = next(n for n in names_a if n.endswith(".onnx"))
            tmp_o = work_dir / "check_a.onnx"
            tmp_o.write_bytes(zf.read(onnx_entry))
            sess = ort.InferenceSession(str(tmp_o), providers=["CPUExecutionProvider"])
            out = sess.run(None, {sess.get_inputs()[0].name: np.random.randn(1, 3, 224, 224).astype(np.float32)})
            assert out[0].shape[-1] >= 2
        print(f"[A3] Output ZIP ONNX load & inference check passed ({onnx_entry})")

        # Test Re-uploading an already FP16-quantized ONNX model -> must detect existing quantization!
        with open(tmp_o, "rb") as f:
            rq = await client.post("/api/upload", files={"file": ("already_fp16.onnx", f, "application/octet-stream")})
        assert rq.status_code == 200
        insp_q = rq.json()
        print(f"[A4] Pre-quantized ONNX detected: quant={insp_q['existing_quantization_detected']} ({insp_q['existing_quantization_details']})")
        assert insp_q["existing_quantization_detected"] is True

        # -----------------------------------------------------------------
        # TEST B: Direct Standalone .pth (state_dict) + Architecture Preset + Companion Config + ONNX Export
        # -----------------------------------------------------------------
        with open(sd_pth, "rb") as f:
            rp = await client.post("/api/upload", files={"file": (sd_pth.name, f, "application/octet-stream")})
        assert rp.status_code == 200, f"Direct PyTorch upload failed: {rp.text}"
        insp_pt = rp.json()
        sid_pt = insp_pt["session_id"]
        print(
            f"[B1] Direct .pth Uploaded: type={insp_pt['pytorch_artifact_type']} | req_arch={insp_pt['requires_architecture']} | "
            f"suggested={insp_pt['suggested_architecture_preset']}"
        )
        assert insp_pt["upload_type"] == "pytorch"
        assert insp_pt["pytorch_artifact_type"] == "state_dict_only"
        assert insp_pt["requires_architecture"] is True
        assert insp_pt["suggested_architecture_preset"] == "mobilenet_v3_small"

        # Bind suggested architecture preset
        rb = await client.post(
            f"/api/pytorch-architecture/{sid_pt}",
            json={"architecture_preset": "mobilenet_v3_small", "num_classes": 5}
        )
        assert rb.status_code == 200, f"Architecture bind failed: {rb.text}"
        insp_bound = rb.json()
        print(f"[B2] Architecture Bound: type={insp_bound['pytorch_artifact_type']} | req_arch={insp_bound['requires_architecture']} | arch={insp_bound['architecture']}")
        assert insp_bound["requires_architecture"] is False
        assert insp_bound["pytorch_artifact_type"] == "state_dict_with_arch"

        # Attach optional class_names.json via /api/upload-config/{sid}
        rc = await client.post(
            f"/api/upload-config/{sid_pt}",
            files={"file": ("class_names.json", json.dumps(classes).encode("utf-8"), "application/json")}
        )
        assert rc.status_code == 200
        assert rc.json()["class_names"] == classes

        # Attach validation dataset
        with open(ds_zip, "rb") as f:
            rds = await client.post(f"/api/upload-dataset/{sid_pt}", files={"file": ("general_val_ds.zip", f, "application/zip")})
        assert rds.status_code == 200, f"Dataset attach failed: {rds.text}"
        assert rds.json()["classes_match_status"] == "exact_match"

        # Compress PyTorch with Adaptive Mode + Optional ONNX Export
        rcmp = await client.post("/api/compress", json={
            "session_id": sid_pt,
            "mode": "auto",
            "level": "auto",
            "accuracy_target": 80.0,
            "device_requirements": {
                "available_ram_gb": 2.0,
                "available_storage_gb": 1.0,
                "processor_type": "CPU",
                "target_device": "Mid-range",
                "max_compressed_size_mb": 4.0,
                "min_accuracy": 0.0,
                "priority": "Balanced"
            },
            "export_onnx": True
        })
        assert rcmp.status_code == 200
        for _ in range(120):
            await asyncio.sleep(0.5)
            p = (await client.get(f"/api/compress/{sid_pt}/progress")).json()
            if p.get("is_complete") or p.get("is_error"):
                break
        assert p.get("is_complete"), f"PyTorch adaptive compression failed: {p}"
        res_pt = (await client.get(f"/api/compress/{sid_pt}/results")).json()
        print(
            f"[B3] PyTorch Compressed: reduction={res_pt['actual_model_reduction_percentage']}%, "
            f"verified={res_pt['validation']['accuracy_verified']}, onnx_export={res_pt['exported_onnx_filename']}"
        )
        assert res_pt["validation"]["accuracy_verified"] is True
        assert res_pt["exported_onnx_filename"] is not None

        dl_pt = await client.get(f"/api/download/{sid_pt}")
        out_zip_b = work_dir / "out_pt.zip"
        out_zip_b.write_bytes(dl_pt.content)
        with zipfile.ZipFile(out_zip_b, "r") as zf:
            names_b = zf.namelist()
            print(f"[B4] PyTorch ZIP contents: {names_b}")
            assert any(n.endswith(".pth") for n in names_b)
            assert res_pt["exported_onnx_filename"] in names_b

        # -----------------------------------------------------------------
        # TEST C: Direct TorchScript (.pt) Upload
        # -----------------------------------------------------------------
        with open(ts_pt, "rb") as f:
            rt = await client.post("/api/upload", files={"file": (ts_pt.name, f, "application/octet-stream")})
        assert rt.status_code == 200, f"TorchScript upload failed: {rt.text}"
        insp_ts = rt.json()
        print(f"[C1] TorchScript Uploaded: type={insp_ts['pytorch_artifact_type']} | arch={insp_ts['architecture']}")
        assert insp_ts["pytorch_artifact_type"] == "torchscript"

    print("\nALL MULTI-FORMAT (.ONNX / .PTH / .PT / SECURITY) TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(run_multiformat_tests())
