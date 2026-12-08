import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import shutil
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small
import onnx
import onnxruntime as ort

from backend.app.techniques.quantization import (
    convert_onnx_to_fp16,
    quantize_onnx_int8,
    quantize_pytorch_fp16,
    quantize_pytorch_int8,
)
from backend.app.techniques.pruning import (
    apply_unstructured_pruning,
    apply_structured_pruning
)

def run_tests():
    test_dir = Path("backend/tests/verify_artifacts")
    try:
        if test_dir.exists():
            shutil.rmtree(test_dir, ignore_errors=True)
    except Exception:
        pass
    test_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("EDGEPLANTAI - REAL MODEL COMPRESSION VERIFICATION SUITE")
    print("=" * 70)

    # 1. SETUP: Create a real trained MobileNetV3-Small model
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 15)
    model.eval()

    orig_pth = test_dir / "mobilenetv3_small_orig.pth"
    torch.save(model, str(orig_pth))
    orig_pth_size = os.path.getsize(orig_pth)
    orig_pth_mb = orig_pth_size / (1024 * 1024)
    print(f"\n[1] Original PyTorch MobileNetV3-Small Size: {orig_pth_mb:.3f} MB ({orig_pth_size} bytes)")

    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        orig_out = model(dummy_input)
    orig_pred = int(orig_out.argmax(dim=-1).item())
    print(f"    Original Model Prediction Class: {orig_pred}")

    # 2. TEST FP16 QUANTIZATION (PyTorch)
    fp16_pth = test_dir / "mobilenetv3_small_fp16.pth"
    quantize_pytorch_fp16(model, fp16_pth)
    fp16_size = os.path.getsize(fp16_pth)
    fp16_mb = fp16_size / (1024 * 1024)
    fp16_reduction = ((orig_pth_size - fp16_size) / orig_pth_size) * 100.0
    fp16_ratio = orig_pth_size / fp16_size

    print(f"\n[2] FP16 Quantized PyTorch Model:")
    print(f"    Saved File: {fp16_pth.name}")
    print(f"    FP16 Size : {fp16_mb:.3f} MB ({fp16_size} bytes)")
    print(f"    Actual Size Reduction : {fp16_reduction:.2f}% (Reduction in MB: {(orig_pth_size - fp16_size)/(1024*1024):.3f} MB)")
    print(f"    Compression Ratio     : {fp16_ratio:.2f}x")
    assert fp16_size < orig_pth_size, "FP16 model must be genuinely smaller than original!"
    assert fp16_reduction >= 45.0, f"Expected ~50% reduction for FP16, got {fp16_reduction:.2f}%"

    # Verify FP16 Inference
    loaded_fp16 = torch.load(str(fp16_pth), map_location="cpu", weights_only=False)
    loaded_fp16.eval()
    with torch.no_grad():
        fp16_out = loaded_fp16(dummy_input.half())
    fp16_pred = int(fp16_out.argmax(dim=-1).item())
    cos_sim = float(torch.nn.functional.cosine_similarity(orig_out.float(), fp16_out.float()).item())
    print(f"    FP16 Model Prediction Class: {fp16_pred} (Matches original: {fp16_pred == orig_pred})")
    print(f"    Cosine Output Similarity   : {cos_sim:.5f}")
    assert cos_sim > 0.99, f"FP16 output diverged significantly (cosine sim: {cos_sim})"

    # 3. TEST INT8 DYNAMIC QUANTIZATION (PyTorch)
    int8_pth = test_dir / "mobilenetv3_small_int8.pth"
    quantize_pytorch_int8(model, int8_pth)
    int8_size = os.path.getsize(int8_pth)
    int8_mb = int8_size / (1024 * 1024)
    int8_reduction = ((orig_pth_size - int8_size) / orig_pth_size) * 100.0
    int8_ratio = orig_pth_size / int8_size

    print(f"\n[3] INT8 Dynamic Quantized PyTorch Model:")
    print(f"    Saved File: {int8_pth.name}")
    print(f"    INT8 Size : {int8_mb:.3f} MB ({int8_size} bytes)")
    print(f"    Actual Size Reduction : {int8_reduction:.2f}% (Reduction in MB: {(orig_pth_size - int8_size)/(1024*1024):.3f} MB)")
    print(f"    Compression Ratio     : {int8_ratio:.2f}x")
    assert int8_size < orig_pth_size, "INT8 model must be genuinely smaller than original!"

    # Verify INT8 Inference
    loaded_int8 = torch.load(str(int8_pth), map_location="cpu", weights_only=False)
    loaded_int8.eval()
    with torch.no_grad():
        int8_out = loaded_int8(dummy_input.float())
    int8_pred = int(int8_out.argmax(dim=-1).item())
    print(f"    INT8 Model Prediction Class: {int8_pred} (Matches original: {int8_pred == orig_pred})")

    # 4. TEST PRUNING FILE SIZE HONESTY
    pruned_model, prune_stats = apply_unstructured_pruning(model, amount=0.30)
    pruned_pth = test_dir / "mobilenetv3_small_pruned_dense.pth"
    torch.save(pruned_model, str(pruned_pth))
    pruned_size = os.path.getsize(pruned_pth)
    prune_reduction = ((orig_pth_size - pruned_size) / orig_pth_size) * 100.0
    print(f"\n[4] Unstructured Pruning (Dense Storage):")
    print(f"    Sparsity Achieved     : {prune_stats['achieved_sparsity_percentage']}%")
    print(f"    Actual Disk Size      : {pruned_size / (1024*1024):.3f} MB")
    print(f"    Actual Size Reduction : {prune_reduction:.2f}% (Honest physical measurement)")

    # 5. TEST ONNX EXPORT & QUANTIZATION
    orig_onnx = test_dir / "mobilenetv3_small_orig.onnx"
    try:
        torch.onnx.export(
            model,
            dummy_input,
            str(orig_onnx),
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            dynamo=False
        )
    except Exception:
        torch.onnx.export(
            model,
            dummy_input,
            str(orig_onnx),
            input_names=["input"],
            output_names=["output"],
            opset_version=17
        )
    orig_onnx_size = os.path.getsize(orig_onnx)
    print(f"\n[5] Original ONNX Model Size: {orig_onnx_size / (1024*1024):.3f} MB ({orig_onnx_size} bytes)")

    # ONNX FP16
    onnx_fp16 = test_dir / "mobilenetv3_small_fp16.onnx"
    convert_onnx_to_fp16(orig_onnx, onnx_fp16)
    onnx_fp16_size = os.path.getsize(onnx_fp16)
    onnx_fp16_reduction = ((orig_onnx_size - onnx_fp16_size) / orig_onnx_size) * 100.0
    print(f"    ONNX FP16 Saved Size   : {onnx_fp16_size / (1024*1024):.3f} MB")
    print(f"    ONNX FP16 Reduction    : {onnx_fp16_reduction:.2f}% (Ratio: {orig_onnx_size/onnx_fp16_size:.2f}x)")
    assert onnx_fp16_size < orig_onnx_size, "ONNX FP16 must be smaller than original ONNX!"

    # ONNX INT8 Dynamic (Selective linear layers without calibration to avoid Conv distortion)
    onnx_int8 = test_dir / "mobilenetv3_small_int8.onnx"
    quantize_onnx_int8(orig_onnx, onnx_int8)
    onnx_int8_size = os.path.getsize(onnx_int8)
    onnx_int8_reduction = ((orig_onnx_size - onnx_int8_size) / orig_onnx_size) * 100.0
    print(f"    ONNX INT8 Saved Size   : {onnx_int8_size / (1024*1024):.3f} MB")
    print(f"    ONNX INT8 Reduction    : {onnx_int8_reduction:.2f}% (Ratio: {orig_onnx_size/onnx_int8_size:.2f}x)")
    assert onnx_int8_size < orig_onnx_size, "ONNX INT8 must be smaller than original ONNX!"
    assert onnx_int8_reduction >= 25.0, f"Expected >= 25% reduction for uncalibrated selective INT8, got {onnx_int8_reduction:.2f}%"

    # ONNX Static INT8 with Calibration
    calib_arr = np.random.randn(8, 3, 224, 224).astype(np.float32)
    calib_file = test_dir / "calib.npy"
    np.save(str(calib_file), calib_arr)
    onnx_static = test_dir / "mobilenetv3_small_static_int8.onnx"
    quantize_onnx_int8(orig_onnx, onnx_static, calibration_path=calib_file, input_name="input", input_shape=[1, 3, 224, 224])
    static_size = os.path.getsize(onnx_static)
    static_reduction = ((orig_onnx_size - static_size) / orig_onnx_size) * 100.0
    print(f"    ONNX Static INT8 (Calibrated) Size: {static_size / (1024*1024):.3f} MB, Reduction: {static_reduction:.2f}%")
    assert static_reduction >= 60.0, f"Expected >= 60% reduction for calibrated static INT8, got {static_reduction:.2f}%"

    # Verify ONNX INT8 Inference
    sess = ort.InferenceSession(str(onnx_int8), providers=['CPUExecutionProvider'])
    ort_out = sess.run(None, {"input": dummy_input.numpy()})[0]
    ort_pred = int(ort_out.argmax(axis=-1)[0])
    print(f"    ONNX INT8 Prediction Class : {ort_pred} (Matches original: {ort_pred == orig_pred})")

    print("\n" + "=" * 70)
    print("ALL REAL MODEL COMPRESSION VERIFICATIONS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
