from typing import Dict, Any, List, Optional
from backend.app.models.schemas import AdaptiveDeviceRequirements, AdaptiveAnalysisPlan


def analyze_adaptive_requirements(
    framework: str,
    original_model_size_mb: float,
    total_parameters: int,
    has_calibration: bool,
    has_training: bool,
    device_req: AdaptiveDeviceRequirements,
    has_dataset: bool = False,
) -> AdaptiveAnalysisPlan:
    """
    Intelligent Hardware & Model Analyzer for Mode A (Automatic Adaptive Compression).
    Analyzes model architecture metrics alongside the user's 7 device & target inputs
    to recommend optimal compression parameters, precision, pruning ratio, and memory targets.
    """
    rationale: List[str] = []

    storage_budget_mb = max(0.1, float(device_req.available_storage_gb) * 1024.0)
    user_max_mb = (
        float(device_req.max_compressed_size_mb)
        if device_req.max_compressed_size_mb and device_req.max_compressed_size_mb > 0
        else original_model_size_mb * 0.65
    )
    effective_budget_mb = min(storage_budget_mb, user_max_mb)
    if storage_budget_mb < user_max_mb:
        rationale.append(
            f"Available storage ({device_req.available_storage_gb} GB) is tighter than max model size; "
            f"effective limit set to {effective_budget_mb:.2f} MB."
        )

    needed_reduction_pct = 0.0
    if original_model_size_mb > 0 and effective_budget_mb < original_model_size_mb:
        needed_reduction_pct = ((original_model_size_mb - effective_budget_mb) / original_model_size_mb) * 100.0

    ram_tight = device_req.available_ram_gb <= 1.5
    ram_moderate = 1.5 < device_req.available_ram_gb <= 4.0
    proc = device_req.processor_type.upper()
    tier = device_req.target_device
    priority = device_req.priority
    min_acc = float(device_req.min_accuracy)

    # Determine score toward size/aggressive vs accuracy/conservative
    if needed_reduction_pct >= 55.0 or priority == "Smaller Size" or (tier == "Low-end" and min_acc <= 94.0):
        rec_level = "aggressive_70"
        target_pct = max(65.0, min(75.0, needed_reduction_pct or 70.0))
    elif needed_reduction_pct >= 35.0 or priority in {"Balanced", "Faster Inference"} or tier == "Mid-range":
        rec_level = "moderate_50"
        target_pct = max(45.0, min(55.0, needed_reduction_pct or 50.0))
    else:
        rec_level = "light_30"
        target_pct = 30.0

    if priority == "Accuracy" and min_acc >= 95.0 and needed_reduction_pct < 55.0:
        rec_level = "light_30" if needed_reduction_pct < 35.0 else "moderate_50"
        target_pct = 30.0 if rec_level == "light_30" else 50.0
        rationale.append(
            f"Accuracy priority with {min_acc:.1f}% minimum accuracy favors conservative precision preservation."
        )

    # Precision & Pruning selection by framework, processor, and RAM
    can_calibrate = has_calibration or has_dataset
    can_train = has_training or has_dataset

    if framework == "onnx":
        operator_fusion = True
        weight_sharing = False
        if rec_level == "aggressive_70" and can_calibrate:
            rec_precision = "INT8 Static (Calibrated)"
            rec_pruning = 0.0
            est_factor = 0.28
            rationale.append(
                f"Static calibrated INT8 selected for {proc} ({tier}) with available calibration samples to safely reach ~70% compression."
            )
        elif proc == "NPU" and can_calibrate:
            rec_precision = "INT8 Static (Calibrated)"
            rec_pruning = 0.0
            est_factor = 0.28
            rationale.append("NPU accelerator detected: Static INT8 provides optimal hardware acceleration.")
        elif proc == "GPU" and rec_level != "aggressive_70":
            rec_precision = "FP16 Half-Precision"
            rec_pruning = 0.0
            est_factor = 0.50
            rationale.append("GPU processor detected: FP16 tensor format preserves accuracy (~99.9%) with ~50% size reduction.")
        elif rec_level == "light_30":
            rec_precision = "INT8 Selective (MatMul/Gemm)" if proc == "CPU" else "FP16 Half-Precision"
            rec_pruning = 0.0
            est_factor = 0.70 if proc == "CPU" else 0.50
            rationale.append(
                "Light compression protects convolutional layers from quantization distortion while reducing dense layer footprint."
            )
        else:
            rec_precision = "FP16 Half-Precision"
            rec_pruning = 0.0
            est_factor = 0.50
            if rec_level == "aggressive_70" and not can_calibrate:
                rationale.append(
                    "No calibration dataset available for full Conv INT8; recommending FP16 or Selective INT8 with automatic accuracy-aware fallback."
                )
            else:
                rationale.append("FP16 + Graph Optimization delivers ~50% size reduction with minimal accuracy variance.")

        distill_feasible = False
        distill_reason = "ONNX graphs are static; Knowledge Distillation requires a trainable PyTorch model."
    else:
        # PyTorch
        operator_fusion = True
        weight_sharing = True
        if rec_level == "aggressive_70":
            rec_precision = "QAT INT8 / Dynamic INT8" if can_train else "INT8 Dynamic"
            rec_pruning = 0.25 if can_train else 0.15
            est_factor = 0.32
            rationale.append(
                f"PyTorch Structured/Adaptive pruning ({int(rec_pruning*100)}%) + INT8 selected to meet tight {effective_budget_mb:.2f} MB target."
            )
        elif rec_level == "moderate_50":
            rec_precision = "FP16 Half-Precision"
            rec_pruning = 0.15
            est_factor = 0.50
            rationale.append("Adaptive magnitude pruning (15%) + FP16 achieves ~50% compression while protecting classifier head.")
        else:
            rec_precision = "FP16 Half-Precision"
            rec_pruning = 0.10
            est_factor = 0.51
            rationale.append("Light adaptive pruning (10%) + FP16 prioritizes peak accuracy preservation.")

        distill_feasible = bool(can_train)
        distill_reason = (
            "Feasible: Training/dataset split available to distill teacher behavior into a smaller student."
            if can_train
            else "Unavailable: Requires a training split or dataset ZIP for teacher-student fine-tuning."
        )

    if ram_tight:
        rationale.append(
            f"Low Available RAM ({device_req.available_ram_gb} GB): Prioritizing reduced weight & activation buffer memory footprint."
        )
    elif ram_moderate:
        rationale.append(
            f"Moderate RAM ({device_req.available_ram_gb} GB): Runtime footprint stays well within available memory ceiling."
        )

    expected_size_mb = round(max(0.05, original_model_size_mb * est_factor), 3)
    # Activation + runtime overhead estimate (~2.2x model weights + ~18 MB runtime context)
    expected_mem_mb = round(expected_size_mb * 2.2 + (14.0 if "INT8" in rec_precision else 22.0), 2)

    if "INT8" in rec_precision and proc in {"CPU", "NPU"}:
        expected_speedup = "1.3x – 2.2x faster integer kernels"
    elif "FP16" in rec_precision and proc == "GPU":
        expected_speedup = "1.5x – 2.5x faster FP16 tensor cores"
    else:
        expected_speedup = "1.1x – 1.5x via graph fusion & reduced memory bandwidth"

    return AdaptiveAnalysisPlan(
        recommended_level=rec_level,
        target_reduction_percentage=round(target_pct, 1),
        recommended_precision=rec_precision,
        recommended_pruning_ratio=rec_pruning,
        distillation_feasible=distill_feasible,
        distillation_reason=distill_reason,
        operator_fusion_supported=operator_fusion,
        weight_sharing_supported=weight_sharing,
        effective_size_budget_mb=round(effective_budget_mb, 3),
        expected_compressed_size_mb=expected_size_mb,
        expected_memory_consumption_mb=expected_mem_mb,
        expected_inference_speedup=expected_speedup,
        rationale=rationale,
    )


def select_compression_strategy(
    framework: str,
    level: str,  # 'light_30', 'moderate_50', 'aggressive_70', 'balanced', 'aggressive'
    has_calibration: bool,
    has_training: bool
) -> Dict[str, Any]:
    """
    Strategy selector supporting Mode B manual targets (30%, 50%, 70%)
    and legacy level names ('balanced', 'aggressive').
    """
    level_map = {
        "light_30": 30.0,
        "moderate_50": 50.0,
        "balanced": 50.0,
        "aggressive_70": 70.0,
        "aggressive": 70.0,
    }
    target_reduction = level_map.get(level, 50.0)

    if framework == "onnx":
        if target_reduction <= 35.0:
            techniques = [
                {"name": "ONNX Computational Graph Optimization", "type": "graph_opt", "priority": 1},
                {"name": "Selective INT8 Quantization (MatMul/Gemm) or FP16", "type": "fp16_or_sel_int8", "priority": 2}
            ]
            skipped = [
                {"name": "Full Conv INT8 Quantization", "reason": "Skipped in 30% Light mode to maximize accuracy preservation."}
            ]
        elif target_reduction <= 55.0:
            techniques = [
                {"name": "ONNX Computational Graph Optimization", "type": "graph_opt", "priority": 1},
                {"name": "FP16 Half-Precision Quantization", "type": "fp16", "priority": 2}
            ]
            skipped = [
                {"name": "INT8 Full Quantization", "reason": "50% Moderate target is cleanly satisfied with near-zero accuracy drop via FP16."}
            ]
        else:
            quant_type = "int8_static" if has_calibration else "int8_selective"
            quant_name = "INT8 Static Quantization" if has_calibration else "INT8 Selective Quantization"
            techniques = [
                {"name": "ONNX Computational Graph Optimization", "type": "graph_opt", "priority": 1},
                {"name": quant_name, "type": quant_type, "priority": 2}
            ]
            skipped = []
            if not has_training:
                skipped.append({"name": "Knowledge Distillation", "reason": "Not applicable to static ONNX graph without training loop."})
    else:
        if target_reduction <= 35.0:
            techniques = [
                {"name": "Light Adaptive Pruning (10%)", "type": "pruning_unstructured", "amount": 0.10, "priority": 1},
                {"name": "FP16 Half-Precision Conversion", "type": "fp16", "priority": 2},
                {"name": "Model Serialization Optimization", "type": "serialization", "priority": 3}
            ]
            skipped = []
        elif target_reduction <= 55.0:
            techniques = [
                {"name": "Adaptive Magnitude Pruning (15%)", "type": "pruning_unstructured", "amount": 0.15, "priority": 1},
                {"name": "FP16 Half-Precision Conversion", "type": "fp16", "priority": 2},
                {"name": "Model Serialization Optimization", "type": "serialization", "priority": 3}
            ]
            skipped = []
        else:
            techniques = [
                {"name": "Structured Filter Pruning (25%)", "type": "pruning_structured", "amount": 0.25, "priority": 1},
                {"name": "INT8 Dynamic / QAT Quantization", "type": "int8_dynamic", "priority": 2},
                {"name": "Model Serialization Optimization", "type": "serialization", "priority": 3}
            ]
            skipped = []
            if has_training:
                techniques.append({"name": "Knowledge Distillation (Teacher–Student)", "type": "distillation", "priority": 4})

    return {
        "level": level,
        "target_reduction_percentage": target_reduction,
        "techniques_to_apply": techniques,
        "techniques_skipped": skipped
    }
