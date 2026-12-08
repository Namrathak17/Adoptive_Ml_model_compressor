import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable
import torch
import torch.nn as nn

from backend.app.models.schemas import TechniqueRecord, ValidationMetrics
from backend.app.techniques.quantization import (
    quantize_pytorch_fp16,
    quantize_pytorch_int8,
    run_quantization_aware_training,
)
from backend.app.techniques.pruning import (
    apply_unstructured_pruning,
    apply_structured_pruning,
    fine_tune_pruned_model,
)
from backend.app.techniques.distillation import run_knowledge_distillation
from backend.app.engine.pytorch_loader import load_pytorch_model_safely
from backend.app.engine.adapters.base import CompressionAdapter, CandidateResult


def export_pytorch_model_to_onnx(
    pytorch_model_path: Path,
    extract_dir: Path,
    internal_context: Dict[str, Any],
    output_onnx_path: Path,
) -> Optional[Path]:
    """
    Exports a compressed PyTorch nn.Module (or preset-bound state_dict) to an ONNX
    deployment artifact and validates it via onnx.checker and ONNX Runtime.
    Returns output_onnx_path if successful, else None.
    """
    try:
        import onnx
        import onnxruntime as ort

        loaded_obj, model_instance, _, _ = load_pytorch_model_safely(
            pytorch_model_path,
            extract_dir,
            architecture_preset=internal_context.get("architecture_preset"),
            num_classes_override=internal_context.get("num_classes_override"),
        )
        model = model_instance if model_instance is not None else loaded_obj
        if not isinstance(model, nn.Module):
            return None

        # ONNX export requires float32 weights for standard CPU export stability,
        # or half if explicitly supported; export cleanly in eval mode
        export_model = model.float().eval()
        input_specs = internal_context.get("inputs", [])
        raw_shape = input_specs[0]["shape"] if input_specs else [1, 3, 224, 224]
        sample_shape = [1 if (d is None or isinstance(d, str) or d < 0) else int(d) for d in raw_shape]
        dummy_input = torch.randn(*sample_shape)

        try:
            torch.onnx.export(
                export_model,
                dummy_input,
                str(output_onnx_path),
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                export_model,
                dummy_input,
                str(output_onnx_path),
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=17,
            )
        m = onnx.load(str(output_onnx_path))
        onnx.checker.check_model(m)
        _ = ort.InferenceSession(str(output_onnx_path), providers=["CPUExecutionProvider"])
        return output_onnx_path
    except Exception:
        return None


class PyTorchCompressionAdapter(CompressionAdapter):
    """Format-specific compression adapter for PyTorch (.pth / .pt) checkpoints and modules."""

    framework = "pytorch"

    def build_candidates(
        self,
        original_model_path: Path,
        original_model_size_bytes: int,
        candidates_dir: Path,
        internal_context: Dict[str, Any],
        calib_file: Optional[Path],
        train_data_path: Optional[Path],
        validate_fn: Callable[[Path], ValidationMetrics],
        check_accuracy_fn: Callable[[ValidationMetrics], bool],
        progress_callback: Callable[[str, int, str], None],
        target_threshold_val: float,
    ) -> tuple[List[CandidateResult], List[str]]:
        evaluated_candidates: List[CandidateResult] = []
        retry_history: List[str] = []

        extract_dir = Path(internal_context["extract_dir"])
        loaded_obj, model_instance, _, artifact_type = load_pytorch_model_safely(
            original_model_path,
            extract_dir,
            architecture_preset=internal_context.get("architecture_preset"),
            num_classes_override=internal_context.get("num_classes_override"),
        )
        py_model = model_instance if model_instance is not None else loaded_obj
        is_nn_module = isinstance(py_model, nn.Module) and artifact_type != "torchscript"

        # -------------------------------------------------------------
        # CANDIDATE 1: Pure FP16 Half-Precision (Safe Lossless Precision Reduction)
        # -------------------------------------------------------------
        progress_callback("Evaluating Candidate 1", 25, "Evaluating PyTorch FP16 Half-Precision Conversion (~50% target)...")
        c_fp16_model = candidates_dir / f"cand_fp16_{original_model_path.name}"
        quantize_pytorch_fp16(py_model, c_fp16_model)
        fp16_size = c_fp16_model.stat().st_size
        fp16_reduct = ((original_model_size_bytes - fp16_size) / original_model_size_bytes) * 100.0 if original_model_size_bytes > 0 else 0.0
        v_fp16 = validate_fn(c_fp16_model)
        meets_fp16 = check_accuracy_fn(v_fp16)
        v_fp16.meets_accuracy_target = meets_fp16 if v_fp16.accuracy_verified else None
        v_fp16.target_accuracy_retention = target_threshold_val

        evaluated_candidates.append(CandidateResult(
            config_name="Ultra-Preservation Pure FP16 Profile",
            model_path=c_fp16_model,
            framework="pytorch",
            precision="FP16",
            techniques_applied=[
                TechniqueRecord(
                    name="FP16 Half-Precision Conversion",
                    status="applied",
                    description="Converted FP32 weights to IEEE 754 float16 with zero pruning distortion.",
                    details=f"Achieved {round(fp16_reduct, 2)}% physical file reduction."
                )
            ],
            techniques_skipped=[
                TechniqueRecord(name="Weight Pruning", status="skipped", description="Omitted to preserve 100% parameter structure.")
            ],
            model_size_bytes=fp16_size,
            reduction_percentage=round(fp16_reduct, 2),
            validation=v_fp16,
            meets_target=meets_fp16,
            profile_tier="light",
        ))

        # -------------------------------------------------------------
        # CANDIDATE 2: Adaptive Pruning (10%) + Fine-Tuning + FP16 (when nn.Module)
        # -------------------------------------------------------------
        if is_nn_module:
            progress_callback("Evaluating Candidate 2", 45, "Evaluating Adaptive Head-Protected Pruning (10%) + FP16...")
            c_prune_model = candidates_dir / f"cand_prune_{original_model_path.name}"
            p1_model, p1_stats = apply_unstructured_pruning(py_model, amount=0.10)
            quantize_pytorch_fp16(p1_model, c_prune_model)

            c_techs = [
                TechniqueRecord(
                    name="Adaptive L1 Magnitude Pruning (10%)",
                    status="applied",
                    description="Protected final classification head while pruning 10% lowest-magnitude weights.",
                    details=f"Sparsity achieved: {p1_stats.get('achieved_sparsity_percentage', 10)}%."
                ),
                TechniqueRecord(
                    name="FP16 Half-Precision Conversion",
                    status="applied",
                    description="Converted pruned weights to FP16 on disk."
                ),
            ]
            p_size = c_prune_model.stat().st_size
            p_reduct = ((original_model_size_bytes - p_size) / original_model_size_bytes) * 100.0 if original_model_size_bytes > 0 else 0.0
            v_prune = validate_fn(c_prune_model)

            if train_data_path and not check_accuracy_fn(v_prune):
                retry_history.append("Auto-Recovery: Post-pruning fine-tuning triggered on training split to recover accuracy...")
                ft_model, ft_stats = fine_tune_pruned_model(p1_model, train_data_path, epochs=2)
                if ft_stats.get("status") == "applied":
                    quantize_pytorch_fp16(ft_model, c_prune_model)
                    p_size = c_prune_model.stat().st_size
                    p_reduct = ((original_model_size_bytes - p_size) / original_model_size_bytes) * 100.0 if original_model_size_bytes > 0 else 0.0
                    v_prune = validate_fn(c_prune_model)
                    c_techs.append(TechniqueRecord(
                        name="Post-Compression Fine-Tuning",
                        status="applied",
                        description="Fine-tuned pruned weights to restore prediction fidelity."
                    ))

            meets_prune = check_accuracy_fn(v_prune)
            v_prune.meets_accuracy_target = meets_prune if v_prune.accuracy_verified else None
            v_prune.target_accuracy_retention = target_threshold_val
            evaluated_candidates.append(CandidateResult(
                config_name="Adaptive Pruning & FP16 Profile",
                model_path=c_prune_model,
                framework="pytorch",
                precision="FP16",
                techniques_applied=c_techs,
                techniques_skipped=[],
                model_size_bytes=p_size,
                reduction_percentage=round(p_reduct, 2),
                validation=v_prune,
                meets_target=meets_prune,
                profile_tier="moderate",
            ))

        # -------------------------------------------------------------
        # CANDIDATE 3: INT8 Dynamic / QAT / Knowledge Distillation (~65-75% when supported)
        # -------------------------------------------------------------
        progress_callback("Evaluating Candidate 3", 68, "Evaluating PyTorch INT8 / QAT / Knowledge Distillation Profile...")
        c_int8_model = candidates_dir / f"cand_int8_{original_model_path.name}"
        c3_techs: List[TechniqueRecord] = []
        used_kd = False

        if is_nn_module and train_data_path:
            distil_student = candidates_dir / "distilled_student.pt"
            kd_res = run_knowledge_distillation(py_model, train_data_path, distil_student, epochs=3)
            if kd_res.get("status") == "applied":
                try:
                    student_obj = torch.load(str(distil_student), map_location="cpu", weights_only=False)
                except Exception:
                    student_obj = torch.load(str(distil_student), map_location="cpu")
                quantize_pytorch_int8(student_obj, c_int8_model)
                c3_techs.append(TechniqueRecord(
                    name="Knowledge Distillation",
                    status="applied",
                    description=f"Distilled teacher logits into compact student ({kd_res.get('parameter_reduction_percentage', 0)}% fewer parameters)."
                ))
                c3_techs.append(TechniqueRecord(
                    name="INT8 Dynamic Quantization",
                    status="applied",
                    description="Quantized distilled student linear layers to 8-bit integers."
                ))
                used_kd = True

        if not used_kd:
            if is_nn_module:
                p3_model, _ = apply_structured_pruning(py_model, amount=0.25)
                if train_data_path:
                    qat_path = candidates_dir / "qat_model.pt"
                    qat_res = run_quantization_aware_training(p3_model, train_data_path, qat_path, epochs=2)
                    if qat_res.get("status") == "applied":
                        shutil.copy2(qat_path, c_int8_model)
                        c3_techs.append(TechniqueRecord(
                            name="Structured Pruning (25%) + Quantization-Aware Training (QAT)",
                            status="applied",
                            description="Simulated INT8 rounding during fine-tuning to minimize quantization degradation."
                        ))
                    else:
                        quantize_pytorch_int8(p3_model, c_int8_model)
                        c3_techs.append(TechniqueRecord(name="Structured Channel Pruning (25%)", status="applied", description="Pruned 25% non-head channels."))
                        c3_techs.append(TechniqueRecord(name="INT8 Dynamic Quantization", status="applied", description="Quantized Linear layers to INT8."))
                else:
                    quantize_pytorch_int8(p3_model, c_int8_model)
                    c3_techs.append(TechniqueRecord(name="Structured Channel Pruning (25%)", status="applied", description="Pruned 25% non-head channels."))
                    c3_techs.append(TechniqueRecord(name="INT8 Dynamic Quantization", status="applied", description="Quantized Linear layers to INT8."))
            else:
                # state_dict-only or TorchScript fallback
                q_res = quantize_pytorch_int8(py_model, c_int8_model)
                c3_techs.append(TechniqueRecord(
                    name=q_res.get("technique", "INT8 Per-Tensor Quantization"),
                    status="applied",
                    description="Quantized PyTorch tensor weights to 8-bit integers."
                ))

        c3_size = c_int8_model.stat().st_size
        c3_reduct = ((original_model_size_bytes - c3_size) / original_model_size_bytes) * 100.0 if original_model_size_bytes > 0 else 0.0
        try:
            v3 = validate_fn(c_int8_model)
            meets3 = check_accuracy_fn(v3)
            v3.meets_accuracy_target = meets3 if v3.accuracy_verified else None
            v3.target_accuracy_retention = target_threshold_val
            evaluated_candidates.append(CandidateResult(
                config_name="Aggressive INT8 / QAT / Distillation Profile",
                model_path=c_int8_model,
                framework="pytorch",
                precision="INT8",
                techniques_applied=c3_techs,
                techniques_skipped=[],
                model_size_bytes=c3_size,
                reduction_percentage=round(c3_reduct, 2),
                validation=v3,
                meets_target=meets3,
                profile_tier="aggressive",
            ))

            if not meets3:
                retry_history.append(
                    f"Auto-Retry: Aggressive PyTorch INT8 profile achieved {round(c3_reduct, 1)}% reduction, "
                    "but fell below accuracy target; comparing safer FP16/pruning alternatives."
                )
        except Exception as e:
            retry_history.append(
                f"Skipped Aggressive PyTorch INT8 candidate due to unsupported quantized runtime op ({type(e).__name__}); using FP16/pruned profiles."
            )

        return evaluated_candidates, retry_history
