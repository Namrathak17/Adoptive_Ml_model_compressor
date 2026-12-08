import os
import json
import importlib.util
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import onnx
from onnx import helper, shape_inference
import torch
import torch.nn as nn

from collections import Counter
from backend.app.core.security import audit_python_code_safety
from backend.app.engine.pytorch_loader import (
    load_pytorch_model_safely,
    guess_architecture_from_state_dict,
    SUPPORTED_ARCHITECTURE_PRESETS,
    _infer_num_classes_from_state_dict,
)
from backend.app.models.schemas import ModelInspectionResponse, TensorSpec

ONNX_DTYPE_MAP = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "double",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16"
}


def _extract_class_names(extract_dir: Path, outputs: List[TensorSpec]) -> Tuple[List[str], int]:
    """Extracts ordered class labels from any standard config/label file in the model archive."""
    class_list: List[str] = []

    # 1. Dedicated class / label JSON files
    for pattern in ["*class*.json", "*label*.json", "*categories*.json"]:
        for match in sorted(extract_dir.rglob(pattern)):
            try:
                with open(match, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    class_list = [str(c) for c in data]
                    break
                elif isinstance(data, dict) and data:
                    indexed = {}
                    for k, v in data.items():
                        try:
                            indexed[int(k)] = str(v)
                        except ValueError:
                            if isinstance(v, int):
                                indexed[v] = str(k)
                    if indexed:
                        max_idx = max(indexed.keys())
                        class_list = [indexed.get(i, f"Class {i}") for i in range(max_idx + 1)]
                        break
            except Exception:
                pass
        if class_list:
            break

    # 2. Text class files
    if not class_list:
        for pattern in ["*class*.txt", "*label*.txt", "classes.txt"]:
            for match in sorted(extract_dir.rglob(pattern)):
                try:
                    lines = [line.strip() for line in match.read_text(encoding="utf-8").splitlines() if line.strip()]
                    if lines:
                        class_list = lines
                        break
                except Exception:
                    pass
            if class_list:
                break

    # 3. Embedded in model_config.json / evaluation_metrics.json / validation_report.json
    if not class_list:
        for cf in sorted(extract_dir.rglob("*.json")):
            if cf.name.lower() in {"model_config.json", "model_info.json", "evaluation_metrics.json", "validation_report.json"}:
                try:
                    with open(cf, "r", encoding="utf-8") as f:
                        cdata = json.load(f)
                    if isinstance(cdata.get("classes"), list) and cdata["classes"]:
                        class_list = [str(c) for c in cdata["classes"]]
                        break
                    if isinstance(cdata.get("per_class_metrics"), dict) and cdata["per_class_metrics"]:
                        class_list = [str(k) for k in cdata["per_class_metrics"].keys()]
                        break
                except Exception:
                    pass

    # Infer num_classes from outputs or class_list
    num_classes = len(class_list)
    if outputs and outputs[0].shape:
        last_dim = outputs[0].shape[-1]
        if isinstance(last_dim, int) and last_dim > 1:
            num_classes = max(num_classes, last_dim) if class_list else last_dim

    return class_list, num_classes


def _extract_preprocessing_config(extract_dir: Path, inputs: List[TensorSpec]) -> Dict[str, Any]:
    """Extracts preprocessing parameters (resize, crop, color_mode, mean, std, layout) from model config or tensor shape."""
    shape = inputs[0].shape if inputs else [1, 3, 224, 224]
    channels_first = True
    c, h, w = 3, 224, 224

    if len(shape) == 4:
        if isinstance(shape[3], int) and shape[3] in (1, 3, 4) and not (isinstance(shape[1], int) and shape[1] in (1, 3, 4)):
            channels_first = False
            h = shape[1] if isinstance(shape[1], int) and shape[1] > 0 else 224
            w = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 224
            c = shape[3]
        else:
            channels_first = True
            c = shape[1] if isinstance(shape[1], int) and shape[1] > 0 else 3
            h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 224
            w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 224

    prep: Dict[str, Any] = {
        "resize": [h, w],
        "crop_size": None,
        "color_mode": "RGB" if c == 3 else ("L" if c == 1 else "RGBA"),
        "channels": c,
        "layout": "NCHW" if channels_first else "NHWC",
        "rescale": 1.0 / 255.0,
        "mean": [0.485, 0.456, 0.406] if c == 3 else [0.5],
        "std": [0.229, 0.224, 0.225] if c == 3 else [0.5],
        "source": "inferred_from_tensor_shape"
    }

    for cf in sorted(extract_dir.rglob("*.json")):
        if cf.name.lower() in {"model_config.json", "model_info.json", "preprocessing_config.json"}:
            try:
                with open(cf, "r", encoding="utf-8") as f:
                    cdata = json.load(f)
                p = cdata.get("preprocessing", cdata if "mean" in cdata or "resize" in cdata else None)
                if isinstance(p, dict):
                    if isinstance(p.get("resize_dimensions"), list):
                        prep["resize"] = p["resize_dimensions"]
                    elif isinstance(p.get("resize"), list):
                        prep["resize"] = p["resize"]
                    if isinstance(p.get("crop_dimensions"), list):
                        prep["crop_size"] = p["crop_dimensions"]
                    elif isinstance(p.get("crop_size"), list):
                        prep["crop_size"] = p["crop_size"]
                    if p.get("color_mode"):
                        prep["color_mode"] = str(p["color_mode"])
                    if isinstance(p.get("rescale"), (int, float)):
                        prep["rescale"] = float(p["rescale"])
                    norm = p.get("normalization", p)
                    if isinstance(norm, dict):
                        if isinstance(norm.get("mean"), list):
                            prep["mean"] = [float(x) for x in norm["mean"]]
                        if isinstance(norm.get("std"), list):
                            prep["std"] = [float(x) for x in norm["std"]]
                    prep["source"] = cf.name
                    break
            except Exception:
                pass

    return prep

def _infer_task_type(inputs: List[TensorSpec], outputs: List[TensorSpec]) -> str:
    """Infers task modality cleanly from tensor specs without assuming domain."""
    if inputs and inputs[0].shape:
        shp = inputs[0].shape
        if len(shp) == 4:
            return "image_classification"
        elif len(shp) == 2 and "int" in str(inputs[0].dtype).lower():
            return "sequence_or_nlp"
        elif len(shp) == 2:
            return "tabular_or_feature"
    return "general"


def inspect_extracted_directory(
    session_id: str,
    extract_dir: Path,
    original_zip_path: Path,
    upload_type: str = "zip",
    architecture_preset: Optional[str] = None,
    num_classes_override: Optional[int] = None,
) -> Tuple[ModelInspectionResponse, Dict[str, Any]]:
    """
    Scans a direct uploaded model file (.onnx / .pth / .pt) or extracted ZIP directory
    to detect format, inspect architecture & tensor specs, check existing quantization,
    and load optional configs/datasets.
    """
    original_upload_size = original_zip_path.stat().st_size
    all_files = list(extract_dir.rglob("*"))

    # 1. Search for primary model artifact
    onnx_files = [f for f in all_files if f.is_file() and f.suffix.lower() == ".onnx"]
    pt_files = [f for f in all_files if f.is_file() and f.suffix.lower() in {".pt", ".pth"}]

    if not onnx_files and not pt_files:
        raise ValueError("No supported model file (.onnx, .pt, .pth) found in the upload.")

    # 2. Check for data and config files
    config_files = [f.name for f in all_files if f.is_file() and f.suffix.lower() in {".json", ".yaml", ".yml", ".txt", ".cfg"}]

    calib_files = [f for f in all_files if f.is_file() and "calib" in f.name.lower() and f.suffix.lower() in {".npy", ".npz", ".pt"}]
    train_files = [f for f in all_files if f.is_file() and ("train" in f.name.lower() or "distil" in f.name.lower()) and f.suffix.lower() in {".npy", ".npz", ".pt"}]
    val_files = [f for f in all_files if f.is_file() and "val" in f.name.lower() and f.suffix.lower() in {".npy", ".npz", ".pt"}]

    has_calib = len(calib_files) > 0
    has_train = len(train_files) > 0
    has_val = len(val_files) > 0

    calib_count = 0
    if has_calib:
        try:
            if calib_files[0].suffix == ".npy":
                arr = np.load(calib_files[0], mmap_mode="r")
                calib_count = arr.shape[0] if arr.ndim > 0 else 1
            elif calib_files[0].suffix == ".npz":
                with np.load(calib_files[0]) as data:
                    first_key = list(data.keys())[0]
                    calib_count = data[first_key].shape[0]
        except Exception:
            calib_count = 10

    # Prioritize ONNX if both exist (or direct ONNX upload), otherwise PyTorch
    if onnx_files and upload_type != "pytorch":
        model_file = onnx_files[0]
        return _inspect_onnx(
            session_id=session_id,
            model_file=model_file,
            original_zip_size=original_upload_size,
            upload_type="onnx" if upload_type == "onnx" else "zip",
            config_files=config_files,
            has_calib=has_calib,
            calib_count=calib_count,
            has_train=has_train,
            has_val=has_val,
            extract_dir=extract_dir,
        )
    else:
        model_file = pt_files[0]
        return _inspect_pytorch(
            session_id=session_id,
            model_file=model_file,
            original_zip_size=original_upload_size,
            upload_type="pytorch" if upload_type == "pytorch" else "zip",
            config_files=config_files,
            has_calib=has_calib,
            calib_count=calib_count,
            has_train=has_train,
            has_val=has_val,
            extract_dir=extract_dir,
            architecture_preset=architecture_preset,
            num_classes_override=num_classes_override,
        )

def _inspect_onnx(
    session_id: str,
    model_file: Path,
    original_zip_size: int,
    upload_type: str,
    config_files: List[str],
    has_calib: bool,
    calib_count: int,
    has_train: bool,
    has_val: bool,
    extract_dir: Path
) -> Tuple[ModelInspectionResponse, Dict[str, Any]]:
    model_size_bytes = model_file.stat().st_size
    try:
        onnx_model = onnx.load(str(model_file))
    except Exception as e:
        raise ValueError(f"Corrupted or unreadable ONNX file '{model_file.name}': {str(e)}")

    # Run checker and shape inference
    try:
        onnx.checker.check_model(onnx_model)
    except Exception as e:
        raise ValueError(f"Invalid ONNX model: {str(e)}")

    try:
        inferred_model = shape_inference.infer_shapes(onnx_model)
        graph = inferred_model.graph
    except Exception:
        graph = onnx_model.graph

    opset_ver = None
    if onnx_model.opset_import:
        opset_ver = int(onnx_model.opset_import[0].version)

    # Total parameters, weights, and existing quantization check
    total_params = 0
    weight_dims = {}
    init_dtypes = Counter()
    for init in graph.initializer:
        dims = list(init.dims)
        p_count = int(np.prod(dims)) if dims else 1
        total_params += p_count
        init_dtypes[ONNX_DTYPE_MAP.get(init.data_type, f"type_{init.data_type}")] += 1
        if len(weight_dims) < 8 and dims:
            weight_dims[init.name] = dims

    # Input specs
    inputs = []
    for inp in graph.input:
        # Filter out initializers that appear in graph.input
        if any(init.name == inp.name for init in graph.initializer):
            continue
        shape = []
        elem_type = 1
        if inp.type.HasField("tensor_type"):
            elem_type = inp.type.tensor_type.elem_type
            if inp.type.tensor_type.HasField("shape"):
                for d in inp.type.tensor_type.shape.dim:
                    if d.HasField("dim_value"):
                        shape.append(d.dim_value)
                    elif d.HasField("dim_param"):
                        shape.append(d.dim_param or -1)
                    else:
                        shape.append(-1)
        inputs.append(TensorSpec(
            name=inp.name,
            shape=shape if shape else [-1],
            dtype=ONNX_DTYPE_MAP.get(elem_type, f"type_{elem_type}")
        ))

    # Output specs
    outputs = []
    for out in graph.output:
        shape = []
        elem_type = 1
        if out.type.HasField("tensor_type"):
            elem_type = out.type.tensor_type.elem_type
            if out.type.tensor_type.HasField("shape"):
                for d in out.type.tensor_type.shape.dim:
                    if d.HasField("dim_value"):
                        shape.append(d.dim_value)
                    elif d.HasField("dim_param"):
                        shape.append(d.dim_param or -1)
                    else:
                        shape.append(-1)
        outputs.append(TensorSpec(
            name=out.name,
            shape=shape if shape else [-1],
            dtype=ONNX_DTYPE_MAP.get(elem_type, f"type_{elem_type}")
        ))

    # Architecture detection - Model-Agnostic inspection
    arch = "Convolutional Neural Network (CNN)"
    op_types = [node.op_type for node in graph.node]
    lower_names = " ".join([n.name.lower() for n in graph.node] + [i.name.lower() for i in graph.initializer] + [model_file.stem.lower()])
    
    # Check for metadata/config specifications in archive
    for cf in extract_dir.rglob("*.json"):
        if cf.name.lower() in {"model_config.json", "model_info.json", "evaluation_metrics.json", "validation_report.json"}:
            try:
                with open(cf, "r", encoding="utf-8") as f:
                    cdata = json.load(f)
                    if "model_name" in cdata:
                        arch = str(cdata["model_name"])
                        break
                    elif "architecture" in cdata:
                        arch = str(cdata["architecture"])
                        break
                    elif "model_architecture" in cdata:
                        arch = str(cdata["model_architecture"])
                        break
            except Exception:
                pass

    if arch in {"ONNX Graph", "Convolutional Neural Network (CNN)"}:
        if "efficientnet" in lower_names:
            arch = "EfficientNet (CNN)"
        elif "mobilenet" in lower_names:
            arch = "MobileNetV3 (CNN)" if "v3" in lower_names else "MobileNet (CNN)"
        elif "resnet" in lower_names or "bottleneck" in lower_names:
            arch = "ResNet (Deep Residual Network)"
        elif "densenet" in lower_names:
            arch = "DenseNet (CNN)"
        elif "convnext" in lower_names:
            arch = "ConvNeXt (CNN)"
        elif "vit" in lower_names or "patch_embed" in lower_names:
            arch = "Vision Transformer (ViT)"
        elif "Conv" in op_types:
            arch = "Convolutional Neural Network (CNN)"
        elif "Gemm" in op_types or "MatMul" in op_types:
            arch = "Deep Feedforward Network (MLP)"

    op_counts = dict(Counter(op_types).most_common(12))
    quant_ops = {"QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul", "ConvInteger", "MatMulInteger", "DynamicQuantizeLinear"}
    detected_q_ops = [op for op in op_counts.keys() if op in quant_ops]
    existing_quant = bool(detected_q_ops or init_dtypes.get("int8", 0) > 0 or init_dtypes.get("uint8", 0) > 0 or init_dtypes.get("float16", 0) > 0)
    if detected_q_ops or init_dtypes.get("int8", 0) > 0 or init_dtypes.get("uint8", 0) > 0:
        existing_quant_details = f"INT8/Quantized ops detected ({', '.join(detected_q_ops) or 'int8 initializers'})"
    elif init_dtypes.get("float16", 0) > 0:
        existing_quant_details = f"FP16 weights already present ({init_dtypes['float16']} tensors)"
    else:
        existing_quant_details = "FP32 Unquantized Baseline"

    supported_techniques = [
        "ONNX Computational Graph Optimization",
        "FP16 Half-Precision Quantization",
        "INT8 Dynamic Quantization (Linear Ops)",
        "Operator Fusion & Redundant Node Elimination"
    ]
    if has_calib:
        supported_techniques.append("INT8 Static Quantization with Calibration Data")
    elif not existing_quant:
        supported_techniques.append("INT8 Static Quantization (with uploaded validation dataset)")

    class_names, num_classes = _extract_class_names(extract_dir, outputs)
    preprocessing_config = _extract_preprocessing_config(extract_dir, inputs)
    task_type = _infer_task_type(inputs, outputs)

    notes = [
        f"Detected ONNX graph with {len(graph.node)} nodes (Opset {opset_ver or 'N/A'}).",
        f"Quantization state: {existing_quant_details}.",
        f"Input shape: {inputs[0].shape if inputs else 'Dynamic'}",
    ]
    if class_names:
        notes.append(f"Loaded {len(class_names)} output class labels.")
    if not has_val:
        notes.append("No validation dataset uploaded yet. Upload a validation dataset ZIP to empirically verify task accuracy.")

    response = ModelInspectionResponse(
        session_id=session_id,
        filename=model_file.name,
        framework="onnx",
        detected_format="ONNX (.onnx)",
        upload_type=upload_type,
        architecture=arch,
        task_type=task_type,
        total_parameters=total_params,
        trainable_parameters=total_params,
        original_model_size_bytes=model_size_bytes,
        original_model_size_mb=round(model_size_bytes / (1024 * 1024), 3),
        original_zip_size_bytes=original_zip_size,
        original_zip_size_mb=round(original_zip_size / (1024 * 1024), 3),
        weight_dimensions=weight_dims,
        operators_summary=op_counts,
        opset_version=opset_ver,
        existing_quantization_detected=existing_quant,
        existing_quantization_details=existing_quant_details,
        inputs=inputs,
        outputs=outputs,
        configuration_files=config_files,
        class_names=class_names,
        num_classes=num_classes,
        preprocessing_config=preprocessing_config,
        has_calibration_data=has_calib,
        calibration_samples_count=calib_count,
        has_training_data=has_train,
        has_validation_data=has_val,
        supported_compression_techniques=supported_techniques,
        notes=notes
    )

    internal_context = {
        "framework": "onnx",
        "upload_type": upload_type,
        "model_path": str(model_file),
        "extract_dir": str(extract_dir),
        "inputs": [i.model_dump() for i in inputs],
        "outputs": [o.model_dump() for o in outputs],
        "class_names": class_names,
        "num_classes": num_classes,
        "preprocessing_config": preprocessing_config,
        "task_type": task_type,
        "existing_quantization_detected": existing_quant,
        "has_calib": has_calib,
        "has_train": has_train,
        "has_val": has_val,
        "arch_name": arch,
        "total_parameters": total_params
    }
    return response, internal_context

def _inspect_pytorch(
    session_id: str,
    model_file: Path,
    original_zip_size: int,
    upload_type: str,
    config_files: List[str],
    has_calib: bool,
    calib_count: int,
    has_train: bool,
    has_val: bool,
    extract_dir: Path,
    architecture_preset: Optional[str] = None,
    num_classes_override: Optional[int] = None,
) -> Tuple[ModelInspectionResponse, Dict[str, Any]]:
    model_size_bytes = model_file.stat().st_size

    loaded_obj, model_instance, arch_name, artifact_type = load_pytorch_model_safely(
        model_file,
        extract_dir,
        architecture_preset=architecture_preset,
        num_classes_override=num_classes_override,
    )
    state_dict = loaded_obj if isinstance(loaded_obj, dict) else (model_instance.state_dict() if model_instance else None)

    total_params = 0
    weight_dims = {}
    dtypes_seen = Counter()
    suggested_preset: Optional[str] = None
    inferred_out_classes = 0

    if state_dict is not None:
        for k, v in state_dict.items():
            if isinstance(v, torch.Tensor):
                p_count = v.numel()
                total_params += p_count
                dtypes_seen[str(v.dtype)] += 1
                if len(weight_dims) < 8:
                    weight_dims[k] = list(v.shape)
        if artifact_type == "state_dict_only":
            suggested_preset, inferred_out_classes = guess_architecture_from_state_dict(state_dict)
        else:
            inferred_out_classes = _infer_num_classes_from_state_dict(state_dict)
    elif model_instance is not None:
        for name, param in model_instance.named_parameters():
            p_count = param.numel()
            total_params += p_count
            dtypes_seen[str(param.dtype)] += 1
            if len(weight_dims) < 8:
                weight_dims[name] = list(param.shape)

    existing_quant = any(
        any(q in dt for q in ("int8", "quint8", "qint", "float16", "bfloat16"))
        for dt in dtypes_seen.keys()
    )
    if any("int8" in dt or "qint" in dt for dt in dtypes_seen.keys()):
        existing_quant_details = "Existing INT8 quantized PyTorch weights detected"
    elif any("float16" in dt for dt in dtypes_seen.keys()):
        existing_quant_details = "Existing FP16 PyTorch weights detected"
    else:
        existing_quant_details = "FP32 Unquantized Baseline"

    # Read config if available
    input_shape = [-1, 3, 224, 224]
    input_dtype = "float32"
    output_shape = [-1, inferred_out_classes if inferred_out_classes > 1 else 1000]
    output_dtype = "float32"

    # If full nn.Module exists, try probing output shape on standard vision or 2D shape
    if model_instance is not None and inferred_out_classes <= 1:
        try:
            with torch.no_grad():
                probe_out = model_instance(torch.randn(1, 3, 224, 224))
                if isinstance(probe_out, torch.Tensor):
                    output_shape = [-1] + list(probe_out.shape[1:])
        except Exception:
            pass

    cfg_file = next((f for f in extract_dir.rglob("*.json") if "config" in f.name.lower() or "meta" in f.name.lower()), None)
    if cfg_file and cfg_file.exists():
        try:
            with open(cfg_file, "r", encoding="utf-8") as cf:
                cfg_data = json.load(cf)
                if "input_shape" in cfg_data:
                    input_shape = cfg_data["input_shape"]
                elif "input_dimensions" in cfg_data:
                    input_shape = cfg_data["input_dimensions"]
                elif isinstance(cfg_data.get("input"), dict) and "shape" in cfg_data["input"]:
                    input_shape = cfg_data["input"]["shape"]
                if "output_shape" in cfg_data:
                    output_shape = cfg_data["output_shape"]
                elif "num_classes" in cfg_data:
                    output_shape = [-1, int(cfg_data["num_classes"])]
                if "architecture" in cfg_data and artifact_type != "state_dict_with_arch":
                    arch_name = cfg_data["architecture"]
                elif "model_name" in cfg_data and arch_name in {"PyTorch Model", "PyTorch State Dict (Weights Only)"}:
                    arch_name = cfg_data["model_name"]
        except Exception:
            pass

    inputs = [TensorSpec(name="input", shape=input_shape, dtype=input_dtype)]
    outputs = [TensorSpec(name="output", shape=output_shape, dtype=output_dtype)]

    class_names, num_classes = _extract_class_names(extract_dir, outputs)
    preprocessing_config = _extract_preprocessing_config(extract_dir, inputs)
    task_type = _infer_task_type(inputs, outputs)
    requires_arch = (artifact_type == "state_dict_only")

    if requires_arch:
        supported_techniques = [
            "FP16 Half-Precision Conversion (Weights-Only)",
            "INT8 Per-Tensor Quantization (Weights-Only)",
            "Weight Sharing / Codebook Clustering",
            "Full Pruning / QAT / ONNX Export (Select Architecture First)"
        ]
    else:
        supported_techniques = [
            "Unstructured Magnitude Pruning (PyTorch)",
            "Structured Channel/Filter Pruning (PyTorch)",
            "FP16 Half-Precision Conversion",
            "INT8 Dynamic Quantization",
            "Operator Fusion (Conv+BN+ReLU)",
            "Optional ONNX Deployment Export"
        ]
        if has_train:
            supported_techniques.append("Knowledge Distillation & Fine-Tuning")
        if has_calib:
            supported_techniques.append("Quantization-Aware Training / Static Calibration")

    notes = [
        f"Detected PyTorch artifact ({artifact_type.replace('_', ' ')}): {arch_name}.",
        f"Quantization state: {existing_quant_details}.",
        f"Input shape: {input_shape}",
    ]
    if requires_arch:
        notes.append(
            "This .pth/.pt file contains weights only (state_dict). Select a supported architecture preset "
            "or attach a safe config/model definition to unlock structural pruning, live evaluation, and ONNX export."
        )
    if class_names:
        notes.append(f"Loaded {len(class_names)} output class labels.")
    if not has_val:
        notes.append("No validation dataset uploaded yet. Upload a validation dataset ZIP to empirically verify task accuracy.")

    response = ModelInspectionResponse(
        session_id=session_id,
        filename=model_file.name,
        framework="pytorch",
        detected_format=f"PyTorch ({model_file.suffix.lower()})",
        upload_type=upload_type,
        pytorch_artifact_type=artifact_type,
        requires_architecture=requires_arch,
        suggested_architecture_preset=suggested_preset,
        supported_architecture_presets=SUPPORTED_ARCHITECTURE_PRESETS,
        architecture=arch_name,
        task_type=task_type,
        total_parameters=total_params,
        trainable_parameters=total_params,
        original_model_size_bytes=model_size_bytes,
        original_model_size_mb=round(model_size_bytes / (1024 * 1024), 3),
        original_zip_size_bytes=original_zip_size,
        original_zip_size_mb=round(original_zip_size / (1024 * 1024), 3),
        weight_dimensions=weight_dims,
        existing_quantization_detected=existing_quant,
        existing_quantization_details=existing_quant_details,
        inputs=inputs,
        outputs=outputs,
        configuration_files=config_files,
        class_names=class_names,
        num_classes=num_classes,
        preprocessing_config=preprocessing_config,
        has_calibration_data=has_calib,
        calibration_samples_count=calib_count,
        has_training_data=has_train,
        has_validation_data=has_val,
        supported_compression_techniques=supported_techniques,
        notes=notes
    )

    internal_context = {
        "framework": "pytorch",
        "upload_type": upload_type,
        "pytorch_artifact_type": artifact_type,
        "requires_architecture": requires_arch,
        "architecture_preset": architecture_preset,
        "num_classes_override": num_classes_override,
        "model_path": str(model_file),
        "extract_dir": str(extract_dir),
        "inputs": [i.model_dump() for i in inputs],
        "outputs": [o.model_dump() for o in outputs],
        "class_names": class_names,
        "num_classes": num_classes,
        "preprocessing_config": preprocessing_config,
        "task_type": task_type,
        "existing_quantization_detected": existing_quant,
        "has_calib": has_calib,
        "has_train": has_train,
        "has_val": has_val,
        "arch_name": arch_name,
        "total_parameters": total_params
    }
    return response, internal_context
