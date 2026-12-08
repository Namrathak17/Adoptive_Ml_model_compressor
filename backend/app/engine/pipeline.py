import os
import shutil
import zipfile
import json
import time
from pathlib import Path
from typing import Dict, Any, Callable, Optional, List
import numpy as np
import torch
import torch.nn as nn
import onnx

from backend.app.core.config import PROCESSED_DIR
from backend.app.engine.selector import select_compression_strategy
from backend.app.engine.validator import validate_models
from backend.app.engine.pytorch_loader import load_pytorch_model_safely
from backend.app.techniques.pruning import apply_unstructured_pruning, apply_structured_pruning
from backend.app.techniques.quantization import (
    convert_onnx_to_fp16,
    quantize_onnx_int8,
    quantize_pytorch_fp16,
    quantize_pytorch_int8
)
from backend.app.techniques.onnx_optimization import optimize_onnx_graph
from backend.app.techniques.distillation import run_knowledge_distillation
from backend.app.techniques.serialization import optimize_serialization
from backend.app.models.schemas import CompressionResultResponse, TechniqueRecord, ValidationMetrics

# In-memory progress tracking
PROGRESS_STATE: Dict[str, Dict[str, Any]] = {}
RESULTS_STATE: Dict[str, CompressionResultResponse] = {}

def get_session_progress(session_id: str) -> Dict[str, Any]:
    return PROGRESS_STATE.get(session_id, {
        "session_id": session_id,
        "stage": "Waiting",
        "percentage": 0,
        "message": "Initialized",
        "is_complete": False,
        "is_error": False
    })

def update_progress(session_id: str, stage: str, percentage: int, message: str, is_complete: bool = False, is_error: bool = False, error: Optional[str] = None):
    PROGRESS_STATE[session_id] = {
        "session_id": session_id,
        "stage": stage,
        "percentage": percentage,
        "message": message,
        "is_complete": is_complete,
        "is_error": is_error,
        "error": error
    }

def run_compression_pipeline(
    session_id: str,
    level: str,
    internal_context: Dict[str, Any],
    original_zip_path: Path,
    original_model_size_bytes: int,
    accuracy_target: float = 95.0,
    mode: str = "manual",
    dataset_context: Optional[Dict[str, Any]] = None,
    device_requirements: Optional[Dict[str, Any]] = None,
    export_onnx: bool = False,
) -> CompressionResultResponse:
    """
    Executes the adaptive, accuracy-aware compression pipeline:
    evaluates candidates on the held-out validation dataset (when uploaded),
    retries safer profiles if accuracy drops, verifies the final artifact loads,
    and packages a complete inference-ready downloadable ZIP.
    """
    out_dir = PROCESSED_DIR / session_id
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = out_dir / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    framework = internal_context["framework"]
    model_path = Path(internal_context["model_path"])
    extract_dir = Path(internal_context["extract_dir"])

    target_map = {
        "light_30": 30.0,
        "moderate_50": 50.0,
        "balanced": 40.0,
        "aggressive_70": 70.0,
        "aggressive": 70.0,
    }
    target_reduction = target_map.get(level, 50.0)

    try:
        from backend.app.engine.optimizer import run_multi_candidate_optimization

        def progress_cb(stage: str, pct: int, msg: str):
            update_progress(session_id, stage, pct, msg)

        # 1. Run multi-candidate generation and empirical evaluation
        selected_candidate = run_multi_candidate_optimization(
            session_id=session_id,
            original_model_path=model_path,
            original_model_size_bytes=original_model_size_bytes,
            framework=framework,
            level=level,
            accuracy_target=accuracy_target,
            extract_dir=extract_dir,
            work_dir=temp_dir,
            internal_context=internal_context,
            progress_callback=progress_cb,
            mode=mode,
            dataset_context=dataset_context,
            device_requirements=device_requirements,
        )

        if selected_candidate.adaptive_plan:
            target_reduction = float(selected_candidate.adaptive_plan.get("target_reduction_percentage", target_reduction))

        final_compressed_model = out_dir / model_path.name
        shutil.copy2(selected_candidate.model_path, final_compressed_model)

        # Verify compressed model loads independently before packaging (using safe audit loader)
        if framework == "onnx":
            import onnxruntime as ort
            _ = ort.InferenceSession(str(final_compressed_model), providers=["CPUExecutionProvider"])
        else:
            _ = load_pytorch_model_safely(
                final_compressed_model,
                extract_dir,
                architecture_preset=internal_context.get("architecture_preset"),
                num_classes_override=internal_context.get("num_classes_override"),
            )

        # Optional ONNX deployment export for PyTorch uploads
        exported_onnx_path: Optional[Path] = None
        if framework == "pytorch" and export_onnx:
            from backend.app.engine.adapters import export_pytorch_model_to_onnx
            update_progress(session_id, "Exporting ONNX Deployment Model", 89, "Exporting compressed PyTorch model to verified ONNX format...")
            candidate_onnx_out = out_dir / f"{model_path.stem}_compressed.onnx"
            exported_onnx_path = export_pytorch_model_to_onnx(
                final_compressed_model,
                extract_dir,
                internal_context,
                candidate_onnx_out,
            )

        precision_used = selected_candidate.precision
        applied_techniques = selected_candidate.techniques_applied
        skipped_techniques = selected_candidate.techniques_skipped
        validation_result = selected_candidate.validation
        actual_model_reduction = selected_candidate.reduction_percentage
        compressed_model_size = final_compressed_model.stat().st_size

        # 2. Packaging Downloadable ZIP
        update_progress(session_id, "Generating downloadable ZIP", 92, "Assembling compressed model, labels, preprocessing config, metadata, and validation report...")

        dataset_summary = None
        if dataset_context:
            dataset_summary = {
                "dataset_filename": dataset_context.get("dataset_filename"),
                "format": dataset_context.get("format"),
                "total_images": dataset_context.get("total_images"),
                "test_samples_count": dataset_context.get("test_samples_count"),
                "calibration_samples_count": dataset_context.get("calibration_samples_count"),
                "split_strategy": dataset_context.get("split_strategy"),
                "classes_match_status": dataset_context.get("classes_match_status"),
            }

        compression_cfg = {
            "compression_mode": mode,
            "requested_level": level,
            "target_reduction_percentage": target_reduction,
            "accuracy_target": accuracy_target,
            "device_requirements": device_requirements,
            "adaptive_plan": selected_candidate.adaptive_plan,
            "best_configuration_selected": selected_candidate.config_name,
            "compressed_precision": precision_used,
            "retry_history": selected_candidate.retry_history,
        }

        download_zip_path = out_dir / f"compressed_{session_id}.zip"
        _create_downloadable_package(
            zip_dest=download_zip_path,
            compressed_model=final_compressed_model,
            framework=framework,
            extract_dir=extract_dir,
            internal_context=internal_context,
            precision=precision_used,
            actual_reduction=actual_model_reduction,
            validation=validation_result,
            applied_techniques=applied_techniques,
            compression_cfg=compression_cfg,
            dataset_summary=dataset_summary,
            exported_onnx_path=exported_onnx_path,
        )

        final_zip_size = download_zip_path.stat().st_size
        orig_zip_size = original_zip_path.stat().st_size
        actual_zip_reduction = ((orig_zip_size - final_zip_size) / orig_zip_size) * 100.0 if orig_zip_size > 0 else 0.0

        storage_saved = max(0, original_model_size_bytes - compressed_model_size)
        is_reduction_achieved = compressed_model_size < original_model_size_bytes
        compression_ratio = round(original_model_size_bytes / max(1, compressed_model_size), 2)
        size_reduction_mb = round((original_model_size_bytes - compressed_model_size) / (1024 * 1024), 3)
        warning_msg = None if is_reduction_achieved else f"Warning: Compressed model size ({round(compressed_model_size / (1024 * 1024), 3)} MB) is not smaller than original model ({round(original_model_size_bytes / (1024 * 1024), 3)} MB)."

        result = CompressionResultResponse(
            session_id=session_id,
            status="completed",
            compression_mode=mode,
            requested_level=level,
            target_reduction_percentage=target_reduction,
            actual_model_reduction_percentage=round(actual_model_reduction, 2),
            actual_zip_reduction_percentage=round(actual_zip_reduction, 2),
            original_model_size_bytes=original_model_size_bytes,
            original_model_size_mb=round(original_model_size_bytes / (1024 * 1024), 3),
            compressed_model_size_bytes=compressed_model_size,
            compressed_model_size_mb=round(compressed_model_size / (1024 * 1024), 3),
            original_zip_size_bytes=orig_zip_size,
            original_zip_size_mb=round(orig_zip_size / (1024 * 1024), 3),
            compressed_zip_size_bytes=final_zip_size,
            compressed_zip_size_mb=round(final_zip_size / (1024 * 1024), 3),
            storage_saved_bytes=storage_saved,
            storage_saved_mb=round(storage_saved / (1024 * 1024), 3),
            compression_ratio=compression_ratio,
            size_reduction_mb=size_reduction_mb,
            is_reduction_achieved=is_reduction_achieved,
            warning_message=warning_msg,
            original_precision="FP32",
            compressed_precision=precision_used,
            accuracy_target=accuracy_target,
            accuracy_retention=validation_result.accuracy_retention,
            accuracy_difference=validation_result.accuracy_difference,
            meets_accuracy_target=validation_result.meets_accuracy_target,
            candidate_count=validation_result.candidate_configurations_evaluated,
            best_configuration_selected=selected_candidate.config_name,
            adaptive_plan=selected_candidate.adaptive_plan,
            retry_history=selected_candidate.retry_history,
            dataset_summary=dataset_summary,
            techniques_applied=applied_techniques,
            techniques_skipped=skipped_techniques,
            validation=validation_result,
            candidate_evaluations=getattr(selected_candidate, "all_candidates_summary", None),
            single_prediction_sample=validation_result.single_prediction_sample,
            exported_onnx_filename=exported_onnx_path.name if exported_onnx_path else None,
            download_url=f"/api/download/{session_id}"
        )

        RESULTS_STATE[session_id] = result
        status_summary = (
            f"Verified accuracy: {validation_result.compressed_accuracy}% (Original: {validation_result.original_accuracy}%)."
            if validation_result.accuracy_verified
            else f"Accuracy unverified (no dataset provided); output cosine similarity: {validation_result.cosine_similarity}."
        )
        update_progress(
            session_id,
            "Completed",
            100,
            f"Compression complete! Selected {selected_candidate.config_name} ({round(actual_model_reduction, 1)}% size reduction). {status_summary}",
            is_complete=True,
        )
        return result

    except Exception as e:
        import traceback
        err_msg = f"{str(e)}\n{traceback.format_exc()}"
        update_progress(session_id, "Failed", 100, f"Error: {str(e)}", is_error=True, error=str(e))
        raise RuntimeError(f"Compression failed: {err_msg}")

def _create_downloadable_package(
    zip_dest: Path,
    compressed_model: Path,
    framework: str,
    extract_dir: Path,
    internal_context: Dict[str, Any],
    precision: str,
    actual_reduction: float,
    validation: ValidationMetrics,
    applied_techniques: List[TechniqueRecord],
    compression_cfg: Optional[Dict[str, Any]] = None,
    dataset_summary: Optional[Dict[str, Any]] = None,
    exported_onnx_path: Optional[Path] = None,
):
    """
    Creates an inference-ready downloadable ZIP that 100% preserves
    the user's original directory structure, scripts (__main__.py), configs,
    sample images, and CLI execution entry points, while replacing the model
    with the genuine compressed artifact.
    """
    orig_model_path = Path(internal_context["model_path"])
    try:
        rel_model_path = orig_model_path.relative_to(extract_dir)
    except ValueError:
        rel_model_path = Path(orig_model_path.name)

    target_model_str = str(rel_model_path).replace("\\", "/")

    with zipfile.ZipFile(zip_dest, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. Copy ALL original extracted files, preserving exact relative directory paths
        existing_filenames = set()
        has_main_py = False
        has_run_bat = False
        has_infer_py = False
        has_readme = False

        MODEL_EXTENSIONS = {".onnx", ".pth", ".pt", ".tflite", ".h5"}

        for item in extract_dir.rglob("*"):
            if item.is_file():
                rel_path = item.relative_to(extract_dir)
                rel_str = str(rel_path).replace("\\", "/")
                existing_filenames.add(rel_str.lower())
                
                # Check for existing entrypoints
                if rel_path.name.lower() == "__main__.py":
                    has_main_py = True
                if rel_path.name.lower() == "run.bat":
                    has_run_bat = True
                if rel_path.name.lower() == "infer.py":
                    has_infer_py = True
                if rel_path.name.lower() == "readme.md":
                    has_readme = True

                # If this file is the model being replaced, write the compressed model instead!
                if rel_path == rel_model_path or item.name == compressed_model.name:
                    zf.write(compressed_model, arcname=rel_str)
                elif item.suffix.lower() in MODEL_EXTENSIONS:
                    # Exclude alternative uncompressed model checkpoints so the downloadable package is genuinely compressed
                    continue
                else:
                    zf.write(item, arcname=rel_str)

        # Include optional ONNX deployment artifact when exported from PyTorch
        if exported_onnx_path and exported_onnx_path.exists():
            zf.write(exported_onnx_path, arcname=exported_onnx_path.name)

        # 2. Input / Output specs & Model Metadata
        if "io_specs.json" not in existing_filenames:
            io_data = {
                "inputs": internal_context.get("inputs", []),
                "outputs": internal_context.get("outputs", []),
                "framework": framework,
                "precision": precision,
                "model_path": target_model_str
            }
            zf.writestr("io_specs.json", json.dumps(io_data, indent=2))

        if "model_metadata.json" not in existing_filenames:
            meta_data = {
                "architecture": internal_context.get("arch_name", "ML Model"),
                "framework": framework,
                "precision": precision,
                "total_parameters": internal_context.get("total_parameters", 0),
                "num_classes": internal_context.get("num_classes", 0),
                "class_names": internal_context.get("class_names", []),
                "model_file": target_model_str,
            }
            zf.writestr("model_metadata.json", json.dumps(meta_data, indent=2))

        # 2b. Preprocessing & Compression Configurations
        if "preprocessing_config.json" not in existing_filenames:
            prep_cfg = internal_context.get("preprocessing_config", {})
            zf.writestr("preprocessing_config.json", json.dumps(prep_cfg, indent=2))

        if "compression_config.json" not in existing_filenames:
            zf.writestr("compression_config.json", json.dumps({
                **(compression_cfg or {}),
                "techniques_applied": [t.model_dump() for t in applied_techniques],
            }, indent=2))

        if (
            internal_context.get("class_names")
            and "config/class_names.json" not in existing_filenames
            and "class_names.json" not in existing_filenames
        ):
            zf.writestr("config/class_names.json", json.dumps(internal_context["class_names"], indent=2))

        # 3. Compression & Validation Report
        report_data = {
            "model_name": compressed_model.name,
            "relative_path": target_model_str,
            "framework": framework,
            "precision": precision,
            "actual_reduction_percentage": round(actual_reduction, 2),
            "dataset_summary": dataset_summary,
            "compression_config": compression_cfg,
            "techniques_applied": [t.model_dump() for t in applied_techniques],
            "validation": validation.model_dump()
        }
        if "compression_report.json" not in existing_filenames:
            zf.writestr("compression_report.json", json.dumps(report_data, indent=2))
        else:
            zf.writestr("edgeplantai_validation_report.json", json.dumps(report_data, indent=2))

        # 4. Requirements.txt
        if "requirements.txt" not in existing_filenames:
            if framework == "onnx":
                reqs = "onnxruntime>=1.16.0\nnumpy>=1.24.0\nPillow>=9.0.0\n"
            else:
                reqs = "torch>=2.0.0\nnumpy>=1.24.0\nPillow>=9.0.0\n"
            zf.writestr("requirements.txt", reqs)

        # 5. Universal Inference Script
        if framework == "onnx":
            infer_code = f'''"""
EdgePlantAI Universal Inference Script (ONNX Runtime)
Model: {target_model_str}
Precision: {precision}
Architecture: Universal Drop-in Replacement for Any ML Model
"""
import sys
import os
import time
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

def find_resource(filename):
    candidates = [
        filename,
        os.path.basename(filename),
        f"models/{{os.path.basename(filename)}}",
        f"weights/{{os.path.basename(filename)}}",
        f"config/{{os.path.basename(filename)}}",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return filename

def find_labels():
    candidates = [
        "config/class_mapping.json", "config/class_names.json", "class_names.json", "labels.json",
        "config/labels.json", "classes.json", "labels.txt", "config/labels.txt",
        "classes.txt", "categories.json"
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                if c.endswith(".json"):
                    with open(c, "r", encoding="utf-8") as f:
                        d = json.load(f)
                        if isinstance(d, list):
                            return d
                        elif isinstance(d, dict):
                            if "idx_to_class" in d and isinstance(d["idx_to_class"], dict):
                                d = d["idx_to_class"]
                            elif "classes" in d and isinstance(d["classes"], list):
                                return d["classes"]
                            try:
                                return [d[str(i)] for i in sorted(int(k) for k in d.keys())]
                            except Exception:
                                return list(d.values())
                else:
                    return [line.strip() for line in open(c, "r", encoding="utf-8") if line.strip()]
            except Exception:
                pass
    return None

def load_preprocessing_config():
    for p in ["preprocessing_config.json", "config/model_config.json", "model_metadata.json"]:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "preprocessing" in data and isinstance(data["preprocessing"], dict):
                    return data["preprocessing"]
                if "mean" in data or "resize" in data:
                    return data
            except Exception:
                pass
    return {{}}

def clean_user_path(raw_path):
    """Normalizes pasted, quoted, file://, or PowerShell-dragged paths (& '...')."""
    from urllib.parse import unquote
    p = (raw_path or "").strip()
    while p:
        prev = p
        if p.startswith("& "):
            p = p[2:].strip()
        if (len(p) >= 2) and ((p[0] == '"' and p[-1] == '"') or (p[0] == "'" and p[-1] == "'")):
            p = p[1:-1].strip()
        p = p.strip('"').strip("'").strip()
        if p.lower().startswith("file:///"):
            p = unquote(p[8:]).replace("/", os.sep)
        if p == prev:
            break
    if not p:
        return ""
    p = os.path.expandvars(os.path.expanduser(p))
    if not os.path.exists(p):
        alt = os.path.abspath(os.path.join("..", p))
        if os.path.exists(alt):
            return alt
    return p

def find_sample_file(extensions):
    matches = []
    for root, dirs, files in os.walk("."):
        dirs.sort()
        for f in sorted(files):
            ext = os.path.splitext(f)[1].lower()
            if ext in extensions and not f.startswith("."):
                matches.append(os.path.join(root, f))
    if not matches:
        return None
    matches.sort(key=lambda p: (0 if ("sample" in p.lower() or "leaf" in p.lower()) else 1, p))
    return matches[0]

def prepare_inputs(session, user_arg=None):
    inputs = session.get_inputs()
    prep_cfg = load_preprocessing_config()
    feed = {{}}
    modality_desc = []
    
    for inp in inputs:
        name = inp.name
        shape = [1 if (d is None or isinstance(d, str) or d < 0) else d for d in inp.shape]
        if not shape:
            shape = [1, 3, 224, 224]
        
        type_str = inp.type.lower()
        dtype = np.float16 if "float16" in type_str else (
                np.int64 if "int64" in type_str else (
                np.int32 if "int32" in type_str else (
                bool if "bool" in type_str else np.float32)))
        
        # 1. 4D Vision input: [B, C, H, W] or [B, H, W, C]
        if len(shape) == 4 and (shape[1] in [1, 3, 4] or shape[3] in [1, 3, 4]):
            channels_first = shape[1] in [1, 3, 4]
            c = shape[1] if channels_first else shape[3]
            h = shape[2] if channels_first else shape[1]
            w = shape[3] if channels_first else shape[2]
            
            img_path = None
            if user_arg and os.path.exists(user_arg):
                img_path = user_arg
            else:
                sample = find_sample_file([".jpg", ".jpeg", ".png", ".bmp", ".webp"])
                if sample:
                    img_path = sample
            
            if img_path:
                try:
                    from PIL import Image, ImageOps
                    img = Image.open(img_path)
                    img = ImageOps.exif_transpose(img)
                    img = img.convert("RGB" if c == 3 else ("L" if c == 1 else "RGBA"))
                    crop_dims = prep_cfg.get("crop_size")
                    resize_dims = prep_cfg.get("resize")
                    if (
                        isinstance(crop_dims, list) and len(crop_dims) == 2
                        and isinstance(resize_dims, list) and len(resize_dims) == 2
                        and tuple(int(x) for x in resize_dims) != tuple(int(x) for x in crop_dims)
                    ):
                        target_dim = int(resize_dims[0])
                        iw, ih = img.size
                        if iw < ih:
                            nw = target_dim
                            nh = max(int(crop_dims[1]), int(ih * (target_dim / max(1, iw))))
                        else:
                            nh = target_dim
                            nw = max(int(crop_dims[0]), int(iw * (target_dim / max(1, ih))))
                        img = img.resize((nw, nh), Image.Resampling.BILINEAR)
                        left = max(0, (nw - int(crop_dims[0])) // 2)
                        top = max(0, (nh - int(crop_dims[1])) // 2)
                        img = img.crop((left, top, left + int(crop_dims[0]), top + int(crop_dims[1])))
                    else:
                        img = img.resize((w, h), Image.Resampling.BILINEAR)
                    rescale = float(prep_cfg.get("rescale", 1.0 / 255.0))
                    arr = np.array(img, dtype=np.float32) * rescale
                    if c == 3:
                        norm = prep_cfg.get("normalization", prep_cfg)
                        mean = np.array(norm.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
                        std = np.array(norm.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
                        arr = (arr - mean) / np.maximum(std, 1e-6)
                    if channels_first:
                        arr = np.transpose(arr, (2, 0, 1)) if c in [3, 4] else np.expand_dims(arr, 0)
                    elif c == 1 and arr.ndim == 2:
                        arr = np.expand_dims(arr, -1)
                    feed[name] = np.expand_dims(arr, 0).astype(dtype)
                    modality_desc.append(f"Image Specimen: {{os.path.basename(img_path)}} (resized to {{w}}x{{h}}x{{c}})")
                    continue
                except Exception as exc:
                    print(f"[Warning] Failed to decode image '{{img_path}}': {{exc}}", file=sys.stderr)
            
            feed[name] = np.random.randn(*shape).astype(dtype)
            modality_desc.append(f"Synthetic Vision Tensor (shape: {{shape}})")
        
        # 2. 2D Tabular input: [B, D]
        elif len(shape) == 2 and dtype in [np.float32, np.float16]:
            arr = None
            if user_arg and os.path.exists(user_arg) and user_arg.endswith((".csv", ".npy", ".txt")):
                try:
                    if user_arg.endswith(".npy"):
                        arr = np.load(user_arg)[:1]
                    elif user_arg.endswith(".csv"):
                        arr = np.loadtxt(user_arg, delimiter=",", max_rows=1)
                        if arr.ndim == 1: arr = np.expand_dims(arr, 0)
                except Exception:
                    pass
            if arr is None or arr.shape[-1] != shape[-1]:
                arr = np.random.randn(*shape)
                modality_desc.append(f"Synthetic Feature Vector (shape: {{shape}})")
            else:
                modality_desc.append(f"Feature Data: {{os.path.basename(user_arg)}}")
            feed[name] = arr.astype(dtype)
        
        # 3. Integer / Index input (NLP / Token IDs)
        elif "int" in type_str:
            feed[name] = np.random.randint(0, 100, size=shape, dtype=dtype)
            modality_desc.append(f"Token/Index Tensor (shape: {{shape}}, dtype: {{dtype}})")
        
        # 4. General tensor
        else:
            feed[name] = np.random.randn(*shape).astype(dtype)
            modality_desc.append(f"Standard Tensor (shape: {{shape}}, dtype: {{dtype}})")
            
    return feed, modality_desc

def main():
    model_path = find_resource("{target_model_str}")
    if not os.path.exists(model_path):
        model_path = "{compressed_model.name}"

    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    # Check for user input or drag-and-drop
    user_arg = None
    if len(sys.argv) > 1:
        raw_arg = " ".join(sys.argv[1:])
        cleaned = clean_user_path(raw_arg)
        if not cleaned or not os.path.exists(cleaned):
            print(f"[ERROR] Input file not found: '{{cleaned or raw_arg}}'", file=sys.stderr)
            sys.exit(1)
        user_arg = cleaned
    elif sys.stdin and sys.stdin.isatty():
        first_input = session.get_inputs()[0]
        shape = first_input.shape
        is_image_model = len(shape) == 4
        
        print("\\n" + "=" * 65)
        print("  MODEL INFERENCE - INPUT SELECTION")
        print("=" * 65)
        prompt_label = "Image path (or press Enter): " if is_image_model else "Data path (or press Enter): "
        if is_image_model:
            print("  • Type or DRAG-AND-DROP an image path below, OR")
            print("  • Press ENTER to run automatic sample/test specimen")
        else:
            print("  • Provide path to input data (.csv/.npy), OR")
            print("  • Press ENTER to run automatic test tensor")
        print("-" * 65)
        while True:
            try:
                raw_val = input(prompt_label)
            except (EOFError, KeyboardInterrupt):
                break
            if not raw_val.strip():
                break
            cleaned = clean_user_path(raw_val)
            if cleaned and os.path.exists(cleaned):
                user_arg = cleaned
                break
            print(f"[Warning] File not found: '{{cleaned or raw_val.strip()}}'. Try again or press Enter for default sample.")

    feed, modality_desc = prepare_inputs(session, user_arg)

    t0 = time.perf_counter()
    outputs = session.run(None, feed)
    latency = (time.perf_counter() - t0) * 1000.0

    print("\\n" + "=" * 65)
    print("COMPRESSED MODEL INFERENCE RESULT")
    print("=" * 65)
    print(f"Model Ingested  : {{model_path}} (Compressed {precision})")
    print(f"Input Specs     : {{', '.join(modality_desc)}}")
    print(f"Inference Time  : {{latency:.2f}} ms (CPU)")
    print("-" * 65)

    primary_out = np.array(outputs[0])
    labels = find_labels()

    # Classification output: 1D or 2D logits
    if (primary_out.ndim in [1, 2]) and (primary_out.shape[-1] > 1):
        logits = primary_out[0] if primary_out.ndim == 2 else primary_out
        exp_x = np.exp(logits - np.max(logits))
        probs = exp_x / np.sum(exp_x)
        
        best_idx = int(np.argmax(probs))
        best_name = labels[best_idx] if (labels and best_idx < len(labels)) else f"Disease Class {{best_idx}}"
        best_conf = probs[best_idx] * 100.0
        
        print(f"Predicted Disease     : {{best_name}}")
        print(f"Prediction Confidence : {{best_conf:.2f}}%")
        print("=" * 65 + "\\n")
    else:
        # Regression / Continuous / Multi-dim output
        print(f"Output Shape    : {{list(primary_out.shape)}}")
        print(f"Output Dtype    : {{primary_out.dtype}}")
        print(f"Value Summary   : Min={{float(np.min(primary_out)):.4f}}, Max={{float(np.max(primary_out)):.4f}}, Mean={{float(np.mean(primary_out)):.4f}}")
        preview = primary_out.flatten()[:min(8, primary_out.size)]
        print(f"Sample Output   : {{preview}}")
    print("=" * 65 + "\\n")

if __name__ == "__main__":
    main()
'''
        else:
            # PyTorch runner
            infer_code = f'''"""
EdgePlantAI Universal Inference Script (PyTorch)
Model: {target_model_str}
Precision: {precision}
Architecture: Universal Drop-in Replacement for Any ML Model
"""
import sys
import os
import time
import json
from pathlib import Path
import numpy as np
import torch

def find_resource(filename):
    candidates = [
        filename,
        os.path.basename(filename),
        f"models/{{os.path.basename(filename)}}",
        f"weights/{{os.path.basename(filename)}}",
        f"config/{{os.path.basename(filename)}}",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return filename

def find_labels():
    candidates = [
        "config/class_mapping.json", "config/class_names.json", "class_names.json", "labels.json",
        "config/labels.json", "classes.json", "labels.txt", "config/labels.txt",
        "classes.txt", "categories.json"
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                if c.endswith(".json"):
                    with open(c, "r", encoding="utf-8") as f:
                        d = json.load(f)
                        if isinstance(d, list):
                            return d
                        elif isinstance(d, dict):
                            if "idx_to_class" in d and isinstance(d["idx_to_class"], dict):
                                d = d["idx_to_class"]
                            elif "classes" in d and isinstance(d["classes"], list):
                                return d["classes"]
                            try:
                                return [d[str(i)] for i in sorted(int(k) for k in d.keys())]
                            except Exception:
                                return list(d.values())
                else:
                    return [line.strip() for line in open(c, "r", encoding="utf-8") if line.strip()]
            except Exception:
                pass
    return None

def main():
    model_file = find_resource("{target_model_str}")
    if not os.path.exists(model_file):
        model_file = "{compressed_model.name}"
    print(f"Loading compressed PyTorch model: {{model_file}}...")
    try:
        model = torch.load(model_file, map_location="cpu")
    except Exception:
        model = torch.load(model_file, map_location="cpu", weights_only=False)
    
    print("Model loaded successfully!")
    labels = find_labels()
    
    if hasattr(model, "eval"):
        model.eval()
        try:
            is_fp16 = next(model.parameters()).dtype == torch.float16
        except Exception:
            is_fp16 = False
            
        dummy_input = torch.randn(1, 3, 224, 224)
        inp = dummy_input.half() if is_fp16 else dummy_input
        
        t0 = time.perf_counter()
        with torch.no_grad():
            try:
                out = model(inp)
            except Exception:
                # Try 2D feature input
                inp = torch.randn(1, 10).half() if is_fp16 else torch.randn(1, 10)
                out = model(inp)
        latency = (time.perf_counter() - t0) * 1000.0
        
        print("\\n" + "=" * 65)
        print("COMPRESSED MODEL INFERENCE RESULT")
        print("=" * 65)
        print(f"Model Ingested  : {{model_file}} (Compressed {precision})")
        print(f"Inference Time  : {{latency:.2f}} ms (CPU)")
        print(f"Output Shape    : {{list(out.shape)}}")
        print("-" * 65)
        if out.ndim in [1, 2] and out.shape[-1] > 1:
            raw = out[0] if out.ndim == 2 else out
            probs = torch.softmax(raw.float(), dim=-1).numpy()
            best_idx = int(np.argmax(probs))
            best_name = labels[best_idx] if (labels and best_idx < len(labels)) else f"Disease Class {{best_idx}}"
            best_conf = probs[best_idx] * 100.0
            print(f"Predicted Disease     : {{best_name}}")
            print(f"Prediction Confidence : {{best_conf:.2f}}%")
        print("=" * 65 + "\\n")
    else:
        print("Compressed model checkpoint contains state_dict weights.")

if __name__ == "__main__":
    main()
'''

        # 6. Save inference script (preserve original infer.py if already present)
        if not has_infer_py:
            zf.writestr("infer.py", infer_code)
        else:
            zf.writestr("edgeplantai_runner.py", infer_code)

        # 7. If original archive didn't have __main__.py, write infer_code as __main__.py so python archive.zip works directly!
        if not has_main_py:
            zf.writestr("__main__.py", infer_code)

        # 8. Write or upgrade run.bat
        run_bat_code = f"""@echo off
setlocal
title EdgePlantAI Compressed Model Runner
echo ========================================================
echo   EdgePlantAI - Running Compressed Model ({compressed_model.name})
echo ========================================================

REM 1. Try Python 3.13 via launcher
py -3.13 -c "import sys" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    if exist __main__.py (
        py -3.13 __main__.py %*
        goto :done
    )
    if exist infer.py (
        py -3.13 infer.py %*
        goto :done
    )
    if exist edgeplantai_runner.py (
        py -3.13 edgeplantai_runner.py %*
        goto :done
    )
)

REM 2. Try default py launcher
py -3 -c "import sys" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    if exist __main__.py (
        py -3 __main__.py %*
        goto :done
    )
    if exist infer.py (
        py -3 infer.py %*
        goto :done
    )
    if exist edgeplantai_runner.py (
        py -3 edgeplantai_runner.py %*
        goto :done
    )
)

REM 3. Try standard python executable
python -c "import sys" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    if exist __main__.py (
        python __main__.py %*
        goto :done
    )
    if exist infer.py (
        python infer.py %*
        goto :done
    )
    if exist edgeplantai_runner.py (
        python edgeplantai_runner.py %*
        goto :done
    )
)

echo [ERROR] No working Python installation found in PATH.
echo Please install Python 3.10+ and add it to your PATH.

:done
echo.
pause
"""
        if not has_run_bat:
            zf.writestr("run.bat", run_bat_code)
        else:
            zf.writestr("run_compressed.bat", run_bat_code)

        # 9. README.md
        readme_md = f"""# EdgePlantAI – Compressed Model Package

### Model Overview
- **Model File**: `{target_model_str}`
- **Framework**: `{framework.upper()}`
- **Precision**: `{precision}`
- **Actual Size Reduction**: **{actual_reduction:.1f}%**
- **Inference Latency**: {validation.compressed_latency_ms} ms (Original: {validation.original_latency_ms} ms)

### Running Inference
You can run this package in two ways:
1. **Direct batch runner (recommended):**
   Double-click `run.bat` or run:
   ```powershell
   .\\run.bat
   ```
2. **Direct Python execution:**
   ```powershell
   py -3.13 __main__.py
   # or
   py -3.13 infer.py
   # or directly as a zipapp:
   py -3.13 {zip_dest.name}
   ```

### Compression Techniques Applied
{chr(10).join(f"- **{t.name}**: {t.description}" for t in applied_techniques)}
"""
        if not has_readme:
            zf.writestr("README.md", readme_md)
        else:
            zf.writestr("COMPRESSION_README.md", readme_md)


