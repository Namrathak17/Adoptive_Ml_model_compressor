from pathlib import Path
from typing import Dict, Any, List, Optional

from backend.app.models.schemas import ValidationMetrics, AdaptiveDeviceRequirements
from backend.app.engine.validator import validate_models
from backend.app.engine.selector import analyze_adaptive_requirements
from backend.app.engine.adapters import get_compression_adapter, CandidateResult


def _check_candidate_accuracy(
    val: ValidationMetrics,
    mode: str,
    accuracy_target: float,
    min_accuracy_req: Optional[float],
) -> bool:
    """Evaluates whether a candidate satisfies the user's accuracy constraint cleanly."""
    if val.accuracy_verified and val.compressed_accuracy is not None and val.original_accuracy is not None:
        if mode == "auto" and min_accuracy_req is not None:
            return val.compressed_accuracy >= min_accuracy_req
        retention = val.accuracy_retention if val.accuracy_retention is not None else 0.0
        return retention >= accuracy_target
    sim_pct = (val.cosine_similarity or 0.0) * 100.0
    required_sim = min(accuracy_target, 96.0)
    if val.prediction_concordance_pct is not None:
        return (sim_pct >= required_sim) and (val.prediction_concordance_pct >= min(accuracy_target, 90.0))
    return sim_pct >= required_sim


def run_multi_candidate_optimization(
    session_id: str,
    original_model_path: Path,
    original_model_size_bytes: int,
    framework: str,
    level: str,  # 'light_30', 'moderate_50', 'aggressive_70', 'balanced', 'aggressive', 'auto'
    accuracy_target: float,
    extract_dir: Path,
    work_dir: Path,
    internal_context: Dict[str, Any],
    progress_callback: Any,
    mode: str = "manual",
    dataset_context: Optional[Dict[str, Any]] = None,
    device_requirements: Optional[Dict[str, Any]] = None,
) -> CandidateResult:
    """
    Adaptive Accuracy-Aware Multi-Candidate Optimization Engine:
    1. Dispatches candidate generation to format-specific adapter (ONNX or PyTorch).
    2. Validates all candidates on the exact same held-out test split.
    3. Selects the smallest model that meets minimum accuracy & device constraints (Mode A)
       or matches requested 30%/50%/70% target safely with automatic retry fallback (Mode B).
    """
    candidates_dir = work_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    val_data_path = next(
        (f for f in extract_dir.rglob("*") if f.is_file() and "val" in f.name.lower() and f.suffix.lower() in {".npy", ".npz"}),
        None,
    )
    val_targets_path = next(
        (f for f in extract_dir.rglob("*") if f.is_file() and ("val_tgt" in f.name.lower() or "val_target" in f.name.lower() or "val_labels" in f.name.lower()) and f.suffix.lower() == ".npy"),
        None,
    )
    train_data_path = (
        Path(dataset_context["train_npz_path"])
        if dataset_context and dataset_context.get("train_npz_path") and Path(dataset_context["train_npz_path"]).exists()
        else next((f for f in extract_dir.rglob("*") if f.is_file() and ("train" in f.name.lower() or "distil" in f.name.lower()) and f.suffix.lower() in {".npy", ".npz"}), None)
    )
    calib_file = (
        Path(dataset_context["calib_npy_path"])
        if dataset_context and dataset_context.get("calib_npy_path") and Path(dataset_context["calib_npy_path"]).exists()
        else next((f for f in extract_dir.rglob("*.npy") if "calib" in f.name.lower()), None)
    )

    input_specs = internal_context.get("inputs", [])
    output_specs = internal_context.get("outputs", [])
    orig_mb = original_model_size_bytes / (1024.0 * 1024.0)

    adaptive_plan_dict: Optional[Dict[str, Any]] = None
    device_req_obj: Optional[AdaptiveDeviceRequirements] = None
    min_accuracy_req: Optional[float] = None

    if mode == "auto":
        device_req_obj = AdaptiveDeviceRequirements(**(device_requirements or {}))
        min_accuracy_req = float(device_req_obj.min_accuracy)
        plan = analyze_adaptive_requirements(
            framework=framework,
            original_model_size_mb=orig_mb,
            total_parameters=int(internal_context.get("total_parameters") or 0),
            has_calibration=bool(calib_file),
            has_training=bool(train_data_path),
            device_req=device_req_obj,
            has_dataset=bool(dataset_context),
        )
        adaptive_plan_dict = plan.model_dump()
        effective_level = plan.recommended_level
    else:
        effective_level = level

    target_threshold_val = min_accuracy_req if (mode == "auto" and min_accuracy_req) else accuracy_target

    def _run_val(comp_path: Path) -> ValidationMetrics:
        return validate_models(
            original_model_path=original_model_path,
            compressed_model_path=comp_path,
            framework=framework,
            input_specs=input_specs,
            output_specs=output_specs,
            val_data_path=val_data_path,
            val_targets_path=val_targets_path,
            extract_dir=extract_dir,
            dataset_context=dataset_context,
            internal_context=internal_context,
        )

    def _check_acc(val: ValidationMetrics) -> bool:
        return _check_candidate_accuracy(val, mode, accuracy_target, min_accuracy_req)

    # Dispatch to modular format-specific compression adapter
    adapter = get_compression_adapter(framework)
    evaluated_candidates, retry_history = adapter.build_candidates(
        original_model_path=original_model_path,
        original_model_size_bytes=original_model_size_bytes,
        candidates_dir=candidates_dir,
        internal_context=internal_context,
        calib_file=calib_file,
        train_data_path=train_data_path,
        validate_fn=_run_val,
        check_accuracy_fn=_check_acc,
        progress_callback=progress_callback,
        target_threshold_val=target_threshold_val,
    )

    # -------------------------------------------------------------
    # SELECTION + ACCURACY-AWARE AUTOMATIC FALLBACK RETRY
    # -------------------------------------------------------------
    progress_callback(
        "Selecting Optimal Profile",
        82,
        f"Benchmarking {len(evaluated_candidates)} candidate models against accuracy & device constraints...",
    )

    def _acc_score(c: CandidateResult) -> float:
        if c.validation.accuracy_verified and c.validation.compressed_accuracy is not None:
            return float(c.validation.compressed_accuracy)
        if c.validation.prediction_concordance_pct is not None:
            return float(0.6 * c.validation.prediction_concordance_pct + 0.4 * (c.validation.cosine_similarity or 0.0) * 100.0)
        return float((c.validation.cosine_similarity or 0.0) * 100.0)

    genuine_smaller = [c for c in evaluated_candidates if c.model_size_bytes < original_model_size_bytes]
    pool = genuine_smaller if genuine_smaller else evaluated_candidates
    qualified = [c for c in pool if c.meets_target]

    selected_candidate: Optional[CandidateResult] = None

    if mode == "auto" and device_req_obj is not None:
        max_mb = adaptive_plan_dict["effective_size_budget_mb"] if adaptive_plan_dict else (orig_mb * 0.65)
        max_ram_mb = float(device_req_obj.available_ram_gb) * 1024.0
        priority = device_req_obj.priority

        within_device = [
            c for c in qualified
            if (c.model_size_bytes / (1024.0 * 1024.0)) <= max_mb
            and (c.validation.compressed_memory_mb or 0.0) <= max_ram_mb
        ]

        if not within_device and qualified:
            retry_history.append(
                f"Device size budget ({max_mb:.2f} MB) could not be met simultaneously with "
                f"{device_req_obj.min_accuracy}% accuracy; selecting smallest accuracy-preserving model."
            )
            within_device = qualified

        if within_device:
            if priority == "Accuracy":
                within_device.sort(key=lambda c: (_acc_score(c), c.reduction_percentage), reverse=True)
            elif priority == "Faster Inference":
                within_device.sort(key=lambda c: (c.validation.compressed_latency_ms, c.model_size_bytes))
            else:
                # Choose the SMALLEST model satisfying minimum accuracy & device requirements
                within_device.sort(key=lambda c: (c.model_size_bytes, -_acc_score(c)))
            selected_candidate = within_device[0]
        else:
            retry_history.append(
                "Auto-Retry Fallback: No compressed candidate satisfied minimum accuracy target; "
                "selecting highest-accuracy compressed configuration and raising warning."
            )
            pool.sort(key=lambda c: (_acc_score(c), c.reduction_percentage), reverse=True)
            selected_candidate = pool[0]

    else:
        if effective_level in {"light_30"}:
            if qualified:
                light_cands = [c for c in qualified if c.profile_tier == "light"]
                cand_list = light_cands if light_cands else qualified
                cand_list.sort(key=lambda c: (_acc_score(c), c.reduction_percentage), reverse=True)
                selected_candidate = cand_list[0]
            else:
                retry_history.append("Auto-Retry: 30% target candidates fell below accuracy threshold; choosing highest-accuracy profile.")
                pool.sort(key=lambda c: _acc_score(c), reverse=True)
                selected_candidate = pool[0]

        elif effective_level in {"moderate_50", "balanced"}:
            if qualified:
                mod_cands = [c for c in qualified if c.reduction_percentage >= 38.0]
                if mod_cands:
                    mod_cands.sort(key=lambda c: (_acc_score(c), c.reduction_percentage), reverse=True)
                    selected_candidate = mod_cands[0]
                else:
                    qualified.sort(key=lambda c: (_acc_score(c), c.reduction_percentage), reverse=True)
                    selected_candidate = qualified[0]
            else:
                retry_history.append("Auto-Retry: Moderate 50% compression exceeded accuracy loss budget; falling back to safest precision profile.")
                pool.sort(key=lambda c: _acc_score(c), reverse=True)
                selected_candidate = pool[0]

        else:
            agg_qualified = [c for c in qualified if c.reduction_percentage >= 58.0]
            if agg_qualified:
                agg_qualified.sort(key=lambda c: (c.reduction_percentage, _acc_score(c)), reverse=True)
                selected_candidate = agg_qualified[0]
            elif qualified:
                retry_history.append(
                    "Auto-Retry Fallback: 70% aggressive compression failed accuracy target or lacked calibration data; "
                    "automatically stepped down to a safer accuracy-preserving configuration."
                )
                qualified.sort(key=lambda c: (c.reduction_percentage, _acc_score(c)), reverse=True)
                selected_candidate = qualified[0]
            else:
                retry_history.append(
                    "Auto-Retry Fallback: All aggressive configurations dropped below target accuracy; "
                    "selected highest-accuracy compressed candidate."
                )
                pool.sort(key=lambda c: (_acc_score(c), c.reduction_percentage), reverse=True)
                selected_candidate = pool[0]

    selected_candidate.validation.candidate_configurations_evaluated = len(evaluated_candidates)
    selected_candidate.validation.best_configuration_name = selected_candidate.config_name
    selected_candidate.validation.target_accuracy_retention = target_threshold_val
    selected_candidate.validation.meets_accuracy_target = (
        selected_candidate.meets_target if selected_candidate.validation.accuracy_verified else None
    )
    selected_candidate.retry_history = retry_history
    selected_candidate.adaptive_plan = adaptive_plan_dict

    selected_candidate.all_candidates_summary = [
        {
            "name": c.config_name,
            "precision": c.precision,
            "size_mb": round(c.model_size_bytes / (1024 * 1024), 3),
            "reduction_percentage": c.reduction_percentage,
            "original_accuracy": c.validation.original_accuracy,
            "compressed_accuracy": c.validation.compressed_accuracy,
            "accuracy_difference": c.validation.accuracy_difference,
            "accuracy_retention": c.validation.accuracy_retention,
            "accuracy_verified": c.validation.accuracy_verified,
            "cosine_similarity": c.validation.cosine_similarity,
            "latency_ms": c.validation.compressed_latency_ms,
            "memory_mb": c.validation.compressed_memory_mb,
            "meets_target": c.meets_target,
            "selected": (c.config_name == selected_candidate.config_name),
        }
        for c in evaluated_candidates
    ]

    return selected_candidate
