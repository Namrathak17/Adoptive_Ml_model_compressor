from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class TensorSpec(BaseModel):
    name: str
    shape: List[Any]
    dtype: str

class ModelInspectionResponse(BaseModel):
    session_id: str
    filename: str
    framework: str  # 'onnx' | 'pytorch'
    detected_format: str = "ONNX (.onnx)"  # e.g. 'ONNX (.onnx)' | 'PyTorch (.pth)'
    upload_type: str = "zip"  # 'onnx' | 'pytorch' | 'zip'
    pytorch_artifact_type: Optional[str] = None  # 'complete_model' | 'torchscript' | 'state_dict_only' | 'state_dict_with_arch'
    requires_architecture: bool = False
    suggested_architecture_preset: Optional[str] = None
    supported_architecture_presets: List[str] = Field(default_factory=list)
    architecture: str
    task_type: str = "image_classification"  # 'image_classification' | 'tabular_or_feature' | 'sequence_or_nlp' | 'general'
    total_parameters: int
    trainable_parameters: int
    original_model_size_bytes: int
    original_model_size_mb: float
    original_zip_size_bytes: int
    original_zip_size_mb: float
    weight_dimensions: Dict[str, List[int]] = Field(default_factory=dict)
    operators_summary: Dict[str, int] = Field(default_factory=dict)
    opset_version: Optional[int] = None
    existing_quantization_detected: bool = False
    existing_quantization_details: Optional[str] = None
    inputs: List[TensorSpec] = Field(default_factory=list)
    outputs: List[TensorSpec] = Field(default_factory=list)
    configuration_files: List[str] = Field(default_factory=list)
    class_names: List[str] = Field(default_factory=list)
    num_classes: int = 0
    preprocessing_config: Dict[str, Any] = Field(default_factory=dict)
    has_calibration_data: bool = False
    calibration_samples_count: int = 0
    has_training_data: bool = False
    has_validation_data: bool = False
    supported_compression_techniques: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class PytorchArchitectureRequest(BaseModel):
    architecture_preset: Optional[str] = None
    num_classes: Optional[int] = None
    input_shape: Optional[List[int]] = None

class DatasetInspectionResponse(BaseModel):
    session_id: str
    dataset_filename: str
    dataset_format: str  # 'image_folders' | 'numpy_arrays' | 'manifest'
    total_images: int
    num_classes_detected: int
    classes_detected: List[str] = Field(default_factory=list)
    class_counts: Dict[str, int] = Field(default_factory=dict)
    model_num_classes: int = 0
    model_classes: List[str] = Field(default_factory=list)
    classes_match_status: str  # 'exact_match' | 'partial_match' | 'mismatch' | 'model_classes_unknown'
    matched_classes: List[str] = Field(default_factory=list)
    unmatched_dataset_classes: List[str] = Field(default_factory=list)
    missing_model_classes: List[str] = Field(default_factory=list)
    class_mapping_used: Dict[str, int] = Field(default_factory=dict)
    split_strategy: str
    test_samples_count: int
    calibration_samples_count: int
    preprocessing_applied: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)

class AdaptiveDeviceRequirements(BaseModel):
    available_ram_gb: float = 4.0
    available_storage_gb: float = 2.0
    processor_type: str = "CPU"  # 'CPU' | 'GPU' | 'NPU'
    target_device: str = "Mid-range"  # 'Low-end' | 'Mid-range' | 'High-end'
    max_compressed_size_mb: Optional[float] = None
    min_accuracy: float = 92.0
    priority: str = "Balanced"  # 'Accuracy' | 'Balanced' | 'Smaller Size' | 'Faster Inference'

class AdaptiveAnalysisRequest(BaseModel):
    session_id: str
    device_requirements: AdaptiveDeviceRequirements

class AdaptiveAnalysisPlan(BaseModel):
    recommended_level: str
    target_reduction_percentage: float
    recommended_precision: str
    recommended_pruning_ratio: float
    distillation_feasible: bool
    distillation_reason: str
    operator_fusion_supported: bool
    weight_sharing_supported: bool
    effective_size_budget_mb: float
    expected_compressed_size_mb: float
    expected_memory_consumption_mb: float
    expected_inference_speedup: str
    rationale: List[str] = Field(default_factory=list)

class CompressionOptionRequest(BaseModel):
    session_id: str
    mode: str = "manual"  # 'auto' | 'manual'
    level: str = "moderate_50"  # 'light_30' | 'moderate_50' | 'aggressive_70' | 'balanced' | 'aggressive' | 'auto'
    accuracy_target: float = 95.0  # minimum retention / accuracy target (%)
    device_requirements: Optional[AdaptiveDeviceRequirements] = None
    export_onnx: bool = False  # optional ONNX export for PyTorch uploads

class TechniqueRecord(BaseModel):
    name: str
    status: str  # 'applied' | 'skipped' | 'partial'
    description: str
    details: Optional[str] = None
    reason_if_skipped: Optional[str] = None

class ValidationMetrics(BaseModel):
    model_loaded_successfully: bool
    architecture_valid: bool
    input_specs_preserved: bool
    output_specs_preserved: bool
    inference_successful: bool
    output_tensor_shape: List[Any]
    valid_numerical_values: bool  # no NaN/Inf
    accuracy_verified: bool = False
    validation_status: str = "Unverified (No Dataset Provided)"
    measurement_type: str = "Numerical Similarity Only"
    mean_squared_error_diff: Optional[float] = None
    cosine_similarity: Optional[float] = None
    original_latency_ms: float
    compressed_latency_ms: float
    original_memory_mb: Optional[float] = None
    compressed_memory_mb: Optional[float] = None
    memory_reduction_percentage: Optional[float] = None
    original_accuracy: Optional[float] = None
    compressed_accuracy: Optional[float] = None
    accuracy_difference: Optional[float] = None
    accuracy_retention: Optional[float] = None  # (compressed_acc / original_acc) * 100
    prediction_concordance_pct: Optional[float] = None
    original_loss: Optional[float] = None
    compressed_loss: Optional[float] = None
    inference_speedup_percentage: Optional[float] = None
    meets_accuracy_target: Optional[bool] = None
    target_accuracy_retention: float = 95.0
    candidate_configurations_evaluated: int = 1
    best_configuration_name: str = "Optimal Profile"
    accuracy_note: str
    test_samples_evaluated: int = 0
    confusion_matrix: Optional[List[List[int]]] = None
    confusion_matrix_labels: Optional[List[str]] = None
    classification_report: Optional[Dict[str, Any]] = None
    per_class_metrics: Optional[List[Dict[str, Any]]] = None
    degraded_classes: Optional[List[Dict[str, Any]]] = None
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    macro_f1: Optional[float] = None
    single_prediction_sample: Optional[Dict[str, Any]] = None

class CompressionResultResponse(BaseModel):
    session_id: str
    status: str  # 'completed' | 'failed' | 'in_progress'
    compression_mode: str = "manual"  # 'auto' | 'manual'
    requested_level: str  # 'light_30' | 'moderate_50' | 'aggressive_70' | 'balanced' | 'aggressive' | 'auto'
    target_reduction_percentage: float
    actual_model_reduction_percentage: float
    actual_zip_reduction_percentage: float
    original_model_size_bytes: int
    original_model_size_mb: float
    compressed_model_size_bytes: int
    compressed_model_size_mb: float
    original_zip_size_bytes: int
    original_zip_size_mb: float
    compressed_zip_size_bytes: int
    compressed_zip_size_mb: float
    storage_saved_bytes: int
    storage_saved_mb: float
    compression_ratio: float = 1.0
    size_reduction_mb: float = 0.0
    is_reduction_achieved: bool = True
    warning_message: Optional[str] = None
    original_precision: str
    compressed_precision: str
    accuracy_target: float = 95.0
    accuracy_retention: Optional[float] = None
    accuracy_difference: Optional[float] = None
    meets_accuracy_target: Optional[bool] = None
    candidate_count: int = 1
    best_configuration_selected: str = "Optimal Profile"
    adaptive_plan: Optional[Dict[str, Any]] = None
    retry_history: Optional[List[str]] = None
    dataset_summary: Optional[Dict[str, Any]] = None
    techniques_applied: List[TechniqueRecord]
    techniques_skipped: List[TechniqueRecord]
    validation: ValidationMetrics
    candidate_evaluations: Optional[List[Dict[str, Any]]] = None
    single_prediction_sample: Optional[Dict[str, Any]] = None
    exported_onnx_filename: Optional[str] = None
    download_url: str
    error_message: Optional[str] = None

class ProgressUpdate(BaseModel):
    session_id: str
    stage: str
    percentage: int
    message: str
    is_complete: bool = False
    is_error: bool = False
    error: Optional[str] = None
