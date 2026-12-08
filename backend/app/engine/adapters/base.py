from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

from backend.app.models.schemas import TechniqueRecord, ValidationMetrics


class CandidateResult:
    def __init__(
        self,
        config_name: str,
        model_path: Path,
        framework: str,
        precision: str,
        techniques_applied: List[TechniqueRecord],
        techniques_skipped: List[TechniqueRecord],
        model_size_bytes: int,
        reduction_percentage: float,
        validation: ValidationMetrics,
        meets_target: bool,
        profile_tier: str = "moderate",  # 'light' | 'moderate' | 'aggressive' | 'fallback'
    ):
        self.config_name = config_name
        self.model_path = model_path
        self.framework = framework
        self.precision = precision
        self.techniques_applied = techniques_applied
        self.techniques_skipped = techniques_skipped
        self.model_size_bytes = model_size_bytes
        self.reduction_percentage = reduction_percentage
        self.validation = validation
        self.meets_target = meets_target
        self.profile_tier = profile_tier
        self.all_candidates_summary: List[Dict[str, Any]] = []
        self.retry_history: List[str] = []
        self.adaptive_plan: Optional[Dict[str, Any]] = None


class CompressionAdapter(ABC):
    """Base interface for format-specific ML model compression adapters."""

    framework: str = "base"

    @abstractmethod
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
        """Generates and validates format-compatible compression candidates."""
        raise NotImplementedError

