from backend.app.engine.adapters.base import CompressionAdapter, CandidateResult
from backend.app.engine.adapters.onnx_adapter import ONNXCompressionAdapter
from backend.app.engine.adapters.pytorch_adapter import PyTorchCompressionAdapter, export_pytorch_model_to_onnx

ADAPTER_REGISTRY = {
    "onnx": ONNXCompressionAdapter,
    "pytorch": PyTorchCompressionAdapter,
}


def get_compression_adapter(framework: str) -> CompressionAdapter:
    """Factory returning the format-specific compression adapter for ONNX or PyTorch."""
    cls = ADAPTER_REGISTRY.get(framework.lower())
    if not cls:
        raise ValueError(f"Unsupported model framework '{framework}'. Supported: {', '.join(ADAPTER_REGISTRY.keys())}")
    return cls()

