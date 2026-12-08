import sys
import importlib.util
from pathlib import Path
from typing import Optional, Tuple, Any, Dict, List
import torch
import torch.nn as nn
from backend.app.core.security import audit_python_code_safety, audit_pytorch_pickle_safety

SUPPORTED_ARCHITECTURE_PRESETS = [
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "mobilenet_v2",
    "resnet18",
    "resnet34",
    "resnet50",
    "efficientnet_b0",
    "densenet121",
]


def _unwrap_state_dict(loaded: Any) -> Optional[Dict[str, torch.Tensor]]:
    """Unwraps common checkpoint dict wrappers (state_dict, model_state_dict, weights)."""
    if not isinstance(loaded, dict):
        return None
    for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
        sub = loaded.get(key)
        if isinstance(sub, dict) and any(isinstance(v, torch.Tensor) for v in sub.values()):
            loaded = sub
            break
    if any(isinstance(v, torch.Tensor) for v in loaded.values()):
        # Strip 'module.' prefix from DataParallel checkpoints if present
        cleaned = {}
        for k, v in loaded.items():
            if isinstance(v, torch.Tensor):
                nk = k[7:] if k.startswith("module.") else k
                cleaned[nk] = v
        return cleaned
    return None


def _infer_num_classes_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> int:
    """Finds output dimension from the final Linear layer weight/bias in a state_dict."""
    linear_candidates: List[Tuple[str, torch.Tensor]] = []
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2 and ("weight" in k.lower()):
            linear_candidates.append((k, v))
    if linear_candidates:
        return int(linear_candidates[-1][1].shape[0])
    for k, v in reversed(list(state_dict.items())):
        if isinstance(v, torch.Tensor) and v.ndim == 1 and "bias" in k.lower():
            return int(v.shape[0])
    return 1000


def guess_architecture_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Tuple[Optional[str], int]:
    """Heuristically matches a PyTorch state_dict against supported torchvision presets."""
    keys = set(state_dict.keys())
    joined = " ".join(keys)
    num_classes = _infer_num_classes_from_state_dict(state_dict)

    if "denseblock1" in joined and "densenet" not in joined:
        return "densenet121", num_classes
    if "layer1.0.conv1.weight" in keys:
        if "layer4.2.conv3.weight" in keys:
            return "resnet50", num_classes
        if "layer3.5.conv1.weight" in keys:
            return "resnet34", num_classes
        return "resnet18", num_classes
    if "classifier.3.weight" in keys and "features.0.0.weight" in keys:
        if "features.15.block.0.0.weight" in keys:
            return "mobilenet_v3_large", num_classes
        return "mobilenet_v3_small", num_classes
    if "classifier.1.weight" in keys and "features.18.0.weight" in keys:
        return "mobilenet_v2", num_classes
    if "classifier.1.weight" in keys and "features.8.0.weight" in keys:
        return "efficientnet_b0", num_classes

    return None, num_classes


def instantiate_architecture_preset(preset_name: str, num_classes: int = 1000) -> nn.Module:
    """Instantiates a supported torchvision architecture with weights=None adapted to num_classes."""
    import torchvision.models as tv_models

    if preset_name not in SUPPORTED_ARCHITECTURE_PRESETS or not hasattr(tv_models, preset_name):
        raise ValueError(
            f"Unsupported architecture preset '{preset_name}'. "
            f"Supported presets: {', '.join(SUPPORTED_ARCHITECTURE_PRESETS)}"
        )

    builder = getattr(tv_models, preset_name)
    model = builder(weights=None)

    if num_classes and num_classes > 0:
        if preset_name in {"mobilenet_v3_small", "mobilenet_v3_large"}:
            in_f = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(in_f, num_classes)
        elif preset_name in {"mobilenet_v2", "efficientnet_b0"}:
            in_f = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_f, num_classes)
        elif preset_name.startswith("resnet"):
            in_f = model.fc.in_features
            model.fc = nn.Linear(in_f, num_classes)
        elif preset_name == "densenet121":
            in_f = model.classifier.in_features
            model.classifier = nn.Linear(in_f, num_classes)

    model.eval()
    return model


def load_pytorch_model_safely(
    model_path: Path,
    extract_dir: Path,
    architecture_preset: Optional[str] = None,
    num_classes_override: Optional[int] = None,
) -> Tuple[Any, Optional[nn.Module], str, str]:
    """
    Safely loads a PyTorch model artifact without unsafe arbitrary code execution:
    1. Prefer weights_only=True deserialization first
    2. Support TorchScript archives cleanly
    3. Audit pickle opcodes via pickletools before falling back to weights_only=False
    4. Support audited .py definitions or torchvision architecture presets for state_dicts

    Returns:
      (loaded_obj, model_instance_or_None, arch_name, artifact_type)
      where artifact_type in {'complete_model', 'torchscript', 'state_dict_with_arch', 'state_dict_only'}
    """
    py_files = sorted(
        [f for f in extract_dir.rglob("*.py") if f.is_file() and not f.name.startswith("__") and f.name != "infer.py"],
        key=lambda p: (0 if "model" in p.name.lower() else 1, p.name.lower())
    )
    model_instance: Optional[nn.Module] = None
    arch_name = "PyTorch Model"

    # Optional AST-audited local model definition (only executes if safe)
    if py_files and not architecture_preset:
        for py_file in py_files:
            is_safe, _ = audit_python_code_safety(py_file)
            if is_safe:
                try:
                    spec = importlib.util.spec_from_file_location("model_def", str(py_file))
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules["model_def"] = mod
                    spec.loader.exec_module(mod)
                    for attr in dir(mod):
                        cls = getattr(mod, attr)
                        if isinstance(cls, type) and issubclass(cls, nn.Module) and cls is not nn.Module:
                            model_instance = cls()
                            arch_name = cls.__name__
                            break
                    if model_instance is not None:
                        break
                except Exception:
                    model_instance = None

    # Step 1: Safe weights_only=True loading first
    loaded = None
    loaded_via_jit = False
    try:
        loaded = torch.load(str(model_path), map_location="cpu", weights_only=True)
    except Exception:
        # Step 2: Check TorchScript archive
        try:
            loaded = torch.jit.load(str(model_path), map_location="cpu")
            loaded_via_jit = True
        except Exception:
            # Step 3: Security-audit pickle opcodes before attempting weights_only=False
            is_safe_pkl, safety_msg = audit_pytorch_pickle_safety(model_path)
            if not is_safe_pkl:
                raise ValueError(f"Security blocked unsafe PyTorch checkpoint: {safety_msg}")
            try:
                loaded = torch.load(str(model_path), map_location="cpu", weights_only=False)
            except Exception as e:
                raise ValueError(f"Unable to load PyTorch checkpoint safely: {str(e)}")

    if loaded_via_jit:
        return loaded, loaded, "TorchScript Model", "torchscript"

    if isinstance(loaded, nn.Module):
        loaded.eval()
        return loaded, loaded, loaded.__class__.__name__, "complete_model"

    state_dict = _unwrap_state_dict(loaded)
    if state_dict is not None:
        # Check if user explicitly selected an architecture preset
        if architecture_preset:
            inferred_cls = num_classes_override or _infer_num_classes_from_state_dict(state_dict)
            preset_model = instantiate_architecture_preset(architecture_preset, num_classes=inferred_cls)
            if any(isinstance(t, torch.Tensor) and t.dtype == torch.float16 for t in state_dict.values()):
                preset_model = preset_model.half()
            try:
                preset_model.load_state_dict(state_dict, strict=True)
            except Exception:
                # Try non-strict if classifier head or buffers have minor key differences
                missing, unexpected = preset_model.load_state_dict(state_dict, strict=False)
                if len(missing) > len(state_dict) * 0.5:
                    raise ValueError(
                        f"Selected architecture '{architecture_preset}' does not match the weights in this state_dict "
                        f"({len(missing)} missing keys)."
                    )
            preset_model.eval()
            return preset_model, preset_model, f"{architecture_preset} ({inferred_cls} classes)", "state_dict_with_arch"

        if model_instance is not None:
            try:
                model_instance.load_state_dict(state_dict)
                model_instance.eval()
                return model_instance, model_instance, arch_name, "state_dict_with_arch"
            except Exception:
                pass

        guessed_preset, _ = guess_architecture_from_state_dict(state_dict)
        label = f"PyTorch State Dict ({guessed_preset} weights)" if guessed_preset else "PyTorch State Dict (Weights Only)"
        return state_dict, None, label, "state_dict_only"

    raise ValueError("Uploaded PyTorch file did not contain a recognized nn.Module, TorchScript graph, or weight state_dict.")
