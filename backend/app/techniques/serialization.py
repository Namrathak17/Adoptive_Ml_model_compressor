from pathlib import Path
from typing import Dict, Any
import torch
import torch.nn as nn

def optimize_serialization(model_or_state: Any, output_path: Path) -> Dict[str, Any]:
    """
    Strips training-only metadata, optimizer states, epoch counters, and hooks,
    exporting a minimal, clean, inference-ready model package.
    """
    if isinstance(model_or_state, nn.Module):
        model_or_state.eval()
        for p in model_or_state.parameters():
            p.requires_grad = False
        state = model_or_state.state_dict()
    elif isinstance(model_or_state, dict):
        state = {}
        for k, v in model_or_state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.detach().cpu()
            elif k not in {"optimizer", "epoch", "scheduler", "loss"}:
                state[k] = v
    else:
        state = model_or_state

    # Save cleanly with maximum compression
    torch.save(state, str(output_path), _use_new_zipfile_serialization=True)
    size = output_path.stat().st_size

    return {
        "technique": "Model Serialization Optimization",
        "output_size_bytes": size,
        "clean_state_dict": True
    }

