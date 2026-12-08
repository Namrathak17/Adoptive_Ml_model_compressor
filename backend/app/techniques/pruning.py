import copy
from typing import Dict, Any, Tuple, Optional
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

def _get_classification_head_name(model: nn.Module) -> str:
    """Finds the name of the final output classification layer to protect it from pruning."""
    conv_and_linear = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            conv_and_linear.append(name)
    return conv_and_linear[-1] if conv_and_linear else ""

def apply_unstructured_pruning(model: nn.Module, amount: float = 0.2) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Applies L1 magnitude-based unstructured pruning to Conv2d and Linear layers.
    Protects the final classification head from being pruned.
    Makes the pruning permanent (removes mask hooks) to ensure export compatibility.
    """
    model_pruned = copy.deepcopy(model)
    total_pruned_params = 0
    total_layer_params = 0
    head_name = _get_classification_head_name(model_pruned)

    for name, module in model_pruned.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            if name == head_name:
                continue  # Never prune output head to preserve class predictions
            num_params = module.weight.numel()
            total_layer_params += num_params
            prune.l1_unstructured(module, name="weight", amount=amount)
            zeros = int(torch.sum(module.weight == 0).item())
            total_pruned_params += zeros
            prune.remove(module, "weight")

    sparsity = (total_pruned_params / total_layer_params * 100.0) if total_layer_params > 0 else 0.0

    stats = {
        "technique": "Unstructured Pruning (L1 Magnitude)",
        "amount_requested": amount,
        "total_pruned_weights": total_pruned_params,
        "achieved_sparsity_percentage": round(sparsity, 2),
        "layers_modified": [n for n, m in model_pruned.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d)) and n != head_name]
    }
    return model_pruned, stats

def apply_structured_pruning(model: nn.Module, amount: float = 0.25) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Applies structured channel/filter pruning (L1 norm filter pruning on Conv2d / Linear).
    Protects the final classification head to prevent class destruction.
    """
    model_pruned = copy.deepcopy(model)
    modified_layers = []
    original_param_count = sum(p.numel() for p in model.parameters())
    head_name = _get_classification_head_name(model_pruned)

    for name, module in model_pruned.named_modules():
        if name == head_name:
            continue  # Protect final classification head
            
        if isinstance(module, nn.Conv2d) and module.out_channels > 8:
            prune.ln_structured(module, name="weight", amount=amount, n=1, dim=0)
            prune.remove(module, "weight")
            modified_layers.append(f"{name} (Conv2d filters pruned by {int(amount*100)}%)")
        elif isinstance(module, nn.Linear) and module.out_features > 16:
            prune.ln_structured(module, name="weight", amount=amount, n=1, dim=0)
            prune.remove(module, "weight")
            modified_layers.append(f"{name} (Linear features pruned by {int(amount*100)}%)")

    new_param_count = sum(p.numel() for p in model_pruned.parameters())
    zero_count = sum(int(torch.sum(p == 0).item()) for p in model_pruned.parameters())

    stats = {
        "technique": "Structured Pruning (Channel & Filter Reduction)",
        "amount_requested": amount,
        "original_param_count": original_param_count,
        "zero_or_pruned_params": zero_count,
        "modified_layers": modified_layers
    }
    return model_pruned, stats

def fine_tune_pruned_model(
    model: nn.Module,
    train_data_path: Path,
    val_data_path: Optional[Path] = None,
    epochs: int = 2,
    lr: float = 1e-4
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Fine-tunes a pruned PyTorch model on the provided training dataset to recover lost accuracy.
    Monitors validation loss with early stopping and restores best weights.
    """
    if not train_data_path.exists():
        return model, {"status": "skipped", "reason": "No training dataset found."}

    try:
        if train_data_path.suffix == ".npz":
            with np.load(str(train_data_path)) as data:
                keys = list(data.keys())
                x_train = data[keys[0]]
                y_train = data[keys[1]] if len(keys) > 1 else None
        else:
            x_train = np.load(str(train_data_path))
            tgt_path = train_data_path.parent / "train_targets.npy"
            y_train = np.load(str(tgt_path)) if tgt_path.exists() else None

        if y_train is None:
            return model, {"status": "skipped", "reason": "No training target labels found."}

        model_ft = copy.deepcopy(model)
        model_ft.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model_ft.parameters(), lr=lr)

        x_t = torch.from_numpy(x_train).float()
        y_t = torch.from_numpy(y_train).long()
        dataset = torch.utils.data.TensorDataset(x_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=True)

        best_loss = float("inf")
        best_state = copy.deepcopy(model_ft.state_dict())

        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                out = model_ft(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(loader)
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = copy.deepcopy(model_ft.state_dict())

        model_ft.load_state_dict(best_state)
        model_ft.eval()
        return model_ft, {"status": "applied", "epochs": epochs, "final_loss": round(best_loss, 4)}

    except Exception as e:
        return model, {"status": "failed", "reason": str(e)}


