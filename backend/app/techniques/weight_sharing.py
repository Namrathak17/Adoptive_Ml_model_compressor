import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans

def apply_weight_sharing(model_or_state: Any, num_clusters: int = 16) -> Tuple[Any, Dict[str, Any]]:
    """
    Applies Codebook-based Weight Sharing / Quantization:
    Clusters weight values into K centroids using K-Means,
    replacing weights with their corresponding centroid values.
    This enables high compression ratios and reduced memory footprint.
    """
    clustered_layers = 0
    total_weights_quantized = 0

    if isinstance(model_or_state, nn.Module):
        state = model_or_state.state_dict()
    elif isinstance(model_or_state, dict):
        state = model_or_state
    else:
        return model_or_state, {"technique": "Weight Sharing", "status": "skipped", "reason": "Unsupported format"}

    shared_state = {}
    for name, tensor in state.items():
        if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32 and tensor.numel() > 100:
            arr = tensor.cpu().numpy().reshape(-1, 1)
            kmeans = MiniBatchKMeans(n_clusters=min(num_clusters, len(arr)), random_state=42, batch_size=1024)
            kmeans.fit(arr)
            centers = kmeans.cluster_centers_.flatten()
            labels = kmeans.labels_
            quantized_arr = centers[labels].reshape(tensor.shape)
            shared_state[name] = torch.from_numpy(quantized_arr).float()
            clustered_layers += 1
            total_weights_quantized += tensor.numel()
        else:
            shared_state[name] = tensor

    if isinstance(model_or_state, nn.Module):
        model_or_state.load_state_dict(shared_state)
        result = model_or_state
    else:
        result = shared_state

    stats = {
        "technique": "Weight Sharing (Codebook Clustering)",
        "num_clusters": num_clusters,
        "clustered_layers_count": clustered_layers,
        "total_weights_quantized": total_weights_quantized,
        "theoretical_bits_per_weight": 4 if num_clusters <= 16 else 8
    }
    return result, stats

