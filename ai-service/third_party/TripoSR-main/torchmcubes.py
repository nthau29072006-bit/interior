"""CPU marching-cubes fallback for TripoSR on Windows without MSVC."""

from __future__ import annotations

import numpy as np
import torch
from skimage.measure import marching_cubes as _skimage_marching_cubes


def marching_cubes(volume: torch.Tensor, threshold: float):
    """Return vertices and triangle indices as torch tensors, matching torchmcubes."""
    volume_np = volume.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    vertices, faces, _normals, _values = _skimage_marching_cubes(volume_np, level=threshold)
    return torch.from_numpy(vertices.copy()), torch.from_numpy(faces.astype(np.int64, copy=True))
