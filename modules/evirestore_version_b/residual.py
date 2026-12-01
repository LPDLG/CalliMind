"""Selected Evirestore Version B operations; this is not the complete module."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class BoundedVisualResidual(nn.Module):
    """Predict a bounded residual direction and magnitude from supplied features.

    This is the isolated directional restorer used by the larger EviRestore
    module. Evidence preparation and the module's gates are not included.
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int, max_ratio: float = 0.35):
        super().__init__()
        self.max_ratio = max(0.0, float(max_ratio))
        self.features = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.direction_head = nn.Linear(hidden_dim, latent_dim)
        self.magnitude_head = nn.Linear(hidden_dim, 1)
        self.output_scale = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if features.shape[:-1] != reference.shape[:-1]:
            raise ValueError("features and reference must share leading dimensions")
        hidden = self.features(features)
        direction = F.normalize(torch.nan_to_num(self.direction_head(hidden)).float(), dim=-1, eps=1e-6)
        magnitude = torch.sigmoid(torch.nan_to_num(self.magnitude_head(hidden), nan=-6.0, posinf=6.0, neginf=-6.0))
        reference_norm = reference.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.tanh(self.output_scale)
        return torch.nan_to_num(scale * direction * magnitude * reference_norm * self.max_ratio).to(features.dtype)
