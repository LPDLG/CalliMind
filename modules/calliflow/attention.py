"""Selected Calliflow operations; this is not the complete module."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .geometry import directed_pair_features


class LocalDirectionalRelation(nn.Module):
    """One geometry-biased attention step over supplied region features."""

    def __init__(self, feature_dim: int, heads: int = 4):
        super().__init__()
        if feature_dim % heads:
            raise ValueError("feature_dim must be divisible by heads")
        self.heads, self.head_dim = heads, feature_dim // heads
        self.qkv = nn.Linear(feature_dim, feature_dim * 3)
        self.geometry_bias = nn.Sequential(
            nn.Linear(10, feature_dim), nn.GELU(), nn.Linear(feature_dim, heads)
        )
        self.output, self.norm = nn.Linear(feature_dim, feature_dim), nn.LayerNorm(feature_dim)

    def forward(
        self, features: torch.Tensor, regions: torch.Tensor,
        allowed_edges: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or regions.shape[:2] != features.shape[:2]:
            raise ValueError("features and regions must share [B, N]")
        batch, count, width = features.shape
        q, k, v = self.qkv(features).chunk(3, dim=-1)

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(batch, count, self.heads, self.head_dim).transpose(1, 2)

        logits = split_heads(q) @ split_heads(k).transpose(-1, -2)
        logits = logits * self.head_dim ** -0.5
        logits = logits + self.geometry_bias(directed_pair_features(regions)).permute(0, 3, 1, 2)
        if allowed_edges is not None:
            if allowed_edges.shape != (batch, count, count):
                raise ValueError("allowed_edges must have shape [B, N, N]")
            mask = allowed_edges.bool() | torch.eye(count, device=features.device, dtype=torch.bool)[None]
            logits = logits.masked_fill(~mask[:, None], torch.finfo(logits.dtype).min)
        attention = F.softmax(logits, dim=-1)
        context = (attention @ split_heads(v)).transpose(1, 2).reshape(batch, count, width)
        return self.norm(features + self.output(context)), attention
