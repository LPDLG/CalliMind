"""Selected Calliflow operations; this is not the complete module."""

from __future__ import annotations

import math
import torch


def pairwise_geometry(regions: torch.Tensor) -> torch.Tensor:
    """Construct the directed relation descriptor used by a local edge scorer.

    The last axis of regions stores normalized center, size, area, and corners.
    This function deliberately stops before edge prediction and sequence decoding.
    """
    if regions.ndim != 2 or regions.shape[-1] < 8:
        raise ValueError("regions must have shape [N, at least 8]")
    a, b = regions[:, None, :], regions[None, :, :]
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    dw, dh = b[..., 2] - a[..., 2], b[..., 3] - a[..., 3]
    distance = torch.sqrt(dx.square() + dy.square() + 1e-6)
    angle = torch.atan2(dy, dx + 1e-6) / math.pi
    column = torch.exp(-dx.abs() / (a[..., 2] + b[..., 2] + 1e-6))
    row = torch.exp(-dy.abs() / (a[..., 3] + b[..., 3] + 1e-6))
    area_ratio = torch.log((b[..., 4] + 1e-6) / (a[..., 4] + 1e-6))
    return torch.stack((
        dx, dy, dw, dh, distance, angle, column, row,
        a[..., 5] - b[..., 5],
        a[..., 6] - b[..., 6],
        a[..., 7] - b[..., 7],
        area_ratio,
    ), dim=-1)



def propose_local_neighbors(regions: torch.Tensor, neighbors: int = 4) -> torch.Tensor:
    """Return a local adjacency proposal from normalized region centers.

    This is only one source of candidate links. The private graph builder also
    considers layout structure and cross-column transitions.
    """
    if regions.ndim != 2 or regions.shape[-1] < 2:
        raise ValueError("regions must have shape [N, D]")
    count = regions.shape[0]
    adjacency = torch.zeros((count, count), dtype=torch.bool, device=regions.device)
    if count < 2:
        return adjacency
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    distance = torch.cdist(regions[:, :2].float(), regions[:, :2].float())
    distance.fill_diagonal_(float("inf"))
    nearest = distance.topk(k=min(neighbors, count - 1), largest=False).indices
    adjacency.scatter_(1, nearest, True)
    return adjacency



def masked_relation_probabilities(logits: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    """Normalize directed edge scores only over supplied legal neighbors."""
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError("logits must have shape [N, N]")
    if adjacency.shape != logits.shape:
        raise ValueError("adjacency must match logits")
    legal = adjacency.bool().clone()
    legal.fill_diagonal_(True)
    masked = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
    return torch.softmax(masked, dim=-1)
