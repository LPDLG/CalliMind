"""Selected Calliflow operations; this is not the complete module."""

from __future__ import annotations

import torch


def normalize_regions(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """Convert xyxy boxes into normalized center, size, area, and corners."""
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [N, 4]")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    x1, y1, x2, y2 = (boxes / boxes.new_tensor([width, height, width, height])).unbind(-1)
    w, h = (x2 - x1).clamp_min(1 / width), (y2 - y1).clamp_min(1 / height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return torch.stack((cx, cy, w, h, w * h, x1, y1, x2, y2), dim=-1)



def directed_pair_features(regions: torch.Tensor) -> torch.Tensor:
    """Describe ordered pairs so that i->j and j->i have distinct features."""
    if regions.ndim != 3 or regions.shape[-1] != 9:
        raise ValueError("regions must have shape [B, N, 9]")
    source, target = regions[:, :, None, :], regions[:, None, :, :]
    sx, sy, sw, sh = (source[..., i] for i in range(4))
    tx, ty, tw, th = (target[..., i] for i in range(4))
    dx, dy = tx - sx, ty - sy
    return torch.stack((
        dx, dy,
        torch.log((tw + 1e-6) / (sw + 1e-6)),
        torch.log((th + 1e-6) / (sh + 1e-6)),
        torch.sqrt(dx.square() + dy.square() + 1e-6),
        torch.exp(-dx.abs() / (sw + tw + 1e-6)),
        torch.exp(-dy.abs() / (sh + th + 1e-6)),
        torch.sigmoid(dx / (sw + 1e-6)),
        torch.sigmoid(dy / (sh + 1e-6)),
        torch.log((target[..., 4] + 1e-6) / (source[..., 4] + 1e-6)),
    ), dim=-1)
