"""Selected Evirestore Version B operations; this is not the complete module."""

from __future__ import annotations

import torch


def align_region_evidence(region_evidence: torch.Tensor, tile_to_region: torch.Tensor, slots_per_tile: int) -> torch.Tensor:
    """Broadcast ordered-region evidence onto cached visual slots."""
    if region_evidence.ndim != 3 or tile_to_region.ndim != 1 or slots_per_tile < 1:
        raise ValueError("expected [regions, hits, dim], a one-dimensional mapping, and positive slots")
    if tile_to_region.numel() and (tile_to_region.min() < 0 or tile_to_region.max() >= region_evidence.shape[0]):
        raise ValueError("tile_to_region contains an invalid region index")
    return region_evidence.index_select(0, tile_to_region.long()).repeat_interleave(slots_per_tile, dim=0)
