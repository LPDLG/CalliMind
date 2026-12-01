"""Selected Glyphanchor operations; this is not the complete module."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def candidate_slot_localization(candidate_attention: torch.Tensor, visual_token_logits: torch.Tensor, candidate_ids: torch.Tensor, available_slots: torch.Tensor) -> dict[str, torch.Tensor]:
    """Combine candidate attention and visual evidence over available slots."""
    if candidate_attention.ndim != 3:
        raise ValueError("candidate_attention must have shape [B,K,S]")
    batch, candidates, slots = candidate_attention.shape
    if visual_token_logits.shape[:2] != (batch, slots) or candidate_ids.shape != (batch, candidates):
        raise ValueError("visual logits must begin [B,S] and candidate IDs must be [B,K]")
    if available_slots.shape != (batch, slots):
        raise ValueError("available_slots must have shape [B,S]")
    masked = candidate_attention * available_slots[:, None, :]
    local_attention = masked / masked.sum(-1, keepdim=True).clamp_min(1e-8)
    selected_logits = visual_token_logits.gather(-1, candidate_ids[:, None, :].expand(-1, slots, -1))
    token_evidence = F.softmax(selected_logits.float(), dim=-1).transpose(1, 2)
    local_support = (local_attention * token_evidence).sum(-1)
    usable = available_slots.gt(0).sum(-1).clamp_min(2).to(local_attention.dtype)
    entropy = -(local_attention * local_attention.clamp_min(1e-8).log()).sum(-1)
    concentration = (1 - entropy / usable.log()[:, None]).clamp(0, 1)
    positions = torch.arange(slots, device=local_attention.device, dtype=local_attention.dtype)
    centers = (local_attention * positions.view(1, 1, -1)).sum(-1)
    return {
        "local_attention": local_attention,
        "token_evidence": token_evidence,
        "local_support": local_support,
        "concentration": concentration,
        "localized_evidence": local_support * concentration,
        "slot_center": centers,
    }
