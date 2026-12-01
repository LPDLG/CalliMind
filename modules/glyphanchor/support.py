"""Selected Glyphanchor operations; this is not the complete module."""

from __future__ import annotations

import torch


def candidate_attention_statistics(attention: torch.Tensor) -> dict[str, torch.Tensor]:
    """Describe how concentrated each candidate is over visual slots."""
    if attention.ndim != 3:
        raise ValueError("attention must have shape [B, K, S]")
    slots = attention.shape[-1]
    if slots == 0:
        raise ValueError("at least one visual slot is required")
    distribution = attention.float().clamp_min(0)
    distribution = distribution / distribution.sum(-1, keepdim=True).clamp_min(1e-8)
    entropy = -(distribution * distribution.clamp_min(1e-8).log()).sum(-1)
    top = distribution.topk(k=min(2, slots), dim=-1).values
    margin = top[..., 0] - top[..., 1] if slots > 1 else torch.ones_like(top[..., 0])
    positions = torch.linspace(0, 1, slots, device=attention.device)
    center = (distribution * positions).sum(-1)
    return {
        "entropy": entropy,
        "effective_slots": entropy.exp(),
        "peak": top[..., 0],
        "peak_margin": margin,
        "position": center,
        "position_offset": center - center[..., :1],
    }



def visual_token_support(
    slot_logits: torch.Tensor, candidate_ids: torch.Tensor,
    attention: torch.Tensor,
) -> torch.Tensor:
    """Pool each candidate's visual recognition score over its attended slots."""
    if slot_logits.ndim != 3 or candidate_ids.ndim != 2 or attention.ndim != 3:
        raise ValueError("expected slot logits [B,S,V], IDs [B,K], attention [B,K,S]")
    batch, slots, _ = slot_logits.shape
    if candidate_ids.shape != attention.shape[:2] or attention.shape[0] != batch or attention.shape[-1] != slots:
        raise ValueError("candidate and slot dimensions do not match")
    gathered = slot_logits.gather(-1, candidate_ids[:, None].expand(-1, slots, -1))
    gathered = gathered.transpose(1, 2)
    weights = attention / attention.sum(-1, keepdim=True).clamp_min(1e-8)
    return (weights * gathered).sum(-1)



def two_view_overlap(attention: torch.Tensor, recognition: torch.Tensor) -> torch.Tensor:
    """Compare candidate localization and token-recognition slot distributions."""
    if attention.shape != recognition.shape or attention.ndim != 3:
        raise ValueError("both views must have shape [B,K,S]")
    a = attention.float().clamp_min(0)
    b = recognition.float().clamp_min(0)
    a = a / a.sum(-1, keepdim=True).clamp_min(1e-8)
    b = b / b.sum(-1, keepdim=True).clamp_min(1e-8)
    return torch.sqrt(a * b).sum(-1).clamp(0.0, 1.0)
