"""Selected Glyphanchor operations; this is not the complete module."""

from __future__ import annotations

import torch


def bidirectional_visual_agreement(candidate_attention: torch.Tensor, token_evidence: torch.Tensor, available_slots: torch.Tensor) -> torch.Tensor:
    """Measure whether attention and recognition favor the same slots."""
    if candidate_attention.shape != token_evidence.shape:
        raise ValueError("attention and token evidence must share [B,K,S]")
    if available_slots.shape != (candidate_attention.shape[0], candidate_attention.shape[2]):
        raise ValueError("available_slots must have shape [B,S]")
    mask = available_slots[:, None, :]
    attention, recognition = candidate_attention * mask, token_evidence * mask
    attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-8)
    recognition = recognition / recognition.sum(-1, keepdim=True).clamp_min(1e-8)
    return torch.sqrt(attention.clamp_min(0) * recognition.clamp_min(0)).sum(-1).clamp(0, 1)



def calibrate_visual_belief(candidate_probabilities: torch.Tensor, reliability: torch.Tensor) -> torch.Tensor:
    """Mix unreliable visual evidence with an uninformative candidate prior."""
    if candidate_probabilities.ndim != 2 or reliability.shape != candidate_probabilities.shape[:1]:
        raise ValueError("expected candidate probabilities [B,K] and reliability [B]")
    uniform = torch.full_like(candidate_probabilities, 1 / candidate_probabilities.shape[-1])
    trust = reliability.clamp(0, 1)[:, None]
    mixed = trust * candidate_probabilities + (1 - trust) * uniform
    return mixed / mixed.sum(-1, keepdim=True).clamp_min(1e-8)
