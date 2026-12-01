"""Selected Evirestore Version B operations; this is not the complete module."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def normalize_similarity(scores: torch.Tensor) -> torch.Tensor:
    """Bring cosine-like retrieval scores into a bounded confidence interval."""
    if scores.numel() == 0:
        return scores
    if bool(scores.detach().amin() < 0):
        scores = (scores + 1.0) * 0.5
    return torch.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)



def summarize_evidence(embeddings: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate K retrieved vectors for each visual slot without decoding."""
    if embeddings.ndim != 4 or scores.shape != embeddings.shape[:-1]:
        raise ValueError("expected embeddings [B,N,K,D] and scores [B,N,K]")
    if embeddings.shape[-2] == 0:
        raise ValueError("at least one retrieved item is required")
    confidence = normalize_similarity(scores)
    weights = confidence / confidence.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    pooled = (embeddings * weights.unsqueeze(-1)).sum(dim=-2)
    return torch.nan_to_num(pooled), confidence.max(dim=-1).values



def cosine_agreement(visual: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
    """Measure local visual/evidence agreement on a [0, 1] scale."""
    if visual.shape != evidence.shape:
        raise ValueError("visual and evidence must share shape")
    a = torch.nan_to_num(visual.float())
    b = torch.nan_to_num(evidence.float())
    similarity = F.cosine_similarity(a, b, dim=-1, eps=1e-6)
    return ((similarity + 1.0) * 0.5).clamp(0.0, 1.0)



def bound_residual(residual: torch.Tensor, reference: torch.Tensor, ratio: float) -> torch.Tensor:
    """Limit a proposed latent update relative to the original visual norm."""
    if residual.shape != reference.shape:
        raise ValueError("residual and reference must share shape")
    if ratio <= 0:
        return torch.zeros_like(residual)
    residual_norm = residual.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    reference_norm = reference.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = (reference_norm * ratio / residual_norm).clamp(max=1.0)
    return torch.nan_to_num(residual * scale.to(residual.dtype))
