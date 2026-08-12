"""Shared probability filtering helpers for speculative decoding."""

import torch


def top_k_top_p_normalize_probs(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> torch.Tensor:
    """Apply SGLang's joint top-k/top-p filter and renormalize probabilities."""
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    ranks = torch.arange(probs.shape[-1], device=probs.device).view(1, -1)
    probs_sort.masked_fill_(
        (ranks >= top_ks.view(-1, 1)) | ((probs_sum - probs_sort) > top_ps.view(-1, 1)),
        0.0,
    )
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True).clamp_min(1e-10))
    return torch.zeros_like(probs_sort).scatter_(-1, probs_idx, probs_sort)
