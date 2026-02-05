from __future__ import annotations

import torch


def compute_preceding(
    s: torch.Tensor,
    active: torch.Tensor,
    track_length: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute preceding vehicle index and longitudinal distance.

    Args:
        s: [B, N] longitudinal coordinate along the route
        active: [B, N] bool mask
        track_length: if set, wrap-around for circular tracks
    Returns:
        idx: [B, N] index of preceding vehicle (self if none)
        dist: [B, N] distance along route to preceding vehicle (inf if none)
    """
    b, n = s.shape
    s_i = s.unsqueeze(-1)  # [B, N, 1]
    s_j = s.unsqueeze(-2)  # [B, 1, N]

    if track_length is None:
        delta = s_j - s_i
        delta = torch.where(delta <= 0, torch.full_like(delta, float("inf")), delta)
    else:
        delta = torch.remainder(s_j - s_i, track_length)
        delta = torch.where(delta == 0, torch.full_like(delta, float("inf")), delta)

    active_i = active.unsqueeze(-1)
    active_j = active.unsqueeze(-2)
    delta = torch.where(active_i & active_j, delta, torch.full_like(delta, float("inf")))

    dist, idx = torch.min(delta, dim=-1)
    return idx, dist
