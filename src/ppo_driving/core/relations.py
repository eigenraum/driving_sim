from __future__ import annotations

import torch


def compute_preceding(
    s: torch.Tensor,
    active: torch.Tensor,
    track_length: float | None = None,
    segment_id: torch.Tensor | None = None,
    wrap_mask: torch.Tensor | None = None,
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

    delta_nowrap = s_j - s_i
    delta_nowrap = torch.where(
        delta_nowrap <= 0, torch.full_like(delta_nowrap, float("inf")), delta_nowrap
    )

    if track_length is None:
        delta = delta_nowrap
    else:
        delta_wrap = torch.remainder(s_j - s_i, track_length)
        delta_wrap = torch.where(
            delta_wrap == 0, torch.full_like(delta_wrap, float("inf")), delta_wrap
        )
        if wrap_mask is None:
            delta = delta_wrap
        else:
            use_wrap = wrap_mask.unsqueeze(-1)
            delta = torch.where(use_wrap, delta_wrap, delta_nowrap)

    active_i = active.unsqueeze(-1)
    active_j = active.unsqueeze(-2)
    delta = torch.where(active_i & active_j, delta, torch.full_like(delta, float("inf")))

    if segment_id is not None:
        same_segment = segment_id.unsqueeze(-1) == segment_id.unsqueeze(-2)
        delta = torch.where(same_segment, delta, torch.full_like(delta, float("inf")))

    dist, idx = torch.min(delta, dim=-1)
    return idx, dist
