from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sleep2world.config import ProjectionConfig
from sleep2world.registry import get_projection_builder, register_projection


@register_projection("cls")
class CLSProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.query = nn.Parameter(torch.empty(in_dim))
        nn.init.normal_(self.query, std=in_dim**-0.5)
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))

    def pool(self, states, valid):
        # Read the local time states without introducing a token they could attend to.
        scores = states @ self.query
        weights = scores.masked_fill(~valid, -torch.inf).softmax(dim=1)
        return (states * weights.unsqueeze(-1)).sum(dim=1)

    def forward(self, normalized):
        return self.mlp(normalized)


@register_projection("dense_cls")
@register_projection("simclr")
class SimCLRProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.bn2 = nn.BatchNorm1d(out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() == 2:
            x = self.fc1(h)
            x = self.bn1(x)
            x = F.relu(x, inplace=False)  # avoid autograd + backward-hook conflicts
            x = self.fc2(x)
            x = self.bn2(x)
            z = F.normalize(x, dim=-1)
            return z

        elif h.dim() == 3:
            B, T, H = h.shape
            x = h.view(B * T, H)
            x = self.fc1(x)
            x = self.bn1(x)
            x = F.relu(x, inplace=False)  # avoid autograd + backward-hook conflicts
            x = self.fc2(x)
            x = self.bn2(x)
            z = F.normalize(x, dim=-1)
            return z.view(B, T, -1)

        else:
            raise ValueError(f"SimCLRProjectionHead expects 2D/3D, got shape {h.shape}")


def build_projection_head(cfg: ProjectionConfig, *, in_dim: int) -> nn.Module | None:
    """Construct projection head from config; returns None if disabled."""
    if not cfg.enabled:
        return None

    kwargs = dict(cfg.kwargs or {})
    kwargs.setdefault("in_dim", in_dim)
    kwargs.setdefault("hidden_dim", cfg.hidden_dim or in_dim)
    kwargs.setdefault("out_dim", cfg.out_dim)
    builder = get_projection_builder(cfg.name)
    return builder(**kwargs)


__all__ = ["CLSProjectionHead", "SimCLRProjectionHead", "build_projection_head"]
