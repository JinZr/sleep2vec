import math

import torch
from torch import nn


class ChannelSetFusion(nn.Module):
    def __init__(self, feature_dim: int, num_channels: int, *, film_shape=None):
        super().__init__()
        self.query = nn.Parameter(torch.empty(feature_dim))
        self.key_norm = nn.LayerNorm(feature_dim)
        self.value_norm = nn.LayerNorm(feature_dim)
        self.channel_embedding = nn.Embedding(num_channels, feature_dim)
        self.output_norm = nn.LayerNorm(feature_dim)
        nn.init.normal_(self.query, std=feature_dim**-0.5)
        self.channel_film = None if film_shape is None else nn.Parameter(torch.zeros(num_channels, *film_shape))

    def modulation(self, channel_mask):
        # Average the selected channels' per-layer (scale delta, shift) pairs.
        weights = channel_mask.to(self.channel_film.dtype) / channel_mask.sum(1, keepdim=True)
        return (weights @ self.channel_film.flatten(1)).view(len(weights), *self.channel_film.shape[1:])

    def single_channel(self, tokens):
        # With one visible channel its softmax weight is exactly one.
        return self.output_norm(self.value_norm(tokens) + self.query)

    def forward(self, channel_tokens: torch.Tensor, channel_mask: torch.Tensor) -> torch.Tensor:
        if not channel_mask.any(dim=1).all():
            raise ValueError("Channel fusion requires at least one visible channel per view.")
        visible = channel_mask[:, None, :]
        channel_tokens = channel_tokens.masked_fill(~visible.unsqueeze(-1), 0)
        channel_ids = torch.arange(channel_tokens.size(2), device=channel_tokens.device)
        keys = self.key_norm(channel_tokens) + self.channel_embedding(channel_ids)
        scores = torch.einsum("blcd,d->blc", keys, self.query) / math.sqrt(self.query.numel())
        weights = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
        pooled = (weights.unsqueeze(-1) * self.value_norm(channel_tokens)).sum(dim=2)
        return self.output_norm(pooled + self.query)
