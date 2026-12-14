from dataclasses import replace
from functools import partial

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sleep2world.backbones.roformer import RoFormerConfig, RoFormerEncoderModel, RoFormerModelOutput
from sleep2world.backbones.roformer.model import init_roformer_weights
from sleep2world.backbones.roformer.modeling_roformer import (
    RoFormerLayer,
    RoFormerSelfAttention,
    RoFormerSinusoidalPositionalEmbedding,
)


class MultiscaleTokenizer(nn.Module):
    """Convolve within one 30-second token, preserving a common frame clock across sample rates."""

    def __init__(self, channel, hierarchy):
        super().__init__()
        self.frames = hierarchy.frames_per_token
        dim = hierarchy.local_dim
        self.frame_projection = nn.Linear(channel.input_dim // self.frames, dim)
        # At four frames per second the first and last samples span 2, 4 and 8 seconds.
        self.filters = nn.ModuleList(
            nn.Conv1d(dim, dim, width, padding=width // 2, groups=dim) for width in (9, 17, 33)
        )
        self.local_norm = nn.LayerNorm(dim)
        group = self.frames // hierarchy.observation_tokens
        self.pool = nn.Conv1d(dim, dim, kernel_size=group, stride=group, groups=dim)
        self.observation = nn.Linear(dim, channel.tokenizer.out_dim)

    def local_features(self, raw):
        frames = self.frame_projection(raw.reshape(len(raw), self.frames, -1)).transpose(1, 2)
        features = frames + sum(F.gelu(conv(frames)) for conv in self.filters)
        return self.local_norm(features.transpose(1, 2))

    def forward(self, raw):
        local = self.local_features(raw)
        pooled = self.pool(local.transpose(1, 2)).transpose(1, 2)
        return local, self.observation(pooled)


class SlotFusion(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        hierarchy = config.hierarchy
        slots = hierarchy.num_slots
        width = config.hidden_size // slots
        self.query = nn.Parameter(torch.empty(slots, width))
        nn.init.normal_(self.query, std=width**-0.5)
        self.channel_embedding = nn.Embedding(len(channels), width)
        self.time_embedding = nn.Embedding(hierarchy.observation_tokens, width)
        nn.init.normal_(self.channel_embedding.weight, std=0.02)
        nn.init.normal_(self.time_embedding.weight, std=0.02)
        self.input_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, config.num_attention_heads // slots, batch_first=True)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, observations, channel_mask):
        # Identity guides attention without adding a fixed signal to the pooled values.
        identity = self.channel_embedding.weight[:, None] + self.time_embedding.weight
        values = self.input_norm(observations)
        keys = (values + identity).flatten(1, 2)
        mask = ~channel_mask[:, :, None].expand(-1, -1, observations.size(2)).flatten(1)
        queries = self.query.expand(len(observations), -1, -1)
        pooled, _ = self.attention(queries, keys, values.flatten(1, 2), key_padding_mask=mask, need_weights=False)
        return self.output_norm(pooled + queries)


class _FactorizedLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.temporal = RoFormerLayer(config)
        self.inter_slot = RoFormerLayer(config)

    def forward(self, x, mask, rotary):
        batch, length, slots, width = x.shape
        time = x.transpose(1, 2).reshape(batch * slots, length, width)
        time, _ = self.temporal(time, attention_mask=mask, rotary_components=rotary)
        states = time.reshape(batch, slots, length, width).transpose(1, 2).reshape(batch * length, slots, width)
        # Time positions are independent here. FlashAttention backward can fail below the forward grid limit.
        if len(states) > 8192:
            states = torch.cat([self.inter_slot(part)[0] for part in states.split(8192)])
        else:
            states, _ = self.inter_slot(states)
        return states.reshape(batch, length, slots, width)


class FactorizedEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.slots = backbone.hierarchy.num_slots
        width = backbone.hidden_size // self.slots
        self.config = RoFormerConfig(
            vocab_size=backbone.vocab_size,
            hidden_size=backbone.hidden_size,
            num_hidden_layers=backbone.num_hidden_layers,
            num_attention_heads=backbone.num_attention_heads,
            attention_backend=backbone.attention_backend,
            **{"intermediate_size": 4 * width, **backbone.config_overrides},
        )
        config = replace(
            self.config,
            hidden_size=width,
            embedding_size=width,
            num_attention_heads=backbone.num_attention_heads // self.slots,
        )
        self.input_norm = nn.LayerNorm(width)
        self.positions = RoFormerSinusoidalPositionalEmbedding(
            config.max_position_embeddings, width // config.num_attention_heads
        )
        self.layers = nn.ModuleList(_FactorizedLayer(config) for _ in range(config.num_hidden_layers))
        self.apply(partial(init_roformer_weights, std=config.initializer_range))

    def forward(self, inputs_embeds, position_ids, attention_mask):
        x = self.input_norm(inputs_embeds.unflatten(-1, (self.slots, -1)))
        # Only temporal attention uses RoPE and the per-view visibility mask.
        angles = F.embedding(position_ids, self.positions.weight).to(x.dtype)
        angles = angles.repeat_interleave(self.slots, dim=0)[:, None]
        rotary = RoFormerSelfAttention.build_rotary_components(angles)
        mask = RoFormerEncoderModel._extend_attention_mask(attention_mask, x.dtype).repeat_interleave(self.slots, dim=0)
        for layer in self.layers:
            if torch.is_grad_enabled():
                x = checkpoint(layer, x, mask, rotary, use_reentrant=False)
            else:
                x = layer(x, mask, rotary)
        return RoFormerModelOutput(last_hidden_state=x.flatten(2))
