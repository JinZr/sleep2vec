from __future__ import annotations

import torch.nn as nn

from sleep2world.backbones.encoder_factory import TransformerEncoderFactory
from sleep2world.config import BackboneConfig, ChannelConfig, ProjectionConfig, channel_feature_dim
from sleep2world.modules.projection import build_projection_head
from sleep2world.modules.tokenizers import build_tokenizer_mapping
from sleep2world.registry import get_backbone_builder


def build_encoder_factory(backbone_cfg: BackboneConfig) -> TransformerEncoderFactory:
    builder = get_backbone_builder(backbone_cfg.name)
    return builder(backbone_cfg)


def build_tokenizers_and_dim(
    channels: list[ChannelConfig], *, device: str = "cuda"
) -> tuple[dict[str, nn.Module], int]:
    feature_dim = channel_feature_dim(channels)
    tokenizer_mapping = build_tokenizer_mapping(channels, device=device)
    return tokenizer_mapping, feature_dim


def build_projection(projection_cfg: ProjectionConfig, *, in_dim: int) -> nn.Module | None:
    return build_projection_head(projection_cfg, in_dim=in_dim)


__all__ = [
    "build_encoder_factory",
    "build_projection",
    "build_tokenizers_and_dim",
]
