from __future__ import annotations

import abc
import typing as t

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sleep2world.config import ChannelConfig
from sleep2world.registry import get_tokenizer_builder, register_tokenizer


class BaseTokenizer(nn.Module, metaclass=abc.ABCMeta):
    """Shared utilities and interface for all tokenizers.

    Subclasses should set up layers in ``__init__`` and rely on
    ``_record_parameter_stats`` for consistent parameter accounting.
    """

    feature_dim: int
    device: str
    total_params: int
    trainable_params: int

    def __init__(self, *, out_feature_dim: int, device: str = "cuda"):
        super().__init__()
        self.feature_dim = out_feature_dim
        self.device = device

    @staticmethod
    def _make_norm(dim: int, enabled: bool) -> nn.Module:
        """Returns a LayerNorm when enabled, otherwise identity."""

        return nn.LayerNorm(dim) if enabled else nn.Identity()

    def _record_parameter_stats(self, verbose: bool = False) -> None:
        """Compute parameter counts once layers are built."""

        self.total_params = sum(p.numel() for p in self.parameters())
        self.trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if verbose:
            print(f"Total parameters: {self.total_params}")
            print(f"Trainable parameters: {self.trainable_params}")

    @abc.abstractmethod
    def forward(self, x):  # pragma: no cover - interface only
        raise NotImplementedError


@register_tokenizer("linear")
class LinearTokenizer(BaseTokenizer):
    def __init__(
        self,
        in_feature_dim: int,
        out_feature_dim: int,
        device: str = "cuda",
        norm_layer: bool = True,
    ):
        super().__init__(out_feature_dim=out_feature_dim, device=device)

        self.proj = nn.Linear(in_feature_dim, out_feature_dim)
        self.norm = self._make_norm(out_feature_dim, norm_layer)

        self._record_parameter_stats(verbose=True)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


@register_tokenizer("sundial")
class SundialTokenizer(BaseTokenizer):
    def __init__(
        self,
        in_feature_dim: int,
        out_feature_dim: int,
        device: str = "cuda",
        norm_layer: bool = True,
    ):
        super().__init__(out_feature_dim=out_feature_dim, device=device)

        inter = 2 * out_feature_dim
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(0.1)

        self.hidden_layer = nn.Linear(in_feature_dim, inter, bias=True)
        self.output_layer = nn.Linear(inter, out_feature_dim, bias=True)
        self.residual_layer = nn.Linear(in_feature_dim, out_feature_dim, bias=True)

        self.norm = self._make_norm(out_feature_dim, norm_layer)

        self._record_parameter_stats(verbose=False)

    def forward(self, x):
        y = self.hidden_layer(x)
        y = self.act(y)
        y = self.output_layer(y)
        y = self.dropout(y)

        res = self.residual_layer(x)
        out = y + res
        out = self.norm(out)
        return out


@register_tokenizer("sundial2")
class SundialTokenizer2(BaseTokenizer):
    def __init__(
        self,
        in_feature_dim: int,
        out_feature_dim: int,
        device: str = "cuda",
        norm_layer: bool = True,
        # here we try to solve the spikiness problem
        pre_norm: bool = True,
        residual_scale: float = 0.5,
        ff_scale: float = 1.0,
        clamp_value: float | None = None,
        modality_scale: float = 1.0,
        num_mlp_layers: int = 2,
        residual_mixing: str = "residual_scaled",
    ):
        super().__init__(out_feature_dim=out_feature_dim, device=device)

        if num_mlp_layers < 2:
            raise ValueError("num_mlp_layers must be at least 2.")

        inter = 2 * out_feature_dim  # keep the same expansion factor

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(0.1)

        # FFN branch
        self.hidden_layer = nn.Linear(in_feature_dim, inter, bias=True)
        self.output_layer = nn.Linear(inter, out_feature_dim, bias=True)
        self.extra_output_layers = nn.ModuleList(
            nn.Linear(out_feature_dim, out_feature_dim, bias=True) for _ in range(num_mlp_layers - 2)
        )

        # Residual projection branch
        self.residual_layer = nn.Linear(in_feature_dim, out_feature_dim, bias=True)

        # Pre-norm to control the scale of everything entering the tokenizer
        self.pre_norm = nn.LayerNorm(in_feature_dim) if pre_norm else nn.Identity()

        # Post-norm stays conceptually the same as before
        self.norm = self._make_norm(out_feature_dim, norm_layer)

        # New scaling factors
        self.residual_scale = residual_scale
        self.ff_scale = ff_scale
        self.clamp_value = clamp_value

        # "residual_scaled": out = residual_scale * res + y (since #139).
        # "ffn_scaled": out = res + residual_scale * y, the formula before #139 (commit 9860221).
        # Tokenizer weights trained with that formula must be read with it.
        if residual_mixing not in ("residual_scaled", "ffn_scaled"):
            raise ValueError(f"residual_mixing must be 'residual_scaled' or 'ffn_scaled', got {residual_mixing!r}.")
        self.residual_mixing = residual_mixing

        # Per-modality global scale. This does not change dim, only scales output & gradients.
        self.modality_scale = nn.Parameter(torch.tensor(modality_scale, dtype=torch.float32))

        self._record_parameter_stats(verbose=False)

    def forward(self, x):
        # we use pre-norm setup to bring problematic modalities onto
        # a similar scale before FFN and residual
        x_norm = self.pre_norm(x)

        # FFN branch (the potentially ''spiky'' path in diagnostics)
        y = self.hidden_layer(x_norm)
        y = self.act(y)
        y = self.output_layer(y)
        for layer in self.extra_output_layers:
            y = self.act(y)
            y = layer(y)

        # Optional soft clamp to avoid extreme tails
        # for SpO2 and nasal etc.
        if self.clamp_value is not None:
            # soft saturation instead of hard clip, which should
            # preserve gradients but limits magnitude
            c = self.clamp_value
            y = c * torch.tanh(y / c)

        y = self.dropout(y)
        y = y * self.ff_scale

        # Residual branch stays linear but now shares the
        # same normalized input
        res = self.residual_layer(x_norm)

        if self.residual_mixing == "ffn_scaled":
            out = res + self.residual_scale * y
        else:
            # Residual mixing with explicit scale on residual branch
            out = self.residual_scale * res + y

        # Post-norm as before, then apply a per-modality scale
        out = self.norm(out)
        out = out * self.modality_scale
        return out


class MultiscaleFrames(nn.Module):
    """Convolve within one 30-second token, preserving a common frame clock across sample rates."""

    def __init__(self, input_dim, frames_per_token, dim, observation_tokens):
        super().__init__()
        self.frames = frames_per_token
        self.frame_projection = nn.Linear(input_dim // self.frames, dim)
        # At four frames per second the first and last samples span 2, 4 and 8 seconds.
        self.filters = nn.ModuleList(
            nn.Conv1d(dim, dim, width, padding=width // 2, groups=dim) for width in (9, 17, 33)
        )
        self.local_norm = nn.LayerNorm(dim)
        group = self.frames // observation_tokens
        self.pool = nn.Conv1d(dim, dim, kernel_size=group, stride=group, groups=dim)

    def local_features(self, raw):
        frames = self.frame_projection(raw.reshape(len(raw), self.frames, -1)).transpose(1, 2)
        features = frames + sum(F.gelu(conv(frames)) for conv in self.filters)
        return self.local_norm(features.transpose(1, 2))

    def forward(self, raw):
        local = self.local_features(raw)
        pooled = self.pool(local.transpose(1, 2)).transpose(1, 2)
        return local, pooled


@register_tokenizer("multiscale_cnn_pool")
class MultiscalePoolTokenizer(BaseTokenizer):
    _tokens_per_block = 2048

    def __init__(
        self,
        in_feature_dim: int,
        out_feature_dim: int,
        device: str = "cuda",
        *,
        frames_per_token: int,
        local_dim: int,
        observation_tokens: int,
    ):
        super().__init__(out_feature_dim=out_feature_dim, device=device)
        if frames_per_token < 1 or in_feature_dim % frames_per_token:
            raise ValueError("in_feature_dim must be divisible by a positive frames_per_token.")
        if observation_tokens < 1 or frames_per_token % observation_tokens:
            raise ValueError("frames_per_token must be divisible by a positive observation_tokens.")
        self.cnn = MultiscaleFrames(in_feature_dim, frames_per_token, local_dim, observation_tokens)
        self.projection = nn.Linear(observation_tokens * local_dim, out_feature_dim)
        self.norm = nn.LayerNorm(out_feature_dim)
        self._record_parameter_stats()

    def _encode(self, raw):
        _, pooled = self.cnn(raw)
        return self.norm(self.projection(pooled.flatten(1)))

    def forward(self, x):
        # Bound frame activations across the packed nights. Each row is an independent 30-second token.
        parts = []
        for raw in x.flatten(0, 1).split(self._tokens_per_block):
            if torch.is_grad_enabled():
                parts.append(checkpoint(self._encode, raw, use_reentrant=False))
            else:
                parts.append(self._encode(raw))
        return torch.cat(parts).unflatten(0, x.shape[:2])


@register_tokenizer("audio_frame_pool")
class AudioFramePoolTokenizer(BaseTokenizer):
    def __init__(
        self,
        in_feature_dim: int,
        out_feature_dim: int,
        device: str = "cuda",
        *,
        frames_per_token: int,
        num_stacks: int,
        hidden_dim: int = 256,
        modality_scale: float = 1.0,
    ):
        super().__init__(out_feature_dim=out_feature_dim, device=device)
        if frames_per_token < 1 or num_stacks < 1:
            raise ValueError("frames_per_token and num_stacks must be positive.")
        if in_feature_dim % (frames_per_token * num_stacks):
            raise ValueError("in_feature_dim must be divisible by frames_per_token * num_stacks.")

        self.frames_per_token = frames_per_token
        self.num_stacks = num_stacks
        self.stack_feature_dim = in_feature_dim // (frames_per_token * num_stacks)
        self.stack_norms = nn.ModuleList(nn.LayerNorm(self.stack_feature_dim) for _ in range(num_stacks))
        self.stack_logits = nn.Parameter(torch.zeros(num_stacks))
        self.frame_projection = nn.Linear(self.stack_feature_dim, hidden_dim)
        self.frame_blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3), nn.GELU(), nn.Dropout(0.1))
            for _ in range(2)
        )
        self.output_layer = nn.Linear(2 * hidden_dim, out_feature_dim)
        self.norm = nn.LayerNorm(out_feature_dim)
        self.modality_scale = nn.Parameter(torch.tensor(modality_scale, dtype=torch.float32))
        self._record_parameter_stats(verbose=False)

    def forward(self, x):
        batch, tokens, _ = x.shape
        x = x.view(batch, tokens, self.frames_per_token, self.num_stacks, self.stack_feature_dim)
        weights = self.stack_logits.softmax(dim=0)
        frames = sum(weight * norm(stack) for weight, norm, stack in zip(weights, self.stack_norms, x.unbind(dim=3)))
        frames = self.frame_projection(frames).flatten(0, 1).transpose(1, 2)
        # Breathing rhythms span several frames, so convolve before pooling.
        for block in self.frame_blocks:
            frames = frames + block(frames)
        # The epsilon keeps gradients finite for constant frames in padded tokens.
        spread = (frames.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        pooled = torch.cat((frames.mean(dim=-1), spread), dim=-1).unflatten(0, (batch, tokens))
        return self.norm(self.output_layer(pooled)) * self.modality_scale


def build_tokenizer_from_channel(channel: ChannelConfig, *, device: str = "cuda") -> nn.Module:
    """Instantiate a tokenizer for a specific channel config."""
    tokenizer_cfg = channel.tokenizer
    if tokenizer_cfg.out_dim is None:
        raise ValueError(f"channel '{channel.name}' is missing tokenizer.out_dim.")
    builder = get_tokenizer_builder(tokenizer_cfg.name)
    kwargs = dict(tokenizer_cfg.kwargs or {})
    kwargs.setdefault("in_feature_dim", channel.input_dim)
    kwargs.setdefault("out_feature_dim", tokenizer_cfg.out_dim)
    kwargs.setdefault("device", device)
    return builder(**kwargs)


def build_tokenizer_mapping(channels: t.List[ChannelConfig], *, device: str = "cuda") -> t.Dict[str, nn.Module]:
    return {channel.name: build_tokenizer_from_channel(channel, device=device) for channel in channels}


__all__ = [
    "BaseTokenizer",
    "LinearTokenizer",
    "SundialTokenizer",
    "SundialTokenizer2",
    "MultiscalePoolTokenizer",
    "AudioFramePoolTokenizer",
    "build_tokenizer_from_channel",
    "build_tokenizer_mapping",
]
