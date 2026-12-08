import typing as t

import torch.nn as nn

from sleep2world.backbones.roformer import RoFormerConfig, RoFormerEncoderModel
from sleep2world.config import BackboneConfig
from sleep2world.registry import register_backbone


class TransformerEncoderFactory:
    """Utility that builds transformer-style encoders on demand."""

    def __init__(
        self,
        *,
        name: str,
        build_fn: t.Callable[[], nn.Module],
        hidden_size: int | None = None,
    ):
        self.name = name
        self._build_fn = build_fn
        self.hidden_size = hidden_size

    def build(self) -> tuple[nn.Module, int]:
        encoder = self._build_fn()
        hidden_size = self.hidden_size
        if hidden_size is None:
            config = getattr(encoder, "config", None)
            hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(
                f"EncoderFactory '{self.name}' cannot infer hidden size. "
                "Pass hidden_size explicitly when creating the factory."
            )
        return encoder, hidden_size

    @classmethod
    def from_hf_config(
        cls,
        *,
        name: str,
        model_cls: t.Type[nn.Module],
        config,
    ) -> "TransformerEncoderFactory":
        def build() -> nn.Module:
            return model_cls(config)

        hidden_size = getattr(config, "hidden_size", None)
        return cls(name=name, build_fn=build, hidden_size=hidden_size)

    @classmethod
    def roformer(
        cls,
        *,
        hidden_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        vocab_size: int = 1,
        attention_backend: str = "eager",
        **config_overrides: t.Any,
    ) -> "TransformerEncoderFactory":
        config = RoFormerConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            attention_backend=attention_backend,
            **config_overrides,
        )
        return cls.from_hf_config(name="roformer", model_cls=RoFormerEncoderModel, config=config)


@register_backbone("roformer")
def build_roformer(cfg: BackboneConfig) -> TransformerEncoderFactory:
    overrides = dict(cfg.config_overrides or {})
    return TransformerEncoderFactory.roformer(
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        vocab_size=cfg.vocab_size,
        attention_backend=cfg.attention_backend,
        **overrides,
    )
