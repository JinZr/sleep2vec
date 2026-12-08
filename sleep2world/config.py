from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


def _keys(raw, path, required=(), optional=()):
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a mapping.")
    for key in raw:
        if key not in required and key not in optional:
            raise ValueError(f"Unknown key {path}.{key}.")
    for key in required:
        if key not in raw:
            raise ValueError(f"Missing required key {path}.{key}.")
    return raw


def _construct(cls, raw, path):
    required = [f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING]
    return cls(**_keys(raw, path, required, [f.name for f in fields(cls)]))


def _positive_int(value, path):
    if type(value) is not int or value < 1:
        raise ValueError(f"{path} must be a positive integer.")


def _positive_number(value, path):
    if type(value) not in (int, float) or not value > 0:
        raise ValueError(f"{path} must be positive.")


def _ratio(value, path):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{path} must be a ratio in [0, 1].")


@dataclass
class TokenizerConfig:
    name: str
    out_dim: int
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChannelConfig:
    name: str
    input_dim: int
    tokenizer: TokenizerConfig
    alias: str | None = None


@dataclass
class BackboneConfig:
    name: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int
    attention_backend: str
    config_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.name != "roformer":
            raise ValueError("model.backbone.name must be roformer.")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("model.backbone.attention_backend must be eager or sdpa.")


@dataclass
class ProjectionConfig:
    name: str
    enabled: bool
    hidden_dim: int | None
    out_dim: int
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.name != "simclr":
            raise ValueError(f"Unknown model.projection.name {self.name!r}.")
        if self.enabled is not True:
            raise ValueError("model.projection.enabled must be true.")


@dataclass
class PredictorConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int

    def __post_init__(self):
        for key, value in vars(self).items():
            _positive_int(value, f"model.predictor.{key}")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("model.predictor.hidden_size must be divisible by num_attention_heads.")


@dataclass
class ModelConfig:
    channels: list[ChannelConfig]
    backbone: BackboneConfig
    projection: ProjectionConfig
    predictor: PredictorConfig


def validate_model_config(model_cfg: ModelConfig) -> int:
    """Check that channel features can be stacked and return their shared width."""
    out_dims = {ch.tokenizer.out_dim for ch in model_cfg.channels}
    if len(out_dims) != 1:
        raise ValueError("All channels must share the same tokenizer.out_dim.")
    return next(iter(out_dims))


def _build_model_config(raw) -> ModelConfig:
    model = _keys(raw, "model", ("channels", "backbone", "projection", "predictor"))
    if not isinstance(model["channels"], list) or not model["channels"]:
        raise ValueError("model.channels must be a non-empty list.")
    channels = []
    for raw_channel in model["channels"]:
        ch = _keys(raw_channel, "model.channels[]", ("name", "input_dim", "tokenizer"), ("alias",))
        tokenizer = _construct(TokenizerConfig, ch["tokenizer"], "channel.tokenizer")
        channels.append(
            ChannelConfig(name=ch["name"], input_dim=ch["input_dim"], tokenizer=tokenizer, alias=ch.get("alias"))
        )
    config = ModelConfig(
        channels=channels,
        backbone=_construct(BackboneConfig, model["backbone"], "model.backbone"),
        projection=_construct(ProjectionConfig, model["projection"], "model.projection"),
        predictor=_construct(PredictorConfig, model["predictor"], "model.predictor"),
    )
    validate_model_config(config)
    return config


@dataclass
class ViewsConfig:
    whole_night_hidden_ratio: list[float]
    hidden_block_tokens: list[int]
    num_crops: int
    crop_tokens: list[int]
    crop_start_at_zero_ratio: float
    crop_hidden_ratio: list[float]
    future_tokens: list[int]
    single_channel_view_ratio: float
    channel_groups: dict[str, list[str]]
    val_seed: int

    def __post_init__(self):
        for key in ("whole_night_hidden_ratio", "crop_hidden_ratio", "hidden_block_tokens", "crop_tokens"):
            values = getattr(self, key)
            if not isinstance(values, list) or len(values) != 2:
                raise ValueError(f"data.views.{key} requires [lo, hi].")
            for value in values:
                if key.endswith("_ratio"):
                    _ratio(value, f"data.views.{key}")
                elif type(value) is not int:
                    raise ValueError(f"data.views.{key} requires integer bounds.")
            if values[0] > values[1]:
                raise ValueError(f"data.views.{key} requires lo <= hi.")
        if self.hidden_block_tokens[0] < 1 or self.crop_tokens[0] < 1:
            raise ValueError("hidden_block_tokens and crop_tokens must give positive lengths to sample views.")
        _positive_int(self.num_crops, "data.views.num_crops")
        _ratio(self.crop_start_at_zero_ratio, "data.views.crop_start_at_zero_ratio")
        _ratio(self.single_channel_view_ratio, "data.views.single_channel_view_ratio")
        if not isinstance(self.future_tokens, list) or not self.future_tokens:
            raise ValueError("data.views.future_tokens must be a non-empty list.")
        for horizon in self.future_tokens:
            _positive_int(horizon, "data.views.future_tokens")
        if type(self.val_seed) is not int:
            raise ValueError("data.views.val_seed must be an integer.")


@dataclass
class PretrainDataConfig:
    max_tokens: int
    views: ViewsConfig

    def __post_init__(self):
        _positive_int(self.max_tokens, "data.max_tokens")


@dataclass
class PredictionLossConfig:
    weight: float
    smooth_l1_beta: float
    sigma_floor: float

    def __post_init__(self):
        for key, value in vars(self).items():
            _positive_number(value, f"loss.prediction.{key}")


@dataclass
class ContrastiveLossConfig:
    weight: float
    temperature: float
    anchors_per_night: int
    within_night_negatives: int
    cross_night_negatives: int
    guard_band_tokens: int

    def __post_init__(self):
        if type(self.weight) not in (int, float) or not self.weight >= 0:
            raise ValueError("loss.contrastive.weight must be non-negative.")
        _positive_number(self.temperature, "loss.contrastive.temperature")
        for key in ("anchors_per_night", "within_night_negatives", "cross_night_negatives", "guard_band_tokens"):
            _positive_int(getattr(self, key), f"loss.contrastive.{key}")


@dataclass
class LossConfig:
    prediction: PredictionLossConfig
    contrastive: ContrastiveLossConfig


@dataclass
class ModelAveragingConfig:
    name: str
    params: dict[str, Any]

    def __post_init__(self):
        if self.name != "ema":
            raise ValueError("model_averaging.name must be ema.")
        _keys(
            self.params,
            "model_averaging.params",
            ("enabled",),
            ("base_momentum", "final_momentum", "use_for_eval", "state_prefix"),
        )
        if self.params["enabled"] is not True:
            raise ValueError("model_averaging.params.enabled must be true.")


@dataclass
class PretrainConfigBundle:
    model: ModelConfig
    loss: LossConfig
    data: PretrainDataConfig
    averaging: ModelAveragingConfig


def load_pretrain_config(path: str | Path) -> PretrainConfigBundle:
    root = _keys(yaml.safe_load(Path(path).read_text()), "config", ("model", "loss", "data", "model_averaging"))
    model = _build_model_config(root["model"])
    data = _keys(root["data"], "data", ("max_tokens", "views"))
    views = _construct(ViewsConfig, data["views"], "data.views")
    groups = views.channel_groups
    if not isinstance(groups, dict) or not groups:
        raise ValueError("data.views.channel_groups must be a non-empty mapping.")
    names = {ch.name for ch in model.channels}
    for group, channels in groups.items():
        if not isinstance(group, str) or not isinstance(channels, list) or not channels:
            raise ValueError(
                f"data.views.channel_groups requires group names and non-empty channel lists, got {group!r}."
            )
        for channel in channels:
            if not isinstance(channel, str) or channel not in names:
                raise ValueError(f"data.views.channel_groups.{group} contains unknown channel {channel!r}.")
    loss = _keys(root["loss"], "loss", ("prediction", "contrastive"))
    return PretrainConfigBundle(
        model=model,
        loss=LossConfig(
            prediction=_construct(PredictionLossConfig, loss["prediction"], "loss.prediction"),
            contrastive=_construct(ContrastiveLossConfig, loss["contrastive"], "loss.contrastive"),
        ),
        data=PretrainDataConfig(max_tokens=data["max_tokens"], views=views),
        averaging=_construct(ModelAveragingConfig, root["model_averaging"], "model_averaging"),
    )
