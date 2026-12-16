from __future__ import annotations

from collections import Counter
from dataclasses import MISSING, InitVar, dataclass, field, fields
import math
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


def _construct(cls, raw, path, **derived):
    options = [f for f in fields(cls) if f.name not in derived]
    required = [f.name for f in options if f.default is MISSING and f.default_factory is MISSING]
    return cls(**_keys(raw, path, required, [f.name for f in options]), **derived)


def _positive_int(value, path):
    if type(value) is not int or value < 1:
        raise ValueError(f"{path} must be a positive integer.")


def _context_bounds(bounds, path):
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError(f"{path} must contain two positive integers.")
    for bound in bounds:
        _positive_int(bound, f"{path}[]")
    if bounds[0] > bounds[1]:
        raise ValueError(f"{path} must have min <= max.")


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
class ChannelNormalization:
    unit: str
    center: float
    scale: float

    def __post_init__(self):
        if self.unit not in ("percent", "rr_seconds"):
            raise ValueError("channel.normalization.unit must be percent or rr_seconds.")
        if type(self.center) not in (int, float) or not math.isfinite(self.center):
            raise ValueError("channel.normalization.center must be finite.")
        _positive_number(self.scale, "channel.normalization.scale")
        if not math.isfinite(self.scale):
            raise ValueError("channel.normalization.scale must be finite.")


@dataclass
class ChannelConfig:
    name: str
    input_dim: int
    tokenizer: TokenizerConfig
    alias: str | None = None
    normalization: ChannelNormalization | None = None


@dataclass
class ChunkAttentionConfig:
    full_attention_ratio: float
    chunk_tokens: list[int]

    def __post_init__(self):
        if type(self.full_attention_ratio) not in (int, float) or not 0 <= self.full_attention_ratio < 1:
            raise ValueError("model.backbone.chunk_attention.full_attention_ratio must be in [0, 1).")
        path = "model.backbone.chunk_attention.chunk_tokens"
        if not isinstance(self.chunk_tokens, list) or len(self.chunk_tokens) != 2:
            raise ValueError(f"{path} must contain two positive integers.")
        for bound in self.chunk_tokens:
            _positive_int(bound, path)
        if self.chunk_tokens[0] > self.chunk_tokens[1]:
            raise ValueError(f"{path} must have min <= max.")


@dataclass
class HierarchyConfig:
    num_slots: int
    local_dim: int
    frames_per_token: int
    observation_tokens: int

    def __post_init__(self):
        for name, value in vars(self).items():
            _positive_int(value, f"model.backbone.hierarchy.{name}")
        if self.frames_per_token % self.observation_tokens:
            raise ValueError("model.backbone.hierarchy.frames_per_token must be divisible by observation_tokens.")


@dataclass
class BackboneConfig:
    name: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int
    attention_backend: str
    config_overrides: dict[str, Any] = field(default_factory=dict)
    chunk_attention: ChunkAttentionConfig | None = None
    chunk_tokens: int | None = None
    hierarchy: HierarchyConfig | None = None
    token_seconds: int = 30
    channel_film: bool = False

    def __post_init__(self):
        if self.name != "roformer":
            raise ValueError("model.backbone.name must be roformer.")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("model.backbone.attention_backend must be eager or sdpa.")
        if type(self.token_seconds) is not int or self.token_seconds not in (2, 10, 30):
            raise ValueError("model.backbone.token_seconds must be 2, 10 or 30.")
        if type(self.channel_film) is not bool:
            raise ValueError("model.backbone.channel_film must be a boolean.")
        if self.channel_film and self.token_seconds == 30:
            raise ValueError("model.backbone.channel_film requires 2- or 10-second tokens.")
        if self.token_seconds == 2 and not self.channel_film:
            raise ValueError("2-second tokens require model.backbone.channel_film=true.")


def _build_backbone_config(raw, *, pretrain):
    cfg = _construct(BackboneConfig, raw, "model.backbone")
    forbidden = "chunk_tokens" if pretrain else "chunk_attention"
    if forbidden in raw:
        raise ValueError(f"Unknown key model.backbone.{forbidden}.")
    if "chunk_attention" in raw:
        cfg.chunk_attention = _construct(ChunkAttentionConfig, raw["chunk_attention"], "model.backbone.chunk_attention")
    if "chunk_tokens" in raw:
        _positive_int(cfg.chunk_tokens, "model.backbone.chunk_tokens")
    if "hierarchy" in raw:
        cfg.hierarchy = _construct(HierarchyConfig, raw["hierarchy"], "model.backbone.hierarchy")
        _positive_int(cfg.num_attention_heads, "model.backbone.num_attention_heads")
        if cfg.num_attention_heads % cfg.hierarchy.num_slots:
            raise ValueError("model.backbone.num_attention_heads must be divisible by hierarchy.num_slots.")
        if cfg.hidden_size % (2 * cfg.num_attention_heads):
            raise ValueError("model.backbone.hidden_size must give an even width per attention head.")
        if "embedding_size" in cfg.config_overrides:
            raise ValueError("model.backbone.config_overrides.embedding_size conflicts with the hierarchy slot width.")
    return cfg


def _check_position_capacity(backbone, max_tokens, *, cls_token=False):
    if backbone.token_seconds < 30:
        positions = max_tokens * (30 // backbone.token_seconds)
        capacity = backbone.config_overrides.get("max_position_embeddings")
        _positive_int(capacity, "model.backbone.config_overrides.max_position_embeddings")
        if capacity < positions:
            raise ValueError(f"max_position_embeddings must cover {positions} tokens for data.max_tokens.")
        if cls_token and capacity == positions:
            raise ValueError("max_position_embeddings must also cover the CLS token.")


@dataclass
class ProjectionConfig:
    name: str
    enabled: bool
    hidden_dim: int | None
    out_dim: int
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.name not in ("simclr", "cls", "dense_cls"):
            raise ValueError(f"Unknown model.projection.name {self.name!r}.")
        if self.enabled is not True:
            raise ValueError("model.projection.enabled must be true.")
        if self.name in ("cls", "dense_cls"):
            _positive_int(self.hidden_dim, "model.projection.hidden_dim")
            _positive_int(self.out_dim, "model.projection.out_dim")
            _keys(self.kwargs, "model.projection.kwargs")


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
    cross_modal: bool = False


def channel_feature_dim(channels: list[ChannelConfig]) -> int:
    """Check that channel features can be stacked and return their shared width."""
    out_dims = {ch.tokenizer.out_dim for ch in channels}
    if len(out_dims) != 1:
        raise ValueError("All channels must share the same tokenizer.out_dim.")
    return next(iter(out_dims))


def validate_model_config(model_cfg: ModelConfig | FinetuneModelConfig) -> int:
    width = channel_feature_dim(model_cfg.channels)
    hierarchy = model_cfg.backbone.hierarchy
    seconds = model_cfg.backbone.token_seconds
    if seconds != 2 and any(ch.normalization is not None for ch in model_cfg.channels):
        raise ValueError("model.channels[].normalization requires 2-second tokens.")
    if isinstance(model_cfg, ModelConfig):
        projection = model_cfg.projection.name
        cls = projection in ("cls", "dense_cls")
        if seconds == 2 and projection != "dense_cls":
            raise ValueError("2-second pretraining requires model.projection.name=dense_cls.")
        if seconds != 2 and (projection == "cls") != model_cfg.backbone.channel_film:
            raise ValueError("model.projection.name=cls and model.backbone.channel_film must be enabled together.")
        if projection == "dense_cls" and seconds == 30:
            raise ValueError("model.projection.name=dense_cls requires model.backbone.token_seconds=2 or 10.")
        if cls and (model_cfg.cross_modal or len(model_cfg.channels) < 2):
            raise ValueError(
                f"model.projection.name={projection} requires at least two model.channels and model.cross_modal=false."
            )
        if seconds == 10 and not (cls or model_cfg.cross_modal):
            raise ValueError("model.backbone.token_seconds=10 requires cross-modal pretraining or CLS projection.")
    if seconds < 30:
        if isinstance(model_cfg, FinetuneModelConfig) and (model_cfg.infill or model_cfg.forecast or hierarchy):
            raise ValueError(f"{seconds}-second finetuning does not support model.infill, model.forecast or hierarchy.")
        if hierarchy is not None:
            raise ValueError(f"{seconds}-second tokens do not support model.backbone.hierarchy.")
        multiple = 15 if seconds == 2 else 120
        for channel in model_cfg.channels:
            if seconds == 2:
                unit = {"heartbeat": "rr_seconds", "spo2": "percent"}.get(channel.name)
                if unit and (channel.normalization is None or channel.normalization.unit != unit):
                    raise ValueError(f"{channel.name}.normalization.unit must be {unit}.")
            _positive_int(channel.input_dim, f"{channel.name}.input_dim")
            if channel.input_dim % multiple:
                raise ValueError(
                    f"{channel.name}.input_dim must contain a multiple of {multiple} samples per 30 seconds."
                )
            tokenizer = channel.tokenizer
            if tokenizer.name == "sundial2":
                continue
            if seconds == 2:
                raise ValueError("2-second tokens require tokenizer.name=sundial2.")
            if tokenizer.name != "multiscale_cnn_pool":
                raise ValueError("10-second tokens require multiscale_cnn_pool or sundial2.")
            _positive_int(tokenizer.kwargs.get("local_dim"), f"{channel.name}.tokenizer.kwargs.local_dim")
            for name, expected in (("frames_per_token", 40), ("observation_tokens", 2)):
                value = tokenizer.kwargs.get(name)
                if type(value) is not int or value != expected:
                    raise ValueError(f"10-second tokens require tokenizer.kwargs.{name}={expected}.")
    if hierarchy is None:
        if any(channel.tokenizer.name == "multiscale_cnn" for channel in model_cfg.channels):
            raise ValueError("multiscale_cnn requires model.backbone.hierarchy.")
        return width
    if width * hierarchy.num_slots != model_cfg.backbone.hidden_size:
        raise ValueError("tokenizer.out_dim must equal model.backbone.hidden_size divided by hierarchy.num_slots.")
    for channel in model_cfg.channels:
        if channel.tokenizer.name != "multiscale_cnn" or channel.tokenizer.kwargs != {}:
            raise ValueError("model.backbone.hierarchy requires tokenizer.name multiscale_cnn and empty kwargs.")
        if channel.input_dim % hierarchy.frames_per_token:
            raise ValueError(
                f"{channel.name}.input_dim must be divisible by model.backbone.hierarchy.frames_per_token."
            )
    return width


def _build_channels(raw) -> list[ChannelConfig]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("model.channels must be a non-empty list.")
    channels = []
    for raw_channel in raw:
        ch = _construct(ChannelConfig, raw_channel, "model.channels[]")
        ch.tokenizer = _construct(TokenizerConfig, ch.tokenizer, "channel.tokenizer")
        if ch.normalization is not None:
            ch.normalization = _construct(ChannelNormalization, ch.normalization, "channel.normalization")
        channels.append(ch)
    counts = Counter(channel.name for channel in channels)
    duplicates = [name for name, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"model.channels contains duplicate names: {duplicates}")
    return channels


def _build_model_config(raw) -> ModelConfig:
    model = _keys(raw, "model", ("channels", "backbone", "projection", "predictor"), ("cross_modal",))
    config = ModelConfig(
        channels=_build_channels(model["channels"]),
        backbone=_build_backbone_config(model["backbone"], pretrain=True),
        projection=_construct(ProjectionConfig, model["projection"], "model.projection"),
        predictor=_construct(PredictorConfig, model["predictor"], "model.predictor"),
        cross_modal=model.get("cross_modal", False),
    )
    if type(config.cross_modal) is not bool:
        raise ValueError("model.cross_modal must be a boolean.")
    if config.cross_modal and (config.backbone.hierarchy is not None or len(config.channels) < 2):
        raise ValueError("model.cross_modal requires at least two model.channels and no model.backbone.hierarchy.")
    validate_model_config(config)
    return config


@dataclass
class MaskedViewsConfig:
    whole_night_hidden_ratio: list[float]
    hidden_block_tokens: list[int]
    num_crops: int
    crop_tokens: list[int]
    crop_start_at_zero_ratio: float
    crop_hidden_ratio: list[float]
    future_tokens: list[int]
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
        if not isinstance(self.future_tokens, list) or not self.future_tokens:
            raise ValueError("data.views.future_tokens must be a non-empty list.")
        for horizon in self.future_tokens:
            _positive_int(horizon, "data.views.future_tokens")
        if type(self.val_seed) is not int:
            raise ValueError("data.views.val_seed must be an integer.")


@dataclass
class TenSecondViewsConfig(MaskedViewsConfig):
    waveform_mask_seconds: list[int]

    def __post_init__(self):
        super().__post_init__()
        if self.hidden_block_tokens[0] != 1:
            raise ValueError("10-second masking requires data.views.hidden_block_tokens to start at 1.")
        low, high = self.whole_night_hidden_ratio
        longest = self.hidden_block_tokens[1]
        if low <= 0 or high > longest / (longest + 1):
            raise ValueError("data.views.whole_night_hidden_ratio must be positive and leave gaps between blocks.")
        _context_bounds(self.waveform_mask_seconds, "data.views.waveform_mask_seconds")
        if self.waveform_mask_seconds[1] >= 10:
            raise ValueError("data.views.waveform_mask_seconds must leave visible waveform samples.")
        if self.crop_hidden_ratio != [0, 0]:
            raise ValueError("10-second prediction requires data.views.crop_hidden_ratio=[0, 0].")
        if len(set(self.future_tokens)) != len(self.future_tokens):
            raise ValueError("data.views.future_tokens must not contain duplicates.")


@dataclass
class ViewsConfig(MaskedViewsConfig):
    single_channel_view_ratio: float
    channel_groups: dict[str, list[str]]

    def __post_init__(self):
        super().__post_init__()
        _ratio(self.single_channel_view_ratio, "data.views.single_channel_view_ratio")


@dataclass
class CLSViewsConfig(TenSecondViewsConfig, ViewsConfig):
    cls_window_tokens: int

    def __post_init__(self):
        super().__post_init__()
        _positive_int(self.cls_window_tokens, "data.views.cls_window_tokens")


@dataclass
class DenseCLSViewsConfig:
    mask_rate: float
    num_crops: int
    crop_tokens: list[int]
    crop_start_at_zero_ratio: float
    future_tokens: list[int]
    val_seed: int

    def __post_init__(self):
        _ratio(self.mask_rate, "data.views.mask_rate")
        if self.mask_rate == 1:
            raise ValueError("data.views.mask_rate must leave visible tokens.")
        _positive_int(self.num_crops, "data.views.num_crops")
        _context_bounds(self.crop_tokens, "data.views.crop_tokens")
        _ratio(self.crop_start_at_zero_ratio, "data.views.crop_start_at_zero_ratio")
        if not isinstance(self.future_tokens, list) or not self.future_tokens:
            raise ValueError("data.views.future_tokens must be a non-empty list.")
        for horizon in self.future_tokens:
            _positive_int(horizon, "data.views.future_tokens")
        if len(set(self.future_tokens)) != len(self.future_tokens):
            raise ValueError("data.views.future_tokens must not contain duplicates.")
        if type(self.val_seed) is not int:
            raise ValueError("data.views.val_seed must be an integer.")


@dataclass
class HierarchicalViewsConfig:
    whole_night_hidden_ratio: list[float]
    hidden_block_tokens: list[int]
    local_tokens: int
    local_mask_frames: list[int]
    context_tokens: list[int]
    future_tokens: list[int]
    channel_groups: dict[str, list[str]]
    val_seed: int
    fixed_channels: list[str]
    frames_per_token: int
    disjoint_history_channels: bool = False
    mixed_alignment_pairs: bool = False

    def __post_init__(self):
        for name in ("disjoint_history_channels", "mixed_alignment_pairs"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"data.views.{name} must be a boolean.")
        path = "data.views.whole_night_hidden_ratio"
        bounds = self.whole_night_hidden_ratio
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"{path} requires [lo, hi].")
        for value in bounds:
            _ratio(value, path)
        if bounds[0] > bounds[1]:
            raise ValueError(f"{path} requires lo <= hi.")
        for name in ("hidden_block_tokens", "context_tokens", "local_mask_frames"):
            _context_bounds(getattr(self, name), f"data.views.{name}")
        if self.local_mask_frames[1] > self.frames_per_token:
            raise ValueError("data.views.local_mask_frames must fit within frames_per_token.")
        _positive_int(self.local_tokens, "data.views.local_tokens")
        if not isinstance(self.future_tokens, list) or not self.future_tokens:
            raise ValueError("data.views.future_tokens must be a non-empty list.")
        for horizon in self.future_tokens:
            _positive_int(horizon, "data.views.future_tokens")
        if self.future_tokens != sorted(set(self.future_tokens)):
            raise ValueError("data.views.future_tokens must be strictly increasing.")
        if type(self.val_seed) is not int:
            raise ValueError("data.views.val_seed must be an integer.")


@dataclass
class PretrainDataConfig:
    max_tokens: int
    views: MaskedViewsConfig | HierarchicalViewsConfig | DenseCLSViewsConfig
    token_seconds: InitVar[int]
    train_window_tokens: int | None = None
    train_windows_per_night: int = 1

    def __post_init__(self, token_seconds):
        _positive_int(self.max_tokens, "data.max_tokens")
        if token_seconds < 30:
            per_epoch = 30 // token_seconds
            _positive_int(self.train_window_tokens, "data.train_window_tokens")
            _positive_int(self.train_windows_per_night, "data.train_windows_per_night")
            if self.train_window_tokens % per_epoch or self.train_window_tokens > self.max_tokens * per_epoch:
                raise ValueError("data.train_window_tokens must cover whole 30-second epochs and fit data.max_tokens.")
            if isinstance(self.views, CLSViewsConfig) and self.views.cls_window_tokens > self.train_window_tokens:
                raise ValueError("data.views.cls_window_tokens must fit data.train_window_tokens.")


@dataclass
class PredictionLossConfig:
    weight: float
    smooth_l1_beta: float
    sigma_floor: float
    _path: InitVar[str] = "loss.prediction"

    def __post_init__(self, _path):
        for key, value in vars(self).items():
            _positive_number(value, f"{_path}.{key}")


@dataclass
class ContrastiveLossConfig:
    weight: float
    temperature: float
    anchors_per_night: int
    within_night_negatives: int
    cross_night_negatives: int
    guard_band_tokens: int
    _path: InitVar[str] = "loss.contrastive"
    _within_night_only: InitVar[bool] = False

    def __post_init__(self, _path, _within_night_only):
        _positive_number(self.temperature, f"{_path}.temperature")
        if _within_night_only:
            _positive_number(self.weight, f"{_path}.weight")
            for key in ("weight", "temperature"):
                if not math.isfinite(getattr(self, key)):
                    raise ValueError(f"{_path}.{key} must be finite.")
            if type(self.cross_night_negatives) is not int or self.cross_night_negatives != 0:
                raise ValueError(f"{_path}.cross_night_negatives must be 0 for CLS pretraining.")
        else:
            if type(self.weight) not in (int, float) or not self.weight >= 0:
                raise ValueError(f"{_path}.weight must be non-negative.")
            _positive_int(self.cross_night_negatives, f"{_path}.cross_night_negatives")
        for key in ("anchors_per_night", "within_night_negatives", "guard_band_tokens"):
            _positive_int(getattr(self, key), f"{_path}.{key}")


@dataclass
class LossConfig:
    prediction: PredictionLossConfig
    contrastive: ContrastiveLossConfig


@dataclass
class LossWeightConfig:
    weight: float


@dataclass
class WaveformLossConfig:
    weight: float
    difference_weight: float

    def __post_init__(self):
        _positive_number(self.weight, "loss.waveform.weight")
        if type(self.difference_weight) not in (int, float) or not self.difference_weight >= 0:
            raise ValueError("loss.waveform.difference_weight must be non-negative.")


@dataclass
class TenSecondLossConfig:
    masked: LossWeightConfig
    future: PredictionLossConfig
    contrastive: ContrastiveLossConfig
    waveform: WaveformLossConfig

    def __post_init__(self):
        _positive_number(self.masked.weight, "loss.masked.weight")


@dataclass
class SIGRegLossConfig(LossWeightConfig):
    num_projections: int

    def __post_init__(self):
        _positive_number(self.weight, "loss.sigreg.weight")
        _positive_int(self.num_projections, "loss.sigreg.num_projections")


@dataclass
class TemporalVarianceLossConfig(LossWeightConfig):
    gamma: float

    def __post_init__(self):
        for name, value in vars(self).items():
            path = f"loss.temporal_variance.{name}"
            _positive_number(value, path)
            if not math.isfinite(value):
                raise ValueError(f"{path} must be finite.")


@dataclass
class CLSLossConfig:
    masked: LossWeightConfig
    future: PredictionLossConfig
    waveform: WaveformLossConfig
    alignment: LossWeightConfig
    sigreg: SIGRegLossConfig
    temporal_variance: TemporalVarianceLossConfig | None = None
    contrastive: ContrastiveLossConfig | None = None

    def __post_init__(self):
        _positive_number(self.masked.weight, "loss.masked.weight")
        _positive_number(self.alignment.weight, "loss.alignment.weight")


@dataclass
class DenseContrastiveLossConfig(LossWeightConfig):
    temperature: float

    def __post_init__(self):
        for key, value in vars(self).items():
            path = f"loss.contrastive.{key}"
            _positive_number(value, path)
            if not math.isfinite(value):
                raise ValueError(f"{path} must be finite.")


@dataclass
class DenseCLSLossConfig:
    contrastive: DenseContrastiveLossConfig
    future: PredictionLossConfig


@dataclass
class RFPLossConfig(LossWeightConfig):
    ridge: float

    def __post_init__(self):
        for key, value in vars(self).items():
            path = f"loss.rfp.{key}"
            _positive_number(value, path)
            if not math.isfinite(value):
                raise ValueError(f"{path} must be finite.")


@dataclass
class DenseRFPLossConfig(DenseCLSLossConfig):
    rfp: RFPLossConfig


@dataclass
class HierarchicalLossConfig:
    state: PredictionLossConfig
    future: LossWeightConfig
    local: LossWeightConfig
    observation: LossWeightConfig
    alignment: ContrastiveLossConfig
    waveform: WaveformLossConfig | None = None

    def __post_init__(self):
        for name in ("future", "local", "observation"):
            _positive_number(getattr(self, name).weight, f"loss.{name}.weight")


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
            ("base_momentum", "final_momentum", "use_for_eval"),
        )
        if type(self.params["enabled"]) is not bool:
            raise ValueError("model_averaging.params.enabled must be a boolean.")
        if self.params["enabled"] and type(self.params.get("use_for_eval")) is not bool:
            raise ValueError("model_averaging.params.use_for_eval must be an explicit boolean when EMA is enabled.")


_STAGE_TASKS = ("stage3", "stage4", "stage5")
_EVENT_TASKS = ("arousal_coarse", "ah_event")
_CLINICAL_LABELS = {
    "stage_transition": "stage5",
    "respiratory_onset": "ah_event",
    "respiratory_duration": "ah_event",
    "respiratory_burden": "ah_event",
}


def split_probe_tasks(tasks):
    stage = next((task for task in tasks if task in _STAGE_TASKS), None)
    return stage, [task for task in tasks if task in _EVENT_TASKS]


def _check_probe_tasks(tasks, path, *, clinical=False):
    allowed = tuple(_CLINICAL_LABELS) if clinical else _STAGE_TASKS + _EVENT_TASKS
    if not isinstance(tasks, list) or not tasks or any(task not in allowed for task in tasks):
        raise ValueError(f"{path}.tasks must be a non-empty list drawn from {allowed}.")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"{path}.tasks must not contain duplicates.")
    if sum(task in _STAGE_TASKS for task in tasks) > 1:
        raise ValueError(f"{path}.tasks accepts at most one staging task.")


@dataclass
class TeacherProbeConfig:
    tasks: list[str]
    chunk_tokens: int | None = None


def _check_forecast_sampling(cfg, *, clinical=False):
    _check_probe_tasks(cfg.tasks, "probe.predictor", clinical=clinical)
    for name in ("context_tokens", "train_targets_per_night", "val_targets_per_night"):
        _positive_int(getattr(cfg, name), f"probe.predictor.{name}")
    if cfg.attention not in ("full", "causal"):
        raise ValueError("probe.predictor.attention must be full or causal.")


@dataclass
class ForecastProbeConfig:
    context_tokens: int
    lead_tokens: list[int]
    attention: str
    train_targets_per_night: int
    val_targets_per_night: int
    tasks: list[str]

    def __post_init__(self):
        _check_forecast_sampling(self)
        if not isinstance(self.lead_tokens, list) or not self.lead_tokens:
            raise ValueError("probe.predictor.lead_tokens must be a non-empty list.")
        for lead in self.lead_tokens:
            _positive_int(lead, "probe.predictor.lead_tokens")
        if len(set(self.lead_tokens)) != len(self.lead_tokens):
            raise ValueError("probe.predictor.lead_tokens must not contain duplicates.")

    @property
    def max_lead(self):
        return max(self.lead_tokens)


@dataclass
class ClinicalProbeConfig:
    tasks: list[str]
    context_tokens: int
    window_tokens: int
    attention: str
    train_targets_per_night: int
    val_targets_per_night: int
    token_seconds: int = 30

    def __post_init__(self):
        _check_forecast_sampling(self, clinical=True)
        _positive_int(self.window_tokens, "probe.predictor.window_tokens")
        window = 300 // self.token_seconds
        if self.window_tokens != window or self.context_tokens < window:
            raise ValueError(
                f"Cross-modal probe.predictor requires window_tokens: {window} and context_tokens >= {window}."
            )
        if self.context_tokens * self.token_seconds % 30:
            raise ValueError("probe.predictor.context_tokens must cover whole 30-second epochs.")

    @property
    def max_lead(self):
        return self.window_tokens


@dataclass
class ProbeConfig:
    teacher: TeacherProbeConfig | None = None
    predictor: ForecastProbeConfig | ClinicalProbeConfig | None = None
    input_channels: list[str] | None = None

    def label_sources(self):
        # Load stage5 once. Each role merges stages independently for stage3 or stage4.
        labels = dict.fromkeys(
            _CLINICAL_LABELS.get(task, task)
            for role in (self.teacher, self.predictor)
            if role is not None
            for task in role.tasks
        )
        stage, events = split_probe_tasks(labels)
        return ("stage5" if stage else None), events


def _parse_probe(raw, model, data):
    probe = _construct(ProbeConfig, raw, "probe")
    if "teacher" in raw:
        probe.teacher = _construct(TeacherProbeConfig, raw["teacher"], "probe.teacher")
        _check_probe_tasks(probe.teacher.tasks, "probe.teacher")
        if "chunk_tokens" in raw["teacher"]:
            _positive_int(probe.teacher.chunk_tokens, "probe.teacher.chunk_tokens")
    if "predictor" in raw:
        if model.cross_modal or model.backbone.token_seconds < 30:
            probe.predictor = _construct(
                ClinicalProbeConfig, raw["predictor"], "probe.predictor", token_seconds=model.backbone.token_seconds
            )
        else:
            probe.predictor = _construct(ForecastProbeConfig, raw["predictor"], "probe.predictor")
        limit = "train_window_tokens" if data.train_window_tokens is not None else "max_tokens"
        if probe.predictor.context_tokens + probe.predictor.max_lead > getattr(data, limit):
            raise ValueError(f"probe.predictor.context_tokens plus the longest lead must not exceed data.{limit}.")
    if probe.teacher is None and probe.predictor is None:
        raise ValueError("probe requires teacher or predictor.")
    return probe


@dataclass
class EvalVisualizationPlotConfig:
    enabled: bool = False


@dataclass
class EvalVisualizationsConfig:
    contrastive_heatmap: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    single_channel_heatmap: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    probe_feature_planes: EvalVisualizationPlotConfig = field(default_factory=lambda: EvalVisualizationPlotConfig(True))
    probe_event_curves: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    probe_event_timeline: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    probe_forecast: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    hierarchy: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    waveform_reconstruction: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    cls_alignment: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    sigreg: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    masked_prediction: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    future_prediction: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)
    temporal_diagnostics: EvalVisualizationPlotConfig = field(default_factory=EvalVisualizationPlotConfig)


@dataclass
class PretrainConfigBundle:
    model: ModelConfig
    loss: LossConfig | TenSecondLossConfig | CLSLossConfig | DenseCLSLossConfig | HierarchicalLossConfig
    data: PretrainDataConfig
    averaging: ModelAveragingConfig
    probe: ProbeConfig | None = field(default=None, kw_only=True)
    eval_visualizations: EvalVisualizationsConfig = field(default_factory=EvalVisualizationsConfig, kw_only=True)


@dataclass
class AdaptConfig:
    new_channels: list[str]


@dataclass
class AdaptConfigBundle(PretrainConfigBundle):
    adapt: AdaptConfig


_PRETRAIN_BLOCKS = ("model", "loss", "data", "model_averaging")


def load_pretrain_config(path: str | Path) -> PretrainConfigBundle:
    root = _keys(yaml.safe_load(Path(path).read_text()), "config", _PRETRAIN_BLOCKS, ("probe", "eval_visualizations"))
    return _parse_pretrain_config(root)


def load_adapt_config(path: str | Path) -> AdaptConfigBundle:
    root = _keys(
        yaml.safe_load(Path(path).read_text()), "config", (*_PRETRAIN_BLOCKS, "adapt"), ("probe", "eval_visualizations")
    )
    base = _parse_pretrain_config(root)
    adapt = _construct(AdaptConfig, root["adapt"], "adapt")
    names = adapt.new_channels
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError("adapt.new_channels must be a non-empty list of channel names.")
    if len(names) != len(set(names)):
        raise ValueError(f"adapt.new_channels contains duplicates: {names}.")
    model_names = {channel.name for channel in base.model.channels}
    if unknown := set(names) - model_names:
        raise ValueError(f"adapt.new_channels contains names absent from model.channels: {sorted(unknown)}.")
    if set(names) == model_names:
        raise ValueError("Adaptation requires at least one legacy channel outside adapt.new_channels.")
    return AdaptConfigBundle(**vars(base), adapt=adapt)


def _parse_pretrain_config(root) -> PretrainConfigBundle:
    model = _build_model_config(root["model"])
    names = {ch.name for ch in model.channels}

    def check_channels(channels, path):
        if (
            not isinstance(channels, list)
            or not channels
            or not all(isinstance(name, str) and name in names for name in channels)
            or len(set(channels)) != len(channels)
        ):
            raise ValueError(f"{path} must be a non-empty list of distinct model.channels names.")

    hierarchy = model.backbone.hierarchy
    cls = model.projection.name == "cls"
    dense_cls = model.projection.name == "dense_cls"
    if (model.cross_modal or cls or dense_cls) and "adapt" in root:
        raise ValueError("adapt does not support model.cross_modal or CLS projection.")
    seconds = model.backbone.token_seconds
    required_data = ("max_tokens", "views")
    if seconds < 30:
        required_data += ("train_window_tokens",)
    if seconds == 2:
        required_data += ("train_windows_per_night",)
    data = _keys(root["data"], "data", required_data)
    if dense_cls:
        views = _construct(DenseCLSViewsConfig, data["views"], "data.views")
        required_loss = ("contrastive", "future", "rfp") if seconds == 2 else ("contrastive", "future")
        raw_loss = _keys(root["loss"], "loss", required_loss)
        contrastive = _construct(DenseContrastiveLossConfig, raw_loss["contrastive"], "loss.contrastive")
        future = _construct(PredictionLossConfig, raw_loss["future"], "loss.future", _path="loss.future")
        if seconds == 2:
            loss = DenseRFPLossConfig(contrastive, future, _construct(RFPLossConfig, raw_loss["rfp"], "loss.rfp"))
        else:
            loss = DenseCLSLossConfig(contrastive, future)
    elif cls:
        views = _construct(CLSViewsConfig, data["views"], "data.views")
        raw_loss = _keys(
            root["loss"],
            "loss",
            ("masked", "future", "waveform", "alignment", "sigreg"),
            ("temporal_variance", "contrastive"),
        )
        loss = CLSLossConfig(
            masked=_construct(LossWeightConfig, raw_loss["masked"], "loss.masked"),
            future=_construct(PredictionLossConfig, raw_loss["future"], "loss.future", _path="loss.future"),
            waveform=_construct(WaveformLossConfig, raw_loss["waveform"], "loss.waveform"),
            alignment=_construct(LossWeightConfig, raw_loss["alignment"], "loss.alignment"),
            sigreg=_construct(SIGRegLossConfig, raw_loss["sigreg"], "loss.sigreg"),
            temporal_variance=(
                _construct(TemporalVarianceLossConfig, raw_loss["temporal_variance"], "loss.temporal_variance")
                if "temporal_variance" in raw_loss
                else None
            ),
            contrastive=(
                _construct(ContrastiveLossConfig, raw_loss["contrastive"], "loss.contrastive", _within_night_only=True)
                if "contrastive" in raw_loss
                else None
            ),
        )
    elif seconds == 10:
        views = _construct(TenSecondViewsConfig, data["views"], "data.views")
        raw_loss = _keys(root["loss"], "loss", ("masked", "future", "contrastive", "waveform"))
        loss = TenSecondLossConfig(
            masked=_construct(LossWeightConfig, raw_loss["masked"], "loss.masked"),
            future=_construct(PredictionLossConfig, raw_loss["future"], "loss.future", _path="loss.future"),
            contrastive=_construct(ContrastiveLossConfig, raw_loss["contrastive"], "loss.contrastive"),
            waveform=_construct(WaveformLossConfig, raw_loss["waveform"], "loss.waveform"),
        )
    elif hierarchy is None:
        views = _construct(MaskedViewsConfig if model.cross_modal else ViewsConfig, data["views"], "data.views")
        raw_loss = _keys(root["loss"], "loss", ("prediction", "contrastive"))
        loss = LossConfig(
            prediction=_construct(PredictionLossConfig, raw_loss["prediction"], "loss.prediction"),
            contrastive=_construct(ContrastiveLossConfig, raw_loss["contrastive"], "loss.contrastive"),
        )
    else:
        if "adapt" in root:
            raise ValueError("adapt does not support model.backbone.hierarchy.")
        views = _construct(
            HierarchicalViewsConfig,
            data["views"],
            "data.views",
            frames_per_token=hierarchy.frames_per_token,
        )
        check_channels(views.fixed_channels, "data.views.fixed_channels")
        if views.mixed_alignment_pairs and len(names) < 4:
            raise ValueError("data.views.mixed_alignment_pairs requires at least four model.channels.")
        if views.disjoint_history_channels and set(views.fixed_channels) == names:
            raise ValueError(
                "data.views.disjoint_history_channels requires channels outside data.views.fixed_channels."
            )
        required_loss = ("state", "future", "local", "observation", "alignment")
        if hierarchy.num_slots == 1:
            if "disjoint_history_channels" not in data["views"]:
                raise ValueError("Missing required key data.views.disjoint_history_channels.")
            if views.local_mask_frames[1] == hierarchy.frames_per_token:
                raise ValueError("data.views.local_mask_frames must leave a visible frame for loss.waveform.")
            required_loss += ("waveform",)
        raw_loss = _keys(root["loss"], "loss", required_loss)
        loss = HierarchicalLossConfig(
            state=_construct(PredictionLossConfig, raw_loss["state"], "loss.state", _path="loss.state"),
            future=_construct(LossWeightConfig, raw_loss["future"], "loss.future"),
            local=_construct(LossWeightConfig, raw_loss["local"], "loss.local"),
            observation=_construct(LossWeightConfig, raw_loss["observation"], "loss.observation"),
            alignment=_construct(
                ContrastiveLossConfig, raw_loss["alignment"], "loss.alignment", _path="loss.alignment"
            ),
            waveform=(
                _construct(WaveformLossConfig, raw_loss["waveform"], "loss.waveform")
                if "waveform" in raw_loss
                else None
            ),
        )
    groups = {} if model.cross_modal or dense_cls else views.channel_groups
    if not (model.cross_modal or dense_cls) and (not isinstance(groups, dict) or not groups):
        raise ValueError("data.views.channel_groups must be a non-empty mapping.")
    for group, channels in groups.items():
        if not isinstance(group, str) or not isinstance(channels, list) or not channels:
            raise ValueError(
                f"data.views.channel_groups requires group names and non-empty channel lists, got {group!r}."
            )
        for channel in channels:
            if not isinstance(channel, str) or channel not in names:
                raise ValueError(f"data.views.channel_groups.{group} contains unknown channel {channel!r}.")
    averaging = _construct(ModelAveragingConfig, root["model_averaging"], "model_averaging")
    if not averaging.params["enabled"]:
        raise ValueError("model_averaging.params.enabled must be true.")
    visualizations = EvalVisualizationsConfig()
    plots = _keys(root.get("eval_visualizations", {}), "eval_visualizations", optional=vars(visualizations))
    for name, raw in plots.items():
        path = f"eval_visualizations.{name}"
        plot = getattr(visualizations, name)
        options = _keys(raw, path, optional=("enabled",))
        plot.enabled = options.get("enabled", plot.enabled)
        if type(plot.enabled) is not bool:
            raise ValueError(f"{path}.enabled must be a boolean.")
    data_config = PretrainDataConfig(**{**data, "views": views}, token_seconds=seconds)
    _check_position_capacity(model.backbone, data_config.max_tokens, cls_token=dense_cls)
    if visualizations.hierarchy.enabled and hierarchy is None:
        raise ValueError("eval_visualizations.hierarchy.enabled requires model.backbone.hierarchy.")
    if visualizations.single_channel_heatmap.enabled and hierarchy is None:
        raise ValueError("eval_visualizations.single_channel_heatmap.enabled requires model.backbone.hierarchy.")
    if visualizations.waveform_reconstruction.enabled and "waveform" not in raw_loss:
        raise ValueError("eval_visualizations.waveform_reconstruction.enabled requires loss.waveform.")
    if cls and visualizations.contrastive_heatmap.enabled and loss.contrastive is None:
        raise ValueError("eval_visualizations.contrastive_heatmap.enabled requires loss.contrastive.")
    if not cls:
        for name in ("cls_alignment", "sigreg", "masked_prediction"):
            if getattr(visualizations, name).enabled:
                raise ValueError(f"eval_visualizations.{name}.enabled requires model.projection.name=cls.")
    if not (cls or dense_cls):
        for name in ("future_prediction", "temporal_diagnostics"):
            if getattr(visualizations, name).enabled:
                raise ValueError(f"eval_visualizations.{name}.enabled requires model.projection.name=cls or dense_cls.")
    probe = _parse_probe(root["probe"], model, data_config) if "probe" in root else None
    if probe is not None and "input_channels" in root["probe"]:
        check_channels(probe.input_channels, "probe.input_channels")
    if (model.cross_modal or cls or dense_cls) and probe is not None and probe.input_channels is None:
        raise ValueError("Independent single-channel probes require probe.input_channels.")
    if visualizations.probe_forecast.enabled and (probe is None or probe.predictor is None):
        raise ValueError("eval_visualizations.probe_forecast.enabled requires probe.predictor.")
    return PretrainConfigBundle(
        eval_visualizations=visualizations,
        model=model,
        loss=loss,
        data=data_config,
        averaging=averaging,
        probe=probe,
    )


@dataclass
class CodebookConfig:
    num_codes: list[int]
    normalization: list[str]
    tokens_per_night: int

    def __post_init__(self):
        _positive_int(self.tokens_per_night, "codebook.tokens_per_night")
        if (
            not isinstance(self.num_codes, list)
            or not self.num_codes
            or any(type(k) is not int or k < 2 for k in self.num_codes)
        ):
            raise ValueError("codebook.num_codes must be a non-empty list of integers >= 2.")
        if (
            not isinstance(self.normalization, list)
            or not self.normalization
            or any(mode not in ("none", "l2") for mode in self.normalization)
        ):
            raise ValueError("codebook.normalization must be a non-empty list of none or l2.")
        for key in ("num_codes", "normalization"):
            values = getattr(self, key)
            if len(set(values)) != len(values):
                raise ValueError(f"codebook.{key} must not contain duplicates.")


@dataclass
class CodebookDataConfig:
    max_tokens: int
    subject_column: str | None = None

    def __post_init__(self):
        _positive_int(self.max_tokens, "data.max_tokens")
        if self.subject_column is not None and (
            not isinstance(self.subject_column, str) or not self.subject_column.strip()
        ):
            raise ValueError("data.subject_column must be a non-empty column name or null.")


@dataclass
class CodebookConfigBundle:
    codebook: CodebookConfig
    data: CodebookDataConfig


def load_codebook_config(path: str | Path) -> CodebookConfigBundle:
    root = _keys(yaml.safe_load(Path(path).read_text()), "config", ("codebook", "data"))
    return CodebookConfigBundle(
        codebook=_construct(CodebookConfig, root["codebook"], "codebook"),
        data=_construct(CodebookDataConfig, root["data"], "data"),
    )


@dataclass
class PredictorGenerationConfig:
    mode: str


@dataclass
class ARPredictorGenerationConfig(PredictorGenerationConfig):
    num_samples: int

    def __post_init__(self):
        _positive_int(self.num_samples, "model.generation.num_samples")


@dataclass
class PredictorModelConfig:
    predictor: PredictorConfig
    generation: PredictorGenerationConfig


@dataclass
class PredictorDataConfig:
    max_tokens: int
    context_tokens: list[int]
    future_tokens: int
    windows_per_night: int
    val_seed: int

    def __post_init__(self):
        _context_bounds(self.context_tokens, "data.context_tokens")
        for name in ("max_tokens", "future_tokens", "windows_per_night"):
            _positive_int(getattr(self, name), f"data.{name}")
        if self.context_tokens[1] + self.future_tokens > self.max_tokens:
            raise ValueError("data.context_tokens plus data.future_tokens must fit within data.max_tokens.")
        if type(self.val_seed) is not int:
            raise ValueError("data.val_seed must be an integer.")


@dataclass
class SmoothL1Config:
    name: str
    beta: float
    sigma_floor: float

    def __post_init__(self):
        _positive_number(self.beta, "loss.beta")
        _positive_number(self.sigma_floor, "loss.sigma_floor")


@dataclass
class CodebookLossConfig:
    name: str
    num_codes: int
    normalization: str

    def __post_init__(self):
        if type(self.num_codes) is not int or self.num_codes < 2:
            raise ValueError("loss.num_codes must be an integer >= 2.")
        if self.normalization not in ("none", "l2"):
            raise ValueError("loss.normalization must be none or l2.")


@dataclass
class PredictorProbeConfig:
    predictor: ForecastProbeConfig
    train_nights: int

    def __post_init__(self):
        _positive_int(self.train_nights, "probe.train_nights")


@dataclass
class PredictorVisualizationsConfig:
    probe_forecast: EvalVisualizationPlotConfig
    probe_forecast_timeline: EvalVisualizationPlotConfig
    probe_forecast_events: EvalVisualizationPlotConfig
    probe_codebook_distribution: EvalVisualizationPlotConfig
    probe_codebook_uncertainty: EvalVisualizationPlotConfig


@dataclass
class ARPredictorVisualizationsConfig(PredictorVisualizationsConfig):
    probe_ar_trajectories: EvalVisualizationPlotConfig
    probe_ar_error_accumulation: EvalVisualizationPlotConfig
    probe_ar_dynamics: EvalVisualizationPlotConfig


@dataclass
class PredictorConfigBundle:
    model: PredictorModelConfig
    data: PredictorDataConfig
    loss: SmoothL1Config | CodebookLossConfig
    probe: PredictorProbeConfig
    eval_visualizations: PredictorVisualizationsConfig


def load_predictor_config(path: str | Path) -> PredictorConfigBundle:
    root = _keys(
        yaml.safe_load(Path(path).read_text()), "config", ("model", "data", "loss", "probe", "eval_visualizations")
    )
    model = _keys(root["model"], "model", ("predictor", "generation"))
    predictor = _construct(PredictorConfig, model["predictor"], "model.predictor")
    raw_generation = model["generation"]
    mode = raw_generation.get("mode") if isinstance(raw_generation, dict) else None
    if mode not in ("nar", "ar"):
        raise ValueError("model.generation.mode must be nar or ar.")
    generation_type = ARPredictorGenerationConfig if mode == "ar" else PredictorGenerationConfig
    generation = _construct(generation_type, raw_generation, "model.generation")
    data = _construct(PredictorDataConfig, root["data"], "data")
    raw = root["loss"]
    if not isinstance(raw, dict) or "name" not in raw:
        raise ValueError("Missing required key loss.name.")
    if raw["name"] == "smooth_l1":
        loss = _construct(SmoothL1Config, raw, "loss")
    elif raw["name"] == "codebook":
        loss = _construct(CodebookLossConfig, raw, "loss")
    else:
        raise ValueError("loss.name must be smooth_l1 or codebook.")
    if mode == "ar" and loss.name != "codebook":
        raise ValueError("model.generation.mode=ar requires loss.name=codebook.")

    probe = _construct(PredictorProbeConfig, root["probe"], "probe")
    probe.predictor = _construct(ForecastProbeConfig, root["probe"]["predictor"], "probe.predictor")
    if set(probe.predictor.tasks) != {"stage5", *_EVENT_TASKS}:
        raise ValueError(
            "Frozen predictor training requires stage5, arousal_coarse and ah_event in probe.predictor.tasks."
        )
    if probe.predictor.attention != "full":
        raise ValueError("probe.predictor.attention must be full for predictor training with a frozen encoder.")
    if probe.predictor.context_tokens + data.future_tokens > data.max_tokens:
        raise ValueError("probe.predictor.context_tokens plus data.future_tokens must fit within data.max_tokens.")
    if probe.predictor.max_lead > data.future_tokens:
        raise ValueError("probe.predictor.lead_tokens must not exceed data.future_tokens.")

    plot_type = ARPredictorVisualizationsConfig if mode == "ar" else PredictorVisualizationsConfig
    plots = _construct(plot_type, root["eval_visualizations"], "eval_visualizations")
    for name, options in vars(plots).items():
        key = f"eval_visualizations.{name}"
        enabled = _keys(options, key, ("enabled",))["enabled"]
        if type(enabled) is not bool:
            raise ValueError(f"{key}.enabled must be a boolean.")
        if enabled and name.startswith("probe_codebook_") and loss.name != "codebook":
            raise ValueError(f"{key}.enabled requires loss.name=codebook.")
        setattr(plots, name, EvalVisualizationPlotConfig(enabled))
    return PredictorConfigBundle(PredictorModelConfig(predictor, generation), data, loss, probe, plots)


@dataclass
class TemporalAggConfig:
    name: str

    def __post_init__(self):
        if self.name != "mean":
            raise ValueError("model.head.temporal_agg.name must be mean.")


@dataclass
class HeadConfig:
    name: str
    hidden_dim: int | None
    dropout: float
    temporal_agg: TemporalAggConfig

    def __post_init__(self):
        if self.name not in ("classification", "regression"):
            raise ValueError("model.head.name must be classification or regression.")
        if self.hidden_dim is not None and type(self.hidden_dim) is not int:
            raise ValueError("model.head.hidden_dim must be an integer or null.")


@dataclass
class ForecastConfig:
    train_context_tokens: list[int]
    eval_context_tokens: int
    lead_tokens: int
    readout: str

    def __post_init__(self):
        _context_bounds(self.train_context_tokens, "model.forecast.train_context_tokens")
        _positive_int(self.eval_context_tokens, "model.forecast.eval_context_tokens")
        _positive_int(self.lead_tokens, "model.forecast.lead_tokens")
        if self.readout not in ("last", "all"):
            raise ValueError("model.forecast.readout must be last or all.")


@dataclass
class InfillConfig:
    readout: str
    train_hidden_ratio: list[float]
    train_hidden_block_tokens: list[int]
    eval_block_tokens: int

    def __post_init__(self):
        if self.readout not in ("predicted", "visible"):
            raise ValueError("model.infill.readout must be predicted or visible.")
        ratio = self.train_hidden_ratio
        if (
            not isinstance(ratio, list)
            or len(ratio) != 2
            or any(type(value) not in (int, float) for value in ratio)
            or not 0 < ratio[0] <= ratio[1] < 1
        ):
            raise ValueError(
                "model.infill.train_hidden_ratio must contain two ordered bounds strictly between 0 and 1."
            )
        block = self.train_hidden_block_tokens
        if not isinstance(block, list) or len(block) != 2:
            raise ValueError("model.infill.train_hidden_block_tokens must contain two positive integers.")
        for bound in block:
            _positive_int(bound, "model.infill.train_hidden_block_tokens[]")
        if block[0] > block[1]:
            raise ValueError("model.infill.train_hidden_block_tokens must have min <= max.")
        _positive_int(self.eval_block_tokens, "model.infill.eval_block_tokens")


@dataclass
class FinetuneModelConfig:
    channels: list[ChannelConfig]
    backbone: BackboneConfig
    head: HeadConfig
    predictor: PredictorConfig | None = None
    forecast: ForecastConfig | None = None
    infill: InfillConfig | None = None


@dataclass
class FinetuneDataConfig:
    max_tokens: int
    input_channels: list[str]
    finetune_data_index: str | None
    finetune_preset_path: str | None
    train_dataset_names: list[str]
    test_dataset_names: list[str]

    def __post_init__(self):
        _positive_int(self.max_tokens, "data.max_tokens")
        for key in ("input_channels", "train_dataset_names", "test_dataset_names"):
            names = getattr(self, key)
            if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                raise ValueError(f"data.{key} must be a list of names.")
        if not self.input_channels or len(set(self.input_channels)) != len(self.input_channels):
            raise ValueError("data.input_channels must be non-empty and contain no duplicates.")
        for key in ("finetune_data_index", "finetune_preset_path"):
            path = getattr(self, key)
            if path is not None and not isinstance(path, str):
                raise ValueError(f"data.{key} must be a path or null.")


FINETUNE_TUNING_GROUPS = ("head", "encoder", "fusion", "tokenizers")
FINETUNE_TUNING_PRESETS = ("full", "head_only", "custom")


@dataclass
class FinetuneGroupConfig:
    train: bool
    lr_scale: float = 1.0


@dataclass
class FinetuneTuningConfig:
    preset: str
    groups: dict[str, FinetuneGroupConfig]

    def trains(self, group: str) -> bool:
        entry = self.groups.get(group)
        return bool(entry is not None and entry.train)

    def lr_scale(self, group: str) -> float:
        entry = self.groups.get(group)
        return float(entry.lr_scale) if entry is not None else 1.0


def _build_finetune_tuning_config(raw, group_names) -> FinetuneTuningConfig:
    block = _keys(raw, "finetune.tuning", ("preset",), ("groups",))
    preset = block["preset"]
    if preset not in FINETUNE_TUNING_PRESETS:
        raise ValueError(f"finetune.tuning.preset must be one of {FINETUNE_TUNING_PRESETS}.")
    overrides = _keys(block.get("groups", {}), "finetune.tuning.groups", optional=group_names)
    if preset == "custom" and set(overrides) != set(group_names):
        raise ValueError(f"finetune.tuning.preset 'custom' requires every group: {group_names}.")
    groups = {}
    for name in group_names:
        if name not in overrides:
            groups[name] = FinetuneGroupConfig(train=(preset == "full" or name == "head"))
            continue
        path = f"finetune.tuning.groups.{name}"
        group = _construct(FinetuneGroupConfig, overrides[name], path)
        if type(group.train) is not bool:
            raise ValueError(f"{path}.train must be a boolean.")
        if "lr_scale" in overrides[name]:
            if not group.train:
                raise ValueError(f"{path}.lr_scale cannot be set when train is false.")
            _positive_number(group.lr_scale, f"{path}.lr_scale")
            if not math.isfinite(group.lr_scale):
                raise ValueError(f"{path}.lr_scale must be finite.")
        groups[name] = group
    if not groups["head"].train:
        raise ValueError("finetune.tuning must train the head.")
    return FinetuneTuningConfig(preset=preset, groups=groups)


@dataclass
class TaskConfig:
    type: str
    output_dim: int
    is_seq: bool
    monitor: str
    monitor_mod: str

    def __post_init__(self):
        if self.type not in ("classification", "regression"):
            raise ValueError("finetune.task.type must be classification or regression.")
        _positive_int(self.output_dim, "finetune.task.output_dim")
        if self.type == "classification" and self.output_dim < 2:
            raise ValueError("finetune.task.output_dim must be >= 2 for classification tasks.")
        if self.type == "regression" and self.output_dim != 1:
            raise ValueError("finetune.task.output_dim must be 1 for regression tasks.")
        if type(self.is_seq) is not bool:
            raise ValueError("finetune.task.is_seq must be a boolean.")
        if not isinstance(self.monitor, str) or not self.monitor:
            raise ValueError("finetune.task.monitor must be a non-empty string.")
        if self.monitor_mod not in ("min", "max"):
            raise ValueError("finetune.task.monitor_mod must be min or max.")


@dataclass
class FinetuneLossConfig:
    class_weights: list[float] | None
    pos_weight: float | list[float] | None

    def __post_init__(self):
        if self.class_weights is not None:
            if not isinstance(self.class_weights, list) or not self.class_weights:
                raise ValueError("finetune.loss.class_weights must be null or a non-empty list of positive numbers.")
            for weight in self.class_weights:
                _positive_number(weight, "finetune.loss.class_weights")
        if isinstance(self.pos_weight, list):
            if not self.pos_weight:
                raise ValueError("finetune.loss.pos_weight must be non-empty.")
            for weight in self.pos_weight:
                _positive_number(weight, "finetune.loss.pos_weight")
        elif self.pos_weight is not None:
            _positive_number(self.pos_weight, "finetune.loss.pos_weight")


@dataclass
class FinetuneConfig:
    tuning: FinetuneTuningConfig
    loss: FinetuneLossConfig
    task: TaskConfig | None = None


@dataclass
class FinetuneConfigBundle:
    model: FinetuneModelConfig
    data: FinetuneDataConfig
    finetune: FinetuneConfig
    averaging: ModelAveragingConfig | None = None


def load_finetune_config(path: str | Path) -> FinetuneConfigBundle:
    root = _keys(yaml.safe_load(Path(path).read_text()), "config", ("model", "data", "finetune"), ("model_averaging",))
    model_block = _keys(root["model"], "model", ("channels", "backbone", "head"), ("predictor", "forecast", "infill"))
    if "infill" in model_block and "forecast" in model_block:
        raise ValueError("model.infill and model.forecast are mutually exclusive.")
    infill = _construct(InfillConfig, model_block["infill"], "model.infill") if "infill" in model_block else None
    needs_predictor = "forecast" in model_block or (infill is not None and infill.readout == "predicted")
    if needs_predictor != ("predictor" in model_block):
        raise ValueError("model.predictor is required exactly for model.forecast or model.infill.readout=predicted.")
    head = _keys(model_block["head"], "model.head", ("name", "hidden_dim", "dropout", "temporal_agg"))
    model = FinetuneModelConfig(
        channels=_build_channels(model_block["channels"]),
        backbone=_build_backbone_config(model_block["backbone"], pretrain=False),
        predictor=(
            _construct(PredictorConfig, model_block["predictor"], "model.predictor")
            if "predictor" in model_block
            else None
        ),
        forecast=(
            _construct(ForecastConfig, model_block["forecast"], "model.forecast") if "forecast" in model_block else None
        ),
        infill=infill,
        head=HeadConfig(
            name=head["name"],
            hidden_dim=head["hidden_dim"],
            dropout=head["dropout"],
            temporal_agg=_construct(TemporalAggConfig, head["temporal_agg"], "model.head.temporal_agg"),
        ),
    )
    validate_model_config(model)
    data = _construct(FinetuneDataConfig, root["data"], "data")
    _check_position_capacity(model.backbone, data.max_tokens)
    unknown = set(data.input_channels) - {ch.name for ch in model.channels}
    if unknown:
        raise ValueError(f"data.input_channels must be a subset of model.channels. Unknown: {sorted(unknown)}.")
    block = _keys(root["finetune"], "finetune", ("tuning", "loss"), ("task",))
    task = block.get("task")
    averaging = root.get("model_averaging")
    return FinetuneConfigBundle(
        model=model,
        data=data,
        finetune=FinetuneConfig(
            tuning=_build_finetune_tuning_config(
                block["tuning"], FINETUNE_TUNING_GROUPS + (("predictor",) if model.predictor is not None else ())
            ),
            loss=_construct(FinetuneLossConfig, block["loss"], "finetune.loss"),
            task=None if task is None else _construct(TaskConfig, task, "finetune.task"),
        ),
        averaging=None if averaging is None else _construct(ModelAveragingConfig, averaging, "model_averaging"),
    )
