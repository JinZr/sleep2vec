from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import re
import typing as t

import torch

_EPOCH_RE = re.compile(r"epoch[=\-](\d+)")
# Lightning's periodic checkpoints; `best-epoch=NN.ckpt`, `best.ckpt` and `last.ckpt` copy one of them.
_PERIODIC_CKPT_RE = re.compile(r"epoch=(\d+)(?:-step=\d+)?\.ckpt")
_CHANNEL_EMBEDDING = "fusion.channel_embedding.weight"
_PRETRAIN_HEADS = ("proj_head.", "local_head.", "observation_head.", "waveform_heads.")
ENCODER_EXCLUDED_PREFIXES = _PRETRAIN_HEADS + ("predictor.",)


@dataclass
class PretrainInitLoadResult:
    used_prefix: str
    loaded_keys: int
    missing_keys: list[str]
    unexpected_keys: list[str]


def _parse_epoch(path: Path) -> int | None:
    match = _EPOCH_RE.search(path.name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def load_checkpoint(path: Path | str, device: torch.device | str) -> t.Any:
    return torch.load(Path(path), map_location=torch.device(device), weights_only=False)


def _load_state_dict(
    path: Path, device: torch.device, validate_checkpoint: t.Callable[[t.Any], None] | None
) -> dict[str, torch.Tensor]:
    ckpt = load_checkpoint(path, device)
    state = get_state_dict_from_checkpoint(ckpt)
    if validate_checkpoint is not None:
        validate_checkpoint(ckpt)
    elif any(key == _CHANNEL_EMBEDDING or key.endswith("." + _CHANNEL_EMBEDDING) for key in state):
        raise ValueError("Averaging channel embeddings requires a checkpoint channel-order validator.")
    return state


def get_state_dict_from_checkpoint(ckpt: t.Any) -> dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError("Checkpoint payload must be a Lightning .ckpt with top-level 'state_dict'.")

    state = ckpt["state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Checkpoint payload 'state_dict' must be a mapping.")
    return state


def extract_pretrain_init_state_dict(
    ckpt: t.Any,
    *,
    prefixes: t.Sequence[str] = ("ema_model.", "model."),
) -> tuple[dict[str, torch.Tensor], str]:
    state_dict = get_state_dict_from_checkpoint(ckpt)
    for prefix in prefixes:
        filtered = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if filtered:
            return filtered, prefix

    preview = ", ".join(list(state_dict.keys())[:8])
    raise ValueError(
        "Checkpoint does not contain any pretrain-model subtree matching "
        f"{list(prefixes)}. Example keys: [{preview}]"
    )


def _checkpoint_channel_names(checkpoint, current_names):
    stored = checkpoint.get("model_config")
    if not isinstance(stored, dict) or not isinstance(stored.get("channels"), list):
        raise ValueError(f"Checkpoint model_config.channels is missing; current channels: {current_names}.")
    names = [channel["name"] for channel in stored["channels"]]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate names in checkpoint channels: {names}; current channels: {current_names}.")
    return names


def validate_checkpoint_channels(checkpoint, model_config) -> None:
    current = [channel.name for channel in model_config.channels]
    stored = _checkpoint_channel_names(checkpoint, current)
    if stored != current:
        raise ValueError(f"Checkpoint channels differ in name or order: checkpoint={stored}, current={current}.")


def checkpoint_model_config(model_config):
    stored = asdict(model_config)
    for channel in stored["channels"]:
        if channel["normalization"] is None:
            del channel["normalization"]
    if not stored["backbone"]["channel_film"]:
        del stored["backbone"]["channel_film"]
    if stored["backbone"]["token_seconds"] == 30:
        del stored["backbone"]["token_seconds"]
    if not stored.get("cross_modal"):
        stored.pop("cross_modal", None)
    for key in ("chunk_attention", "chunk_tokens", "hierarchy"):
        if stored["backbone"][key] is None:
            del stored["backbone"][key]
    return stored


def _checkpoint_backbone(checkpoint):
    # Earlier checkpoints had a flat, full-attention backbone.
    return {
        "chunk_attention": None,
        "chunk_tokens": None,
        "hierarchy": None,
        "token_seconds": 30,
        "channel_film": False,
        **checkpoint["model_config"]["backbone"],
    }


def _checkpoint_channels(checkpoint):
    return [{"normalization": None, **channel} for channel in checkpoint["model_config"]["channels"]]


def validate_pretrain_resume_checkpoint(checkpoint, model_config) -> None:
    validate_checkpoint_channels(checkpoint, model_config)
    stored = {"cross_modal": False, **checkpoint["model_config"]}
    stored["channels"] = _checkpoint_channels(checkpoint)
    if isinstance(stored.get("backbone"), dict):
        stored["backbone"] = _checkpoint_backbone(checkpoint)
    differing = [field for field, value in asdict(model_config).items() if stored.get(field) != value]
    if differing:
        raise ValueError(f"Pretraining checkpoint model_config differs in: {', '.join(differing)}.")


def validate_downstream_checkpoint(checkpoint, model_config, *, offline_head=False) -> None:
    validate_checkpoint_channels(checkpoint, model_config)
    stored = checkpoint["model_config"]
    if _checkpoint_channels(checkpoint) != [asdict(channel) for channel in model_config.channels]:
        raise ValueError("Checkpoint and downstream config differ in model.channels.")
    if _checkpoint_backbone(checkpoint) != asdict(model_config.backbone):
        raise ValueError("Checkpoint and downstream config differ in model.backbone.")
    if offline_head:
        if "infill" in stored or "forecast" in stored:
            raise ValueError(
                "--offline-head requires an offline checkpoint trained without model.infill or model.forecast."
            )
        return
    forecast = stored.get("forecast")
    if (forecast is None) != (model_config.forecast is None):
        raise ValueError("Checkpoint and downstream config differ in forecast mode.")
    infill = stored.get("infill")
    if (infill is None) != (model_config.infill is None):
        raise ValueError("Checkpoint and downstream config differ in infill mode.")
    if infill is not None and infill["readout"] != model_config.infill.readout:
        raise ValueError("Checkpoint and downstream config differ in model.infill.readout.")
    if model_config.predictor is not None and stored.get("predictor") != asdict(model_config.predictor):
        raise ValueError("Checkpoint and downstream config differ in model.predictor.")
    if forecast is not None:
        if forecast["lead_tokens"] != model_config.forecast.lead_tokens:
            raise ValueError("Checkpoint and downstream config differ in model.forecast.lead_tokens.")
        if forecast.get("readout") != model_config.forecast.readout:
            raise ValueError("Checkpoint and downstream config differ in model.forecast.readout.")


def load_pretrained_encoder_state_dict(ckpt_path: Path | str, model_config) -> dict[str, torch.Tensor]:
    ckpt = load_checkpoint(ckpt_path, "cpu")
    state, _ = extract_pretrain_init_state_dict(ckpt, prefixes=("ema_model.",))
    validate_checkpoint_channels(ckpt, model_config)
    stored = {**ckpt["model_config"], "backbone": _checkpoint_backbone(ckpt)}
    if stored.get("cross_modal") and model_config.predictor is not None:
        raise ValueError(
            "A cross-modal checkpoint supports encoder-only initialization, not an unconditioned predictor."
        )
    stored["channels"] = _checkpoint_channels(ckpt)
    expected = asdict(model_config)
    training_attention = stored["backbone"]["chunk_attention"]
    for config in (stored, expected):
        del config["backbone"]["chunk_attention"], config["backbone"]["chunk_tokens"]
    fields = ("channels", "backbone") if model_config.predictor is None else ("channels", "backbone", "predictor")
    differing = [field for field in fields if stored.get(field) != expected[field]]
    if differing:
        raise ValueError(f"Pretraining checkpoint model_config differs in: {', '.join(differing)}.")
    chunk_tokens = model_config.backbone.chunk_tokens
    if chunk_tokens is not None:
        bounds = training_attention["chunk_tokens"] if training_attention is not None else None
        if bounds is None or not bounds[0] <= chunk_tokens <= bounds[1]:
            logging.warning(
                "Finetuning chunk_tokens=%d falls outside the configured pretraining chunk range %s.",
                chunk_tokens,
                bounds,
            )
    excluded = ENCODER_EXCLUDED_PREFIXES if model_config.predictor is None else _PRETRAIN_HEADS
    return {name: value for name, value in state.items() if not name.startswith(excluded)}


# PEFT wraps a target module as `<name>.base_layer` and adds `<name>.lora_A/lora_B`, so a
# checkpoint carrying either marker was written after adapters were inserted.
_ADAPTER_KEY_MARKERS = ("lora_", ".base_layer.")


def _adapter_keys(state_dict: t.Mapping[str, t.Any]) -> list[str]:
    return [key for key in state_dict if any(marker in key for marker in _ADAPTER_KEY_MARKERS)]


def load_pretrain_init_weights(
    module: torch.nn.Module,
    ckpt_path: Path | str,
    *,
    device: torch.device | str = torch.device("cpu"),
    strict: bool = False,
    prefixes: t.Sequence[str] = ("ema_model.", "model."),
) -> PretrainInitLoadResult:
    ckpt = load_checkpoint(ckpt_path, device)
    filtered_state_dict, used_prefix = extract_pretrain_init_state_dict(ckpt, prefixes=prefixes)
    return _load_pretrain_init_state(module, ckpt_path, ckpt, filtered_state_dict, used_prefix, strict)


def load_adapt_init_weights(module, ckpt_path, model_config, new_channels) -> PretrainInitLoadResult:
    ckpt = load_checkpoint(ckpt_path, "cpu")
    state, prefix = extract_pretrain_init_state_dict(ckpt, prefixes=("ema_model.",))
    current = {channel.name: asdict(channel) for channel in model_config.channels}
    stored_names = _checkpoint_channel_names(ckpt, list(current))
    stored = {**ckpt["model_config"], "backbone": _checkpoint_backbone(ckpt)}
    for field in ("backbone", "projection", "predictor"):
        if stored.get(field) != asdict(getattr(model_config, field)):
            raise ValueError(f"Adaptation checkpoint model_config differs in {field}.")
    for channel in _checkpoint_channels(ckpt):
        name = channel["name"]
        if name not in current:
            raise ValueError(f"Checkpoint channel {name!r} is missing from the adaptation model.")
        if channel != current[name]:
            raise ValueError(f"Adaptation channel config differs for {name!r}.")
    fresh = current.keys() - stored_names
    if unlisted := fresh.difference(new_channels):
        raise ValueError(f"Channels absent from the checkpoint must be in adapt.new_channels: {sorted(unlisted)}.")

    target = module.state_dict()
    for key in state.keys() & target.keys():
        if state[key].dtype != target[key].dtype:
            raise ValueError(
                f"Adaptation dtype mismatch for {key}: checkpoint={state[key].dtype}, model={target[key].dtype}."
            )
    fresh_prefixes = tuple(f"tokenizer_mapping.{name}." for name in fresh)
    fresh_tensors = {key for key in target if key.startswith(fresh_prefixes)}
    # PyTorch can silently synthesize some missing buffers (e.g. BatchNorm.num_batches_tracked).
    absent = target.keys() - state.keys()
    # A tokenizer with no channel entry in the source metadata must start fresh.
    undeclared = fresh_tensors & state.keys()
    result = _load_pretrain_init_state(module, ckpt_path, ckpt, state, prefix, strict=False)
    allowed = fresh_tensors | {f"{_CHANNEL_EMBEDDING}[{name}]" for name in fresh}
    missing = (absent | set(result.missing_keys)) - allowed
    unexpected = undeclared | set(result.unexpected_keys)
    if missing or unexpected:
        raise ValueError(
            f"Adaptation checkpoint mismatch. Missing: {sorted(missing)}. Unexpected: {sorted(unexpected)}."
        )
    logging.info(
        "Adaptation channels continued from EMA: %s; freshly initialized: %s",
        sorted(set(new_channels) - fresh),
        sorted(fresh),
    )
    return result


def _load_pretrain_init_state(module, ckpt_path, ckpt, filtered_state_dict, used_prefix, strict):
    # Wrapped encoder keys can be missed even when the projection weights load.
    adapter_keys = _adapter_keys(filtered_state_dict)
    if adapter_keys:
        preview = ", ".join(adapter_keys[:3])
        raise ValueError(
            f"Cannot initialize a backbone from {ckpt_path}: it holds LoRA adapter weights, so its "
            "encoder weights sit under PEFT's renamed modules. Merge the adapters into the base model "
            f"first, or start from a pretrain checkpoint. Adapter keys: [{preview}]"
        )
    target_state = module.state_dict()
    target_keys = target_state.keys()
    target_uses_standalone_roformer = any(".attention.self_attention." in key for key in target_keys)
    legacy_roformer_keys = [key for key in filtered_state_dict if ".attention.self." in key or ".LayerNorm." in key]
    if target_uses_standalone_roformer and legacy_roformer_keys:
        preview = ", ".join(legacy_roformer_keys[:3])
        raise ValueError(
            "sleep2world does not support loading legacy sleep2vec/HF RoFormer checkpoints into the standalone "
            f"RoFormer backbone. Train or convert a sleep2world checkpoint instead. Legacy keys: {preview}"
        )
    loadable_keys = filtered_state_dict.keys() & target_keys
    missing_rows = []
    unexpected_rows = []
    for key in (_CHANNEL_EMBEDDING, "fusion.channel_film", "predictor.target_channel_embedding.weight"):
        if key not in filtered_state_dict or key not in target_state:
            continue
        # The encoder builds its ModuleDict in config order and stacks channels in that same order.
        current = list(module.tokenizer_mapping)
        stored = _checkpoint_channel_names(ckpt, current)
        weight = filtered_state_dict[key]
        if weight.size(0) != len(stored):
            raise ValueError(f"Checkpoint has {weight.size(0)} channel embedding rows for channels {stored}.")
        if stored != current:
            rows = dict(zip(stored, weight))
            fresh = target_state[key]
            missing_rows += [f"{key}[{name}]" for name in current if name not in rows]
            unexpected_rows += [f"{key}[{name}]" for name in stored if name not in current]
            if strict and (missing_rows or unexpected_rows):
                raise RuntimeError(f"Missing channel rows: {missing_rows}. Unexpected channel rows: {unexpected_rows}.")
            filtered_state_dict[key] = torch.stack(
                [rows[name].to(fresh) if name in rows else fresh[i] for i, name in enumerate(current)]
            )
            if not rows.keys() & set(current):
                loadable_keys.discard(key)
    load_info = module.load_state_dict(filtered_state_dict, strict=strict)
    # A subtree matched but the module took nothing from it: this checkpoint holds a different
    # model. `strict=False` is there to tolerate a partial mismatch -- a renamed channel, a
    # dropped CLS head -- not a total one, which leaves every parameter at its random
    # initialization while the caller logs a successful load and trains on.
    if not loadable_keys:
        preview = ", ".join(list(filtered_state_dict)[:3])
        raise ValueError(
            f"No weights loaded from {ckpt_path}: no matching weights under prefix '{used_prefix}'. Keys: [{preview}]"
        )
    return PretrainInitLoadResult(
        used_prefix=used_prefix,
        loaded_keys=len(filtered_state_dict),
        missing_keys=load_info.missing_keys + missing_rows,
        unexpected_keys=load_info.unexpected_keys + unexpected_rows,
    )


def select_checkpoints(
    ckpt_dir: Path,
    *,
    end_ckpt: Path | None,
    num_ckpts: int,
) -> list[Path]:
    """Return the last `num_ckpts` periodic `epoch=*.ckpt` checkpoints, up to `end_ckpt`'s epoch when given.

    Best/last aliases are never candidates: each copies a periodic checkpoint, so averaging it in would count
    one state twice. Too few periodic checkpoints is an error rather than a reason to widen the candidates.
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    end_epoch = None
    if end_ckpt is not None:
        end_ckpt = Path(end_ckpt)
        if not end_ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {end_ckpt}")
        end_epoch = _parse_epoch(end_ckpt)
        if end_epoch is None:
            raise ValueError(
                f"Cannot average checkpoints ending at {end_ckpt}: its file name carries no epoch. "
                "Pass an epoch=*.ckpt path, or --ckpt-path best/last with --avg-ckpt-dir."
            )

    epoch_paths: dict[int, Path] = {}
    for path in sorted(ckpt_dir.glob("epoch=*.ckpt")):
        match = _PERIODIC_CKPT_RE.fullmatch(path.name)
        if match is None:
            continue
        epoch = int(match.group(1))
        if epoch in epoch_paths:
            raise ValueError(
                f"Duplicate epoch {epoch} checkpoints under {ckpt_dir}: {epoch_paths[epoch].name}, {path.name}"
            )
        epoch_paths[epoch] = path

    selected = [epoch_paths[epoch] for epoch in sorted(epoch_paths) if end_epoch is None or epoch <= end_epoch]
    selected = selected[-num_ckpts:]
    if len(selected) < num_ckpts:
        raise ValueError(
            f"Not enough epoch=*.ckpt checkpoints to average under {ckpt_dir}: "
            f"requested {num_ckpts}, found {len(selected)}"
        )
    return selected


def average_checkpoints(
    filenames: t.Sequence[Path],
    *,
    device: torch.device | str = torch.device("cpu"),
    validate_checkpoint: t.Callable[[t.Any], None] | None = None,
) -> dict[str, torch.Tensor]:
    if not filenames:
        raise ValueError("No checkpoints provided for averaging.")

    device = torch.device(device)
    state = _load_state_dict(Path(filenames[0]), device=device, validate_checkpoint=validate_checkpoint)
    avg: dict[str, torch.Tensor] = {}

    for key, value in state.items():
        if torch.is_tensor(value):
            avg[key] = value.clone()

    for path in filenames[1:]:
        state_dict = _load_state_dict(Path(path), device=device, validate_checkpoint=validate_checkpoint)
        for key, value in avg.items():
            if key not in state_dict:
                raise KeyError(f"Missing key '{key}' in checkpoint {path}")
            avg[key] += state_dict[key]

    n = len(filenames)
    for key, value in avg.items():
        if value.is_floating_point():
            value.div_(n)
        else:
            value //= n

    logging.info("Averaged %d checkpoints", n)
    return avg
