from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import typing as t

import torch


@dataclass
class PretrainInitLoadResult:
    used_prefix: str
    loaded_keys: int
    missing_keys: list[str]
    unexpected_keys: list[str]


def load_checkpoint(path: Path | str, device: torch.device | str) -> t.Any:
    return torch.load(Path(path), map_location=torch.device(device), weights_only=False)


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


def load_pretrained_encoder_state_dict(ckpt_path: Path | str, model_config) -> dict[str, torch.Tensor]:
    ckpt = load_checkpoint(ckpt_path, "cpu")
    state, _ = extract_pretrain_init_state_dict(ckpt, prefixes=("ema_model.",))
    stored = ckpt.get("model_config")
    if not isinstance(stored, dict):
        raise ValueError("Pretraining checkpoint must contain a stashed model_config.")
    expected = asdict(model_config)
    differing = [field for field in ("channels", "backbone") if stored.get(field) != expected[field]]
    if differing:
        raise ValueError(f"Pretraining checkpoint model_config differs in: {', '.join(differing)}.")
    return {name: value for name, value in state.items() if not name.startswith(("proj_head.", "predictor."))}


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
    # Wrapped encoder keys can be missed even when the projection weights load.
    adapter_keys = _adapter_keys(filtered_state_dict)
    if adapter_keys:
        preview = ", ".join(adapter_keys[:3])
        raise ValueError(
            f"Cannot initialize a backbone from {ckpt_path}: it holds LoRA adapter weights, so its "
            "encoder weights sit under PEFT's renamed modules. Merge the adapters into the base model "
            f"first, or start from a pretrain checkpoint. Adapter keys: [{preview}]"
        )
    target_keys = module.state_dict().keys()
    target_uses_standalone_roformer = any(".attention.self_attention." in key for key in target_keys)
    legacy_roformer_keys = [key for key in filtered_state_dict if ".attention.self." in key or ".LayerNorm." in key]
    if target_uses_standalone_roformer and legacy_roformer_keys:
        preview = ", ".join(legacy_roformer_keys[:3])
        raise ValueError(
            "sleep2world does not support loading legacy sleep2vec/HF RoFormer checkpoints into the standalone "
            f"RoFormer backbone. Train or convert a sleep2world checkpoint instead. Legacy keys: {preview}"
        )
    load_info = module.load_state_dict(filtered_state_dict, strict=strict)
    # A subtree matched but the module took nothing from it: this checkpoint holds a different
    # model. `strict=False` is there to tolerate a partial mismatch -- a renamed channel, a
    # dropped CLS head -- not a total one, which leaves every parameter at its random
    # initialization while the caller logs a successful load and trains on.
    if filtered_state_dict and len(load_info.unexpected_keys) == len(filtered_state_dict):
        preview = ", ".join(list(load_info.unexpected_keys)[:3])
        raise ValueError(
            f"No weights loaded from {ckpt_path}: all {len(filtered_state_dict)} keys under prefix "
            f"'{used_prefix}' were unexpected for this module. Unexpected: [{preview}]"
        )
    return PretrainInitLoadResult(
        used_prefix=used_prefix,
        loaded_keys=len(filtered_state_dict),
        missing_keys=list(load_info.missing_keys),
        unexpected_keys=list(load_info.unexpected_keys),
    )
