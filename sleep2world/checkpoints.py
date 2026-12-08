from __future__ import annotations

from dataclasses import dataclass
import logging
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
    channel_init_from: t.Mapping[str, str] | None = None,
) -> PretrainInitLoadResult:
    ckpt = load_checkpoint(ckpt_path, device)
    filtered_state_dict, used_prefix = extract_pretrain_init_state_dict(ckpt, prefixes=prefixes)
    # A LoRA finetune checkpoint cannot initialize a bare backbone: PEFT renamed every wrapped
    # module, so the encoder weights arrive under names this model does not have and `strict=False`
    # drops them -- while `mask_embed`, `embedding_projection` and `proj_head` were never wrapped
    # and still load. That partial match is enough for the total-mismatch guard below to pass, so
    # the run would train on a randomly initialized encoder and say nothing.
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
    # Each target channel's tokenizer (and mask_embed) starts from a differently named checkpoint channel.
    # Sources and targets are checked against the checkpoint's own channels, so a mapping cannot chain
    # through another init_from target and the outcome does not depend on channel order.
    checkpoint_channels = sorted(
        {key.split(".")[1] for key in filtered_state_dict if key.startswith("tokenizer_mapping.")}
    )
    copies: dict[str, torch.Tensor] = {}
    for target, source in (channel_init_from or {}).items():
        if source not in checkpoint_channels:
            raise ValueError(
                f"Channel '{target}' sets init_from '{source}', but {ckpt_path} has no tokenizer for '{source}'. "
                f"Checkpoint tokenizer channels: {checkpoint_channels}"
            )
        if target in checkpoint_channels:
            raise ValueError(
                f"Channel '{target}' sets init_from '{source}', but {ckpt_path} already holds a pretrained "
                f"tokenizer for '{target}'; init_from would overwrite it."
            )
        source_prefix = f"tokenizer_mapping.{source}."
        target_copies = {
            f"tokenizer_mapping.{target}.{key[len(source_prefix):]}": value
            for key, value in filtered_state_dict.items()
            if key.startswith(source_prefix)
        }
        if f"mask_embed.{source}" in filtered_state_dict:
            target_copies[f"mask_embed.{target}"] = filtered_state_dict[f"mask_embed.{source}"]
        expected = {
            key
            for key in target_keys
            if key.startswith(f"tokenizer_mapping.{target}.") or key == f"mask_embed.{target}"
        }
        if set(target_copies) != expected:
            missing = sorted(expected - set(target_copies))
            unexpected = sorted(set(target_copies) - expected)
            raise ValueError(
                f"Channel '{target}' sets init_from '{source}', but the '{source}' tokenizer in {ckpt_path} does not "
                f"match this model's '{target}' tokenizer layout (missing: {missing[:3]}, "
                f"unexpected: {unexpected[:3]}); init_from requires the same tokenizer architecture."
            )
        copies.update(target_copies)
        logging.info(
            "Initialized channel '%s' from checkpoint channel '%s' (%d tensors).", target, source, len(target_copies)
        )
    # load_state_dict copies values into each parameter, so targets sharing a source stay independent.
    filtered_state_dict.update(copies)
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
