from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import logging
from pathlib import Path
import shutil
import typing as t

import yaml

from sleep2world.config import ModelConfig


def channel_input_dims_from_model_config(model_cfg: ModelConfig) -> dict[str, int]:
    return {channel.name: int(channel.input_dim) for channel in model_cfg.channels}


def apply_model_config_args(args, model_cfg: ModelConfig, *, set_backbone_arch: bool = False) -> None:
    args.channel_names = [c.name for c in model_cfg.channels]
    args.channel_input_dims = channel_input_dims_from_model_config(model_cfg)
    args.channel_aliases = {c.name: c.alias for c in model_cfg.channels if c.alias}
    if set_backbone_arch:
        args.backbone_arch = model_cfg.backbone.name


def _copy_file(src: Path, dest: Path, *, label: str) -> None:
    try:
        shutil.copy2(src, dest)
        logging.info(f"Copied {label} to {dest}")
    except Exception as exc:  # pragma: no cover - best-effort
        logging.warning(f"Failed to copy {label} to {dest}: {exc}")


def _write_cli_args(args: argparse.Namespace, dest: Path) -> None:
    try:
        dump_cli_args_yaml(args, dest)
        logging.info(f"Saved CLI args to {dest}")
    except Exception as exc:  # pragma: no cover - best-effort
        logging.warning(f"Failed to write CLI args YAML to {dest}: {exc}")


def persist_run_config_and_args(
    args: argparse.Namespace,
    exp_dir: Path,
    *,
    phase_name: str | None = None,
    write_root_files: bool = True,
) -> None:
    from sleep2world.distributed import is_rank_zero_process

    if not is_rank_zero_process():
        return
    exp_dir.mkdir(parents=True, exist_ok=True)
    config_src = Path(args.config)

    if write_root_files:
        _copy_file(config_src, exp_dir / "config.yaml", label="config")
        _write_cli_args(args, exp_dir / "cli_args.yaml")

    if phase_name:
        suffix = f".{phase_name}"
        _copy_file(config_src, exp_dir / f"config{suffix}.yaml", label=f"{phase_name} config")
        _write_cli_args(args, exp_dir / f"cli_args{suffix}.yaml")


def _to_yamlable(obj: t.Any) -> t.Any:
    """Convert argparse / pathlib objects into YAML-safe primitives."""

    if is_dataclass(obj):
        return _to_yamlable(asdict(obj))

    if isinstance(obj, argparse.Namespace):
        obj = vars(obj)

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, dict):
        converted: dict[t.Any, t.Any] = {}
        for key, value in obj.items():
            yaml_key = _to_yamlable(key)
            if isinstance(yaml_key, list):
                yaml_key = str(yaml_key)
            elif not isinstance(yaml_key, (str, int, float, bool)) and yaml_key is not None:
                yaml_key = str(yaml_key)
            converted[yaml_key] = _to_yamlable(value)
        return converted

    if isinstance(obj, (list, tuple)):
        return [_to_yamlable(v) for v in obj]

    return obj


def dump_cli_args_yaml(args: argparse.Namespace, dest_path: Path) -> Path:
    """Persist CLI/derived args to ``dest_path`` as YAML for experiment tracking."""

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_safe_obj = _to_yamlable(args)
    dest_path.write_text(yaml.safe_dump(yaml_safe_obj, sort_keys=True))
    return dest_path
