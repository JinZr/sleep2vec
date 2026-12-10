from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import logging
from pathlib import Path
import shutil
import typing as t

import yaml

from sleep2world.config import FinetuneConfig, FinetuneModelConfig, ModelConfig, TaskConfig, load_finetune_config

_BUILTIN_TASK_SPECS = {
    "stage3": {
        "type": "classification",
        "output_dim": 3,
        "is_seq": True,
        "monitor": "val_accuracy",
        "monitor_mod": "max",
        "label_source_name": "stage5",
        "stage_names": ["W", "NREM", "REM"],
        "label_merge_map": {0: 0, 1: 1, 2: 1, 3: 1, 4: 2},
    },
    "stage4": {
        "type": "classification",
        "output_dim": 4,
        "is_seq": True,
        "monitor": "val_accuracy",
        "monitor_mod": "max",
        "label_source_name": "stage5",
        "stage_names": ["W", "N1N2", "N3", "REM"],
        "label_merge_map": {0: 0, 1: 1, 2: 1, 3: 2, 4: 3},
    },
    "stage5": {
        "type": "classification",
        "output_dim": 5,
        "is_seq": True,
        "monitor": "val_accuracy",
        "monitor_mod": "max",
        "label_source_name": "stage5",
        "stage_names": ["W", "N1", "N2", "N3", "REM"],
    },
    "ahi": {
        "type": "classification",
        "output_dim": 30,
        "is_seq": True,
        "is_multilabel": True,
        "monitor": "val_ahi_pearson",
        "monitor_mod": "max",
        "label_source_name": "ahi",
        "auxiliary_label_source_names": ["stage5"],
    },
    "arousal_coarse": {
        "type": "classification",
        "output_dim": 30,
        "is_seq": True,
        "is_multilabel": True,
        "monitor": "val_arousal_coarse_event_f1",
        "monitor_mod": "max",
    },
    "sex": {
        "type": "classification",
        "output_dim": 2,
        "is_seq": False,
        "monitor": "val_accuracy",
        "monitor_mod": "max",
        "class_labels": ["female", "male"],
    },
    "age": {
        "type": "regression",
        "output_dim": 1,
        "is_seq": False,
        "monitor": "val_mae",
        "monitor_mod": "min",
    },
}


def get_task_label_source_name(label_name: str) -> str:
    spec = _BUILTIN_TASK_SPECS.get(label_name)
    if spec is None:
        return label_name
    return str(spec.get("label_source_name", label_name))


def get_task_stage_names(label_name: str) -> list[str] | None:
    spec = _BUILTIN_TASK_SPECS.get(label_name)
    if spec is None or "stage_names" not in spec:
        return None
    return list(spec["stage_names"])


def get_probe_stage_names(label_name: str) -> list[str]:
    names = get_task_stage_names(label_name)
    if names is None:
        raise ValueError(f"probe.label_name must name a built-in staging task, got {label_name!r}.")
    return names


def get_task_class_labels(label_name: str) -> list[str] | None:
    spec = _BUILTIN_TASK_SPECS.get(label_name)
    if spec is None:
        return None
    if "class_labels" in spec:
        return list(spec["class_labels"])
    if "stage_names" in spec:
        return list(spec["stage_names"])
    return None


def get_task_label_merge_map(label_name: str) -> dict[int, int] | None:
    spec = _BUILTIN_TASK_SPECS.get(label_name)
    if spec is None or "label_merge_map" not in spec:
        return None
    return {int(k): int(v) for k, v in spec["label_merge_map"].items()}


def remap_stage_labels(labels, label_name: str):
    label_merge_map = get_task_label_merge_map(label_name)
    if label_merge_map is None:
        return labels

    remapped = labels.clone()
    for raw_label, merged_label in label_merge_map.items():
        remapped[labels == raw_label] = merged_label
    return remapped


def channel_input_dims_from_model_config(model_cfg: ModelConfig | FinetuneModelConfig) -> dict[str, int]:
    return {channel.name: int(channel.input_dim) for channel in model_cfg.channels}


def apply_model_config_args(
    args, model_cfg: ModelConfig | FinetuneModelConfig, *, set_backbone_arch: bool = False
) -> None:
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


def _validate_builtin_task_cfg(label_name: str, task_cfg: TaskConfig, spec: dict[str, t.Any]) -> None:
    if task_cfg.output_dim != spec["output_dim"]:
        raise ValueError(f"finetune.task.output_dim must be {spec['output_dim']} when --label-name is '{label_name}'.")
    if task_cfg.type != spec["type"]:
        raise ValueError(f"finetune.task.type must be '{spec['type']}' when --label-name is '{label_name}'.")
    if task_cfg.is_seq != spec["is_seq"]:
        raise ValueError(f"finetune.task.is_seq must be {spec['is_seq']} when --label-name is '{label_name}'.")
    if task_cfg.type == "classification" and not spec.get("is_multilabel"):
        allowed_classification_monitors = {
            "val_accuracy": "max",
            "val_f1_macro": "max",
            "val_f1_weighted": "max",
            "val_cohen_kappa": "max",
        }
        if task_cfg.output_dim == 2:
            allowed_classification_monitors["val_roc_auc"] = "max"
        expected_monitor_mod = allowed_classification_monitors.get(task_cfg.monitor)
        if expected_monitor_mod is None:
            raise ValueError(
                "finetune.task.monitor must be one of "
                f"{sorted(allowed_classification_monitors)} when --label-name is '{label_name}'."
            )
        if task_cfg.monitor_mod != expected_monitor_mod:
            raise ValueError(
                f"finetune.task.monitor_mod must be '{expected_monitor_mod}' when "
                f"finetune.task.monitor is '{task_cfg.monitor}' and --label-name is '{label_name}'."
            )
        return
    if label_name == "ahi":
        if task_cfg.monitor not in (spec["monitor"], "val_ahi_event_f1"):
            raise ValueError("finetune.task.monitor must be 'val_ahi_pearson' or 'val_ahi_event_f1' for 'ahi'.")
    elif task_cfg.monitor != spec["monitor"]:
        raise ValueError(f"finetune.task.monitor must be '{spec['monitor']}' when --label-name is '{label_name}'.")
    if task_cfg.monitor_mod != spec["monitor_mod"]:
        raise ValueError(
            f"finetune.task.monitor_mod must be '{spec['monitor_mod']}' when --label-name is '{label_name}'."
        )


def apply_task_flags(args, task_cfg: TaskConfig | None = None) -> None:
    label = args.label_name
    spec = _BUILTIN_TASK_SPECS.get(label)
    if task_cfg is None:
        if spec is None:
            raise ValueError(
                f"Unknown label_name '{label}'. "
                "Define finetune.task in the YAML to specify task semantics for custom labels."
            )
        task_cfg = TaskConfig(
            type=spec["type"],
            output_dim=spec["output_dim"],
            is_seq=spec["is_seq"],
            monitor=spec["monitor"],
            monitor_mod=spec["monitor_mod"],
        )
    elif spec is not None:
        _validate_builtin_task_cfg(label, task_cfg, spec)
    elif task_cfg.is_seq:
        raise ValueError(
            "finetune.task.is_seq is only supported for built-in sequence labels "
            "(stage3, stage4, stage5, ahi, arousal_coarse)."
        )
    elif task_cfg.type == "classification" and task_cfg.output_dim != 2:
        raise ValueError(
            f"Metadata classification currently supports only binary labels (output_dim=2). Got '{label}'."
        )

    args.label_source_name = get_task_label_source_name(label)
    args.stage_names = get_task_stage_names(label)
    args.class_labels = get_task_class_labels(label)
    args.label_merge_map = get_task_label_merge_map(label)
    args.output_dim = task_cfg.output_dim
    args.is_classification = task_cfg.type == "classification"
    args.is_multilabel = bool(spec and spec.get("is_multilabel", False))
    args.auxiliary_label_source_names = list(spec.get("auxiliary_label_source_names", [])) if spec else []
    args.is_seq = task_cfg.is_seq
    args.monitor = task_cfg.monitor
    args.monitor_mod = task_cfg.monitor_mod


def validate_and_apply_imbalance_config(args: argparse.Namespace, finetune_cfg: FinetuneConfig) -> None:
    weights = finetune_cfg.loss.class_weights
    if weights is not None:
        if not args.is_classification or args.is_multilabel:
            raise ValueError("finetune.loss.class_weights is only supported for single-label classification tasks.")
        if len(weights) != args.output_dim:
            raise ValueError(
                f"finetune.loss.class_weights length must match finetune.task.output_dim ({args.output_dim}); "
                f"got {len(weights)}."
            )
    pos_weight = finetune_cfg.loss.pos_weight
    if pos_weight is not None:
        if not args.is_multilabel:
            raise ValueError("finetune.loss.pos_weight must be null for single-label classification and regression.")
        if isinstance(pos_weight, list):
            if len(pos_weight) != args.output_dim:
                raise ValueError(
                    f"finetune.loss.pos_weight length must match finetune.task.output_dim ({args.output_dim})."
                )
        else:
            pos_weight = [float(pos_weight)] * args.output_dim
    args.class_weights = weights
    args.pos_weight = pos_weight


def apply_finetune_config(args):
    bundle = load_finetune_config(args.config)
    context = getattr(args, "forecast_context_tokens", None)
    forecast_fields = ("forecast_context_tokens", "forecast_train_targets", "forecast_window_batch_size")
    if bundle.model.forecast is not None:
        if args.label_name not in ("stage3", "stage4", "stage5", "ahi", "arousal_coarse"):
            raise ValueError(
                f"model.forecast only supports stage3, stage4, stage5, ahi and arousal_coarse, got {args.label_name!r}."
            )
        args.forecast_context_tokens = bundle.model.forecast.eval_context_tokens if context is None else context
        for field in forecast_fields:
            if hasattr(args, field) and getattr(args, field) < 1:
                raise ValueError(f"--{field.replace('_', '-')} must be a positive integer.")
    elif context is not None:
        raise ValueError("--forecast-context-tokens requires model.forecast.")
    else:
        # Keep the recorded CLI arguments for ordinary whole-night runs unchanged.
        for field in forecast_fields:
            vars(args).pop(field, None)
    data = bundle.data
    apply_model_config_args(args, bundle.model)
    args.input_channels = data.input_channels
    args.max_tokens = data.max_tokens
    args.finetune_data_index = Path(data.finetune_data_index) if data.finetune_data_index else None
    args.finetune_preset_path = Path(data.finetune_preset_path) if data.finetune_preset_path else None
    args.train_dataset_names = data.train_dataset_names
    args.test_dataset_names = data.test_dataset_names
    args.finetune_tuning = bundle.finetune.tuning
    apply_task_flags(args, bundle.finetune.task)
    if bundle.model.infill is not None and args.is_seq:
        raise ValueError(f"model.infill requires a whole-night label (is_seq=false), got {args.label_name!r}.")
    task_type = "classification" if args.is_classification else "regression"
    if bundle.model.head.name != task_type:
        raise ValueError(f"model.head.name must be {task_type!r} for label {args.label_name!r}.")
    validate_and_apply_imbalance_config(args, bundle.finetune)
    return bundle, bundle.model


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
