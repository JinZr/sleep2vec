from collections.abc import Mapping
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import pandas as pd

from sleep2world.checkpoints import load_checkpoint
from sleep2world.distributed import is_rank_zero_process

_EPOCH_RE = re.compile(r"(?:epoch[=\-]?)(\d+)")
_STEP_RE = re.compile(r"(?:step[=\-]?)(\d+)")

RESULT_METADATA_COLUMNS = (
    "experiment_version",
    "result_source",
    "config_path",
    "label_name",
    "eval_split",
    "ckpt_path",
    "lr",
    "batch_size",
    "channel_names",
    "preset_path",
)


def _result_row(pretrain_result: Mapping[str, float], args: Any | None) -> dict[str, Any]:
    new_row: dict[str, Any] = dict(copy.deepcopy(pretrain_result))
    new_row["experiment_version"] = _resolve_experiment_version(args)
    new_row["result_source"] = "finetune" if args is not None else ""
    new_row["config_path"] = _stringify_optional_path(getattr(args, "config", None)) if args is not None else ""
    new_row["eval_split"] = getattr(args, "eval_split", None) if args is not None else None

    if args is not None:
        new_row["ckpt_path"] = getattr(args, "ckpt_path", None)
        new_row["lr"] = getattr(args, "lr", None)
        new_row["batch_size"] = getattr(args, "batch_size", None)
        new_row["label_name"] = getattr(args, "label_name", None)
        new_row["channel_names"] = ",".join(getattr(args, "input_channels", ()))
        preset_path = getattr(args, "finetune_preset_path", None)
        new_row["preset_path"] = _stringify_optional_path(preset_path)
    return new_row


def _commit_result_rows(df_new: pd.DataFrame, csv_file: Path) -> None:
    with _result_csv_lock(csv_file):
        if not csv_file.exists() or csv_file.stat().st_size == 0:
            ordered_columns = _ordered_result_columns(df_new)
            _write_result_csv(df_new.reindex(columns=ordered_columns), csv_file)
            return

        try:
            # Atomic rewrites must preserve historical field text such as zero-padded experiment versions.
            df_old = pd.read_csv(csv_file, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            ordered_columns = _ordered_result_columns(df_new)
            _write_result_csv(df_new.reindex(columns=ordered_columns), csv_file)
            return

        existing_columns = list(df_old.columns)
        if all(column in existing_columns for column in df_new.columns):
            _write_result_csv(df_new.reindex(columns=existing_columns), csv_file, mode="a", header=False)
        else:
            ordered_columns = _ordered_result_columns(df_old, df_new)
            df_merged = pd.concat(
                [df_old.reindex(columns=ordered_columns), df_new.reindex(columns=ordered_columns)],
                axis=0,
                ignore_index=True,
            )
            _write_result_csv(df_merged, csv_file)


def save_result_csv(pretrain_result: Mapping[str, float], csv_path: str, args: Any | None = None):
    """Append one experiment result row to `csv_path`.

    The rank-zero gate here intentionally follows the repository's current
    single-node assumption by delegating to `is_rank_zero_process()`. Multi-node
    distributed jobs are not considered in this write path today.
    """
    if not csv_path or not is_rank_zero_process():
        return

    new_row = _result_row(pretrain_result, args)
    _commit_result_rows(pd.DataFrame([new_row]), Path(csv_path))
    print(f"Results written to {csv_path} [experiment_version={new_row['experiment_version']}]")


def save_training_run_manifest(
    args: Any,
    *,
    manifest_path: str | Path,
    status: str,
    monitor: str | None = None,
    monitor_mode: str | None = None,
    best_model_path: str | Path | None = None,
    best_model_score: Any = None,
    last_checkpoint_path: str | Path | None = None,
    results_csv_path: str | Path | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> None:
    if not is_rank_zero_process():
        return
    path = Path(manifest_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "kind": "sleep2world_finetune_run",
        "status": status,
        "created_at_utc": created_at,
        "finished_at_utc": created_at,
        "version": getattr(args, "version", None),
        "config_path": _stringify_optional_path(getattr(args, "config", None)),
        "config_copy_path": _stringify_optional_path(Path(f"log-finetune/{getattr(args, 'version', '')}/config.yaml")),
        "cli_args_path": _stringify_optional_path(Path(f"log-finetune/{getattr(args, 'version', '')}/cli_args.yaml")),
        "label_name": getattr(args, "label_name", None),
        "monitor": monitor,
        "monitor_mode": monitor_mode,
        "best_model_path": _stringify_optional_path(best_model_path),
        "best_model_score": _json_safe(best_model_score),
        "last_checkpoint_path": _stringify_optional_path(last_checkpoint_path),
        "test_after_fit": getattr(args, "test_after_fit", None),
        "results_csv_path": _stringify_optional_path(results_csv_path),
        "metrics": dict(metrics or {}),
        "git": _git_manifest(),
    }
    _write_json_atomic(_json_safe(manifest), path)


def _git_manifest() -> dict[str, Any]:
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"], check=False, capture_output=True, text=True
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(["git", "status", "--short"], check=False, capture_output=True, text=True).stdout.strip()
        )
    except OSError:
        return {"available": False}
    return {"available": True, "branch": branch, "commit": commit, "dirty": dirty}


def _stringify_optional_path(value: Any) -> str:
    if value in (None, ""):
        return ""
    return str(value)


def _resolve_experiment_version(args: Any | None) -> str:
    if args is None:
        return "unversioned"

    for attr_name in ("version", "version_name", "wandb_name", "wandb_id"):
        value = getattr(args, attr_name, None)
        if value not in (None, ""):
            return str(value)

    pieces: list[str] = []
    config_path = getattr(args, "config", None)
    if config_path not in (None, ""):
        pieces.append(Path(str(config_path)).stem)
    label_name = getattr(args, "label_name", None)
    if label_name not in (None, ""):
        pieces.append(str(label_name))
    eval_split = getattr(args, "eval_split", None)
    if eval_split not in (None, ""):
        pieces.append(str(eval_split))
    ckpt_path = getattr(args, "ckpt_path", None)
    if ckpt_path not in (None, ""):
        ckpt_text = str(ckpt_path)
        pieces.append(Path(ckpt_text).stem if ckpt_text not in {"best", "last"} else ckpt_text)
    return "-".join(pieces) if pieces else "unversioned"


def _resolve_checkpoint_info(args: Any) -> dict[str, Any]:
    ckpt_input = getattr(args, "ckpt_input", None) or getattr(args, "ckpt_path", None)
    resolved_path = getattr(args, "ckpt_resolved_path", None)
    ckpt_path = resolved_path or getattr(args, "ckpt_path", None)
    if ckpt_path in (None, ""):
        return {
            "ckpt_input": _stringify_optional_path(ckpt_input),
            "ckpt_resolved_path": _stringify_optional_path(resolved_path),
            "checkpoint_paths": [],
            "ckpt_epoch": None,
            "ckpt_step": None,
            "ckpt_tag": "ckpt",
        }
    if str(ckpt_path) in {"best", "last"}:
        return {
            "ckpt_input": _stringify_optional_path(ckpt_input),
            "ckpt_resolved_path": _stringify_optional_path(resolved_path),
            "checkpoint_paths": [],
            "ckpt_epoch": None,
            "ckpt_step": None,
            "ckpt_tag": _slug_piece(ckpt_path) or "ckpt",
        }

    path = Path(str(ckpt_path))
    info = _read_single_checkpoint_info(path)
    ckpt_tag = _format_checkpoint_tag(info["epoch"], info["step"], fallback=path.stem)
    return {
        "ckpt_input": _stringify_optional_path(ckpt_input),
        "ckpt_resolved_path": str(path),
        "checkpoint_paths": [str(path)],
        "ckpt_epoch": info["epoch"],
        "ckpt_step": info["step"],
        "ckpt_tag": ckpt_tag,
    }


def _read_single_checkpoint_info(path: Path) -> dict[str, int | None]:
    epoch, step = _parse_checkpoint_name(path)
    if path.exists():
        ckpt = load_checkpoint(path, "cpu")
        if isinstance(ckpt, Mapping):
            epoch = _as_int(ckpt.get("epoch"), epoch)
            step = _as_int(ckpt.get("global_step"), step)
    return {"epoch": epoch, "step": step}


def _parse_checkpoint_name(path: Path) -> tuple[int | None, int | None]:
    epoch_match = _EPOCH_RE.search(path.name)
    step_match = _STEP_RE.search(path.name)
    epoch = int(epoch_match.group(1)) if epoch_match else None
    if epoch is None and path.stem.isdigit():
        epoch = int(path.stem)
    step = int(step_match.group(1)) if step_match else None
    return epoch, step


def _format_checkpoint_tag(epoch: int | None, step: int | None, *, fallback: str) -> str:
    if epoch is not None and step is not None:
        return f"epoch{epoch:02d}_step{step}"
    if epoch is not None:
        return f"epoch{epoch:02d}"
    return _slug_piece(fallback) or "ckpt"


def _as_int(value: Any, default: int | None) -> int | None:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _slug_piece(value: Any) -> str:
    text = str(value)
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in text).strip("_")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _write_json_atomic(payload: Mapping[str, Any], json_path: Path) -> None:
    if json_path.parent:
        json_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = json_path.with_name(f".{json_path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        with temp_path.open("w") as file_obj:
            json.dump(payload, file_obj, indent=2, sort_keys=True)
            file_obj.write("\n")
        os.replace(temp_path, json_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _ordered_result_columns(*frames: pd.DataFrame) -> list[str]:
    ordered_columns: list[str] = []
    for column in RESULT_METADATA_COLUMNS:
        if any(column in frame.columns for frame in frames):
            ordered_columns.append(column)
    for frame in frames:
        for column in frame.columns:
            if column not in ordered_columns:
                ordered_columns.append(column)
    return ordered_columns


@contextmanager
def _result_csv_lock(csv_path: Path):
    lock_path = csv_path.with_name(f".{csv_path.name}.lock")
    if lock_path.parent:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _write_result_csv(df: pd.DataFrame, csv_path: Path, *, mode: str = "w", header: bool = True) -> None:
    if csv_path.parent:
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "a":
        df.to_csv(csv_path, mode=mode, header=header, index=False)
        return

    temp_path = csv_path.with_name(f".{csv_path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        df.to_csv(temp_path, index=False)
        os.replace(temp_path, csv_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
