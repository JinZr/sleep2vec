"""Thin shell that resolves a config path to its structured summary.

Config families claimed by shape come first: sleep2stat, sleep2world frozen teacher tasks, then
``sex_age_baseline`` (also forced by that variant). Everything else gets
the generic body from ``domain.finetune_summary``. Also owns the recipe-level
loader that summarizes a recipe's ``inputs.config`` relative to the recipe's
runtime workdir. Never imports the adapter registry.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from .adapters import sleep2stat
from .domain.finetune_summary import finetune_summary_body, guess_variant
from .domain.sex_age_summary import looks_like_sex_age_baseline_config_data, sex_age_baseline_config_summary
from .models import (
    REPO_ROOT,
    YAML_SAFE_LOADER,
    CodebookConfigSummary,
    ConfigSummary,
    JsonValue,
    PredictorConfigSummary,
    load_yaml,
    repo_relative,
    resolve_repo_path,
)


def _codebook_summary(path: Path, data: dict[str, JsonValue]) -> CodebookConfigSummary:
    issues = []
    raw_book, raw_data = data.get("codebook"), data.get("data")
    book = raw_book if isinstance(raw_book, dict) else {}
    source = raw_data if isinstance(raw_data, dict) else {}
    if set(data) != {"codebook", "data"}:
        issues.append("A codebook config must contain only codebook and data.")
    if set(book) != {"num_codes", "normalization", "tokens_per_night"}:
        issues.append("codebook requires exactly num_codes, normalization and tokens_per_night.")
    if "max_tokens" not in source or set(source) - {"max_tokens", "subject_column"}:
        issues.append("data requires max_tokens and allows an optional subject_column.")
    return {
        "config_path": repo_relative(path),
        "authoritative_variant": "sleep2world",
        "data_backend": None,
        "codebook": book,
        "data": source,
        "warnings": [],
        "blocking_issues": issues,
    }


def _predictor_summary(path: Path, config: dict[str, JsonValue], data: dict[str, JsonValue]) -> PredictorConfigSummary:
    issues = []
    if not isinstance(data.get("context_tokens"), list) or type(data.get("future_tokens")) is not int:
        issues.append("Predictor training requires data.context_tokens as a list and data.future_tokens as an integer.")
    loss = config.get("loss")
    objective = loss if isinstance(loss, dict) else {}
    if objective.get("name") not in ("smooth_l1", "codebook"):
        issues.append("Predictor loss.name must be smooth_l1 or codebook.")
    raw_model = config.get("model")
    model = raw_model if isinstance(raw_model, dict) else {}
    raw_generation = model.get("generation")
    generation = raw_generation if isinstance(raw_generation, dict) else {}
    if generation.get("mode") not in ("nar", "ar"):
        issues.append("Predictor model.generation.mode must be explicitly set to nar or ar.")
    elif generation["mode"] == "ar":
        if objective.get("name") != "codebook":
            issues.append("model.generation.mode=ar requires loss.name=codebook.")
        samples = generation.get("num_samples")
        if type(samples) is not int or samples < 1:
            issues.append("model.generation.num_samples must be a positive integer for ar.")
    elif "num_samples" in generation:
        issues.append("model.generation.num_samples is only valid for ar.")
    for key in generation:
        if key not in ("mode", "num_samples"):
            issues.append(f"Unknown predictor key model.generation.{key}.")
    return {
        "config_path": repo_relative(path),
        "authoritative_variant": "sleep2world",
        "data_backend": None,
        "model": model,
        "loss": objective,
        "data": data,
        "warnings": [],
        "blocking_issues": issues,
    }


def config_summary(
    config_path: str | Path,
    *,
    variant: str | None = None,
    validate_survival_local_paths: bool = True,
    local_path_base: str | Path | None = None,
    config_bytes: bytes | None = None,
    validated_sidecar_keys: dict[str, set[str]] | None = None,
) -> ConfigSummary:
    resolved = resolve_repo_path(config_path)
    if resolved is None:
        raise FileNotFoundError("Config path is required.")
    snapshot = None
    summary_path = resolved
    if config_bytes is None:
        data = load_yaml(resolved)
    else:
        data = yaml.load(config_bytes, Loader=YAML_SAFE_LOADER)
        if not isinstance(data, dict):
            raise ValueError(f"YAML must be a mapping: {resolved}")
        # Summary loaders accept paths but preserve configured relative strings, so an immutable snapshot keeps
        # validation byte-exact; the original source path metadata is restored below.
        snapshot = NamedTemporaryFile(suffix=resolved.suffix or ".yaml")
        snapshot.write(config_bytes)
        snapshot.flush()
        summary_path = Path(snapshot.name)
    summary: ConfigSummary
    try:
        # A shape claim wins over any variant the caller names.
        if sleep2stat.looks_like_sleep2stat_config_data(data):
            summary = sleep2stat.sleep2stat_config_summary(summary_path)
            summary["config_path"] = repo_relative(resolved)
            return summary
        if "codebook" in data:
            return _codebook_summary(resolved, data)
        data_block = data.get("data")
        if isinstance(data_block, dict) and "context_tokens" in data_block and "future_tokens" in data_block:
            return _predictor_summary(resolved, data, data_block)
        structural_match = looks_like_sex_age_baseline_config_data(data)
        whole_night_config = (
            isinstance(data.get("finetune"), dict) and isinstance(data_block, dict) and "input_channels" in data_block
        )
        if structural_match or (variant == "sex_age_baseline" and not whole_night_config):
            summary = sex_age_baseline_config_summary(
                summary_path,
                validate_survival_local_paths=validate_survival_local_paths,
                local_path_base=local_path_base,
                validated_sidecar_keys=validated_sidecar_keys,
            )
            summary["config_path"] = repo_relative(resolved)
            # Structural ownership is authoritative; variant_guess may only reflect the config's directory name.
            if structural_match:
                summary["authoritative_variant"] = "sex_age_baseline"
            return summary
        variant_guess = guess_variant(resolved)
        finetune_variant = variant or (variant_guess if "finetune" in data else None)
        summary = finetune_summary_body(
            summary_path,
            sleep2world_finetune=whole_night_config or finetune_variant == "sleep2world",
            validate_survival_local_paths=validate_survival_local_paths,
            local_path_base=local_path_base,
            validated_sidecar_keys=validated_sidecar_keys,
        )
        summary["config_path"] = repo_relative(resolved)
        summary["variant_guess"] = variant_guess
        if whole_night_config:
            summary["authoritative_variant"] = "sleep2world"
        return summary
    finally:
        if snapshot is not None:
            snapshot.close()


def load_config_summary_for_recipe(
    recipe: dict,
    *,
    config_bytes: bytes | None = None,
    validated_sidecar_keys: dict[str, set[str]] | None = None,
) -> ConfigSummary | None:
    inputs = recipe["inputs"] if isinstance(recipe.get("inputs"), dict) else {}
    config = inputs.get("config")
    if not config:
        return None
    resolved = resolve_repo_path(config)
    if resolved is None or (config_bytes is None and not resolved.exists()):
        return None
    summary = config_summary(
        config,
        variant=recipe.get("variant"),
        local_path_base=runtime_path_base(recipe),
        config_bytes=config_bytes,
        validated_sidecar_keys=validated_sidecar_keys,
    )
    if "codebook" in summary and recipe.get("task") != "build_codebook":
        summary["blocking_issues"].append("A codebook config requires task=build_codebook.")
    if "loss" in summary and recipe.get("task") != "train_predictor":
        summary["blocking_issues"].append("A predictor training config requires task=train_predictor.")
    return summary


def runtime_path_base(recipe: dict) -> Path:
    execution = recipe["execution"] if isinstance(recipe.get("execution"), dict) else {}
    workdir = execution.get("workdir")
    if workdir not in (None, "") and Path(str(workdir)).is_absolute():
        return Path(str(workdir))
    return REPO_ROOT
