"""One frozen teacher extraction and joint codebook comparison, or a refit from its cached features."""

from __future__ import annotations

from pathlib import Path

from ..decision_models import DecisionIssue, DecisionStatus, ResolvedDecision
from ..models import REPO_ROOT, SUPPORTED_VARIANTS, ConfigSummaryInput, JsonValue, coerce_list
from ..plan_rendering import append_option, render_command
from .base import TaskAdapter, config_summary_issues, recipe_inputs

_SOURCES = ("pretrain_preset_path", "pretrain_data_index", "features_dir")
_INPUT_PATHS = ("pretrained_backbone_path", *_SOURCES, "reuse_parts_from")
_DIRECTORY_MANIFESTS = {"features_dir": "manifest.json", "reuse_parts_from": "progress.json"}
_RUNTIME = ("output_dir", "seed", "device", "devices", "batch_size", "num_workers")


class BuildCodebookAdapter(TaskAdapter):
    task = "build_codebook"
    unsupported_variants = frozenset(SUPPORTED_VARIANTS) - {"sleep2world"}
    recipe_extra_fields = frozenset({"inputs", "runtime", "execution"})
    contract_sections = {"inputs": frozenset({"config", *_INPUT_PATHS})}
    supports_runtime_identity = True

    def runtime_fields(self, variant: JsonValue) -> frozenset[str]:
        return frozenset(_RUNTIME)

    def task_issues(
        self,
        recipe: dict[str, JsonValue],
        config_summary: ConfigSummaryInput | None,
        decisions: dict[str, ResolvedDecision],
        high_impact: dict[str, dict[str, JsonValue]],
    ) -> list[DecisionIssue]:
        issues = config_summary_issues(recipe, config_summary)
        if config_summary and "codebook" not in config_summary:
            issues.append(DecisionIssue(DecisionStatus.FAIL, "config", "build_codebook requires a codebook config."))
        inputs = recipe_inputs(recipe)
        if inputs.get("pretrained_backbone_path") is None and "pretrained_backbone_path" in inputs:
            issues.append(
                DecisionIssue(DecisionStatus.FAIL, "pretrained_backbone_path", "A frozen EMA checkpoint is required.")
            )
        if sum(inputs.get(k) not in (None, "", "ASK_USER") for k in _SOURCES) != 1:
            issues.append(
                DecisionIssue(DecisionStatus.FAIL, "inputs", f"Specify exactly one of {', '.join(_SOURCES)}.")
            )
        reuse = inputs.get("reuse_parts_from")
        if reuse == "ASK_USER":
            issues.append(
                DecisionIssue(
                    DecisionStatus.NEEDS_USER_INPUT,
                    "reuse_parts_from",
                    "reuse_parts_from is marked ASK_USER.",
                    "Which previous features directory should this extraction reuse?",
                )
            )
        elif reuse and inputs.get("features_dir"):
            issues.append(
                DecisionIssue(
                    DecisionStatus.FAIL,
                    "reuse_parts_from",
                    "reuse_parts_from requires an original preset or index and cannot be combined with features_dir.",
                )
            )
        raw = recipe.get("runtime")
        runtime = raw if isinstance(raw, dict) else {}
        output = runtime.get("output_dir")
        if not isinstance(output, str) or not output.strip() or output == "ASK_USER":
            issues.append(
                DecisionIssue(DecisionStatus.FAIL, "runtime.output_dir", "A fresh runtime.output_dir is required.")
            )
        if type(runtime.get("seed")) is not int:
            issues.append(DecisionIssue(DecisionStatus.FAIL, "runtime.seed", "runtime.seed must be an integer."))
        for key, minimum in (("devices", 1), ("batch_size", 1), ("num_workers", 0)):
            val = runtime.get(key, minimum)
            if type(val) is not int or val < minimum:
                issues.append(
                    DecisionIssue(
                        DecisionStatus.FAIL, f"runtime.{key}", f"runtime.{key} must be an integer >= {minimum}."
                    )
                )
        devices = runtime.get("devices", 1)
        if inputs.get("features_dir") and devices != 1:
            issues.append(
                DecisionIssue(DecisionStatus.FAIL, "runtime.devices", "Reusing features_dir requires devices=1.")
            )
        if type(devices) is int and devices > 1 and runtime.get("device", "cuda") not in ("cuda", "cpu"):
            issues.append(DecisionIssue(DecisionStatus.FAIL, "runtime.device", "Multiple devices require cuda or cpu."))
        return issues

    def required_input_paths(self, recipe: dict[str, JsonValue]) -> list[tuple[str, JsonValue]]:
        inputs = recipe_inputs(recipe)
        paths: list[tuple[str, JsonValue]] = []
        for key in _INPUT_PATHS:
            value = inputs.get(key)
            if value not in (None, "", "ASK_USER"):
                if key in _DIRECTORY_MANIFESTS:
                    value = str(Path(str(value)) / _DIRECTORY_MANIFESTS[key])
                paths.append((key, value))
        return paths

    def frozen_input_paths(self, recipe: dict[str, JsonValue]) -> list[tuple[str, Path]]:
        execution = recipe.get("execution")
        workdir = execution.get("workdir") if isinstance(execution, dict) else None
        context = recipe.get("_plan_context")
        base = context.get("repo_root") if isinstance(context, dict) else REPO_ROOT
        return [
            (f"inputs.{key}", Path(str(workdir or base)) / str(value))
            for key, value in self.required_input_paths(recipe)
        ]

    def external_output_paths(self, recipe: dict[str, JsonValue]) -> list[Path]:
        execution = recipe.get("execution")
        workdir = execution.get("workdir") if isinstance(execution, dict) else None
        runtime = recipe["runtime"]
        assert isinstance(runtime, dict)
        return [Path(str(workdir or REPO_ROOT)) / str(runtime["output_dir"])]

    def index_summary_inputs_override(
        self, recipe: dict[str, JsonValue], config_summary: ConfigSummaryInput | None
    ) -> tuple[list[JsonValue], JsonValue, list[JsonValue]] | None:
        if recipe.get("task") != self.task:
            return None
        inputs = recipe_inputs(recipe)
        return coerce_list(inputs.get("pretrain_data_index")), inputs.get("config"), ["train", "val"]

    def frozen_command_prefix(self, recipe: dict[str, JsonValue]) -> tuple[str, ...]:
        execution = recipe.get("execution")
        python = execution.get("python") if isinstance(execution, dict) else None
        return (str(python or "python"), "-m", "sleep2world.build_codebook")

    def commands(self, recipe: dict[str, JsonValue], config_summary: ConfigSummaryInput | None) -> list[str]:
        inputs = recipe_inputs(recipe)
        runtime = recipe["runtime"]
        assert isinstance(runtime, dict)
        args: list[JsonValue] = list(self.frozen_command_prefix(recipe))
        for key in ("config", *_INPUT_PATHS):
            append_option(args, "--" + key.replace("_", "-"), inputs.get(key))
        for key in _RUNTIME:
            append_option(args, "--" + key.replace("_", "-"), runtime.get(key))
        return [render_command(args)]


BUILD_CODEBOOK_ADAPTER = BuildCodebookAdapter()
