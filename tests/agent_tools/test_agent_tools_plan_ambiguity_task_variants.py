from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
from shlex import quote as shlex_quote
import sys
from unittest.mock import patch

from agent_tool_test_helpers import (
    plan_first_run,
    run_cli,
    write_finetune_recipe,
    write_preset_recipe,
    write_variant_hparam_recipe,
    write_yaml,
)
import pytest
import yaml

from agent_tools import configs, plan_context, plans
from agent_tools.adapters.preset_prepare import PRESET_PREPARE_ADAPTER
from agent_tools.adapters.registry import get_adapter
from agent_tools.models import REPO_ROOT

pytestmark = pytest.mark.usefixtures("stub_execution_target")


def _use_sleep2world_ahi_config(tmp_path: Path):
    config = yaml.safe_load((REPO_ROOT / "configs/sleep2world/sleep2world_large_finetune_ahi_ppg.yaml").read_text())
    config["data"]["finetune_data_index"] = str(tmp_path / "index.csv")
    return write_yaml(tmp_path / "config.yaml", config)


def test_unlock_final_test_required_for_final_external_script(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path)
    blocked_output = tmp_path / "blocked"
    unlocked_output = tmp_path / "unlocked"

    blocked = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(blocked_output))
    unlocked = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(unlocked_output), "--unlock-final-test")

    assert blocked.returncode == 0
    assert not (blocked_output / "final_external_test.sh").exists()
    assert unlocked.returncode == 2
    assert not (unlocked_output / "final_external_test.sh").exists()


@pytest.mark.parametrize("variant", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_unlock_final_test_with_explicit_ckpt_generates_final_script(tmp_path: Path, variant: str):
    ckpt = tmp_path / "best model.ckpt"
    ckpt.write_text("checkpoint")
    recipe = write_variant_hparam_recipe(tmp_path, variant=variant, ckpt_path=ckpt)
    output_dir = tmp_path / "unlocked"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir), "--unlock-final-test")

    assert result.returncode == 0
    script = (output_dir / "final_external_test.sh").read_text()
    assert f"python -m {variant}.infer" in script
    assert shlex_quote(str(ckpt)) in script
    assert "This script evaluates the configured final test split." in script
    assert "Run commands do not evaluate the external test split." not in script
    trial_script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert f"python -m {variant}.finetune" in trial_script
    assert "--no-test-after-fit" in trial_script
    assert "--test-after-fit" not in trial_script


def test_unlock_final_test_uses_hparam_user_decision_checkpoint(tmp_path: Path):
    ckpt = tmp_path / "selected model.ckpt"
    ckpt.write_text("checkpoint")
    recipe = write_variant_hparam_recipe(tmp_path)
    decisions = write_yaml(
        tmp_path / "decisions.yaml",
        {"decisions": {"ckpt_path": {"value": str(ckpt), "source": "explicit_user"}}},
    )
    output_dir = tmp_path / "unlocked"

    result = run_cli(
        "plan",
        "--recipe",
        str(recipe),
        "--user-decisions",
        str(decisions),
        "--output-dir",
        str(output_dir),
        "--unlock-final-test",
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert shlex_quote(str(ckpt)) in (output_dir / "final_external_test.sh").read_text()
    plan = json.loads((output_dir / "plan.json").read_text())
    assert plan["recipe"]["inputs"]["ckpt_path"] == str(ckpt)
    launch_script = Path(plan["runs"][0]["script"]).read_text()
    assert "--ckpt-path" not in launch_script
    assert str(ckpt) not in launch_script


def test_plan_uses_user_decision_label_name_in_command(tmp_path: Path):
    recipe = write_finetune_recipe(tmp_path, include_label=False)
    decisions = write_yaml(
        tmp_path / "decisions.yaml",
        {"decisions": {"label_name": {"value": "ahi", "source": "explicit_user"}}},
    )
    output_dir = tmp_path / "plan"

    result = run_cli(
        "plan", "--recipe", str(recipe), "--user-decisions", str(decisions), "--output-dir", str(output_dir)
    )

    assert result.returncode == 0
    script = (output_dir / "run.sh").read_text()
    assert "--label-name ahi" in script
    assert "--label-name --version-name" not in script


def test_plan_uses_user_decision_test_after_fit_in_command(tmp_path: Path):
    recipe = write_finetune_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"].pop("test_after_fit")
    write_yaml(recipe, payload)
    source_bytes = recipe.read_bytes()
    decisions = write_yaml(
        tmp_path / "decisions.yaml",
        {"decisions": {"test_after_fit": {"value": False, "source": "explicit_user"}}},
    )
    output_dir = tmp_path / "plan"

    result = run_cli(
        "plan", "--recipe", str(recipe), "--user-decisions", str(decisions), "--output-dir", str(output_dir)
    )

    assert result.returncode == 0
    assert "--no-test-after-fit" in (output_dir / "run.sh").read_text()
    assert recipe.read_bytes() == source_bytes
    effective = json.loads((output_dir / "plan.json").read_text())["recipe"]
    resolved = yaml.safe_load((output_dir / "recipe.resolved.yaml").read_text())
    assert effective["evaluation_policy"]["test_after_fit"] is False
    assert effective["decisions"]["test_after_fit"]["source"] == "explicit_user"
    assert resolved["evaluation_policy"]["test_after_fit"] is False
    assert resolved["decisions"]["test_after_fit"]["source"] == "explicit_user"


@pytest.mark.parametrize("variant", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_finetune_plan_materializes_test_after_fit_policy_default(tmp_path: Path, variant: str):
    recipe = write_finetune_recipe(tmp_path, variant=variant)
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"].pop("test_after_fit")
    payload["evaluation_policy"]["external_test_locked"] = False
    write_yaml(recipe, payload)
    source_bytes = recipe.read_bytes()
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stderr or result.stdout
    script = (output_dir / "run.sh").read_text()
    assert f"python -m {variant}.finetune" in script
    assert "--test-after-fit" in script
    assert "--no-test-after-fit" not in script
    assert recipe.read_bytes() == source_bytes
    source = yaml.safe_load(recipe.read_text())
    assert "test_after_fit" not in source["evaluation_policy"]
    assert "test_after_fit" not in source["decisions"]
    effective = json.loads((output_dir / "plan.json").read_text())["recipe"]
    resolved = yaml.safe_load((output_dir / "recipe.resolved.yaml").read_text())
    for frozen in (effective, resolved):
        assert frozen["evaluation_policy"]["test_after_fit"] is True
        assert frozen["decisions"]["test_after_fit"]["value"] is True
        assert frozen["decisions"]["test_after_fit"]["source"] == "policy_default"


def test_finetune_plan_rejects_test_selection_before_workspace_mutation(tmp_path: Path):
    source_dir = tmp_path / "source"
    recipe = write_finetune_recipe(source_dir)
    workspace = tmp_path / "workspace"
    payload = yaml.safe_load(recipe.read_text())
    payload["experiment"]["root"] = str(workspace)
    payload["evaluation_policy"].update(
        {
            "selection_split": "test",
            "external_test_locked": False,
            "test_after_fit": True,
        }
    )
    payload["decisions"].update(
        {
            "train_val_test_policy": {"value": "test", "source": "explicit_user"},
            "external_test_locked": {"value": False, "source": "explicit_user"},
            "test_after_fit": {"value": True, "source": "explicit_user"},
        }
    )
    recipe.write_text(yaml.safe_dump(payload, sort_keys=False))
    source_recipe_bytes = recipe.read_bytes()
    config = Path(payload["inputs"]["config"])
    source_config_bytes = config.read_bytes()

    planned = run_cli(
        "plan",
        "--recipe",
        str(recipe),
        "--output-dir",
        str(workspace / "plans" / "direct-finetune"),
    )

    assert planned.returncode == 1
    assert "The test split is never a selection split" in planned.stdout
    assert not workspace.exists()
    assert recipe.read_bytes() == source_recipe_bytes
    assert config.read_bytes() == source_config_bytes


def test_finetune_lock_does_not_silently_disable_default_test_after_fit(tmp_path: Path):
    recipe = write_finetune_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"].pop("test_after_fit")
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 2
    assert "test_after_fit=true would evaluate test while external_test_locked=true" in result.stdout
    assert not (output_dir / "run.sh").exists()


@pytest.mark.parametrize("external_test_locked", [False, True, None], ids=["unlocked", "locked", "omitted"])
def test_direct_test_evaluation_requires_external_test_unlock(tmp_path: Path, external_test_locked: bool | None):
    task = "infer"
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_text("checkpoint")
    config = yaml.safe_load(write_finetune_recipe(tmp_path).read_text())["inputs"]["config"]
    payload = {
        "name": f"unit_{task}",
        "task": task,
        "variant": "sleep2vec",
        "inputs": {
            "config": config,
            "label_name": "ahi",
            "ckpt_path": str(ckpt),
            "eval_split": "test",
        },
        "evaluation_policy": {"final_test_unlocked": True},
        "decisions": {
            "task": {"value": task, "source": "explicit_recipe"},
            "label_name": {"value": "ahi", "source": "explicit_recipe"},
            "ckpt_path": {"value": str(ckpt), "source": "explicit_recipe"},
            "final_eval_unlock": {"value": True, "source": "explicit_recipe"},
        },
    }
    if external_test_locked is not None:
        payload["evaluation_policy"]["external_test_locked"] = external_test_locked
        payload["decisions"]["external_test_locked"] = {
            "value": external_test_locked,
            "source": "explicit_recipe",
        }
    recipe = write_yaml(tmp_path / f"{task}.yaml", payload)
    output_dir = tmp_path / "plan"

    _, _, report = plans.evaluate_recipe(recipe)
    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    matching = [issue.message for issue in report.blocking_issues() if issue.field == "external_test_locked"]
    if external_test_locked is False:
        assert report.exit_code == 0
        assert result.returncode == 0
        assert "--eval-split test" in (output_dir / "run.sh").read_text()
    else:
        assert report.exit_code == 2
        assert matching == ["Test evaluation requires external_test_locked=false."]
        assert result.returncode == 2
        assert "Test evaluation requires external_test_locked=false." in result.stdout
        assert not (output_dir / "run.sh").exists()


@pytest.mark.parametrize("variant", ["sleep2vec2", "sleep2world"])
def test_variant_controls_generated_finetune_module(tmp_path: Path, variant: str):
    recipe = write_finetune_recipe(tmp_path, variant=variant)
    if variant == "sleep2world":
        _use_sleep2world_ahi_config(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload["runtime"]["lr_scheduler"] = "plateau"
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    common = import_module(f"{variant}.common")
    schedulers = import_module(f"{variant}.schedulers")
    with (
        patch.object(common, "apply_task_flags", wraps=common.apply_task_flags) as task_flags,
        patch.object(
            schedulers, "validate_finetune_scheduler_args", wraps=schedulers.validate_finetune_scheduler_args
        ) as scheduler,
    ):
        result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stdout or result.stderr
    assert task_flags.called and scheduler.call_args.args[0].monitor == "val_ahi_pearson"
    script = (output_dir / "run.sh").read_text()
    assert f"python -m {variant}.finetune" in script
    assert "--no-test-after-fit" in script


def test_sleep2world_forecast_consultation_and_runtime_options(tmp_path: Path):
    recipe = write_finetune_recipe(tmp_path, variant="sleep2world")
    config = yaml.safe_load(
        (REPO_ROOT / "configs/sleep2world/sleep2world_large_finetune_forecast_stage5_eeg.yaml").read_text()
    )
    config["model"]["backbone"]["chunk_tokens"] = 5
    config["data"]["finetune_data_index"] = str(tmp_path / "index.csv")
    write_yaml(tmp_path / "config.yaml", config)
    payload = yaml.safe_load(recipe.read_text())
    payload["inputs"]["label_name"] = "stage5"
    payload["evaluation_policy"]["selection_metric"] = "val_accuracy"
    payload["runtime"].update(forecast_train_targets=8, forecast_window_batch_size=32)
    write_yaml(recipe, payload)
    resolved, summary, report = plans.evaluate_recipe(recipe)
    assert report.exit_code == 0, report.issues
    assert summary["model"]["backbone_chunk_tokens"] == 5
    assert summary["model"]["forecast"] == config["model"]["forecast"]
    assert summary["model"]["predictor"] == config["model"]["predictor"]
    assert yaml.safe_load(summary["_source_config_bytes"]) == config
    command = get_adapter("finetune").commands(resolved, summary)[0]
    assert "--forecast-train-targets 8" in command and "--forecast-window-batch-size 32" in command

    payload["task"] = "infer"
    payload["inputs"].update(ckpt_path="model.ckpt", eval_split="val")
    payload["runtime"] = {"forecast_context_tokens": 90, "forecast_window_batch_size": 64}
    command = get_adapter("infer").commands(payload, summary)[0]
    assert "--forecast-context-tokens 90" in command and "--forecast-window-batch-size 64" in command
    for task in ("finetune", "infer", "hparam_tune"):
        adapter = get_adapter(task)
        assert "forecast_window_batch_size" in adapter.runtime_fields("sleep2world")
        assert "forecast_window_batch_size" not in adapter.runtime_fields("sleep2vec2")

    del config["model"]["predictor"]
    write_yaml(tmp_path / "config.yaml", config)
    _, summary, report = plans.evaluate_recipe(recipe)
    assert report.blocking_issues()
    assert any("model.predictor is required" in issue for issue in summary["blocking_issues"])


def _offline_head_infer_recipe(tmp_path, variant="sleep2world"):
    recipe = write_finetune_recipe(tmp_path, variant=variant)
    config_path = tmp_path / "config.yaml"
    if variant == "sleep2world":
        example = REPO_ROOT / "configs/sleep2world/sleep2world_large_finetune_forecast_ahi_ppg.yaml"
        config = yaml.safe_load(example.read_text())
        config["data"]["finetune_data_index"] = str(tmp_path / "index.csv")
        write_yaml(config_path, config)
    offline, pretrained = tmp_path / "offline.ckpt", tmp_path / "pretrain.ckpt"
    offline.touch()
    pretrained.touch()
    return write_yaml(
        recipe,
        {
            "task": "infer",
            "variant": variant,
            "inputs": {
                "config": str(config_path),
                "label_name": "ahi",
                "ckpt_path": str(offline),
                "pretrained_backbone_path": str(pretrained),
                "eval_split": "val",
            },
            "evaluation_policy": {"external_test_locked": True, "final_test_unlocked": False},
        },
    )


def test_sleep2world_infer_renders_offline_head_only_when_true(tmp_path):
    recipe = _offline_head_infer_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    commands = []
    for runtime in ({}, {"offline_head": False}, {"offline_head": True}):
        write_yaml(recipe, {**payload, "runtime": runtime})
        resolved, summary, report = plans.evaluate_recipe(recipe)
        assert report.exit_code == 0, report.issues
        (command,) = get_adapter("infer").commands(resolved, summary)
        commands.append(command)
    omitted, disabled, enabled = commands
    assert omitted == disabled
    assert "--offline-head" not in omitted
    assert enabled.split().count("--offline-head") == 1


@pytest.mark.parametrize("value", ["true", 1, None])
def test_sleep2world_infer_requires_boolean_offline_head(tmp_path, value):
    recipe = _offline_head_infer_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    write_yaml(recipe, {**payload, "runtime": {"offline_head": value}})
    _, _, report = plans.evaluate_recipe(recipe)
    assert any(
        issue.field == "runtime.offline_head" and "boolean" in issue.message for issue in report.blocking_issues()
    )


@pytest.mark.parametrize(
    ("variant", "task"), [("sleep2vec2", "infer"), ("sleep2world", "finetune"), ("sleep2world", "hparam_tune")]
)
def test_offline_head_is_unknown_outside_sleep2world_infer(tmp_path, variant, task):
    if task == "infer":
        recipe = _offline_head_infer_recipe(tmp_path, variant)
    else:
        writer = write_finetune_recipe if task == "finetune" else write_variant_hparam_recipe
        recipe = writer(tmp_path, variant=variant)
        _use_sleep2world_ahi_config(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload.setdefault("runtime", {})["offline_head"] = True
    write_yaml(recipe, payload)
    _, _, report = plans.evaluate_recipe(recipe)
    assert any(
        issue.field == "runtime.offline_head" and "Unknown runtime field" in issue.message
        for issue in report.blocking_issues()
    )


@pytest.mark.parametrize("readout", ["predicted", "visible"])
def test_sleep2world_infill_summary_requires_the_matching_predictor(tmp_path: Path, readout: str):
    recipe = write_finetune_recipe(tmp_path, variant="sleep2world")
    payload = yaml.safe_load(recipe.read_text())
    payload["inputs"]["label_name"] = "age"
    payload["evaluation_policy"].update(selection_metric="val_mae", selection_mode="min")
    write_yaml(recipe, payload)
    example = REPO_ROOT / "configs/sleep2world/sleep2world_large_finetune_infill_age_ppg.yaml"
    config = yaml.safe_load(example.read_text())
    model = config["model"]
    predictor = model["predictor"]
    model["infill"]["readout"] = readout
    config["data"]["finetune_data_index"] = str(tmp_path / "index.csv")
    if readout == "visible":
        del model["predictor"]
    path = tmp_path / "config.yaml"
    write_yaml(path, config)
    _, summary, report = plans.evaluate_recipe(recipe)
    assert report.exit_code == 0, report.issues
    assert summary["model"]["infill"] == model["infill"]
    assert summary["model"].get("predictor") == model.get("predictor")

    model["forecast"] = {"readout": "last"}
    write_yaml(path, config)
    assert any("mutually exclusive" in issue for issue in configs.config_summary(path)["blocking_issues"])
    del model["forecast"]
    config["finetune"]["task"]["is_seq"] = True
    write_yaml(path, config)
    assert any("whole-night" in issue for issue in configs.config_summary(path)["blocking_issues"])
    config["finetune"]["task"]["is_seq"] = False
    if readout == "visible":
        model["predictor"] = predictor
    else:
        del model["predictor"]
    write_yaml(path, config)
    assert any("model.predictor is required" in issue for issue in configs.config_summary(path)["blocking_issues"])


def test_sleep2world_consults_sensor_subset_and_detects_config_conflict(tmp_path: Path):
    recipe = write_finetune_recipe(tmp_path, variant="sleep2world")
    _use_sleep2world_ahi_config(tmp_path)
    _, summary, report = plans.evaluate_recipe(recipe)
    decision = report.decisions["required_channels"]
    assert decision.value == ["ppg"] and decision.source == "explicit_config"
    assert summary["data"]["data_channel_names"] == ["ppg"]
    assert summary["blocking_issues"] == [] and summary["warnings"] == []

    payload = yaml.safe_load(recipe.read_text())
    payload["decisions"]["required_channels"] = {"value": ["ppg", "ahi", "stage5"], "source": "explicit_user"}
    write_yaml(recipe, payload)
    _, _, report = plans.evaluate_recipe(recipe)
    assert report.exit_code == 1
    issue = next(issue for issue in report.blocking_issues() if issue.field == "required_channels")
    assert issue.message == "required_channels decision differs from config data.input_channels."
    assert issue.evidence["config"] == ["ppg"]

    payload["decisions"]["required_channels"]["value"] = ["ppg"]
    write_yaml(recipe, payload)
    assert plans.evaluate_recipe(recipe)[2].exit_code == 0

    payload["variant"] = "sleep2vec2"
    write_yaml(recipe, payload)
    _, _, report = plans.evaluate_recipe(recipe)
    assert report.exit_code == 1
    assert any(issue.field == "variant" and "requires variant=sleep2world" in issue.message for issue in report.issues)


@pytest.mark.parametrize("input_channels", [None, "ppg", [], [7], ["ppg", "unknown"]])
def test_sleep2world_summary_blocks_invalid_input_channels(tmp_path: Path, input_channels, monkeypatch):
    config = _use_sleep2world_ahi_config(tmp_path)
    payload = yaml.safe_load(config.read_text())
    payload["data"]["input_channels"] = input_channels
    write_yaml(config, payload)
    monkeypatch.setitem(sys.modules, "sleep2world.config", None)

    assert any("data.input_channels" in issue for issue in configs.config_summary(config)["blocking_issues"])


def test_sleep2world_recipe_variant_requires_input_channels_when_the_marker_is_absent(tmp_path: Path):
    recipe = write_finetune_recipe(tmp_path, variant="sleep2world")
    config = _use_sleep2world_ahi_config(tmp_path)
    payload = yaml.safe_load(config.read_text())
    del payload["data"]["input_channels"]
    write_yaml(config, payload)

    _, summary, report = plans.evaluate_recipe(recipe)
    assert "data.input_channels is missing; the sleep2world config loader requires it." in summary["blocking_issues"]
    assert report.blocking_issues()


def test_sleep2world_hparam_cannot_change_consulted_input_channels(tmp_path: Path):
    recipe = write_variant_hparam_recipe(
        tmp_path, variant="sleep2world", parameters={"yaml:/data/input_channels": [["ppg"], ["actigraphy"]]}, max_runs=2
    )
    _use_sleep2world_ahi_config(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload["decisions"]["required_channels"] = {"value": ["ppg"], "source": "explicit_user"}
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    report = plans.build_plan(recipe_path=recipe, output_dir=output_dir)

    assert report.exit_code == 1
    assert any(issue.field == "required_channels" and "data.input_channels" in issue.message for issue in report.issues)
    assert not (output_dir / "plan.json").exists()


@pytest.mark.parametrize(
    ("both_set", "blocker"),
    [
        (False, "data.backend=npz but both finetune_data_index and finetune_preset_path are missing."),
        (True, "sleep2world requires exactly one of data.finetune_data_index and data.finetune_preset_path."),
    ],
)
def test_sleep2world_finetune_requires_exactly_one_night_source(tmp_path: Path, both_set: bool, blocker: str):
    recipe = write_finetune_recipe(tmp_path, variant="sleep2world")
    config = _use_sleep2world_ahi_config(tmp_path)
    payload = yaml.safe_load(config.read_text())
    if both_set:
        preset_path = tmp_path / "nights.pickle"
        preset_path.write_bytes(b"preset")
        payload["data"]["finetune_preset_path"] = str(preset_path)
    else:
        payload["data"]["finetune_data_index"] = None
    write_yaml(config, payload)

    _, summary, report = plans.evaluate_recipe(recipe)
    assert blocker in summary["blocking_issues"]
    assert any(issue.field == "config" and issue.message == blocker for issue in report.blocking_issues())


@pytest.mark.parametrize("misleading_dir", ["sleep2vec2", "sleep2world", "sex_age_baseline"])
def test_path_based_variant_guess_does_not_override_recipe_routing(tmp_path: Path, misleading_dir: str):
    work_dir = tmp_path / misleading_dir
    recipe = write_finetune_recipe(work_dir, variant="sleep2vec")
    output_dir = work_dir / "plan"
    config = Path(yaml.safe_load(recipe.read_text())["inputs"]["config"])

    summary = configs.config_summary(config)

    report = plans.build_plan(recipe_path=recipe, output_dir=output_dir)

    assert summary["variant_guess"] == misleading_dir
    assert summary.get("authoritative_variant") is None
    assert report.exit_code == 0
    assert "python -m sleep2vec.finetune" in (output_dir / "run.sh").read_text()


@pytest.mark.parametrize("variant", ["sleep2vec", "sleep2vec2", "sleep2expert", "sleep2world"])
def test_model_variant_controls_generated_hparam_module(tmp_path: Path, variant: str, monkeypatch):
    recipe = write_variant_hparam_recipe(
        tmp_path, variant=variant, parameters={"yaml:/data/max_tokens": [3, 4]}, max_runs=2
    )
    if variant == "sleep2world":
        _use_sleep2world_ahi_config(tmp_path)
    config_module = import_module(f"{variant}.config")
    load_config = config_module.load_finetune_config
    validated = set()

    def record_validation(path):
        bundle = load_config(path)
        validated.add(Path(path).read_bytes())
        return bundle

    monkeypatch.setattr(config_module, "load_finetune_config", record_validation)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stdout or result.stderr
    runs = json.loads((output_dir / "plan.json").read_text())["runs"]
    frozen = {Path(run["config"]).read_bytes() for run in runs}
    assert len(frozen) == 2 and frozen <= validated
    assert all(f"python -m {variant}.finetune" in Path(run["script"]).read_text() for run in runs)
    script = Path(runs[0]["script"]).read_text()
    assert f"cd {shlex_quote(str(REPO_ROOT))}" in script
    assert f"export PYTHONPATH={shlex_quote(str(REPO_ROOT))}" in script
    assert "--no-test-after-fit" in script
    assert "--test-after-fit" not in script
    assert "--test-all-checkpoints-after-fit" not in script
    assert f"--results-csv-path {shlex_quote(str(tmp_path / 'results.csv'))}" in script


@pytest.mark.parametrize("test_after_fit", [False, True])
def test_hparam_plan_preflight_uses_resolved_test_after_fit(tmp_path: Path, monkeypatch, test_after_fit: bool):
    recipe = write_variant_hparam_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"]["test_after_fit"] = test_after_fit
    payload["decisions"]["test_after_fit"] = {"value": test_after_fit, "source": "explicit_recipe"}
    if test_after_fit:
        payload["evaluation_policy"]["external_test_locked"] = False
        payload["decisions"]["external_test_locked"] = {"value": False, "source": "explicit_recipe"}
    write_yaml(recipe, payload)
    observed_split_values = []
    real_index_summary = plan_context.index_summary

    def record_split_values(*args, **kwargs):
        observed_split_values.append(kwargs.get("split_values"))
        return real_index_summary(*args, **kwargs)

    monkeypatch.setattr(plan_context, "index_summary", record_split_values)

    report = plans.build_plan(recipe_path=recipe, output_dir=tmp_path / "plan")

    assert report.exit_code == 0
    assert observed_split_values
    assert all(
        ("test" in split_values) is test_after_fit for split_values in observed_split_values if split_values is not None
    )


@pytest.mark.parametrize("variant", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_hparam_plan_materializes_test_after_fit_policy_default(tmp_path: Path, variant: str):
    recipe = write_variant_hparam_recipe(tmp_path, variant=variant)
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"]["external_test_locked"] = False
    payload["evaluation_policy"].pop("test_after_fit")
    payload["decisions"]["external_test_locked"] = {"value": False, "source": "explicit_recipe"}
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stderr or result.stdout
    plan = json.loads((output_dir / "plan.json").read_text())
    resolved = yaml.safe_load((output_dir / "recipe.resolved.yaml").read_text())
    for frozen in (plan["recipe"], resolved):
        assert frozen["evaluation_policy"]["test_after_fit"] is True
        assert frozen["decisions"]["test_after_fit"] == {
            "value": True,
            "source": "policy_default",
            "meaning": "Run the configured test split after each trial unless the recipe or user explicitly opts out.",
        }
    script = Path(plan["runs"][0]["script"]).read_text()
    assert f"{shlex_quote(sys.executable)} -m {variant}.finetune" in script
    assert "--test-after-fit" in script
    assert "--no-test-after-fit" not in script
    assert "--test-all-checkpoints-after-fit" not in script
    assert "Candidate selection uses the frozen val split metric." in script
    assert not (output_dir / "final_external_test.sh").exists()


def test_hparam_scalar_user_test_after_fit_false_overrides_policy_default(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"].pop("test_after_fit")
    write_yaml(recipe, payload)
    decisions = write_yaml(tmp_path / "decisions.yaml", {"decisions": {"test_after_fit": False}})
    output_dir = tmp_path / "plan"

    result = run_cli(
        "plan",
        "--recipe",
        str(recipe),
        "--user-decisions",
        str(decisions),
        "--output-dir",
        str(output_dir),
    )

    assert result.returncode == 0, result.stderr or result.stdout
    plan = json.loads((output_dir / "plan.json").read_text())
    assert plan["recipe"]["evaluation_policy"]["test_after_fit"] is False
    assert "--no-test-after-fit" in plan["runs"][0]["command"]
    assert "--test-after-fit" not in plan["runs"][0]["command"]
    assert "--test-all-checkpoints-after-fit" not in plan["runs"][0]["command"]


def test_hparam_plan_guards_stale_final_script_when_unlocked_without_ckpt(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path, variant="sleep2vec2")
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"].update(
        {
            "external_test_locked": False,
            "test_after_fit": False,
            "final_test_unlocked": True,
            "require_manual_unlock_for_final_test": False,
        }
    )
    payload["decisions"].update(
        {
            "external_test_locked": {"value": False, "source": "explicit_user"},
            "test_after_fit": {"value": False, "source": "explicit_user"},
            "final_eval_unlock": {"value": True, "source": "explicit_user"},
        }
    )
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"
    output_dir.mkdir()
    stale_final_script = output_dir / "final_external_test.sh"
    stale_final_script.write_text("# stale final test script\n")
    stale_final_config = output_dir / "config.final_eval.yaml"
    stale_final_config.write_text("stale: true\n")

    result = run_cli(
        "plan",
        "--recipe",
        str(recipe),
        "--output-dir",
        str(output_dir),
        "--unlock-final-test",
    )

    assert result.returncode == 1
    assert "Output artifacts already exist" in result.stdout
    assert str(stale_final_script) in result.stdout
    assert str(stale_final_config) in result.stdout
    assert not (output_dir / "plan.md").exists()


def test_hparam_plan_skips_final_script_when_unlocked_without_ckpt(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path, variant="sleep2vec2")
    payload = yaml.safe_load(recipe.read_text())
    payload["evaluation_policy"].update(
        {
            "external_test_locked": False,
            "test_after_fit": False,
            "final_test_unlocked": True,
            "require_manual_unlock_for_final_test": False,
        }
    )
    payload["decisions"].update(
        {
            "external_test_locked": {"value": False, "source": "explicit_user"},
            "test_after_fit": {"value": False, "source": "explicit_user"},
            "final_eval_unlock": {"value": True, "source": "explicit_user"},
        }
    )
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0
    assert not (output_dir / "final_external_test.sh").exists()
    assert not (output_dir / "config.final_eval.yaml").exists()
    trial_script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert "--no-test-after-fit" in trial_script
    assert "--test-after-fit" not in trial_script
    plan = (output_dir / "plan.md").read_text()
    assert "explicit checkpoint path is required" in plan
    assert "Final external-test script generated" not in plan


def test_hparam_plan_blocks_user_test_after_fit_when_lock_stays_resolved(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path, variant="sleep2vec2")
    decisions = write_yaml(
        tmp_path / "decisions.yaml",
        {"decisions": {"test_after_fit": {"value": True, "source": "explicit_user"}}},
    )
    output_dir = tmp_path / "plan"

    result = run_cli(
        "plan",
        "--recipe",
        str(recipe),
        "--user-decisions",
        str(decisions),
        "--output-dir",
        str(output_dir),
    )

    assert result.returncode == 2
    assert "test_after_fit" in (output_dir / "questions.md").read_text()
    assert not (output_dir / "runs").exists()


def test_pretrain_and_adapt_are_not_runnable_recipe_tasks(tmp_path: Path):
    pretrained = tmp_path / "pretrained.ckpt"
    pretrained.write_text("checkpoint")
    recipes = []
    for task in ("pretrain", "adapt"):
        recipe = {
            "name": f"unit_{task}",
            "task": task,
            "variant": "sleep2vec",
            "inputs": {},
            "artifacts": {"output_dir": str(tmp_path / task)},
            "decisions": {"task": {"value": task, "source": "explicit_recipe"}},
        }
        if task == "adapt":
            recipe["inputs"]["pretrained_backbone_path"] = str(pretrained)
            recipe["decisions"]["pretrained_backbone_path"] = {
                "value": str(pretrained),
                "source": "explicit_recipe",
            }
        recipes.append((task, write_yaml(tmp_path / f"{task}.yaml", recipe)))

    for task, recipe in recipes:
        output_dir = tmp_path / f"{task}_plan"
        result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

        assert result.returncode == 1
        assert f"Unsupported task: {task}" in result.stdout
        assert not output_dir.exists()
        assert not (output_dir / "run.sh").exists()


def test_preset_plan_includes_explicit_preset_args(tmp_path: Path):
    base = write_finetune_recipe(tmp_path)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    config_payload = yaml.safe_load(Path(config).read_text())
    config_payload.pop("preset_build")
    write_yaml(Path(config), config_payload)
    index = tmp_path / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask,ah_event_mask\nx.npz,train,60,1,1\n")
    output_template = tmp_path / "{dataset}_{split}_{tokens}.pkl"
    manifest_output = tmp_path / "manifest.json"
    recipe = write_preset_recipe(
        tmp_path,
        config=config,
        index=index,
        preset={
            "n_tokens": 128,
            "stride_tokens": 64,
            "split": ["train"],
            "channels": ["ppg", "ahi"],
            "meta_data_names": ["age"],
            "include_no_metadata": True,
            "allow_missing_channels": True,
            "min_channels": 2,
            "output_template": str(output_template),
            "batch_size": 4,
            "shuffle": False,
            "mask_rate": 0.1,
            "dry_run": True,
            "manifest_output": str(manifest_output),
            "write_sidecar_manifest": False,
        },
    )
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0
    wrapper = (output_dir / "run.sh").read_text()
    assert f'preset-launch --plan-dir {shlex_quote(str(output_dir))} "$@"' in wrapper
    assert "--execute" not in wrapper
    script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert "--stride-tokens 64" in script
    assert "--channels ppg ahi" in script
    assert "--meta-data-names age" in script
    assert "--include-no-metadata" in script
    assert "--allow-missing-channels" in script
    assert "--min-channels 2" in script
    assert f"--output-template {shlex_quote(str(output_template))}" in script
    assert "--overwrite" not in script
    assert "--batch-size 4" in script
    assert "--no-shuffle" in script
    assert "--mask-rate 0.1" in script
    assert "--dry-run" in script
    assert f"--manifest-output {shlex_quote(str(manifest_output))}" in script
    assert "--no-write-sidecar-manifest" in script


@pytest.mark.parametrize("existing", ["pickle", "sidecar"])
def test_preset_plan_rejects_existing_preset_outputs(tmp_path: Path, existing: str):
    base = write_finetune_recipe(tmp_path)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    index = tmp_path / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask\nx.npz,train,60,1\n")
    recipe = write_preset_recipe(tmp_path, config=config, index=index)
    preset_path = tmp_path / "presets" / "unit_train_128.pickle"
    target = preset_path if existing == "pickle" else preset_path.with_name(f"{preset_path.name}.manifest.json")
    target.parent.mkdir()
    target.write_text("old preset output\n")
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 1, result.stderr or result.stdout
    assert (
        "Task output files already exist; these outputs are single-use, so choose fresh output paths." in result.stdout
    )
    assert str(target) in result.stdout
    assert target.read_text() == "old preset output\n"
    assert not (output_dir / "plan.json").exists()


def test_preset_external_output_paths_mirror_the_preset_script(tmp_path: Path):
    recipe = {
        "variant": "sleep2vec",
        "inputs": {"dataset_name": "shhs"},
        "execution": {"workdir": str(tmp_path)},
        "preset": {
            "n_tokens": 128,
            "stride_tokens": 64,
            "split": ["train", "val", "train"],
            "meta_data_names": ["age", "age"],
            "include_no_metadata": True,
            "output_template": "data/{dataset}_{split}_{tokens}{meta_suffix}.pickle",
            "manifest_output": "data/manifest.json",
        },
    }

    # Overlapping windows drop val/test unless explicitly included; splits and metadata names are deduplicated.
    assert PRESET_PREPARE_ADAPTER.external_output_paths(recipe) == [
        tmp_path / "data/shhs_train_128.pickle",
        tmp_path / "data/shhs_train_128.pickle.manifest.json",
        tmp_path / "data/shhs_train_128_age.pickle",
        tmp_path / "data/shhs_train_128_age.pickle.manifest.json",
        tmp_path / "data/manifest.json",
    ]
    recipe["variant"] = "sleep2vec2"
    recipe["preset"].update({"stride_tokens": 128, "meta_data_names": [], "manifest_output": None})
    assert PRESET_PREPARE_ADAPTER.external_output_paths(recipe) == [
        tmp_path / "data/shhs_train_128.pickle",
        tmp_path / "data/shhs_val_128.pickle",
    ]
    recipe["preset"]["dry_run"] = True
    assert PRESET_PREPARE_ADAPTER.external_output_paths(recipe) == []


def test_preset_plan_materializes_rendered_recipe_decisions(tmp_path: Path):
    base = write_finetune_recipe(tmp_path)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    config_payload = yaml.safe_load(Path(config).read_text())
    config_payload.pop("preset_build")
    write_yaml(Path(config), config_payload)
    index = tmp_path / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask,ah_event_mask,stage_mask\nx.npz,train,60,1,1,1\n")
    recipe = write_preset_recipe(
        tmp_path,
        config=config,
        index=index,
        preset={
            "n_tokens": 128,
            "split": ["train"],
            "channels": ["stage5"],
            "allow_missing_channels": True,
            "min_channels": 1,
        },
    )
    payload = yaml.safe_load(recipe.read_text())
    payload["decisions"].update(
        {
            "required_channels": {"value": ["ppg", "ahi"], "source": "explicit_recipe"},
            "min_channels": {"value": 2, "source": "explicit_recipe"},
        }
    )
    write_yaml(recipe, payload)
    output_dir = tmp_path / "preset-plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stderr or result.stdout
    wrapper = (output_dir / "run.sh").read_text()
    assert f'preset-launch --plan-dir {shlex_quote(str(output_dir))} "$@"' in wrapper
    assert "--execute" not in wrapper
    script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert "--channels ppg ahi" in script
    assert "--channels stage5" not in script
    assert "--min-channels 2" in script
    resolved = yaml.safe_load((output_dir / "recipe.resolved.yaml").read_text())
    assert "regenerate" not in resolved["preset"]


@pytest.mark.parametrize(
    ("variant", "expected_script"),
    [
        ("sleep2vec", "preprocess/save_dataset_presets.py"),
        ("sleep2vec2", "sleep2vec2/preprocess/save_dataset_presets.py"),
        ("sleep2expert", "sleep2expert/preprocess/save_dataset_presets.py"),
    ],
)
def test_preset_plan_routes_to_variant_local_script(tmp_path: Path, variant: str, expected_script: str):
    base = write_finetune_recipe(tmp_path, variant=variant)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    config_bytes = Path(config).read_bytes()
    index = tmp_path / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask\nx.npz,train,60,1\n")
    recipe = write_preset_recipe(
        tmp_path,
        config=config,
        index=index,
        variant=variant,
        preset={"n_tokens": 128, "split": ["train"], "allow_missing_channels": True},
    )
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stderr or result.stdout
    wrapper = (output_dir / "run.sh").read_text()
    assert f'preset-launch --plan-dir {shlex_quote(str(output_dir))} "$@"' in wrapper
    assert "--execute" not in wrapper
    script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert expected_script in script
    assert "--channels" not in script
    assert "--min-channels" not in script
    resolved = yaml.safe_load((output_dir / "recipe.resolved.yaml").read_text())
    assert "channels" not in resolved["preset"]
    assert "min_channels" not in resolved["preset"]
    assert resolved["decisions"]["required_channels"] == {
        "value": ["ppg", "ahi", "stage5"],
        "source": "explicit_config",
    }
    assert resolved["decisions"]["min_channels"] == {"value": 3, "source": "explicit_config"}
    assert Path(config).read_bytes() == config_bytes
    assert Path(plan_first_run(output_dir)["config"]).read_bytes() == config_bytes


@pytest.mark.parametrize(
    ("field", "preset_field"),
    [("required_channels", "channels"), ("min_channels", "min_channels")],
)
@pytest.mark.parametrize("ask_user_source", ["preset", "decision"])
def test_preset_plan_accepts_config_owned_user_decision_for_ask_user(
    tmp_path: Path,
    field: str,
    preset_field: str,
    ask_user_source: str,
):
    source_dir = tmp_path / "source"
    base = write_finetune_recipe(source_dir)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    config_payload = yaml.safe_load(Path(config).read_text())
    config_value = config_payload["preset_build"][field]
    index = source_dir / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask\nx.npz,train,60,1\n")
    recipe = write_preset_recipe(source_dir, config=config, index=index)
    payload = yaml.safe_load(recipe.read_text())
    if ask_user_source == "preset":
        payload["preset"][preset_field] = "ASK_USER"
    else:
        payload["decisions"][field] = {"value": "ASK_USER", "source": "explicit_recipe"}
    write_yaml(recipe, payload)
    user_decisions = write_yaml(
        source_dir / "user_decisions.yaml",
        {"decisions": {field: {"value": config_value, "source": "explicit_user"}}},
    )
    output_dir = source_dir / "plan"

    result = run_cli(
        "plan",
        "--recipe",
        str(recipe),
        "--user-decisions",
        str(user_decisions),
        "--output-dir",
        str(output_dir),
    )

    assert result.returncode == 0, result.stderr or result.stdout
    script = (output_dir / "run.sh").read_text()
    assert "--channels" not in script
    assert "--min-channels" not in script
    resolved = yaml.safe_load((output_dir / "recipe.resolved.yaml").read_text())
    assert preset_field not in resolved["preset"]
    assert resolved["decisions"][field] == {"value": config_value, "source": "explicit_user"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("required_channels", ["ahi", "ppg", "stage5"]),
        ("min_channels", 1),
    ],
)
def test_preset_plan_rejects_config_owned_channel_conflict_before_workspace(
    tmp_path: Path,
    field: str,
    value: list[str] | int,
):
    source_dir = tmp_path / "source"
    base = write_finetune_recipe(source_dir)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    index = source_dir / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask\nx.npz,train,60,1\n")
    recipe = write_preset_recipe(source_dir, config=config, index=index)
    payload = yaml.safe_load(recipe.read_text())
    payload["decisions"][field] = {"value": value, "source": "explicit_recipe"}
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 1
    assert f"{field} differs from config preset_build.{field}" in result.stdout
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("field", "preset_field", "value"),
    [
        ("required_channels", "channels", ["ppg"]),
        ("min_channels", "min_channels", 1),
    ],
)
def test_preset_plan_rejects_authored_recipe_conflict_when_decision_matches_config(
    tmp_path: Path,
    field: str,
    preset_field: str,
    value: list[str] | int,
):
    source_dir = tmp_path / "source"
    base = write_finetune_recipe(source_dir)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    index = source_dir / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask\nx.npz,train,60,1\n")
    recipe = write_preset_recipe(source_dir, config=config, index=index)
    payload = yaml.safe_load(recipe.read_text())
    payload["preset"][preset_field] = value
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 1
    assert f"{field} differs from config preset_build.{field}" in result.stdout
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [("manifest_output", "manifest.json"), ("write_sidecar_manifest", False)],
)
@pytest.mark.parametrize("variant", ["sleep2vec2", "sleep2expert"])
def test_variant_preset_rejects_root_only_manifest_flags_before_writing(
    tmp_path: Path,
    variant: str,
    field: str,
    value: str | bool,
):
    base = write_finetune_recipe(tmp_path, variant=variant)
    config = yaml.safe_load(base.read_text())["inputs"]["config"]
    index = tmp_path / "preset_index.csv"
    index.write_text("path,split,duration,ppg_mask\nx.npz,train,60,1\n")
    recipe = write_preset_recipe(
        tmp_path,
        config=config,
        index=index,
        variant=variant,
        preset={"n_tokens": 128, "split": ["train"], "allow_missing_channels": False, field: value},
    )
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 1
    assert f"does not support {field}" in result.stdout
    assert not (output_dir / "run.sh").exists()
    assert not (output_dir / "plan.json").exists()


def test_hparam_runtime_parameter_reaches_run_script(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path, parameters={"runtime.lr": [2e-6]})
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0
    assert "--lr 2e-06" in Path(plan_first_run(output_dir)["script"]).read_text()


def test_hparam_runtime_training_knobs_reach_run_script(tmp_path: Path):
    recipe = write_variant_hparam_recipe(
        tmp_path,
        parameters={
            "runtime.gradient_clip_val": [0.5],
            "runtime.accumulate_grad_batches": [2],
            "runtime.warmup_steps": [500],
            "runtime.patience": [4],
            "runtime.check_val_every_n_epoch": [2],
            "runtime.ckpt_every_n_epochs": [3],
        },
    )
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0
    script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert "--gradient-clip-val 0.5" in script
    assert "--accumulate-grad-batches 2" in script
    assert "--warmup-steps 500" in script
    assert "--patience 4" in script
    assert "--check-val-every-n-epoch 2" in script
    assert "--ckpt-every-n-epochs 3" in script


def test_hparam_run_includes_base_input_and_runtime_args(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    base_recipe = Path(payload["base_recipe"])
    base_payload = yaml.safe_load(base_recipe.read_text())
    pretrained = tmp_path / "base pretrained.ckpt"
    pretrained.write_text("checkpoint")
    base_payload["inputs"]["pretrained_backbone_path"] = str(pretrained)
    base_payload["runtime"].update({"warmup_steps": 7, "gradient_clip_val": 0.75, "accumulate_grad_batches": 3})
    base_payload["decisions"]["pretrained_backbone_path"] = {
        "value": str(pretrained),
        "source": "explicit_recipe",
    }
    write_yaml(base_recipe, base_payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0
    script = Path(plan_first_run(output_dir)["script"]).read_text()
    assert f"--pretrained-backbone-path {shlex_quote(str(pretrained))}" in script
    assert "--warmup-steps 7" in script
    assert "--gradient-clip-val 0.75" in script
    assert "--accumulate-grad-batches 3" in script


def test_hparam_blocks_when_base_finetune_pretrained_decision_is_missing(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    base_recipe = Path(payload["base_recipe"])
    base_payload = yaml.safe_load(base_recipe.read_text())
    base_payload["decisions"].pop("pretrained_backbone_path")
    write_yaml(base_recipe, base_payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 2
    assert "base_finetune.pretrained_backbone_path" in result.stdout
    assert not (output_dir / "run_all.sh").exists()


def test_hparam_local_ask_user_overrides_base_test_after_fit_decision(tmp_path: Path):
    recipe = write_variant_hparam_recipe(tmp_path)
    payload = yaml.safe_load(recipe.read_text())
    base_recipe = Path(payload["base_recipe"])
    base_payload = yaml.safe_load(base_recipe.read_text())
    base_payload["evaluation_policy"].update({"external_test_locked": False, "test_after_fit": True})
    base_payload["decisions"].update(
        {
            "external_test_locked": {"value": False, "source": "explicit_recipe"},
            "test_after_fit": {"value": True, "source": "explicit_recipe"},
        }
    )
    write_yaml(base_recipe, base_payload)
    payload["evaluation_policy"].pop("test_after_fit")
    payload["evaluation_policy"].update(
        {
            "external_test_locked": False,
            "final_test_unlocked": True,
            "require_manual_unlock_for_final_test": False,
        }
    )
    payload["decisions"].update(
        {
            "external_test_locked": {"value": False, "source": "explicit_recipe"},
            "final_eval_unlock": {"value": True, "source": "explicit_recipe"},
            "test_after_fit": {"value": "ASK_USER", "source": "unresolved"},
        }
    )
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 2
    assert "base_finetune.test_after_fit" in result.stdout
    assert not (output_dir / "plan.json").exists()
    assert not (output_dir / "runs").exists()


@pytest.mark.parametrize("variant", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_hparam_joint_schedulers_freeze_and_render_conditional_runtime(tmp_path: Path, variant: str):
    recipe = write_variant_hparam_recipe(tmp_path, variant=variant)
    payload = yaml.safe_load(recipe.read_text())
    base_path = Path(payload["base_recipe"])
    base = yaml.safe_load(base_path.read_text())
    base["runtime"].update({"lr_scheduler": "wsd", "lr_decay_ratio": 0.2, "warmup_steps": 7})
    write_yaml(base_path, base)
    rows = [
        {
            "runtime.lr_scheduler": scheduler,
            "runtime.lr_decay_shape": shape,
            "runtime.lr_decay_floor": floor,
            "runtime.lr_decay_ratio": ratio,
            "runtime.lr_plateau_factor": factor,
            "runtime.lr_plateau_patience": patience,
            "runtime.warmup_steps": warmup,
        }
        for scheduler, shape, floor, ratio, factor, patience, warmup in [
            ("decay", "linear", 0.2, None, None, None, 0),
            ("wsd", "cosine", 0.3, 0.29, None, None, 0),
            ("plateau", "cosine", 0.25, None, 0.5, 2, None),
        ]
    ]
    payload["search"] = {"method": "grid", "max_runs": 3, "configurations": rows}
    write_yaml(recipe, payload)
    output_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode == 0, result.stderr or result.stdout
    runs = json.loads((output_dir / "plan.json").read_text())["runs"]
    assert len(runs) == 3
    for run, expected in zip(runs, rows):
        script = Path(run["script"]).read_text()
        assert f"python -m {variant}.finetune" in script
        for field, value in expected.items():
            assert run[field] == value
            flag = "--" + field.removeprefix("runtime.").replace("_", "-")
            if value is None:
                assert flag not in script
            else:
                assert f"{flag} {value}" in script


@pytest.mark.parametrize("variant", ["sleep2vec", "sleep2vec2", "sleep2expert"])
@pytest.mark.parametrize("task", ["finetune", "hparam_tune"])
@pytest.mark.parametrize(
    "runtime,message",
    [
        ({"lr_scheduler": "wsd"}, "lr_decay_ratio"),
        ({"lr_scheduler": "plateau", "warmup_steps": 0}, "warmup_steps"),
        ({"lr_scheduler": "decay", "lr_plateau_factor": 0.5}, "plateau"),
        ({"lr_scheduler": "decay", "lr_decay_floor": 1.1}, "lr_decay_floor"),
        ({"lr_scheduler": "decay", "lr_decay_floor": True}, "lr_decay_floor"),
        ({"lr_scheduler": "decay", "lr_decay_shape": "exponential"}, "lr_decay_shape"),
        ({"lr_scheduler": "plateau", "lr_plateau_patience": 1.5}, "lr_plateau_patience"),
    ],
)
def test_invalid_managed_scheduler_rejected_before_plan_publication(tmp_path: Path, variant, task, runtime, message):
    if task == "finetune":
        recipe = write_finetune_recipe(tmp_path, variant=variant)
        payload = yaml.safe_load(recipe.read_text())
        payload["runtime"].update(runtime)
    else:
        recipe = write_variant_hparam_recipe(tmp_path, variant=variant)
        payload = yaml.safe_load(recipe.read_text())
        valid_runtime = dict(runtime)
        valid_runtime["lr_scheduler"] = "plateau" if "lr_plateau_factor" in runtime else "decay"
        if "lr_decay_floor" in valid_runtime:
            valid_runtime["lr_decay_floor"] = 0.2
        if "lr_decay_shape" in valid_runtime:
            valid_runtime["lr_decay_shape"] = "cosine"
        if "lr_plateau_patience" in valid_runtime:
            valid_runtime.update(lr_scheduler="plateau", lr_plateau_patience=2)
        payload["search"] = {
            "method": "grid",
            "max_runs": 2,
            "configurations": [
                {f"runtime.{key}": value for key, value in candidate.items()} for candidate in (valid_runtime, runtime)
            ],
        }
    write_yaml(recipe, payload)
    output_dir = tmp_path / "invalid-plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(output_dir))

    assert result.returncode != 0
    assert message in result.stdout + result.stderr
    assert not output_dir.exists()
