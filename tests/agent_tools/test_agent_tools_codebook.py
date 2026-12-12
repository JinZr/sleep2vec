import hashlib
import json
from pathlib import Path
import shlex

from agent_tool_test_helpers import run_cli, write_yaml
import pytest
import yaml

from agent_tools.models import REPO_ROOT


@pytest.fixture
def codebook(tmp_path):
    checkpoint = tmp_path / "ema teacher.ckpt"
    checkpoint.write_bytes(b"frozen teacher")
    preset = tmp_path / "whole nights.pickle"
    preset.write_bytes(b"train and val")
    config = REPO_ROOT / "configs/sleep2world/sleep2world_large_codebook.yaml"
    decisions = {"task": "build_codebook", "config": str(config), "pretrained_backbone_path": str(checkpoint)}
    return {
        "name": "unit-codebook",
        "task": "build_codebook",
        "variant": "sleep2world",
        "inputs": {
            "config": str(config),
            "pretrained_backbone_path": str(checkpoint),
            "pretrain_preset_path": str(preset),
        },
        "runtime": {
            "seed": 12345,
            "device": "cuda",
            "devices": 4,
            "batch_size": 8,
            "num_workers": 4,
            "output_dir": str(tmp_path / "fitted books"),
        },
        "decisions": {k: {"value": v, "source": "explicit_recipe"} for k, v in decisions.items()},
    }


@pytest.mark.parametrize(
    ("source", "reuse_parts"),
    [
        ("pretrain_preset_path", False),
        ("pretrain_preset_path", True),
        ("pretrain_data_index", False),
        ("pretrain_data_index", True),
        ("features_dir", False),
    ],
)
def test_codebook_doctor_and_plan_freeze_one_shared_build(tmp_path, codebook, source, reuse_parts):
    inputs = codebook["inputs"]
    source_file = Path(inputs.pop("pretrain_preset_path"))
    if source == "pretrain_data_index":
        source_file = tmp_path / "index.csv"
        source_file.write_text("path,split,duration\na.npz,train,120\nb.npz,val,90\n")
    elif source == "features_dir":
        source_file = tmp_path / "extracted features" / "manifest.json"
        source_file.parent.mkdir()
        source_file.write_text("{}")
        codebook["runtime"].update(device="cpu", devices=1)
    inputs[source] = str(source_file.parent if source == "features_dir" else source_file)
    frozen = {source: source_file, "pretrained_backbone_path": Path(inputs["pretrained_backbone_path"])}
    if reuse_parts:
        progress = tmp_path / "previous features" / "progress.json"
        progress.parent.mkdir()
        progress.write_text('{"parts": []}')
        inputs["reuse_parts_from"] = str(progress.parent)
        frozen["reuse_parts_from"] = progress
    recipe = write_yaml(tmp_path / "recipe.yaml", codebook)
    plan_dir = tmp_path / "plan"

    doctor = run_cli("doctor", "--recipe", str(recipe))
    assert doctor.returncode == 0, doctor.stdout + doctor.stderr
    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(plan_dir))
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads((plan_dir / "plan.json").read_text())
    (run,) = plan["runs"]
    (command,) = plan["commands"]
    assert command in Path(run["script"]).read_text()
    assert Path(run["config"]).read_bytes() == Path(inputs["config"]).read_bytes()
    argv = shlex.split(command)
    assert argv[:3] == ["python", "-m", "sleep2world.build_codebook"]
    expected = {**inputs, **codebook["runtime"], "config": run["config"]}
    assert dict(zip(argv[3::2], argv[4::2], strict=True)) == {
        "--" + key.replace("_", "-"): str(value) for key, value in expected.items()
    }
    assert {s["field"]: (s["path"], s["sha256"]) for s in run["input_snapshots"]} == {
        f"inputs.{key}": (str(path), hashlib.sha256(path.read_bytes()).hexdigest()) for key, path in frozen.items()
    }
    assert not Path(codebook["runtime"]["output_dir"]).exists()


@pytest.mark.parametrize(
    ("invalid", "field"),
    [
        ("missing_source", "exactly one"),
        ("two_sources", "exactly one"),
        ("test_only_index", "train and val"),
        ("indexed_gpu_with_shards", "runtime.device"),
        ("missing_manifest", "features_dir"),
        ("missing_progress", "reuse_parts_from"),
        ("parts_only", "exactly one"),
        ("parts_and_features", "reuse_parts_from"),
        ("refit_with_shards", "runtime.devices"),
        ("missing_seed", "runtime.seed"),
        ("missing_checkpoint", "pretrained_backbone_path"),
        ("wrong_config", "config"),
        ("missing_token_budget", "tokens_per_night"),
        ("occupied_output", "output_artifacts"),
    ],
)
def test_codebook_blocks_invalid_build_before_rendering(tmp_path, codebook, invalid, field):
    inputs = codebook["inputs"]
    if invalid == "missing_source":
        inputs.pop("pretrain_preset_path")
    elif invalid == "two_sources":
        inputs["pretrain_data_index"] = inputs["pretrain_preset_path"]
    elif invalid == "test_only_index":
        inputs.pop("pretrain_preset_path")
        index = tmp_path / "test.csv"
        index.write_text("path,split,duration\na.npz,test,120\n")
        inputs["pretrain_data_index"] = str(index)
    elif invalid == "indexed_gpu_with_shards":
        codebook["runtime"]["device"] = "cuda:4"
    elif invalid == "missing_progress":
        inputs["reuse_parts_from"] = str(tmp_path)
    elif invalid in ("parts_only", "parts_and_features"):
        inputs.pop("pretrain_preset_path")
        inputs["reuse_parts_from"] = str(tmp_path)
        (tmp_path / "progress.json").write_text("{}")
        if invalid == "parts_and_features":
            codebook["runtime"]["devices"] = 1
            complete = tmp_path / "complete"
            complete.mkdir()
            inputs["features_dir"] = str(complete)
            (complete / "manifest.json").write_text("{}")
    elif invalid in ("missing_manifest", "refit_with_shards"):
        inputs.pop("pretrain_preset_path")
        inputs["features_dir"] = str(tmp_path)
        if invalid == "missing_manifest":
            codebook["runtime"]["devices"] = 1
        else:
            (tmp_path / "manifest.json").write_text("{}")
    elif invalid == "missing_seed":
        codebook["runtime"].pop("seed")
    elif invalid == "missing_checkpoint":
        Path(inputs["pretrained_backbone_path"]).unlink()
    elif invalid in ("wrong_config", "missing_token_budget"):
        config = REPO_ROOT / "configs/sleep2world/sleep2world_large_pretrain.yaml"
        if invalid == "missing_token_budget":
            cfg = yaml.safe_load(Path(inputs["config"]).read_text())
            cfg["codebook"].pop("tokens_per_night")
            config = write_yaml(tmp_path / "no_budget.yaml", cfg)
        inputs["config"] = str(config)
        codebook["decisions"]["config"]["value"] = inputs["config"]
    elif invalid == "occupied_output":
        output = Path(codebook["runtime"]["output_dir"])
        output.mkdir()
        (output / "success.json").write_text("{}")
    recipe = write_yaml(tmp_path / "recipe.yaml", codebook)
    plan_dir = tmp_path / "plan"

    result = run_cli("plan", "--recipe", str(recipe), "--output-dir", str(plan_dir))
    assert result.returncode != 0
    assert field in result.stdout, result.stdout + result.stderr
    assert not (plan_dir / "run.sh").exists()
    assert not (plan_dir / "plan.json").exists()
