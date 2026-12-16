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


def _predictor_recipe(codebook, objective, tmp_path):
    config = REPO_ROOT / f"configs/sleep2world/sleep2world_predictor_{objective}.yaml"
    codebook["task"] = codebook["decisions"]["task"]["value"] = "train_predictor"
    codebook["inputs"]["config"] = codebook["decisions"]["config"]["value"] = str(config)
    if objective != "continuous":
        centers = tmp_path / "frozen codebook.pt"
        centers.write_bytes(b"centers")
        codebook["inputs"]["codebook_path"] = str(centers)
    runtime = codebook["runtime"]
    runtime.pop("device")
    runtime.pop("devices")
    runtime.update(
        epochs=5,
        lr=0.0001,
        warmup_steps=10,
        weight_decay=0.05,
        precision="bf16-mixed",
        wandb_project="unit-predictor",
        wandb_mode="offline",
    )


@pytest.mark.parametrize(
    ("source", "reuse_parts", "objective"),
    [
        ("pretrain_preset_path", False, None),
        ("pretrain_preset_path", True, None),
        ("pretrain_data_index", False, None),
        ("pretrain_data_index", True, None),
        ("features_dir", False, None),
        ("pretrain_data_index", False, "continuous"),
        ("pretrain_preset_path", False, "k256"),
        ("pretrain_preset_path", False, "k1024"),
        ("pretrain_preset_path", False, "ar_k256"),
        ("pretrain_preset_path", False, "ar_k1024"),
    ],
)
def test_doctor_and_plan_freeze_teacher_inputs_and_command(tmp_path, codebook, source, reuse_parts, objective):
    inputs = codebook["inputs"]
    if objective:
        _predictor_recipe(codebook, objective, tmp_path)
        summary = run_cli("config-summary", "--config", inputs["config"], "--json")
        assert summary.returncode == 0, summary.stdout + summary.stderr
        generation = {"mode": "ar", "num_samples": 8} if objective.startswith("ar_") else {"mode": "nar"}
        assert json.loads(summary.stdout)["model"]["generation"] == generation
        if objective in ("k256", "ar_k256"):
            codebook["runtime"]["encoder_batch_size"] = 32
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
    if "codebook_path" in inputs:
        frozen["codebook_path"] = Path(inputs["codebook_path"])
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
    assert argv[:3] == ["python", "-m", "sleep2world." + codebook["task"]]
    expected = {**inputs, **codebook["runtime"], "config": run["config"]}
    assert dict(zip(argv[3::2], argv[4::2], strict=True)) == {
        "--" + key.replace("_", "-"): str(value) for key, value in expected.items()
    }
    assert {s["field"]: (s["path"], s["sha256"]) for s in run["input_snapshots"]} == {
        f"inputs.{key}": (str(path), hashlib.sha256(path.read_bytes()).hexdigest()) for key, path in frozen.items()
    }
    assert not Path(codebook["runtime"]["output_dir"]).exists()


def _assert_predictor_blocked(tmp_path, payload, field):
    recipe = write_yaml(tmp_path / "recipe.yaml", payload)
    plan_dir = tmp_path / "plan"
    for command in [("doctor",), ("plan", "--output-dir", str(plan_dir))]:
        result = run_cli(*command, "--recipe", str(recipe))
        assert result.returncode != 0
        assert field in result.stdout, result.stdout + result.stderr
    assert not (plan_dir / "run.sh").exists()
    assert not (plan_dir / "plan.json").exists()


@pytest.mark.parametrize("size", [0, -8, 12, 8.0, True])
def test_predictor_rejects_invalid_frozen_encoder_batch(tmp_path, codebook, size):
    _predictor_recipe(codebook, "ar_k256", tmp_path)
    codebook["runtime"]["encoder_batch_size"] = size
    _assert_predictor_blocked(tmp_path, codebook, "runtime.encoder_batch_size")


@pytest.mark.parametrize(
    ("objective", "generation", "field"),
    [
        ("continuous", None, "model.generation.mode"),
        ("k256", {}, "model.generation.mode"),
        ("k256", {"mode": "auto"}, "model.generation.mode"),
        ("k256", {"mode": "nar", "num_samples": 8}, "model.generation.num_samples"),
        ("k256", {"mode": "ar"}, "model.generation.num_samples"),
        ("k256", {"mode": "ar", "num_samples": 0}, "model.generation.num_samples"),
        ("k256", {"mode": "ar", "num_samples": True}, "model.generation.num_samples"),
        ("continuous", {"mode": "ar", "num_samples": 8}, "loss.name=codebook"),
        ("k256", {"mode": "ar", "num_samples": 8, "samples": 2}, "model.generation.samples"),
    ],
)
def test_predictor_consultation_requires_explicit_generation(tmp_path, codebook, objective, generation, field):
    _predictor_recipe(codebook, objective, tmp_path)
    config = yaml.safe_load(Path(codebook["inputs"]["config"]).read_text())
    if generation is None:
        config["model"].pop("generation")
    else:
        config["model"]["generation"] = generation
    path = write_yaml(tmp_path / "bad_generation.yaml", config)
    codebook["inputs"]["config"] = codebook["decisions"]["config"]["value"] = str(path)
    _assert_predictor_blocked(tmp_path, codebook, field)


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


@pytest.mark.parametrize(
    ("invalid", "field"),
    [
        ("missing_centers", "codebook_path"),
        ("extra_centers", "codebook_path"),
        ("nonexistent_file", "codebook_path"),
        ("missing_epochs", "runtime.epochs"),
        ("missing_batch_size", "runtime.batch_size"),
        ("missing_lr", "runtime.lr"),
        ("missing_source", "exactly one"),
        ("train_only_index", "train and val"),
        ("multiple_devices", "devices"),
        ("wrong_config", "config"),
        ("wrong_loss", "loss.name"),
    ],
)
def test_predictor_plan_fails_before_publication(tmp_path, codebook, invalid, field):
    _predictor_recipe(codebook, "continuous" if invalid == "extra_centers" else "k256", tmp_path)
    inputs = codebook["inputs"]
    if invalid == "missing_centers":
        inputs.pop("codebook_path")
    elif invalid == "extra_centers":
        inputs["codebook_path"] = inputs["pretrained_backbone_path"]
    elif invalid == "nonexistent_file":
        Path(inputs["codebook_path"]).unlink()
    elif invalid == "missing_source":
        inputs.pop("pretrain_preset_path")
    elif invalid == "train_only_index":
        inputs.pop("pretrain_preset_path")
        index = tmp_path / "train.csv"
        index.write_text("path,split,duration\na.npz,train,36000\n")
        inputs["pretrain_data_index"] = str(index)
    elif invalid == "multiple_devices":
        codebook["runtime"]["devices"] = 2
    elif invalid in ("wrong_config", "wrong_loss"):
        config = REPO_ROOT / "configs/sleep2world/sleep2world_large_codebook.yaml"
        if invalid == "wrong_loss":
            cfg = yaml.safe_load(Path(inputs["config"]).read_text())
            cfg["loss"]["name"] = "bad"
            config = write_yaml(tmp_path / "bad_loss.yaml", cfg)
        inputs["config"] = codebook["decisions"]["config"]["value"] = str(config)
    else:
        codebook["runtime"].pop(invalid.removeprefix("missing_"))

    _assert_predictor_blocked(tmp_path, codebook, field)
