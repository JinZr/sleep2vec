import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from sleep2world.results import _resolve_checkpoint_info, save_result_csv, save_training_run_manifest


def test_result_rows_and_run_manifest_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    args = SimpleNamespace(
        config=Path("configs/stage5.yaml"),
        version="001",
        label_name="stage5",
        channel_names=["heartbeat", "ppg"],
        input_channels=["ppg"],
        finetune_preset_path=Path("nights.pkl"),
        ckpt_path="best",
        test_after_fit=True,
        batch_size=8,
        lr=0.001,
    )
    csv_path = tmp_path / "results.csv"
    save_result_csv({"test_loss": 0.75}, str(csv_path), args)
    args.version = "002"
    metrics = {"test_loss": 0.5, "test_accuracy": 0.875}
    save_result_csv(metrics, str(csv_path), args)
    with csv_path.open(newline="") as stream:
        old, new = csv.DictReader(stream)
    assert old["experiment_version"] == "001" and old["test_accuracy"] == ""
    assert new == {
        "experiment_version": "002",
        "result_source": "finetune",
        "config_path": "configs/stage5.yaml",
        "label_name": "stage5",
        "eval_split": "",
        "ckpt_path": "best",
        "lr": "0.001",
        "batch_size": "8",
        "channel_names": "ppg",
        "preset_path": "nights.pkl",
        "test_loss": "0.5",
        "test_accuracy": "0.875",
    }
    manifest = tmp_path / "run_manifest.json"
    best = tmp_path / "best.ckpt"
    save_training_run_manifest(
        args,
        manifest_path=manifest,
        status="completed",
        monitor="val_accuracy",
        monitor_mode="max",
        best_model_path=best,
        best_model_score=torch.tensor(0.75),
        last_checkpoint_path=tmp_path / "last.ckpt",
        results_csv_path=csv_path,
        metrics=metrics,
    )
    run = json.loads(manifest.read_text())
    assert run["kind"] == "sleep2world_finetune_run" and run["status"] == "completed"
    assert run["version"] == new["experiment_version"] and run["config_path"] == new["config_path"]
    assert (run["monitor"], run["monitor_mode"]) == ("val_accuracy", "max")
    assert run["best_model_path"] == str(best) and run["best_model_score"] == 0.75
    assert run["last_checkpoint_path"] == str(tmp_path / "last.ckpt")
    assert run["results_csv_path"] == str(csv_path) and run["metrics"] == metrics
    assert (
        run["config_copy_path"] == "log-finetune/002/config.yaml"
        and run["cli_args_path"] == "log-finetune/002/cli_args.yaml"
    )
    assert run["test_after_fit"] is True and run["git"]["available"]


def test_checkpoint_info_reads_evaluated_weights_and_filename_fallback(tmp_path):
    best = tmp_path / "best-epoch=02-step=54.ckpt"
    args = SimpleNamespace(ckpt_path="best", ckpt_resolved_path=best)
    info = _resolve_checkpoint_info(args)
    assert info["ckpt_input"] == "best" and info["ckpt_resolved_path"] == str(best)
    assert (info["ckpt_epoch"], info["ckpt_step"], info["ckpt_tag"]) == (2, 54, "epoch02_step54")
    torch.save({"epoch": 3, "global_step": 100}, best)
    info = _resolve_checkpoint_info(args)
    assert (info["ckpt_epoch"], info["ckpt_step"], info["ckpt_tag"]) == (3, 100, "epoch03_step100")
