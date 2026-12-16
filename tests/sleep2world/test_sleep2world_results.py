import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from sleep2world.checkpoints import average_checkpoints, select_checkpoints
from sleep2world.results import (
    _resolve_checkpoint_info,
    prepare_inference_result_paths,
    save_inference_manifest,
    save_prediction_csv,
    save_result_csv,
    save_training_run_manifest,
)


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
        prediction_csv_path=tmp_path / "predictions.csv",
        metrics=metrics,
    )
    run = json.loads(manifest.read_text())
    assert run["kind"] == "sleep2world_finetune_run" and run["status"] == "completed"
    assert run["version"] == new["experiment_version"] and run["config_path"] == new["config_path"]
    assert (run["monitor"], run["monitor_mode"]) == ("val_accuracy", "max")
    assert run["best_model_path"] == str(best) and run["best_model_score"] == 0.75
    assert run["last_checkpoint_path"] == str(tmp_path / "last.ckpt")
    assert run["prediction_csv_path"] == str(tmp_path / "predictions.csv")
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


@pytest.mark.parametrize("entrypoint", ["infer", "finetune"])
@pytest.mark.parametrize("readout", ["all", "last"])
def test_lead_metrics_csv_and_manifest(tmp_path, monkeypatch, entrypoint, readout):
    from sleep2world import finetune, infer
    from sleep2world.common import apply_finetune_config

    config = yaml.safe_load(Path("configs/sleep2world/sleep2world_large_finetune_forecast_stage5_eeg.yaml").read_text())
    config["model"]["forecast"].update(lead_tokens=2, readout=readout)
    config["data"]["finetune_data_index"] = "synthetic.csv"
    config_path = tmp_path / "forecast.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RANK", "0")
    cli = ["--config", str(config_path), "--label-name", "stage5", "--ckpt-path", "best"]
    rows = [{"lead_tokens": 1, "accuracy": 0.75}, {"lead_tokens": 2, "accuracy": 0.5}]
    model = SimpleNamespace(lead_metric_rows=rows, prediction_rows=[])
    trainer = SimpleNamespace(ckpt_path="epoch=2-step=30.ckpt", test=lambda **kwargs: [{"test_accuracy": 0.5}])
    module = infer if entrypoint == "infer" else finetune
    monkeypatch.setattr(module.pl, "Trainer", lambda **kwargs: trainer)
    monkeypatch.setattr(module, "Sleep2worldFinetuning", lambda *args: model)
    if entrypoint == "infer":
        monkeypatch.setattr(module, "_build_inference_loader", lambda args: [])
        args = infer.build_parser().parse_args([*cli, "--accelerator", "cpu", "--results-root", str(tmp_path)])
        infer.run_inference(args)
        paths = json.loads(args.manifest_path.read_text())["paths"]
        expected = args.run_dir / "lead_metrics__stage5__test__epoch02_step30.csv"
    else:
        monkeypatch.setattr(module, "build_finetune_dataloaders", lambda **kwargs: ([], [], []))
        monkeypatch.setattr(module, "WandbLogger", lambda **kwargs: None)
        monkeypatch.setattr(module.pl, "seed_everything", lambda *args: None)
        monkeypatch.setattr(module.torch, "set_float32_matmul_precision", lambda *args: None)
        args = finetune.build_parser().parse_args(
            [*cli, "--devices", "0", "--epochs", "0", "--results-csv-path", "r.csv"]
        )
        args.version = "test"
        bundle, _ = apply_finetune_config(args)
        finetune.supervised(args, bundle)
        run_dir = Path("log-finetune/test")
        paths = json.loads((run_dir / "run_manifest.json").read_text())
        expected = run_dir / "lead_metrics.csv"
    if readout == "all":
        assert Path(paths["lead_metrics_csv_path"]) == expected
        with expected.open(newline="") as stream:
            assert list(csv.DictReader(stream)) == [{k: str(v) for k, v in row.items()} for row in rows]
    else:
        assert "lead_metrics_csv_path" not in paths
        assert not expected.exists()


def test_periodic_selection_and_checkpoint_average(tmp_path):
    periodic = []
    for epoch, values in [(9, [1.0, 6.0]), (10, [2.0, 3.0]), (11, [6.0, 9.0])]:
        path = tmp_path / f"epoch={epoch:02d}-step={epoch * 5}.ckpt"
        torch.save({"state_dict": {"weight": torch.tensor(values), "count": torch.tensor(epoch)}}, path)
        periodic.append(path)
    for extra in ["best.ckpt", "last.ckpt", "best-epoch=11.ckpt", "epoch=12.ckpt"]:
        (tmp_path / extra).touch()
    selected = select_checkpoints(tmp_path, end_ckpt=tmp_path / "best-epoch=11.ckpt", num_ckpts=3)
    assert selected == periodic
    state = average_checkpoints(selected)
    torch.testing.assert_close(state["weight"], torch.tensor([3.0, 6.0]))
    torch.testing.assert_close(state["count"], torch.tensor(10))


def test_averaging_channel_embeddings_requires_a_validator(tmp_path):
    path = tmp_path / "epoch=01.ckpt"
    torch.save(
        {
            "state_dict": {"model.backbone.fusion.channel_embedding.weight": torch.ones(2, 4)},
            "model_config": {"channels": [{"name": "breath"}, {"name": "heartbeat"}]},
        },
        path,
    )
    with pytest.raises(ValueError, match="channel-order validator"):
        average_checkpoints([path])


def test_inference_run_paths_csv_and_manifest_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    args = SimpleNamespace(
        version="012",
        config="stage5.yaml",
        label_name="stage5",
        is_seq=True,
        is_classification=True,
        eval_split="test",
        ckpt_path="last",
        input_channels=["ppg"],
        inference_preset_path="holdout.pkl",
        finetune_preset_path="train.pkl",
        avg_ckpts=3,
    )
    checkpoints = [tmp_path / f"epoch={epoch:02d}-step={epoch * 5}.ckpt" for epoch in (9, 10, 11)]
    timestamp = "20260101T000000Z"
    prepare_inference_result_paths(args, root=tmp_path, checkpoint_paths=checkpoints, timestamp=timestamp)
    assert args.prediction_run_id.startswith(f"{timestamp}__sleep2world__012__stage5__test__avg3_epoch09-11__")
    run_dir = tmp_path / "sleep2world" / "stage5" / args.prediction_run_id
    assert args.run_dir == run_dir
    assert args.inference_metrics_csv_path == run_dir / "metrics__stage5__test__avg3_epoch09-11.csv"
    assert args.inference_prediction_csv_path == run_dir / "predictions__stage5__test__avg3_epoch09-11.csv"
    assert args.manifest_path == run_dir / "run_manifest.json"

    metrics = {"test_accuracy": 0.5}
    save_result_csv(metrics, str(args.inference_metrics_csv_path), args)
    save_result_csv(metrics, str(args.inference_overview_csv_path), args)
    assert args.inference_metrics_csv_path.read_bytes() == (tmp_path / "overview.csv").read_bytes()
    with args.inference_metrics_csv_path.open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert row["prediction_run_id"] == args.prediction_run_id
    assert row["result_source"] == "infer" and row["experiment_version"] == "012"
    assert row["channel_names"] == "ppg" and row["preset_path"] == "holdout.pkl"
    assert row["test_accuracy"] == "0.5"
    save_prediction_csv(
        [
            {
                "path": "night.npz",
                "groundtruth": [0, 1],
                "prediction": [0, 0],
                "prob_1": [0.2, 0.4],
                "prob_0": [0.8, 0.6],
            }
        ],
        str(args.inference_prediction_csv_path),
        args,
    )
    with args.inference_prediction_csv_path.open(newline="") as stream:
        (prediction,) = csv.DictReader(stream)
    assert prediction["prediction_run_id"] == args.prediction_run_id
    assert json.loads(prediction["groundtruth"]) == [0, 1] and json.loads(prediction["prob_0"]) == [0.8, 0.6]
    assert list(prediction).index("prob_0") < list(prediction).index("prob_1")
    save_inference_manifest(args, metrics, prediction_row_count=1)
    run = json.loads(args.manifest_path.read_text())
    assert run["kind"] == "sleep2world_inference_run" and run["prediction_run_id"] == args.prediction_run_id
    assert run["namespace"] == "sleep2world" and run["task_family"] == "sequence_classification"
    assert run["paths"] == {
        "run_dir": str(run_dir),
        "overview_csv_path": str(tmp_path / "overview.csv"),
        "metrics_csv_path": str(args.inference_metrics_csv_path),
        "prediction_csv_path": str(args.inference_prediction_csv_path),
        "manifest_path": str(args.manifest_path),
    }
    assert run["checkpoint"] == {
        "input": "last",
        "resolved_path": ",".join(map(str, checkpoints)),
        "paths": list(map(str, checkpoints)),
        "epoch": 11,
        "step": 55,
        "tag": "avg3_epoch09-11",
        "avg_ckpts": 3,
    }
    assert run["runtime"]["inference_preset_path"] == "holdout.pkl"
    assert run["metrics"] == metrics and run["prediction_row_count"] == 1
