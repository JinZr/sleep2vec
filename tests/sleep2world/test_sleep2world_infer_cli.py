from argparse import Namespace
import csv
import json

import numpy as np
import pytest
from torch.utils.data import SequentialSampler

from sleep2world.common import apply_finetune_config
from sleep2world.infer import _build_inference_loader, build_parser, run_inference
from sleep2world.results import save_inference_manifest


def test_inference_cli_options():
    parser = build_parser()
    flags = {flag for action in parser._actions for flag in action.option_strings if flag.startswith("--")}
    assert flags == set("""
        --help --config --ckpt-path --label-name --batch-size --num-workers --devices --accelerator
        --device --lr --weight-decay --eval-split --override-dataset-names --inference-preset-path
        --results-root --precision --avg-ckpts --avg-ckpt-dir --seed --pretrained-backbone-path --wandb
        --wandb-project --wandb-name --wandb-entity --wandb-group --wandb-id --wandb-mode --no-wandb-artifact
        --forecast-window-batch-size --forecast-context-tokens --offline-head
        """.split())
    args = parser.parse_args(["--config", "stage5.yaml", "--label-name", "stage5", "--ckpt-path", "last"])
    assert args.avg_ckpts == 1
    assert args.forecast_window_batch_size == 256
    assert args.eval_split == "test"
    assert args.wandb_project == "sleep2world-infer"
    assert not args.offline_head
    assert not args.wandb


@pytest.mark.parametrize(("override", "expected"), [([], 60), (["--forecast-context-tokens", "45"], 45)])
def test_forecast_manifest_records_effective_context(tmp_path, override, expected):
    args = build_parser().parse_args(
        [
            "--config",
            "configs/sleep2world/sleep2world_large_finetune_forecast_stage5_eeg.yaml",
            "--label-name",
            "stage5",
            "--ckpt-path",
            "last",
            *override,
        ]
    )
    apply_finetune_config(args)
    args.manifest_path = tmp_path / "run_manifest.json"
    save_inference_manifest(args)
    runtime = json.loads(args.manifest_path.read_text())["runtime"]
    assert runtime["forecast_context_tokens"] == expected
    assert "offline_head" not in runtime


def test_inference_context_override_requires_forecast_config():
    args = build_parser().parse_args(
        [
            "--config",
            "configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml",
            "--label-name",
            "stage5",
            "--ckpt-path",
            "last",
            "--forecast-context-tokens",
            "45",
        ]
    )
    with pytest.raises(ValueError, match="forecast"):
        run_inference(args)


@pytest.mark.parametrize("label", ["ahi", "arousal_coarse"])
def test_event_inference_rejects_checkpoint_averaging_before_trainer_setup(label):
    args = build_parser().parse_args(
        [
            "--config",
            f"configs/sleep2world/sleep2world_large_finetune_{label}_ppg.yaml",
            "--ckpt-path",
            "last",
            "--label-name",
            label,
            "--avg-ckpts",
            "2",
        ]
    )
    with pytest.raises(ValueError, match=f"{label}_eval_threshold.*checkpoint-specific"):
        run_inference(args)


def test_inference_on_train_split_keeps_partial_batch_and_overrides_sources(tmp_path):
    index = tmp_path / "index.csv"
    with index.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "duration", "split", "source", "age"])
        for age, site, split in [(29, "clinic-a", "train"), (40, "clinic-b", "train"), (50, "clinic-b", "val")]:
            path = tmp_path / f"{age}.npz"
            np.savez(path, ppg=np.arange(2))
            writer.writerow([str(path), 60, split, site, age])
    args = Namespace(
        seed=42,
        eval_split="train",
        override_dataset_names=["clinic-b"],
        train_dataset_names=["clinic-a"],
        channel_names=["ppg"],
        channel_input_dims={"ppg": 1},
        channel_aliases={},
        input_channels=["ppg"],
        label_name="age",
        is_seq=False,
        is_classification=False,
        max_tokens=8,
        finetune_data_index=index,
        finetune_preset_path=None,
        batch_size=2,
        num_workers=0,
    )
    loader = _build_inference_loader(args)
    assert isinstance(loader.sampler, SequentialSampler)
    (batch,) = loader
    assert batch["path"] == [str(tmp_path / "40.npz")]
    assert batch["labels"].tolist() == [40.0]


@pytest.mark.parametrize(
    ("preset", "option", "value", "message"),
    [
        ("stage5_ppg", None, None, "config.*infill.*forecast"),
        ("forecast_stage5_eeg", "--avg-ckpts", "2", "--avg-ckpts 1"),
        ("forecast_stage5_eeg", "--ckpt-path", "last", "checkpoint file"),
        ("infill_age_ppg", "--ckpt-path", "directory", "checkpoint file"),
        ("forecast_stage5_eeg", None, None, "--pretrained-backbone-path"),
        ("infill_age_ppg", None, None, "--pretrained-backbone-path"),
    ],
)
def test_offline_head_checks_inputs_before_building_loader(tmp_path, preset, option, value, message):
    checkpoint = tmp_path / "offline.ckpt"
    checkpoint.touch()
    extra = [option, str(tmp_path) if value == "directory" else value] if option else []
    args = build_parser().parse_args(
        [
            "--offline-head",
            "--config",
            f"configs/sleep2world/sleep2world_large_finetune_{preset}.yaml",
            "--label-name",
            "age" if preset == "infill_age_ppg" else "stage5",
            "--ckpt-path",
            str(checkpoint),
            *extra,
        ]
    )
    with pytest.raises(ValueError, match=message):
        run_inference(args)
