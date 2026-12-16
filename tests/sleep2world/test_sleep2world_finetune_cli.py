from argparse import Namespace

import pytest

from sleep2world.finetune import build_parser, supervised
from sleep2world.schedulers import validate_finetune_scheduler_args


def test_finetune_cli_options():
    parser = build_parser()
    flags = {flag for action in parser._actions for flag in action.option_strings if flag.startswith("--")}
    assert flags == set("""
        --help --config --epochs --lr --lr-scheduler --lr-decay-ratio --lr-plateau-factor
        --lr-plateau-patience --warmup-steps --lr-decay-floor --lr-decay-shape --weight-decay
        --batch-size --num-workers --patience --gradient-clip-val --accumulate-grad-batches
        --precision --devices --device --label-name --pretrained-backbone-path --ckpt-path
        --version-name --version-prefix --version-tag --results-csv-path --wandb-project
        --wandb-group --wandb-mode --test-after-fit --no-test-after-fit --check-val-every-n-epoch
        --ckpt-every-n-epochs --export-predictions --forecast-train-targets --forecast-window-batch-size
        """.split())
    required = ["--config", "stage5.yaml", "--label-name", "stage5", "--results-csv-path", "results.csv"]
    assert parser.parse_args(required).test_after_fit
    assert parser.parse_args(required).forecast_train_targets == 16
    assert parser.parse_args(required).forecast_window_batch_size == 256
    assert not parser.parse_args([*required, "--no-test-after-fit"]).test_after_fit


@pytest.mark.parametrize(("index", "preset"), [(None, None), ("night_index.csv", "nights.pkl")])
def test_invalid_data_source_fails_before_run_setup(index, preset):
    data = Namespace(finetune_data_index=index, finetune_preset_path=preset)
    with pytest.raises(ValueError, match="exactly one"):
        supervised(Namespace(), Namespace(data=data))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"lr_scheduler": "wsd"}, "WSD requires lr_decay_ratio"),
        ({"lr_scheduler": "decay", "lr_decay_ratio": 0.5}, "only supported by WSD"),
        ({"lr_scheduler": "wsd", "lr_decay_ratio": 0.2, "lr_plateau_factor": 0.5}, "only supported by plateau"),
        ({"lr_scheduler": "plateau", "warmup_steps": 10}, "does not support warmup_steps"),
        ({"lr_scheduler": "plateau", "monitor": "train_loss"}, "requires a validation monitor"),
    ],
)
def test_finetune_scheduler_rejects_incompatible_options(options, message):
    with pytest.raises(ValueError, match=message):
        validate_finetune_scheduler_args(Namespace(**options))
