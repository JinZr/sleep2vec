from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import yaml

from sleep2world import adapt, pretrain


@pytest.fixture
def pretrain_run(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_pretrain.yaml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RANK", "0")
    args = Namespace(
        config=config,
        version_name="example",
        exp_info="",
        ckpt_path=None,
        pretrain_data_index="index.csv",
        pretrain_preset_path=None,
        batch_size=1,
        num_workers=0,
        val_num_workers=0,
    )
    run_dir = Path("log-pretrain/example-roformer-unsupervised")
    loader = Mock(side_effect=RuntimeError("reached data scan"))
    monkeypatch.setattr(pretrain.pl, "seed_everything", Mock())
    monkeypatch.setattr(pretrain.torch, "set_float32_matmul_precision", Mock())
    monkeypatch.setattr(pretrain, "build_pretrain_dataloaders", loader)
    return args, run_dir, loader


def test_fresh_pretraining_rejects_nonempty_run_before_data_scan(pretrain_run):
    args, run_dir, loader = pretrain_run
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    checkpoint = checkpoints / "previous.ckpt"
    checkpoint.write_bytes(b"previous run")
    with pytest.raises(FileExistsError, match="already contains files") as error:
        pretrain.sleep2world_pretrain(args)
    for part in (str(run_dir), "--version-name", "--exp-info", "--ckpt-path"):
        assert part in str(error.value)
    loader.assert_not_called()
    assert checkpoint.read_bytes() == b"previous run"
    assert list(run_dir.iterdir()) == [checkpoints]


@pytest.mark.parametrize("case", ["missing", "empty", "child_rank", "resume"])
def test_pretraining_allows_data_scan(pretrain_run, monkeypatch, case):
    args, run_dir, loader = pretrain_run
    if case != "missing":
        run_dir.mkdir(parents=True)
    if case == "empty":
        (run_dir / "checkpoints").mkdir()
    if case == "child_rank":
        (run_dir / "config.yaml").write_text("written by rank zero")
        monkeypatch.setenv("RANK", "1")
    if case == "resume":
        args.ckpt_path = run_dir / "checkpoints/epoch=1.ckpt"
        args.ckpt_path.parent.mkdir()
        args.ckpt_path.touch()
    with pytest.raises(RuntimeError, match="reached data scan"):
        pretrain.sleep2world_pretrain(args)
    loader.assert_called_once()


def test_pretrain_passes_event_probes_to_loaders(pretrain_run, tmp_path):
    args, _, loader = pretrain_run
    raw = yaml.safe_load(args.config.read_text())
    raw["probe"] = {"teacher": {"tasks": ["stage5", "arousal_coarse", "ah_event"], "chunk_tokens": 1}}
    args.config = tmp_path / "events.yaml"
    args.config.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match="reached data scan"):
        pretrain.sleep2world_pretrain(args)
    assert loader.call_args.kwargs["probe_label_name"] == "stage5"
    assert loader.call_args.kwargs["probe_events"] == ["arousal_coarse", "ah_event"]


@pytest.mark.parametrize(
    ("teacher", "predictor", "stage", "events"),
    [
        ([], ["stage_transition"], "stage5", []),
        ([], ["respiratory_onset", "respiratory_duration", "respiratory_burden"], None, ["ah_event"]),
        (["arousal_coarse"], ["respiratory_onset"], None, ["arousal_coarse", "ah_event"]),
        (["stage3", "ah_event"], ["stage_transition", "respiratory_burden"], "stage5", ["ah_event"]),
    ],
)
def test_pretrain_loads_only_the_union_of_selected_probe_labels(
    pretrain_run, tmp_path, teacher, predictor, stage, events
):
    args, _, loader = pretrain_run
    raw = yaml.safe_load(args.config.with_name("sleep2world_cross_modal_pretrain.yaml").read_text())
    if teacher:
        raw["probe"]["teacher"]["tasks"] = teacher
    else:
        del raw["probe"]["teacher"]
    raw["probe"]["predictor"]["tasks"] = predictor
    args.config = tmp_path / "clinical.yaml"
    args.config.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match="reached data scan"):
        pretrain.sleep2world_pretrain(args)
    assert loader.call_args.kwargs["probe_label_name"] == stage
    assert loader.call_args.kwargs["probe_events"] == events


@pytest.fixture
def adapt_run(pretrain_run, monkeypatch, tmp_path):
    pretrain_args, _, loader = pretrain_run
    raw = yaml.safe_load(pretrain_args.config.read_text())
    raw["adapt"] = {"new_channels": ["heartbeat", "ppg"]}
    raw["data"]["views"]["channel_groups"] = {"mixed": ["ppg", "breath"]}
    config = tmp_path / "adapt.yaml"
    config.write_text(yaml.safe_dump(raw))
    args = adapt.build_parser(adapt=True).parse_args(
        [
            "--config",
            str(config),
            "--version-name",
            "example",
            "--pretrain-data-index",
            "index.csv",
            "--pretrained-backbone-path",
            "base.ckpt",
        ]
    )
    model = Mock()
    monkeypatch.setattr(pretrain, "Sleep2worldAdaptation", Mock(return_value=model))
    init = Mock()
    monkeypatch.setattr(pretrain, "load_adapt_init_weights", init)
    return args, model, init, loader


def test_adapt_parser_has_pretrain_flags_and_explains_fresh_and_resume():
    parser = adapt.build_parser(adapt=True)
    assert set(parser._option_string_actions) == set(pretrain.build_parser()._option_string_actions)
    help_text = " ".join(parser.format_help().split())
    assert "adapt.new_channels" in help_text
    assert "fresh adaptation" in help_text and "--ckpt-path to resume" in help_text


@pytest.mark.parametrize("adapting", [False, True], ids=["pretrain", "adapt"])
def test_pretrain_and_adapt_reject_patience(adapting, capsys):
    parser = pretrain.build_parser(adapt=adapting)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(
            [
                "--version-name",
                "test",
                "--config",
                "config.yaml",
                "--pretrain-data-index",
                "index.csv",
                "--patience",
                "3",
            ]
        )
    assert exc.value.code == 2
    assert "unrecognized arguments: --patience 3" in capsys.readouterr().err


def test_shared_trainer_keeps_every_validation_epoch_checkpoint(adapt_run, monkeypatch):
    args, _, _, loader = adapt_run
    loader.side_effect = None
    loader.return_value = ([], [])
    monkeypatch.setattr(pretrain, "WandbLogger", Mock())
    trainer = Mock()
    monkeypatch.setattr(pretrain.pl, "Trainer", trainer)
    adapt.sleep2world_adapt(args)

    callbacks = trainer.call_args.kwargs["callbacks"]
    assert not any(isinstance(callback, EarlyStopping) for callback in callbacks)
    (checkpoint,) = [callback for callback in callbacks if isinstance(callback, ModelCheckpoint)]
    assert checkpoint.monitor is None
    assert checkpoint.save_top_k == -1
    assert checkpoint._save_on_train_epoch_end is False
    assert checkpoint.every_n_epochs == 1
    assert checkpoint.filename == "epoch={epoch}-step={step}"
    assert trainer.call_args.kwargs["max_epochs"] == args.epochs


def test_adaptation_default_preflight_and_ungrouped_warning(adapt_run, caplog):
    args, model, init, loader = adapt_run
    assert (args.precision, args.strategy) == ("bf16", "ddp")
    with pytest.raises(RuntimeError, match="reached data scan"):
        adapt.sleep2world_adapt(args)
    init.assert_called_once()
    model.model_averager.sync_from_student.assert_called_once_with()
    assert loader.call_args.kwargs["new_channels"] == ["heartbeat", "ppg"]
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("channel_groups" in w and "heartbeat" in w and "ppg" not in w for w in warnings)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("strategy", "deepspeed", "deepspeed"),
        ("precision", "16-true", "16-true"),
        ("precision", "bf16-true", "bf16-true"),
        ("precision", "transformer-engine", "transformer-engine"),
        ("pretrained_backbone_path", None, "--pretrained-backbone-path"),
    ],
)
def test_adaptation_rejects_invalid_fresh_run_before_scan(adapt_run, field, value, error):
    args, _, init, loader = adapt_run
    setattr(args, field, value)
    with pytest.raises(ValueError, match=error):
        adapt.sleep2world_adapt(args)
    init.assert_not_called()
    loader.assert_not_called()


def test_adaptation_rejects_used_run_directory_before_init_or_scan(adapt_run):
    args, _, init, loader = adapt_run
    checkpoint = Path("log-adapt/example-roformer-adapt/checkpoints/epoch=2.ckpt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"previous run")
    with pytest.raises(FileExistsError, match="log-adapt.*already contains files"):
        adapt.sleep2world_adapt(args)
    assert checkpoint.read_bytes() == b"previous run"
    init.assert_not_called()
    loader.assert_not_called()


def test_wandb_hides_details_without_filtering_metric_history():
    run = Mock()
    logger = pretrain.PretrainWandbLogger(experiment=run)
    overview = {
        "train_loss",
        "val_future_loss",
        "val_masked_loss",
        "val_waveform_loss",
        "train_grad_norm_waveform",
        "val_self_pred_loss",
        "val_cross_pred_loss",
        "val_pred_skill",
        "val_teacher_sigma_mean",
        "val_contrastive_acc",
        "breath/val_probe_stage5_macro_f1",
        "heartbeat/val_probe_ah_event_chunk1_auprc",
        "lr-AdamW/pg1",
    }
    details = {
        "val_pair_acc/breath__heartbeat",
        "train_pred_loss_h60",
        "val_persist_loss_h20",
        "val_probe_stage5_forecast_lead4_macro_f1",
        "breath/val_probe_stage5_accuracy",
        "heartbeat/val_probe_ah_event_auroc",
        "heartbeat/train_teacher_chunk1_effective_rank",
        "val_forecast_stage_transition_5min_breath_to_heartbeat_night_auprc",
    }
    metrics = {name: i * 0.01 for i, name in enumerate(sorted(overview | details))}
    metrics["breath/val_probe_event_timeline"] = [Mock()]
    metrics["val_forecast_stage_transition"] = [Mock()]
    sections = {
        "train_grad_norm_waveform": "Gradients/train_grad_norm_waveform",
        "val_pred_skill": "Predictor/val_pred_skill",
        "val_teacher_sigma_mean": "Teacher/val_teacher_sigma_mean",
        "breath/val_probe_stage5_macro_f1": "Teacher/breath_val_probe_stage5_macro_f1",
        "heartbeat/val_probe_ah_event_chunk1_auprc": "Teacher/heartbeat_val_probe_ah_event_chunk1_auprc",
        "val_probe_stage5_forecast_lead4_macro_f1": "Predictor/val_probe_stage5_forecast_lead4_macro_f1",
        "breath/val_probe_stage5_accuracy": "Teacher/breath_val_probe_stage5_accuracy",
        "heartbeat/val_probe_ah_event_auroc": "Teacher/heartbeat_val_probe_ah_event_auroc",
        "heartbeat/train_teacher_chunk1_effective_rank": "Teacher/heartbeat_train_teacher_chunk1_effective_rank",
        "breath/val_probe_event_timeline": "Teacher/breath_val_probe_event_timeline",
        "val_forecast_stage_transition": "Predictor/val_forecast_stage_transition",
        "val_forecast_stage_transition_5min_breath_to_heartbeat_night_auprc": (
            "Predictor/val_forecast_stage_transition_5min_breath_to_heartbeat_night_auprc"
        ),
    }
    original = metrics.copy()
    expected = {sections.get(key, key): value for key, value in metrics.items()}
    for step in (5, 10):
        logger.log_metrics(metrics, step=step)
        run.log.assert_called_with({**expected, "trainer/global_step": step})
        assert metrics == original
    assert run.define_metric.call_count == len(details)
    assert {call.args[0] for call in run.define_metric.call_args_list} == {sections.get(key, key) for key in details}
    for call in run.define_metric.call_args_list:
        assert call.kwargs == dict(step_metric="trainer/global_step", step_sync=True, hidden=True)


def test_wandb_groups_cls_losses_with_their_images():
    run = Mock()
    logger = pretrain.PretrainWandbLogger(experiment=run, cls_objectives=True)
    for section, objective, image in (
        ("Alignment", "alignment", "cls_alignment"),
        ("SIGReg", "sigreg", "sigreg"),
        ("InfoNCE", "contrastive", "contrastive_acc"),
        ("Waveform", "waveform", "waveform_reconstruction"),
        ("Infill", "masked", "masked_prediction"),
        ("Future", "future", "future_prediction"),
        ("Temporal", "temporal_variance", "temporal_diagnostics"),
    ):
        metrics = {f"train_{objective}_loss": 1.0, f"val_{objective}_loss": 2.0, f"val_{image}": [Mock()]}
        logger.log_metrics(metrics, step=3)
        run.log.assert_called_with(
            {**{f"{section}/{key}": value for key, value in metrics.items()}, "trainer/global_step": 3}
        )
    run.define_metric.assert_not_called()


def test_temporal_curves_show_scales_and_ranks_and_keep_lags_in_wandb_history():
    run = Mock()
    logger = pretrain.PretrainWandbLogger(experiment=run, cls_objectives=True)
    metrics = {
        "train_rfp_loss": 0.7,
        "val_rfp_loss": 0.8,
        "train_student_sigma_mean": 0.2,
        "train_teacher_sigma_mean": 0.3,
        "val_student_sigma_mean": 0.4,
        "val_teacher_sigma_mean": 0.5,
        "val_temporal_teacher_effective_rank": 12,
        "val_temporal_student_effective_rank": 18,
        "val_temporal_student_centered_cosine_60s": 0.6,
    }
    logger.log_metrics(metrics, step=5)
    expected = {
        ("RFP/" if "rfp" in key else "Teacher/" if key.endswith("teacher_sigma_mean") else "Temporal/") + key: value
        for key, value in metrics.items()
    }
    run.log.assert_called_once_with({**expected, "trainer/global_step": 5})
    run.define_metric.assert_called_once_with(
        "Temporal/val_temporal_student_centered_cosine_60s",
        step_metric="trainer/global_step",
        step_sync=True,
        hidden=True,
    )
