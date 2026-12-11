from argparse import Namespace
from contextlib import nullcontext
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
import yaml

from sleep2world.checkpoints import average_checkpoints, validate_downstream_checkpoint
from sleep2world.common import apply_finetune_config
from sleep2world.config import ModelConfig, ProjectionConfig
from sleep2world.data.collate import collate_nights
from sleep2world.downstream_model import Sleep2worldDownstreamModel
from sleep2world.infer import build_parser, run_inference
from sleep2world.pretrain_model import Sleep2worldPretrainModel
from sleep2world.results import prepare_inference_result_paths
from sleep2world.sleep2world_finetuning import Sleep2worldFinetuning


def _module_inputs(tmp_path, label, preset="full", input_channels=None, forecast=False, infill=None):
    source = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml"
    cfg = yaml.safe_load(source.read_text())
    model = cfg["model"]
    model["channels"] = model["channels"][:2]
    for channel in model["channels"]:
        channel.update(input_dim=4, tokenizer={"name": "linear", "out_dim": 8})
    model["backbone"].update(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        config_overrides={"max_position_embeddings": 8, "intermediate_size": 16},
    )
    model["head"]["name"] = "regression" if label == "age" else "classification"
    if forecast or infill == "predicted":
        model["predictor"] = dict(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    if forecast:
        model["forecast"] = dict(readout="last", lead_tokens=1, train_context_tokens=[1, 3], eval_context_tokens=2)
    if infill:
        model["infill"] = dict(
            readout=infill, train_hidden_ratio=[0.5, 0.75], train_hidden_block_tokens=[1, 3], eval_block_tokens=2
        )
    cfg["data"]["input_channels"] = (
        input_channels if input_channels is not None else [ch["name"] for ch in model["channels"]]
    )
    cfg["finetune"].pop("task")
    if label == "stage5":
        cfg["finetune"]["loss"]["class_weights"] = [1, 2, 3, 4, 5]
    cfg["finetune"]["tuning"] = {"preset": preset, "groups": {"head": {"train": True, "lr_scale": 2.0}}}
    if preset == "full":
        cfg["finetune"]["tuning"]["groups"]["tokenizers"] = {"train": False}
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg))
    args = Namespace(
        config=path,
        label_name=label,
        lr=0.01,
        weight_decay=0.1,
        warmup_steps=0,
        device="cpu",
        pretrained_backbone_path=None,
        ckpt_path=None,
        forecast_train_targets=2,
        forecast_window_batch_size=2,
    )
    bundle, _ = apply_finetune_config(args)
    return args, bundle


def _batch(labels, input_channels=("heartbeat", "breath")):
    rng = torch.Generator().manual_seed(38)
    samples = [
        {
            "id": i,
            "length": length,
            "tokens": {name: torch.randn(length, 4, generator=rng) for name in input_channels},
            "metadata": {"path": f"{i}.npz"},
            "labels": target,
        }
        for i, (length, target) in enumerate(zip((3, 2), labels))
    ]
    return collate_nights(samples, ["heartbeat", "breath"])


@pytest.mark.parametrize(
    ("label", "preset", "trained"), [("stage5", "head_only", {"head"}), ("age", "full", {"fusion", "encoder", "head"})]
)
def test_optimization_step_trains_only_configured_groups(tmp_path, label, preset, trained):
    args, bundle = _module_inputs(tmp_path, label, preset)
    module = Sleep2worldFinetuning(args, bundle)
    module.trainer = SimpleNamespace(estimated_stepping_batches=10)
    optimizers, _ = module.configure_optimizers()
    optimizer = optimizers[0]
    for group in optimizer.param_groups:
        name, decay = group["name"].split("/")
        assert name in trained
        assert group["lr"] == args.lr * (2 if name == "head" else 1)
        assert group["weight_decay"] == (args.weight_decay if decay == "decay" else 0.0)
    labels = (
        [torch.tensor([0, -1, 2]), torch.tensor([1, 0])]
        if label == "stage5"
        else [torch.tensor(48.0), torch.tensor(52.0)]
    )
    batch = _batch(labels)
    with patch.object(module, "log"):
        loss = module.training_step(batch, 0)
    assert loss.isfinite()
    loss.backward()
    got_grads = {
        module._semantic_group_for_param(name)
        for name, p in module.model.named_parameters()
        if p.grad is not None and p.grad.abs().sum() > 0
    }
    assert got_grads == trained
    assert all(
        p.grad is None
        for name, p in module.model.named_parameters()
        if module._semantic_group_for_param(name) not in trained
    )
    before = module.model.head[-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(module.model.head[-1].weight, before)


def test_stage_loss_ignores_missing_and_padded_labels(tmp_path):
    args, bundle = _module_inputs(tmp_path, "stage5")
    module = Sleep2worldFinetuning(args, bundle)
    batch = _batch([torch.tensor([0, -1, 2]), torch.tensor([3, 4])])
    logits = torch.randn(2, 3, 5)
    mask = batch["labels"] != -1
    expected = F.cross_entropy(logits[mask], batch["labels"][mask], weight=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))
    with patch.object(module, "log"), patch.object(module.model, "forward", return_value=logits):
        torch.testing.assert_close(module.training_step(batch, 0), expected)
        logits[~mask] = float("nan")
        torch.testing.assert_close(module.training_step(batch, 0), expected)


@pytest.mark.parametrize("preset", ["head_only", "full"])
@pytest.mark.parametrize("label", ["stage5", "ahi", "arousal_coarse"])
def test_forecast_predictor_tuning(tmp_path, preset, label):
    args, bundle = _module_inputs(tmp_path, label, preset, forecast=True)
    module = Sleep2worldFinetuning(args, bundle)
    module.trainer = SimpleNamespace(estimated_stepping_batches=10)
    optimizer = module.configure_optimizers()[0][0]
    predictor = module.model.predictor
    before = predictor.out_proj.weight.detach().clone()
    assert predictor.training == (preset == "full")
    assert all(p.requires_grad == (preset == "full") for p in predictor.parameters())
    labels = [torch.tensor([0, 2, 4]), torch.tensor([0, 3])]
    if label in ("ahi", "arousal_coarse"):
        labels = [torch.arange(length * 30).reshape(length, 30) % 2 for length in (3, 2)]
    with patch.object(module, "log"):
        module.training_step(_batch(labels), 0).backward()
    if preset == "full":
        assert predictor.out_proj.weight.grad.abs().sum() > 0
    else:
        assert module.model.head[-1].weight.grad.abs().sum() > 0
        assert all(p.grad is None for name, p in module.model.named_parameters() if not name.startswith("head."))
    optimizer.step()
    assert torch.equal(before, predictor.out_proj.weight) == (preset == "head_only")


def test_forecast_samples_only_scored_targets_and_feasible_contexts(tmp_path):
    args, bundle = _module_inputs(tmp_path, "stage5", forecast=True)
    bundle.model.forecast.train_context_tokens = [2, 4]
    bundle.model.forecast.lead_tokens = 2
    module = Sleep2worldFinetuning(args, bundle)
    labels = torch.tensor([[0, 1, -1, 3, -1, 2, 4, 4], [0, 1, 4, 2, -1, -1, 0, -1]])
    batch = {"labels": labels, "length": torch.tensor([8, 7])}
    with (
        patch.object(
            module.model, "forward", side_effect=lambda batch, night, pos, context: torch.zeros(len(pos), 5)
        ) as forward,
        patch.object(module, "log"),
    ):
        module.training_step(batch, 0)
    windows = torch.cat([torch.stack(call.args[1:], dim=1) for call in forward.call_args_list])
    night, pos, context = windows.T
    assert torch.bincount(night).tolist() == [2, 2]
    assert len(set(zip(night.tolist(), pos.tolist()))) == len(pos)
    assert ((labels[night, pos] != -1) & (pos < batch["length"][night])).all()
    assert ((context >= 2) & (context <= 4) & (pos - 2 - context + 1 >= 0)).all()
    assert module._stage_outputs["train"][0][1].tolist() == labels[night, pos].tolist()


def test_forecast_evaluates_every_eligible_token_and_masks_loss_metrics_and_export(tmp_path):
    base_args, _ = _module_inputs(tmp_path, "stage5", forecast=True)
    args = build_parser().parse_args(
        [
            "--config",
            str(base_args.config),
            "--label-name",
            "stage5",
            "--ckpt-path",
            "last",
            "--device",
            "cpu",
            "--forecast-context-tokens",
            "3",
            "--forecast-window-batch-size",
            "2",
        ]
    )
    bundle, _ = apply_finetune_config(args)
    assert bundle.model.forecast.eval_context_tokens == 2
    args.inference_prediction_csv_path = "predictions.csv"
    module = Sleep2worldFinetuning(args, bundle).eval()
    batch = {
        "labels": torch.tensor([[0, 1, 2, 3, -1, 0, 4], [4, 3, -1, -1, -1, -1, -1]]),
        "length": torch.tensor([7, 2]),
        "path": ["long", "short"],
    }

    def score(batch, night, pos, context):
        assert (night == 0).all() and (context == 3).all()
        assert len(pos) <= args.forecast_window_batch_size
        return F.one_hot(pos % 5, num_classes=5).float()

    metrics = {}
    with (
        patch.object(module._get_eval_model(), "forward", side_effect=score) as forward,
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        module.test_step(batch, 0)
        module.on_test_epoch_end()
    positions = torch.cat([call.args[2] for call in forward.call_args_list])
    assert positions.tolist() == [3, 4, 5, 6]
    long, short = module.prediction_rows
    assert long["prediction_full"] == [-1, -1, -1, 3, 4, 0, 1]
    assert long["prediction"] == [3, 0, 1] and long["groundtruth"] == [3, 0, 4]
    assert all(len(long[f"{kind}_{c}"]) == 3 for kind in ("prob", "logit") for c in range(5))
    assert short["prediction_full"] == [-1, -1] and short["n_predictions"] == 0
    assert metrics["test_accuracy"] == pytest.approx(2 / 3)
    expected = F.cross_entropy(
        F.one_hot(torch.tensor([3, 0, 1]), num_classes=5).float(),
        torch.tensor([3, 0, 4]),
        weight=module._class_weights,
    )
    assert metrics["test_loss"] == pytest.approx(expected.item())


def test_empty_forecast_batch_skips_evaluation_and_rejects_training(tmp_path):
    args, bundle = _module_inputs(tmp_path, "stage5", forecast=True)
    module = Sleep2worldFinetuning(args, bundle)
    batch = {"length": torch.tensor([1]), "labels": torch.tensor([[4]])}
    with patch.object(module._get_eval_model(), "forward") as forward:
        module.validation_step(batch, 0)
        assert not module._stage_outputs["val"]
        forward.assert_not_called()
    with pytest.raises(ValueError, match="No valid labels"):
        module.training_step(batch, 0)


@pytest.mark.parametrize("label", ["ahi", "arousal_coarse"])
def test_event_forecast_train_loss_and_counts_use_only_sampled_scored_seconds(tmp_path, label):
    args, bundle = _module_inputs(tmp_path, label, forecast=True)
    args.pos_weight = [2.0] * 30
    module = Sleep2worldFinetuning(args, bundle)
    labels = torch.arange(2 * 6 * 30).reshape(2, 6, 30) % 2
    labels[0, 2] = -1
    labels[1, 1:, :] = -1
    labels[1, 3, 9] = 1
    batch = {"labels": labels, "length": torch.tensor([6, 4])}
    scores = torch.linspace(-2, 2, labels.numel()).reshape_as(labels)
    with (
        patch.object(module.model, "forward", side_effect=lambda batch, night, pos, ctx: scores[night, pos]) as forward,
        patch.object(module, "log"),
    ):
        loss = module.training_step(batch, 0)
    night, pos = (torch.cat([call.args[i] for call in forward.call_args_list]) for i in (1, 2))
    assert night.tolist() == [0, 0, 1] and pos[-1] == 3
    assert len(set(pos[:2].tolist())) == 2 and set(pos[:2].tolist()) <= {1, 3, 4, 5}
    valid = labels[night, pos] != -1
    truth = labels[night, pos][valid].bool()
    logits = scores[night, pos][valid]
    expected = torch.where(truth, 2 * F.softplus(-logits), F.softplus(logits)).mean()
    torch.testing.assert_close(loss, expected)
    predicted = logits >= 0
    counts = [predicted & truth, predicted & ~truth, ~predicted & ~truth, ~predicted & truth]
    assert module._event_train_counts == [int(mask.sum()) for mask in counts]


def test_ahi_forecast_validation_mask_threshold_and_test_export(tmp_path):
    args, bundle = _module_inputs(tmp_path, "ahi", forecast=True)
    args.ahi_val_search_thresholds = (0.5, 0.9)
    args.inference_prediction_csv_path = "predictions.csv"
    module = Sleep2worldFinetuning(args, bundle).eval()
    labels = torch.zeros(2, 5, 30)
    labels[:, 0] = 1
    labels[:, 2, :12] = 1
    labels[:, 3] = -1
    labels[0, 4, 5:17] = 1
    labels[1, 2, -3:] = labels[1, 4] = -1
    batch = {
        "labels": labels,
        "length": torch.tensor([5, 4]),
        "path": ["one", "two"],
        "stage5": torch.full((2, 5), 2),
        "tst": torch.tensor([2.0, 2.0]),
        "ahi": torch.tensor([1.5, 1.0]),
    }

    def score(batch, night, pos, context):
        return torch.where(labels[night, pos] == 1, 0.8, 0.2).logit()

    metrics = {}
    with (
        patch.object(module._get_eval_model(), "forward", side_effect=score) as forward,
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        module.validation_step(batch, 0)
        windows = torch.cat([torch.stack(call.args[1:3], dim=1) for call in forward.call_args_list])
        assert windows.tolist() == [[0, 2], [0, 3], [0, 4], [1, 2], [1, 3]]
        records, _, count = module._stage_outputs["val"][0]
        for i, record in enumerate(records):
            truth = labels[i, : batch["length"][i]]
            valid = truth != -1
            valid[:2] = False
            assert record["second_valid_mask"].tolist() == valid.flatten().tolist()
            assert record["truth"].tolist() == truth[valid].tolist()
        assert count == 87
        module.on_validation_epoch_end()
    assert metrics["val_ahi_event_f1"] == 1 and metrics["val_ahi_opt_threshold"] == 0.5
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    restored = Sleep2worldFinetuning(args, bundle).eval()
    restored.on_load_checkpoint(checkpoint)
    restored.load_state_dict(checkpoint["state_dict"])
    restored.on_test_start()
    with patch.object(restored._get_eval_model(), "forward", side_effect=score), patch.object(restored, "log"):
        restored.test_step(batch, 0)
        restored.on_test_epoch_end()
    assert [row["n_predictions"] for row in restored.prediction_rows] == [60, 27]
    assert [row["pred_ahi"] for row in restored.prediction_rows] == [1.0, 0.5]
    assert all(
        row["ahi_threshold"] == 0.5 and row["groundtruth"] == row["prediction"] for row in restored.prediction_rows
    )


@pytest.mark.parametrize("label", ["ahi", "arousal_coarse"])
def test_event_forecast_logits_ignore_signal_after_context(tmp_path, label):
    args, bundle = _module_inputs(tmp_path, label, forecast=True)
    bundle.model.forecast.lead_tokens = 2
    args.forecast_context_tokens = 1
    module = Sleep2worldFinetuning(args, bundle).eval()
    batch = _batch([torch.zeros(3, 30), torch.zeros(2, 30)])
    with torch.no_grad():
        before, mask = module._forecast_logits(batch, "val", module.model)
        assert before.shape == (2, 3, 30) and mask.nonzero().tolist() == [[0, 2]]
        for tokens in batch["tokens"].values():
            tokens[1:3] = torch.randn_like(tokens[1:3])
        after, _ = module._forecast_logits(batch, "val", module.model)
        assert torch.equal(before[0, 2], after[0, 2])
        for tokens in batch["tokens"].values():
            tokens[0].neg_()
        changed, _ = module._forecast_logits(batch, "val", module.model)
        assert not torch.equal(before[0, 2], changed[0, 2])


@pytest.mark.parametrize("forecast", [False, True])
def test_arousal_coarse_record_threshold_restore_and_export(tmp_path, forecast):
    args, bundle = _module_inputs(tmp_path, "arousal_coarse", forecast=forecast)
    prepare_inference_result_paths(args, root=tmp_path)
    assert args.task_family == "arousal_coarse_sequence"
    module = Sleep2worldFinetuning(args, bundle).eval()
    labels = torch.zeros(1, 5, 30)
    labels[0, 0, 4:6] = 1
    labels[0, 1, -2:] = labels[0, 2, :4] = 1
    labels[0, 4, 1:5] = 1
    batch = {"length": torch.tensor([5]), "path": ["night"], "labels": labels, "tst": torch.tensor([2.0])}
    start = 2 if forecast else 0

    def scores(batch, night=None, pos=None, context=None):
        truth = batch["labels"] if night is None else batch["labels"][night, pos]
        return torch.where(truth == 1, 0.755, 0.255).logit()

    metrics = {}
    with (
        patch.object(module._get_eval_model(), "forward", side_effect=scores),
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        module.validation_step(batch, 0)
        (([record], loss_sum, count),) = module._stage_outputs["val"]
        truth = labels[0, start:]
        assert record["token_start"] == start and count == truth.numel()
        assert record["truth"].tolist() == truth.flatten().tolist()
        assert record["true_event_count_full_night"] == 3
        if not forecast:
            runs = record["truth"][1:] > record["truth"][:-1]
            assert int(record["truth"][0]) + runs.sum() == record["true_event_count_full_night"]
        expected = F.binary_cross_entropy_with_logits(scores(batch)[0, start:], truth)
        assert loss_sum / count == pytest.approx(expected.item())
        module.on_validation_epoch_end()
    assert metrics["val_arousal_coarse_event_support"] == (2 if forecast else 3)
    assert metrics["val_arousal_coarse_opt_threshold"] == 0.75
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["arousal_coarse_eval_threshold"] == 0.75 and "ahi_eval_threshold" not in checkpoint
    restored = Sleep2worldFinetuning(args, bundle).eval()
    with pytest.raises(ValueError, match="arousal_coarse_eval_threshold"):
        restored.on_test_start()
    restored.on_load_checkpoint(checkpoint)
    restored.load_state_dict(checkpoint["state_dict"])
    restored.on_test_start()
    batch["labels"].zero_()
    with (
        patch.object(restored._get_eval_model(), "forward", side_effect=scores),
        patch.object(restored, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        restored.test_step(batch, 0)
        restored.on_test_epoch_end()
    assert metrics["test_arousal_coarse_opt_threshold"] == 0.75
    for statistic in ("precision", "recall", "f1", "support"):
        assert metrics[f"test_arousal_coarse_event_{statistic}"] == 0
    (row,) = restored.prediction_rows
    assert row["token_start"] == start and row["n_predicted_seconds"] == count
    assert row["true_event_count_full_night"] == row["pred_event_count"] == 0


def test_arousal_coarse_sanity_batches_do_not_fit_or_leak(tmp_path):
    args, bundle = _module_inputs(tmp_path, "arousal_coarse")
    module = Sleep2worldFinetuning(args, bundle).eval()
    module.trainer = SimpleNamespace(sanity_checking=True)
    batch = {"labels": torch.zeros(1, 2, 30), "length": torch.tensor([2]), "path": ["empty"], "tst": [2.5]}
    with (
        patch.object(module._get_eval_model(), "forward", return_value=torch.zeros_like(batch["labels"])) as forward,
        patch.object(module, "log") as log,
    ):
        module.validation_step(batch, 0)
        assert module._stage_outputs["val"][0][1] > 0
        module.on_validation_epoch_end()
        assert not module._stage_outputs["val"] and module._event_eval_threshold is None
        forward.assert_called_once()
        log.assert_not_called()
        module.trainer.sanity_checking = False
        module.validation_step(batch, 0)
        with pytest.raises(ValueError, match="No ground-truth arousal_coarse events"):
            module.on_validation_epoch_end()


def test_arousal_coarse_rejects_noncontiguous_record(tmp_path):
    args, bundle = _module_inputs(tmp_path, "arousal_coarse", forecast=True)
    module = Sleep2worldFinetuning(args, bundle).eval()
    labels = torch.zeros(1, 6, 30)
    labels[0, 4] = -1
    batch = {"labels": labels, "length": torch.tensor([6]), "path": ["gap"], "tst": [2.5]}
    with patch.object(module._get_eval_model(), "forward", side_effect=lambda b, n, p, ctx: torch.zeros(len(n), 30)):
        with pytest.raises(ValueError, match="contiguous suffix"):
            module.validation_step(batch, 0)


@pytest.mark.parametrize("label", ["stage5", "arousal_coarse"])
def test_all_lead_metrics_include_scored_nights_from_other_ranks(tmp_path, monkeypatch, label):
    from sleep2world import sleep2world_finetuning as ft

    args, bundle = _module_inputs(tmp_path, label, forecast=True)
    bundle.model.forecast.readout = "all"
    bundle.model.forecast.lead_tokens = 2
    args.forecast_context_tokens = 1
    module = Sleep2worldFinetuning(args, bundle).eval()
    labels = [torch.tensor([0, 1, 2]), torch.tensor([1, 0])]
    if label == "arousal_coarse":
        labels = [(night > 0).long()[:, None].expand(-1, 30) for night in labels]
        module._event_eval_threshold = 0.5
    batch = _batch(labels)
    batch["tst"] = torch.tensor([2.0, 3.0])
    monkeypatch.setattr(module, "log", lambda *args, **kwargs: None)
    with torch.no_grad():
        module.test_step(batch, 0)
        module.on_test_epoch_end()
        expected = module.lead_metric_rows
        module.test_step(batch, 0)

    # Only rank one has scored nights. Replay its collective submissions at rank zero.
    rank = 1
    pending = []

    def gather(outputs, gathered, dst=0):
        if rank == 1:
            pending.append(list(outputs))
            if gathered is not None:
                gathered[:] = [[], outputs]
        else:
            gathered[:] = [outputs, pending.pop(0)]

    def broadcast(payload, src):
        if rank == 1:
            payload[0] = {}

    monkeypatch.setattr(ft, "is_torch_distributed_ready", lambda: True)
    monkeypatch.setattr(ft, "get_rank_world_size", lambda: (rank, 2))
    monkeypatch.setattr(ft.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(ft.dist, "all_gather_object", lambda gathered, outputs: gather(outputs, gathered))
    monkeypatch.setattr(ft.dist, "gather_object", gather)
    monkeypatch.setattr(ft.dist, "broadcast_object_list", broadcast)
    module.on_test_epoch_end()
    assert module.lead_metric_rows == []
    rank = 0
    module.on_test_epoch_end()
    assert not pending
    assert [row["lead_tokens"] for row in module.lead_metric_rows] == [1, 2]
    for result, reference in zip(module.lead_metric_rows, expected, strict=True):
        assert result == pytest.approx(reference, rel=0, abs=0, nan_ok=True)


def test_weighted_validation_loss_uses_target_weights_across_batches(tmp_path):
    args, bundle = _module_inputs(tmp_path, "stage5")
    module = Sleep2worldFinetuning(args, bundle).eval()
    logits = torch.tensor([0.5, 0.125, 0.125, 0.125, 0.125]).log()
    labels = torch.tensor([[0, 0], [4, -1]])
    values = {}
    with (
        patch.object(
            module._get_eval_model(), "forward", side_effect=lambda batch: logits.expand(*batch["labels"].shape, -1)
        ),
        patch.object(module, "log", side_effect=lambda key, val, **kwargs: values.update({key: val})),
    ):
        for batch_idx, rows in enumerate(labels.split(1)):
            module.validation_step({"labels": rows}, batch_idx)
        module.on_validation_epoch_end()
        split_loss = values.pop("val_loss")
        module.validation_step({"labels": labels}, 0)
        module.on_validation_epoch_end()

    # Two class-0 tokens of weight 1 and one class-4 token of weight 5.
    assert split_loss == pytest.approx((2 * math.log(2) + 5 * math.log(8)) / 7)
    assert values["val_loss"] == pytest.approx(split_loss)


def test_unknown_parameter_prefix_raises(tmp_path):
    args, bundle = _module_inputs(tmp_path, "age")
    module = Sleep2worldFinetuning(args, bundle)
    module.model.unclassified = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="unclassified"):
        module._apply_finetune_tuning_policy()


@pytest.mark.parametrize("label", ["stage5", "age", "sex"])
def test_validation_metrics_and_denominators(tmp_path, label):
    args, bundle = _module_inputs(tmp_path, label)
    module = Sleep2worldFinetuning(args, bundle).eval()
    values = {}
    if label == "stage5":
        batch = _batch([torch.tensor([0, 0, -1]), torch.tensor([1, 1])])
        logits = F.one_hot(torch.tensor([[0, 1, 0], [1, 1, 0]]), num_classes=5).float()
    elif label == "age":
        batch = _batch([torch.tensor(40.0), torch.tensor(50.0)])
        logits = torch.tensor([[39.0], [52.0]])
    else:
        batch = {"labels": torch.tensor([0, 0, 1]), "path": ["a", "a", "b"]}
        logits = torch.tensor([[0.8, 0.2], [0.7, 0.3], [0.6, 0.4]]).log()
    with (
        patch.object(module._get_eval_model(), "forward", return_value=logits),
        patch.object(module, "log", side_effect=lambda key, val, **kwargs: values.update({key: val})),
    ):
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
    assert "val_loss" in values
    if label == "stage5":
        assert values["val_accuracy"] == 0.75
        assert values["val_cohen_kappa"] == 0.5
        assert {"val_spec", "val_sens", "val_f1_REM"} <= values.keys()
    elif label == "age":
        assert values["val_mae"] == 1.5
        assert values["val_loss"] == values["val_mse"] == 2.5
    else:
        assert values["val_accuracy"] == pytest.approx(2 / 3)
        assert values["val_episode_accuracy"] == 0.5
        assert values["val_episode_brier"] == pytest.approx(0.2)
        assert {"val_episode_auprc", "val_episode_ece", "val_roc_auc"} <= values.keys()


def test_single_night_regression_keeps_defined_metrics(tmp_path):
    args, bundle = _module_inputs(tmp_path, "age")
    module = Sleep2worldFinetuning(args, bundle).eval()
    values = {}
    with (
        patch.object(module._get_eval_model(), "forward", return_value=torch.tensor([[32.0]])),
        patch.object(module, "log", side_effect=lambda key, val, **kwargs: values.update({key: val})),
    ):
        module.test_step({"labels": torch.tensor([30.0])}, 0)
        module.on_test_epoch_end()
    assert values["test_mae"] == 2
    assert values["test_mse"] == values["test_loss"] == 4
    assert math.isnan(values["test_pearsonr"])


@pytest.mark.parametrize("resuming", [False, True])
def test_backbone_initialized_once_only_for_fresh_run(tmp_path, resuming):
    args, bundle = _module_inputs(tmp_path, "age")
    args.pretrained_backbone_path = "pretrained.ckpt"
    args.ckpt_path = "resume.ckpt" if resuming else None
    with patch.object(Sleep2worldDownstreamModel, "load_pretrained_backbone") as load:
        module = Sleep2worldFinetuning(args, bundle)
    assert load.call_count == (0 if resuming else 1)
    assert module._get_eval_model() is module.ema_model
    assert not any(p.requires_grad for p in module.ema_model.parameters())


def test_finetune_checkpoint_requires_matching_channel_order(tmp_path):
    args, bundle = _module_inputs(tmp_path, "age")
    module = Sleep2worldFinetuning(args, bundle)
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    module.on_load_checkpoint(checkpoint)
    checkpoint["model_config"]["channels"].reverse()
    with pytest.raises(ValueError, match="channels"):
        module.on_load_checkpoint(checkpoint)
    del checkpoint["model_config"]
    with pytest.raises(ValueError, match="model_config"):
        module.on_load_checkpoint(checkpoint)


@pytest.mark.parametrize("offline_head", [False, True])
@pytest.mark.parametrize("mixing", ["residual_scaled", "ffn_scaled"])
def test_downstream_restore_requires_matching_tokenizer_settings(tmp_path, offline_head, mixing):
    args, bundle = _module_inputs(tmp_path, "age")
    tokenizer = bundle.model.channels[0].tokenizer
    tokenizer.name = "sundial2"
    tokenizer.kwargs["residual_mixing"] = "residual_scaled"
    source = Sleep2worldFinetuning(args, bundle)
    checkpoint = {"state_dict": source.state_dict()}
    source.on_save_checkpoint(checkpoint)

    args, bundle = _module_inputs(tmp_path, "age", infill="visible" if offline_head else None)
    tokenizer = bundle.model.channels[0].tokenizer
    tokenizer.name = "sundial2"
    tokenizer.kwargs["residual_mixing"] = mixing
    restored = Sleep2worldFinetuning(args, bundle)
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    with nullcontext() if mixing == "residual_scaled" else pytest.raises(ValueError, match=r"model\.channels"):
        if offline_head:
            path = tmp_path / "offline.ckpt"
            torch.save(checkpoint, path)
            restored.load_offline_head_checkpoint(path)
        else:
            restored.on_load_checkpoint(checkpoint)


@pytest.mark.parametrize("forecast", [False, True])
@pytest.mark.parametrize("stored,current", [(None, None), (None, 2), (2, None), (2, 2), (2, 4)])
def test_downstream_restore_and_averaging_require_matching_chunks(tmp_path, forecast, stored, current):
    args, bundle = _module_inputs(tmp_path, "stage5", forecast=forecast)
    bundle.model.backbone.chunk_tokens = current
    module = Sleep2worldFinetuning(args, bundle)
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    first, second = (tmp_path / name for name in ("first.ckpt", "second.ckpt"))
    torch.save(checkpoint, first)
    saved = checkpoint["model_config"]["backbone"]
    saved.pop("chunk_attention", None)
    if stored is None:
        saved.pop("chunk_tokens", None)
    else:
        saved["chunk_tokens"] = stored
    torch.save(checkpoint, second)
    for load in (
        lambda: module.on_load_checkpoint(checkpoint),
        lambda: average_checkpoints(
            [first, second], validate_checkpoint=lambda ckpt: validate_downstream_checkpoint(ckpt, bundle.model)
        ),
    ):
        with nullcontext() if stored == current else pytest.raises(ValueError, match="backbone"):
            load()


@pytest.mark.parametrize("reordered_epoch, forecast", [(None, False), (0, False), (1, False), (None, True)])
def test_averaged_inference_checks_every_checkpoint_order(tmp_path, reordered_epoch, forecast):
    args, bundle = _module_inputs(tmp_path, "stage5" if forecast else "age", forecast=forecast)
    module = Sleep2worldFinetuning(args, bundle)
    for epoch in range(2):
        checkpoint = {"state_dict": module.state_dict()}
        module.on_save_checkpoint(checkpoint)
        if forecast:
            for prefix, offset in (("model", 1), ("ema_model", 5)):
                key = f"{prefix}.predictor.mask_token"
                checkpoint["state_dict"][key] = torch.full_like(checkpoint["state_dict"][key], offset + 2 * epoch)
        if epoch == reordered_epoch:
            checkpoint["model_config"]["channels"].reverse()
        path = tmp_path / f"epoch={epoch}.ckpt"
        torch.save(checkpoint, path)

    inference_args = build_parser().parse_args(
        ["--config", str(args.config), "--label-name", args.label_name, "--ckpt-path", str(path), "--avg-ckpts", "2"]
    )
    inference_args.device = inference_args.accelerator = "cpu"
    inference_args.results_root = tmp_path
    with patch("sleep2world.infer.pl.Trainer") as trainer, patch("sleep2world.infer._build_inference_loader"):
        trainer.return_value.test.return_value = []
        if reordered_epoch is not None:
            with pytest.raises(ValueError, match="channels"):
                run_inference(inference_args)
            trainer.return_value.test.assert_not_called()
        else:
            run_inference(inference_args)
            trainer.return_value.test.assert_called_once()
            loaded = trainer.return_value.test.call_args.kwargs["model"]
            assert torch.equal(
                loaded.model.backbone.fusion.channel_embedding.weight,
                module.model.backbone.fusion.channel_embedding.weight,
            )
            if forecast:
                assert (loaded.model.predictor.mask_token == 2).all()
                assert (loaded._get_eval_model().predictor.mask_token == 6).all()


@pytest.mark.parametrize("stored_ema,eval_ema", [(False, True), (True, True), (True, False)])
def test_averaged_offline_inference_restores_evaluation_weights(tmp_path, stored_ema, eval_ema):
    args, bundle = _module_inputs(tmp_path, "age")
    if not stored_ema:
        bundle.averaging = None
    module = Sleep2worldFinetuning(args, bundle)
    for epoch in range(2):
        checkpoint = {
            "state_dict": {
                key: torch.full_like(value, (5 if key.startswith("ema_model.") else 1) + 2 * epoch)
                for key, value in module.state_dict().items()
            }
        }
        module.on_save_checkpoint(checkpoint)
        path = tmp_path / f"epoch={epoch}.ckpt"
        torch.save(checkpoint, path)

    if not eval_ema:
        config = yaml.safe_load(args.config.read_text())
        del config["model_averaging"]
        args.config.write_text(yaml.safe_dump(config))
    args = build_parser().parse_args(
        ["--config", str(args.config), "--label-name", "age", "--ckpt-path", str(path), "--avg-ckpts", "2"]
    )
    args.device = args.accelerator = "cpu"
    args.results_root = tmp_path
    with patch("sleep2world.infer.pl.Trainer") as trainer, patch("sleep2world.infer._build_inference_loader"):
        if not eval_ema:
            with pytest.raises(RuntimeError, match="Unexpected key.*ema_model"):
                run_inference(args)
            trainer.return_value.test.assert_not_called()
            return
        trainer.return_value.test.return_value = []
        run_inference(args)
        loaded = trainer.return_value.test.call_args.kwargs["model"]
        assert loaded._get_eval_model() is loaded.ema_model
        for value in loaded.model.state_dict().values():
            assert torch.equal(value, torch.full_like(value, 2))
        for value in loaded._get_eval_model().state_dict().values():
            assert torch.equal(value, torch.full_like(value, 6 if stored_ema else 2))


def test_averaged_predicted_infill_requires_complete_predictor(tmp_path):
    args, bundle = _module_inputs(tmp_path, "age", infill="predicted")
    module = Sleep2worldFinetuning(args, bundle)
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    del checkpoint["state_dict"]["ema_model.predictor.mask_token"]
    for epoch in range(2):
        path = tmp_path / f"epoch={epoch}.ckpt"
        torch.save(checkpoint, path)
    args = build_parser().parse_args(
        ["--config", str(args.config), "--label-name", "age", "--ckpt-path", str(path), "--avg-ckpts", "2"]
    )
    args.device = args.accelerator = "cpu"
    args.results_root = tmp_path
    with patch("sleep2world.infer.pl.Trainer") as trainer, patch("sleep2world.infer._build_inference_loader"):
        with pytest.raises(RuntimeError, match="ema_model.predictor.mask_token"):
            run_inference(args)
        trainer.return_value.test.assert_not_called()


@pytest.mark.parametrize("weighted_resume", [False, True])
def test_strict_resume_uses_current_yaml_class_weights(tmp_path, weighted_resume):
    args, bundle = _module_inputs(tmp_path, "stage5")
    weights = bundle.finetune.loss.class_weights
    bundle.finetune.loss.class_weights = None if weighted_resume else weights
    state = Sleep2worldFinetuning(args, bundle).state_dict()
    bundle.finetune.loss.class_weights = weights if weighted_resume else None
    resumed = Sleep2worldFinetuning(args, bundle)
    resumed.load_state_dict(state, strict=True)
    batch = _batch([torch.tensor([0, -1, 2]), torch.tensor([3, 4])])
    logits = torch.randn(2, 3, 5)
    valid = batch["labels"] != -1
    expected = F.cross_entropy(
        logits[valid],
        batch["labels"][valid],
        weight=torch.tensor(weights, dtype=torch.float32) if weighted_resume else None,
    )
    with patch.object(resumed, "log"), patch.object(resumed.model, "forward", return_value=logits):
        torch.testing.assert_close(resumed.training_step(batch, 0), expected)


def test_absent_trainable_tokenizer_is_skipped_and_gets_no_gradient(tmp_path):
    args, bundle = _module_inputs(tmp_path, "age", input_channels=["heartbeat"])
    bundle.finetune.tuning.groups["tokenizers"].train = True
    module = Sleep2worldFinetuning(args, bundle).eval()
    batch = _batch([torch.tensor(40.0), torch.tensor(50.0)], input_channels=args.input_channels)
    tokenizers = module.model.backbone.tokenizer_mapping
    assert "breath" not in batch["tokens"]
    with patch.object(module, "log"), patch.object(tokenizers["breath"], "forward") as absent:
        module.training_step(batch, 0).backward()
        absent.assert_not_called()
    assert all(p.requires_grad and p.grad is None for p in tokenizers["breath"].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tokenizers["heartbeat"].parameters())


@pytest.mark.parametrize("label", ["stage5", "ahi", "arousal_coarse"])
def test_all_forecast_train_uses_same_windows_and_scores_each_valid_lead(tmp_path, label):
    args, bundle = _module_inputs(tmp_path, label, forecast=True)
    cfg = bundle.model.forecast
    cfg.lead_tokens = 3
    args.pos_weight = [2.0] * 30 if label != "stage5" else None
    module = Sleep2worldFinetuning(args, bundle)
    labels = torch.tensor([[0, 1, 2, 3, -1, 4, 0], [1, 0, -1, 3, 4, 1, -1]])
    if module.is_event_task:
        valid = labels != -1
        labels = (labels.unsqueeze(-1) + torch.arange(30)) % 2
        labels[~valid] = -1
        labels[:, :, 10] = -1
    batch = {"length": torch.tensor([7, 6]), "labels": labels}
    generator = torch.Generator().manual_seed(49)
    scores = torch.randn(2, 7, 3, args.output_dim, generator=generator)

    def forward(batch, night, pos, ctx, *, all_leads=False):
        return scores[night, pos] if all_leads else scores[night, pos, -1]

    windows = []
    for cfg.readout in ("last", "all"):
        module._event_train_counts = [0] * 4
        with torch.random.fork_rng(devices=[]), patch.object(module.model, "forward", side_effect=forward) as calls:
            torch.manual_seed(34)
            with patch.object(module, "log"):
                loss = module.training_step(batch, 0)
        windows.append(torch.cat([torch.stack(call.args[1:], dim=1) for call in calls.call_args_list]))
    assert torch.equal(*windows)
    night, pos, _ = windows[-1].T
    truth = labels[night[:, None], pos[:, None] + torch.arange(-2, 1)]
    valid = truth != -1
    if module.is_event_task:
        logits = scores[night, pos][valid]
        positive = truth[valid].bool()
        expected = torch.where(positive, 2 * F.softplus(-logits), F.softplus(logits)).mean()
        predicted = logits >= 0
        assert module._event_train_counts == [
            int(x.sum())
            for x in (predicted & positive, predicted & ~positive, ~predicted & ~positive, ~predicted & positive)
        ]
    else:
        expected = F.cross_entropy(scores[night, pos][valid], truth[valid], weight=module._class_weights)
    torch.testing.assert_close(loss, expected)


@torch.no_grad()
def test_all_forecast_test_uses_matching_absolute_windows_and_masks_tail_positions(tmp_path):
    args, bundle = _module_inputs(tmp_path, "stage5", forecast=True)
    cfg = bundle.model.forecast
    cfg.lead_tokens = 3
    cfg.readout = "all"
    module = Sleep2worldFinetuning(args, bundle).eval()
    model = module._get_eval_model()
    batch = {
        "length": torch.tensor([7]),
        "labels": torch.tensor([[3, 2, 4, 2, 0, 3, 4]]),
        "tokens": {"breath": torch.randn(7, 4)},
        "available_channel_mask": torch.tensor([[False, True]]),
        "path": ["night"],
    }

    def capture(stage):
        with patch.object(module, "_score_logits", wraps=module._score_logits) as score_logits:
            module._shared_step(batch, stage, model)
        return [(call.args[2], call.args[5]) for call in score_logits.call_args_list]

    with patch.object(model.predictor, "forward", wraps=model.predictor.forward) as predictor:
        per_lead = capture("test")
    target_positions = torch.cat([call.args[3] for call in predictor.call_args_list])
    target_lengths = torch.cat([call.args[4] for call in predictor.call_args_list])
    assert target_positions.tolist() == [[2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 0], [6, 0, 0]]
    assert target_lengths.tolist() == [3, 3, 3, 2, 1]
    assert len(per_lead) == 3
    for logits, mask in per_lead:
        assert mask.tolist() == [[False] * 4 + [True] * 3]
        assert logits[mask].isfinite().all()
    (val_all,) = capture("val")
    cfg.readout = "last"
    (val_last,) = capture("val")
    assert all(torch.equal(x, y) for x, y in zip(val_all, val_last))
    torch.testing.assert_close(per_lead[-1][0], val_last[0], rtol=1e-5, atol=1e-6)
    cfg.readout = "all"
    for lead, (logits, _) in enumerate(per_lead, start=1):
        end = 6 - lead
        signal = batch["tokens"]["breath"]
        original = signal.clone()
        signal[end + 1 :] += 10
        changed = capture("test")[lead - 1][0]
        assert torch.equal(logits[0, 6], changed[0, 6])
        signal[end] += 10
        assert not torch.equal(logits[0, 6], capture("test")[lead - 1][0][0, 6])
        signal.copy_(original)


@pytest.mark.parametrize("label", ["stage5", "ahi", "arousal_coarse"])
def test_forecast_lead_table_reuses_primary_metrics_export_and_event_threshold(tmp_path, label):
    args, bundle = _module_inputs(tmp_path, label, forecast=True)
    cfg = bundle.model.forecast
    cfg.lead_tokens, cfg.readout = 2, "all"
    args.inference_prediction_csv_path = "predictions.csv"
    module = Sleep2worldFinetuning(args, bundle).eval()
    if module.is_event_task:
        module._event_eval_threshold = 0.7
    truth = torch.tensor([[0, 0, 0, 1, 2, 3], [4, 4, 4, 4, 3, 2]])
    if module.is_event_task:
        truth = ((truth[:, :, None] + torch.arange(30) // 15) % 2).float()
    batch = {
        "length": torch.tensor([6, 5]),
        "labels": truth,
        "path": ["one", "two"],
        "ahi": [1.5, 1.0],
        "stage5": torch.full((2, 6), 2),
        "tst": [2.0, 2.5],
    }

    def parallel_scores(batch, night, target, ctx, *, all_leads):
        assert all_leads
        pos = target[:, None] + torch.arange(-1, 1)
        labels = truth[night[:, None], pos.clamp_max(5)]
        if module.is_event_task:
            scores = torch.where(labels == 1, 0.9, 0.6)
            scores[:, 0] = 0.6
            return scores.logit()
        labels[:, 0] = (labels[:, 0] + 1) % 5
        return F.one_hot(labels, num_classes=5).float()

    metrics = {}
    with (
        patch.object(module._get_eval_model(), "forward", side_effect=parallel_scores),
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k.removeprefix("test_"): v.item()})),
    ):
        module.test_step(batch, 0)
        module.on_test_epoch_end()
    checkpoint = {}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["model_config"]["forecast"]["readout"] == "all"
    first, last = module.lead_metric_rows
    assert first.keys() == last.keys() == {"lead_tokens", *metrics}
    assert first["lead_tokens"] == 1 and last["lead_tokens"] == 2
    for key, value in metrics.items():
        assert value == last[key] or (math.isnan(value) and math.isnan(last[key]))
    assert first["loss"] > last["loss"]
    assert len(module.prediction_rows) == 2
    if module.is_event_task:
        assert first[f"{label}_opt_threshold"] == last[f"{label}_opt_threshold"] == 0.7
        assert first[f"{label}_event_f1"] == 0 < last[f"{label}_event_f1"]
    else:
        assert first["accuracy"] == 0 and last["accuracy"] == 1
        assert module.prediction_rows[0]["prediction_full"] == [-1, -1, -1, 1, 2, 3]


def test_single_lead_readout_keeps_the_primary_row_with_short_nights(tmp_path):
    args, bundle = _module_inputs(tmp_path, "stage5", forecast=True)
    bundle.model.forecast.readout = "all"
    module = Sleep2worldFinetuning(args, bundle).eval()
    batch = _batch([torch.tensor([0, 1, 4]), torch.tensor([0, 1])])
    args.inference_prediction_csv_path = "predictions.csv"
    with patch.object(module, "log"), torch.no_grad():
        module.test_step(batch, 0)
        module.on_test_epoch_end()
    (row,) = module.lead_metric_rows
    assert row["lead_tokens"] == 1
    assert [r["n_predictions"] for r in module.prediction_rows] == [1, 0]
    assert row["loss"] > 0


@pytest.mark.parametrize("readout", ["visible", "predicted"])
def test_infill_complementary_passes_pool_every_token_once(tmp_path, readout):
    args, bundle = _module_inputs(tmp_path, "age", infill=readout)
    bundle.model.backbone.chunk_tokens = 2
    module = Sleep2worldFinetuning(args, bundle).eval()
    model = module.model
    lengths = [2, 3, 5, 7]
    available = torch.tensor([[True, False], [True, True], [False, True], [True, True]])
    batch = {"length": torch.tensor(lengths), "available_channel_mask": available}
    seen = []

    def encode(masked_batch):
        views = masked_batch["views"]
        assert torch.equal(views["channel_mask"], available)
        assert views["chunk_tokens"].tolist() == [2] * len(lengths)
        assert views["night"].tolist() == [0, 1, 2, 3]
        seen.append([row[:n].tolist() for row, n in zip(views["visible_pos"], views["visible_len"])])
        return views["visible_pos"].float().square().unsqueeze(-1)

    def predict(hidden, visible_pos, visible_len, target_pos, target_len):
        for n, vis, row, count in zip(lengths, seen[-1], target_pos, target_len):
            assert row[:count].tolist() == sorted(set(range(n)) - set(vis))
        return target_pos.float().square().unsqueeze(-1)

    model.head = torch.nn.Identity()
    predictor = (
        patch.object(model.predictor, "forward", side_effect=predict) if readout == "predicted" else nullcontext()
    )
    with patch.object(model.backbone, "encode_views", side_effect=encode), predictor:
        logits = module._infill_logits(batch, "val", model)
    assert seen == [
        [[0], [0, 2], [0, 1, 4], [0, 1, 4, 5]],
        [[1], [1], [2, 3], [2, 3, 6]],
    ]
    expected = torch.tensor([sum(i**2 for i in range(n)) / n for n in lengths])
    torch.testing.assert_close(logits[:, 0], expected)


@pytest.mark.parametrize(("length", "ratio"), [(2, 0.1), (3, 0.1), (2, 0.25)])
def test_infill_training_hides_and_retains_tokens_at_small_ratios(tmp_path, length, ratio):
    masks = []
    for readout in ("visible", "predicted"):
        args, bundle = _module_inputs(tmp_path, "age", infill=readout)
        bundle.model.infill.train_hidden_ratio = [ratio, ratio]
        module = Sleep2worldFinetuning(args, bundle)
        batch = {"length": torch.tensor([length])}
        with (
            torch.random.fork_rng(devices=[]),
            patch.object(module.model, "forward", return_value=(torch.ones(1, 8), torch.ones(1))) as forward,
        ):
            torch.manual_seed(70)
            module._infill_logits(batch, "train", module.model)
        (mask,) = forward.call_args.kwargs["hidden_masks"]
        assert 1 <= mask.sum() < length
        masks.append(mask)
    assert torch.equal(*masks)


@pytest.mark.parametrize("stage", ["train", "val", "test"])
def test_infill_rejects_single_token_night_with_path(tmp_path, stage):
    args, bundle = _module_inputs(tmp_path, "age", infill="predicted")
    module = Sleep2worldFinetuning(args, bundle)
    with pytest.raises(ValueError, match=r"short-night\.npz"):
        module._infill_logits(
            {"length": torch.tensor([3, 1]), "path": ["a.npz", "short-night.npz"]}, stage, module.model
        )


@torch.no_grad()
def test_infill_predictions_only_depend_on_visible_signals(tmp_path):
    args, bundle = _module_inputs(tmp_path, "age", infill="predicted")
    model = Sleep2worldFinetuning(args, bundle).model.eval()
    batch = _batch([torch.tensor(40), torch.tensor(65)])
    masks = [torch.tensor([True, False, True]), torch.tensor([False, True])]
    pooled, count = model(batch, hidden_masks=masks)
    assert count.tolist() == [2, 1]
    for signal in batch["tokens"].values():
        signal[torch.cat(masks)] += 50
    assert torch.equal(model(batch, hidden_masks=masks)[0], pooled)
    for signal in batch["tokens"].values():
        signal[1] += 50
    changed, _ = model(batch, hidden_masks=masks)
    assert not torch.equal(changed[0], pooled[0]) and torch.equal(changed[1], pooled[1])


@pytest.mark.parametrize("readout", ["visible", "predicted"])
@pytest.mark.parametrize("label", ["age", "sex"])
def test_whole_night_infill_steps_train_only_head_and_score_nights(tmp_path, readout, label):
    args, bundle = _module_inputs(tmp_path, label, preset="head_only", infill=readout)
    module = Sleep2worldFinetuning(args, bundle)
    batch = _batch([torch.tensor(40.0), torch.tensor(52.0)] if label == "age" else [torch.tensor(0), torch.tensor(1)])
    has_predictor = any(name.startswith("predictor.") for name, _ in module.model.named_parameters())
    assert has_predictor == (readout == "predicted")
    module.eval()
    module.train()
    if has_predictor:
        assert not module.model.predictor.training
    metrics = {}
    with patch.object(module, "log", side_effect=lambda key, val, **kw: metrics.update({key: val})):
        loss = module.training_step(batch, 0)
        assert loss.isfinite()
        loss.backward()
        assert {name for name, p in module.model.named_parameters() if p.grad is not None} == {
            name for name, _ in module.model.named_parameters() if name.startswith("head.")
        }
        module.on_train_epoch_end()
        module.eval()
        with torch.no_grad():
            module.validation_step(batch, 0)
            module.on_validation_epoch_end()
            module.test_step(batch, 0)
            module.on_test_epoch_end()
    for stage in ("val", "test"):
        assert math.isfinite(metrics[f"{stage}_loss"])
        key = "mae" if label == "age" else "episode_accuracy"
        assert math.isfinite(metrics[f"{stage}_{key}"])
    checkpoint = {}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["model_config"]["infill"]["readout"] == readout
    assert ("predictor" in checkpoint["model_config"]) == has_predictor
    assert "forecast" not in checkpoint["model_config"]


def _offline_head_inputs(tmp_path, label, readout):
    offline_args, offline_bundle = _module_inputs(tmp_path, label, preset="head_only")
    forecast = readout in ("last", "all")
    args, bundle = _module_inputs(
        tmp_path, label, preset="head_only", forecast=forecast, infill=None if forecast else readout
    )
    if forecast:
        raw = yaml.safe_load(args.config.read_text())
        raw["model"]["forecast"].update(readout=readout, lead_tokens=2, eval_context_tokens=1)
        args.config.write_text(yaml.safe_dump(raw))

    teacher = {}
    flags = []
    if bundle.model.predictor is not None:
        config = ModelConfig(
            bundle.model.channels, bundle.model.backbone, ProjectionConfig("simclr", True, 8, 4), bundle.model.predictor
        )
        teacher = Sleep2worldPretrainModel(config).state_dict()
        teacher_path = tmp_path / "pretraining.ckpt"
        torch.save(
            {
                "model_config": asdict(config),
                "state_dict": {
                    **{f"ema_model.{k}": v for k, v in teacher.items()},
                    **{f"model.{k}": v + 0.1 for k, v in teacher.items()},
                },
            },
            teacher_path,
        )
        offline_args.pretrained_backbone_path = str(teacher_path)
        flags = ["--pretrained-backbone-path", str(teacher_path)]
    offline = Sleep2worldFinetuning(offline_args, offline_bundle)
    with torch.no_grad():
        offline.model.head[-1].bias.add_(0.25)
        offline.ema_model.head[-1].bias.sub_(0.25)
        # The EMA may round frozen encoder weights even in a head-only run.
        offline.ema_model.backbone.fusion.query.add_(0.001)
    if offline.is_event_task:
        offline._event_eval_threshold = 0.73
    checkpoint = {"state_dict": offline.state_dict()}
    offline.on_save_checkpoint(checkpoint)
    path = tmp_path / "offline.ckpt"
    torch.save(checkpoint, path)
    cli = build_parser().parse_args(
        ["--offline-head", "--config", str(args.config), "--label-name", label, "--ckpt-path", str(path), *flags]
    )
    cli.device = cli.accelerator = "cpu"
    cli.results_root = tmp_path / "results"
    return cli, checkpoint, teacher


@pytest.mark.parametrize(
    ("label", "readout"), [("age", "visible"), ("age", "predicted"), ("ahi", "last"), ("arousal_coarse", "all")]
)
@torch.no_grad()
def test_offline_head_scores_with_offline_encoder_and_head_and_pretrained_predictor(tmp_path, label, readout):
    args, offline, teacher = _offline_head_inputs(tmp_path, label, readout)
    batch = _batch(
        [torch.tensor(46.0), torch.tensor(57.0)]
        if label == "age"
        else [torch.arange(t * 30).reshape(t, 30) % 2 for t in (3, 2)]
    )
    batch.update(tst=[2.5, 3], ahi=[2, 3], stage5=torch.full((2, 3), 2))

    def direct_test(*, model, ckpt_path, dataloaders):
        assert ckpt_path is None
        model.eval()
        model.on_test_start()
        assert model._get_eval_model() is model.ema_model
        for key, expected in offline["state_dict"].items():
            assert torch.equal(model.state_dict()[key], expected), key
        if readout != "visible":
            for copy in (model.model, model._get_eval_model()):
                for key, actual in copy.predictor.state_dict().items():
                    assert torch.equal(actual, teacher[f"predictor.{key}"]), key
        metrics = {}
        with patch.object(model, "log", side_effect=lambda name, value, **kw: metrics.update({name: float(value)})):
            model.test_step(batch, 0)
            model.on_test_epoch_end()
        assert math.isfinite(metrics["test_loss"])
        if label != "age":
            assert metrics[f"test_{label}_opt_threshold"] == 0.73
        return [metrics]

    with patch("sleep2world.infer.pl.Trainer") as trainer, patch("sleep2world.infer._build_inference_loader"):
        trainer.return_value.test.side_effect = direct_test
        run_inference(args)
        trainer.return_value.test.assert_called_once()
    manifest = json.loads(args.manifest_path.read_text())
    assert manifest["runtime"]["offline_head"] is True
    assert manifest["checkpoint"].get("pretrained_backbone_path") == args.pretrained_backbone_path
    if readout == "all":
        with Path(manifest["paths"]["lead_metrics_csv_path"]).open() as f:
            rows = list(csv.DictReader(f))
        assert [int(row["lead_tokens"]) for row in rows] == [1, 2]
        assert all(float(row[f"{label}_opt_threshold"]) == 0.73 for row in rows)
    else:
        assert "lead_metrics_csv_path" not in manifest["paths"]


@pytest.mark.parametrize(
    "problem,match",
    [
        ("encoder", "model.backbone.fusion.query"),
        ("missing", "model.head.1.weight"),
        ("missing_ema", "ema_model"),
        ("extra", "model.unexpected"),
        ("predictor", "ema_model.predictor.mask_token"),
        ("forecast", "offline"),
        ("infill", "offline"),
        ("backbone", "backbone"),
        ("channels", "channel"),
    ],
)
def test_offline_head_rejects_incompatible_checkpoint(tmp_path, problem, match):
    args, checkpoint, _ = _offline_head_inputs(tmp_path, "stage5", "last")
    state = checkpoint["state_dict"]
    config = checkpoint["model_config"]
    if problem == "encoder":
        state["model.backbone.fusion.query"] += 0.01
    elif problem == "missing":
        del state["model.head.1.weight"]
    elif problem == "missing_ema":
        checkpoint["state_dict"] = {k: v for k, v in state.items() if not k.startswith("ema_model.")}
    elif problem == "extra":
        state["model.unexpected"] = torch.ones(1)
    elif problem == "predictor":
        state["ema_model.predictor.mask_token"] = torch.zeros(1, 1, 8)
    elif problem == "backbone":
        config["backbone"]["chunk_tokens"] = 1
    elif problem == "channels":
        config["channels"].reverse()
    else:
        config[problem] = {"readout": "last" if problem == "forecast" else "visible"}
    torch.save(checkpoint, args.ckpt_path)
    with patch("sleep2world.infer.pl.Trainer") as trainer, patch("sleep2world.infer._build_inference_loader"):
        with pytest.raises((RuntimeError, ValueError), match=match):
            run_inference(args)
        trainer.return_value.test.assert_not_called()


@pytest.mark.parametrize("readout,label", [("last", "stage5"), ("predicted", "age")])
def test_offline_checkpoint_requires_offline_head_opt_in(tmp_path, readout, label):
    args, offline, _ = _offline_head_inputs(tmp_path, label, readout)
    args.offline_head = False

    def restore(*, model, ckpt_path, dataloaders):
        assert ckpt_path == args.ckpt_path
        model.on_load_checkpoint(offline)

    with patch("sleep2world.infer.pl.Trainer") as trainer, patch("sleep2world.infer._build_inference_loader"):
        trainer.return_value.test.side_effect = restore
        with pytest.raises(ValueError, match="differ in (forecast|infill) mode"):
            run_inference(args)
