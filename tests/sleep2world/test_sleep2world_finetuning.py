from argparse import Namespace
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
import yaml

from sleep2world.common import apply_finetune_config
from sleep2world.data.collate import collate_nights
from sleep2world.downstream_model import Sleep2worldDownstreamModel
from sleep2world.infer import build_parser, run_inference
from sleep2world.sleep2world_finetuning import Sleep2worldFinetuning


def _module_inputs(tmp_path, label, preset="full", input_channels=None):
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


@pytest.mark.parametrize("reordered_epoch", [None, 0, 1])
def test_averaged_inference_checks_every_checkpoint_order(tmp_path, reordered_epoch):
    args, bundle = _module_inputs(tmp_path, "age")
    module = Sleep2worldFinetuning(args, bundle)
    for epoch in range(2):
        checkpoint = {"state_dict": module.state_dict()}
        module.on_save_checkpoint(checkpoint)
        if epoch == reordered_epoch:
            checkpoint["model_config"]["channels"].reverse()
        path = tmp_path / f"epoch={epoch}.ckpt"
        torch.save(checkpoint, path)

    inference_args = build_parser().parse_args(
        ["--config", str(args.config), "--label-name", "age", "--ckpt-path", str(path), "--avg-ckpts", "2"]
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
