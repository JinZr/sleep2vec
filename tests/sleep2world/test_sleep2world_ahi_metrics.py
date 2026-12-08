from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
import yaml

from sleep2world.common import apply_finetune_config
from sleep2world.sleep2world_finetuning import Sleep2worldFinetuning


@pytest.fixture
def module(tmp_path):
    config_dir = Path(__file__).resolve().parents[2] / "configs/sleep2world"
    config = yaml.safe_load((config_dir / "sleep2world_large_finetune_ahi_ppg.yaml").read_text())
    ppg = next(ch for ch in config["model"]["channels"] if ch["name"] == "ppg")
    ppg.update(input_dim=4, tokenizer={"name": "linear", "out_dim": 4})
    config["model"]["channels"] = [ppg]
    config["model"]["backbone"].update(
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        config_overrides={"intermediate_size": 8, "max_position_embeddings": 8},
    )
    config["finetune"]["loss"]["pos_weight"] = 2
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(config))
    args = Namespace(
        config=path,
        label_name="ahi",
        device="cpu",
        ckpt_path=None,
        pretrained_backbone_path=None,
        ahi_val_search_thresholds=(0.4, 0.7, 0.9),
        inference_prediction_csv_path="predictions.csv",
    )
    bundle, _ = apply_finetune_config(args)
    return Sleep2worldFinetuning(args, bundle)


@pytest.fixture
def nights():
    length = torch.tensor([2, 3, 1])
    labels = torch.zeros(3, 3, 30)
    labels[0, 0, 1:13] = 1
    labels[1, 0, 1:13] = labels[1, 1, 5:17] = 1
    labels[0, 1, -1] = -1
    stage5 = torch.full((3, 3), 2)
    for i, n in enumerate(length):
        labels[i, n:] = -1
        stage5[i, n:] = -1
    return {
        "path": ["one", "two", "zero"],
        "length": length,
        "labels": labels,
        "stage5": stage5,
        "ahi": torch.tensor([0.5, 1.0, 0.0]),
        "tst": torch.tensor([2.0, 2.0, 2.0]),
    }


def test_ahi_train_loss_and_pointwise_counts(module, nights):
    targets = nights["labels"]
    logits = torch.where(targets == 1, 0.8, 0.2).logit().requires_grad_()
    logits.data[0, 0, 0] = 2
    valid = targets != -1
    expected = F.binary_cross_entropy_with_logits(
        logits, targets.clamp_min(0), weight=(1 + (targets == 1).float()), reduction="none"
    )[valid].mean()
    metrics = {}
    with (
        patch.object(module.model, "forward", return_value=logits),
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        loss = module.training_step(nights, 0)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert torch.all(logits.grad[~valid] == 0)
        module.on_train_epoch_end()
    assert metrics["train_ahi_pointwise_precision"] == pytest.approx(36 / 37)
    assert metrics["train_ahi_pointwise_recall"] == 1
    assert metrics["train_ahi_pointwise_accuracy"] == pytest.approx((valid.sum().item() - 1) / valid.sum().item())


def test_validation_threshold_persists_and_scores_test_without_search(module, nights):
    targets = nights["labels"]
    val_logits = torch.where(targets == 1, 0.8, 0.2).logit()
    metrics = {}
    module.eval()
    with pytest.raises(ValueError, match="ahi_eval_threshold"):
        module.on_test_start()
    with (
        patch.object(module._get_eval_model(), "forward", return_value=val_logits),
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        module.validation_step(nights, 0)
        module.on_validation_epoch_end()
        # One, two and zero events respectively, each over two hours of sleep.
        assert metrics["val_ahi_pearson"] == pytest.approx(1)
        assert metrics["val_ahi_mae"] == 0 and metrics["val_ahi_event_f1"] == 1
        assert metrics["val_ahi_opt_threshold"] == 0.7
        module.test_step(nights, 0)
        module.on_test_epoch_end()
        assert [row["pred_ahi"] for row in module.prediction_rows] == [0.5, 1.0, 0.0]
        assert [row["n_predictions"] for row in module.prediction_rows] == [59, 90, 30]
        assert module.prediction_rows[0]["prediction"] == module.prediction_rows[0]["groundtruth"]
        assert module.prediction_rows[0]["prob"] == pytest.approx(
            torch.sigmoid(val_logits[0])[targets[0] != -1].tolist()
        )
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["ahi_eval_threshold"] == 0.7
    module.on_load_checkpoint({"state_dict": checkpoint["state_dict"]})
    with pytest.raises(ValueError, match="ahi_eval_threshold"):
        module.on_test_start()
    module.on_load_checkpoint(checkpoint)
    module.on_test_start()
    test_logits = torch.where(targets == 1, 0.6, 0.2).logit()
    with (
        patch.object(module._get_eval_model(), "forward", return_value=test_logits),
        patch.object(module, "log", side_effect=lambda k, v, **kw: metrics.update({k: v})),
    ):
        module.test_step(nights, 0)
        module.on_test_epoch_end()
    assert metrics["test_ahi_opt_threshold"] == 0.7
    assert metrics["test_ahi_mae"] == pytest.approx(0.5)
    assert all(row["pred_ahi"] == 0 and row["ahi_threshold"] == 0.7 for row in module.prediction_rows)
