from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F
import yaml

from sleep2world.common import apply_finetune_config
from sleep2world.metrics import ahi as ahi_module
from sleep2world.metrics.arousal_coarse import build_arousal_coarse_prediction_rows, compute_arousal_coarse_metrics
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
    module.on_load_checkpoint({key: value for key, value in checkpoint.items() if key != "ahi_eval_threshold"})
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


def test_ahi_events_do_not_merge_across_unscored_gap():
    # Two scored stretches (seconds 0-19 and 40-59) around an unscored gap; each holds one 12 s event.
    second_valid_mask = np.zeros(60, dtype=np.bool_)
    second_valid_mask[:20] = True
    second_valid_mask[40:] = True
    truth = np.zeros(40, dtype=np.int64)
    truth[8:32] = 1  # Compressed view: seconds 8-19 and 40-51 look like one 24 s event.
    score = np.where(truth == 1, 0.9, 0.05).astype(np.float32)
    tst_hours = 4.0
    record = {
        "path": "rec_a.npz",
        "token_start": 0,
        "truth": truth,
        "score": score,
        "true_ahi": np.float32(2 / tst_hours),
        "tst_hours": np.float32(tst_hours),
        "stage5": np.array([2, 2], dtype=np.int64),
        "second_valid_mask": second_valid_mask,
    }

    prepared = ahi_module._prepare_ahi_record(record)
    assert prepared.gt_segments == [[8, 19], [40, 51]]
    assert not prepared.sleep_mask[20:40].any()

    metrics, threshold = ahi_module.compute_ahi_event_metrics([record], threshold=0.5)

    assert threshold == 0.5
    assert metrics["ahi_event_precision"] == 1.0
    assert metrics["ahi_event_recall"] == 1.0
    # Two predicted runs over four hours match the scalar AHI; a merged run would halve the prediction.
    assert metrics["ahi_mae"] == pytest.approx(0.0)


def test_merge_intervals_never_bridges_unscored_seconds():
    scored_mask = np.ones(20, dtype=np.bool_)
    scored_mask[4:6] = False
    # A two-second unscored gap stays a boundary; a two-second scored gap is still bridged.
    assert ahi_module.merge_intervals([[0, 3], [6, 10]], scored_mask=scored_mask) == [[0, 3], [6, 10]]
    assert ahi_module.merge_intervals([[10, 12], [15, 18]], scored_mask=scored_mask) == [[10, 18]]


def test_ahi_short_unscored_gap_does_not_create_qualifying_event():
    # Positives at seconds 0-3 and 6-10 around unscored seconds 4-5: merging would yield an 11 s event.
    second_valid_mask = np.ones(30, dtype=np.bool_)
    second_valid_mask[4:6] = False
    full_truth = np.zeros(30, dtype=np.int64)
    full_truth[0:4] = 1
    full_truth[6:11] = 1
    truth = full_truth[second_valid_mask]
    record = {
        "truth": truth,
        "score": np.where(truth == 1, 0.9, 0.05).astype(np.float32),
        "true_ahi": np.float32(0.0),
        "tst_hours": np.float32(4.0),
        "stage5": np.array([2], dtype=np.int64),
        "second_valid_mask": second_valid_mask,
    }

    prepared = ahi_module._prepare_ahi_record(record)
    assert prepared.gt_segments == []
    (tp, fp, fn), _, _ = ahi_module._evaluate_prepared_ahi_record(prepared, threshold=0.5)
    assert (tp, fp, fn) == (0, 0, 0)


def test_arousal_coarse_pools_events_and_seconds_and_uses_full_night_indices():
    truth = np.zeros((3, 30), dtype=np.uint8)
    truth[0, 4] = truth[0, 6:9] = truth[0, 18:21] = truth[1, :3] = 1
    score = np.full((3, 30), 0.1, dtype=np.float32)
    # One prediction covers two GT events (one match); the 1 s gap before the next prediction stays open.
    score[0, 3:9] = score[0, 10:13] = score[0, 18:20] = score[1, :3] = score[2, 20:23] = 0.8
    nights = [
        dict(path=str(i), token_start=4, truth=truth[i], score=score[i], tst_hours=hours, true_event_count_full_night=n)
        for i, (hours, n) in enumerate([(2, 5), (4, 4), (1.5, 100)])
    ]
    records = [*nights, nights[0]]  # DistributedSampler padding must not change any pooled result.
    metrics, threshold = compute_arousal_coarse_metrics(records, threshold=0.5)
    assert threshold == 0.5
    assert metrics == pytest.approx(
        {
            "arousal_coarse_event_precision": 2 / 4,
            "arousal_coarse_event_recall": 2 / 4,
            "arousal_coarse_event_f1": 0.5,
            "arousal_coarse_event_support": 4,
            "arousal_coarse_pointwise_precision": 7 / 15,
            "arousal_coarse_pointwise_recall": 7 / 10,
            "arousal_coarse_pointwise_f1": 14 / 25,
            "arousal_coarse_pointwise_auprc": 0.9 * 9 / 17 + 0.1 * 10 / 90,
            "arousal_coarse_index_per_hour_pearson": 1,
            "arousal_coarse_index_per_hour_mae": 1.125,
            "arousal_coarse_index_per_hour_bias": -1.125,
            "arousal_coarse_opt_threshold": 0.5,
        }
    )
    rows = build_arousal_coarse_prediction_rows(records, threshold)
    assert [row["path"] for row in rows] == ["0", "1", "2"]
    row = rows[0]
    assert row["token_start"] == 4 and row["n_predicted_seconds"] == 30
    assert row["pred_event_count"] == 2 and row["true_event_count_full_night"] == 5
    assert row["pred_arousal_coarse_index_per_hour"] == 1 and row["true_arousal_coarse_index_per_hour"] == 2.5
    assert np.flatnonzero(row["prediction"]).tolist() == [3, 4, 5, 6, 7, 8, 10, 11, 12]


def test_arousal_coarse_fits_largest_tied_threshold_and_requires_validation_events():
    truth = np.zeros(30, dtype=np.uint8)
    truth[5:8] = 1
    record = dict(
        path="night",
        token_start=0,
        truth=truth,
        score=np.where(truth, 0.75, 0.5),
        tst_hours=1.5,
        true_event_count_full_night=1,
    )
    metrics, threshold = compute_arousal_coarse_metrics([record])
    assert threshold == 0.74 and metrics["arousal_coarse_event_f1"] == 1
    assert np.isnan(metrics["arousal_coarse_index_per_hour_mae"])
    record["truth"] = np.zeros_like(truth)
    with pytest.raises(ValueError, match="No ground-truth"):
        compute_arousal_coarse_metrics([record])
    with pytest.raises(ValueError, match="No ground-truth"):
        compute_arousal_coarse_metrics([])
    metrics, _ = compute_arousal_coarse_metrics([record], threshold=threshold)
    assert all(metrics[f"arousal_coarse_event_{key}"] == 0 for key in ("precision", "recall", "f1", "support"))
    assert np.isnan(metrics["arousal_coarse_pointwise_auprc"])
