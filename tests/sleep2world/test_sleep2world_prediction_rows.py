from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sleep2world.config import load_finetune_config
from sleep2world.sleep2world_finetuning import Sleep2worldFinetuning
from sleep2world.sleep2world_inference import build_prediction_rows, extract_prediction_records


def test_scored_stage_predictions_and_full_stage5_timeline():
    logits = torch.tensor([[[2.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 3.0, 0.0], [1.0, 2.0, 3.0]]])
    labels = torch.tensor([[0, -1, 1, -1]])
    batch = {"path": ["n"], "length": torch.tensor([3])}
    for stage in ("stage3", "stage5"):
        args = SimpleNamespace(is_seq=True, is_classification=True, label_name=stage)
        records = extract_prediction_records(args, batch, logits, labels)
        (row,) = build_prediction_rows(records + records)
        expected = {
            "path": "n",
            "n_windows": 1,
            "token_starts": [0],
            "n_predictions": 2,
            "groundtruth": [0, 1],
            "prediction": [0, 1],
        }
        if stage == "stage5":
            expected.update(prediction_full=[0, 2, 1], token_lengths=[3])
        for c in range(3):
            expected[f"logit_{c}"] = logits[0, [0, 2], c].tolist()
            expected[f"prob_{c}"] = logits.softmax(-1)[0, [0, 2], c].tolist()
        assert row == expected


@pytest.mark.parametrize("label", ["sex", "age"])
def test_metadata_prediction_rows(label):
    args = SimpleNamespace(is_seq=False, is_classification=label == "sex", label_name=label)
    logits = torch.tensor([[0.0, 1.0]]) if label == "sex" else torch.tensor([[35.25]])
    truth = torch.tensor([1]) if label == "sex" else torch.tensor([36.5])
    records = extract_prediction_records(args, {"path": ["night"]}, logits, truth)
    (row,) = build_prediction_rows(records)
    expected = {
        "path": "night",
        "n_windows": 1,
        "token_starts": [0],
        "n_predictions": 1,
        "groundtruth": truth.item(),
        "prediction": 1 if label == "sex" else 35.25,
    }
    if label == "sex":
        p0, p1 = logits.softmax(-1)[0].tolist()
        expected.update(logit_0=0.0, logit_1=1.0, logit=1.0, prob_0=p0, prob_1=p1)
    assert row == expected


def test_export_gate_preserves_unscored_stage5_night():
    cfg = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml"
    bundle = load_finetune_config(cfg)
    bundle.model.channels = bundle.model.channels[:1]
    ch = bundle.model.channels[0]
    ch.input_dim = ch.tokenizer.out_dim = 4
    backbone = bundle.model.backbone
    backbone.hidden_size, backbone.num_hidden_layers, backbone.num_attention_heads = 4, 1, 1
    backbone.config_overrides = {"max_position_embeddings": 4, "intermediate_size": 8}
    args = SimpleNamespace(
        output_dim=5,
        is_seq=True,
        is_classification=True,
        device="cpu",
        pretrained_backbone_path=None,
        ckpt_path=None,
        label_name="stage5",
        stage_names=["W", "N1", "N2", "N3", "REM"],
        inference_prediction_csv_path="predictions.csv",
    )
    module = Sleep2worldFinetuning(args, bundle).eval()
    logits = torch.tensor([[[0.0, 2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0, 0.0]]])
    batch = {"path": ["night"], "length": torch.tensor([2]), "labels": torch.full((1, 3), -1)}
    with patch.object(module._get_eval_model(), "forward", return_value=logits):
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
        assert not module.prediction_rows
        module.test_step(batch, 0)
        module.on_test_epoch_end()
        (row,) = module.prediction_rows
        assert row["prediction_full"] == [1, 2] and row["token_lengths"] == [2]
        assert row["groundtruth"] == [] and row["logit_0"] == [] and row["n_predictions"] == 0
        args.inference_prediction_csv_path = None
        module.test_step(batch, 0)
        module.on_test_epoch_end()
        assert not module.prediction_rows
