import argparse
import csv
import importlib
import json

import pytest
import torch

PACKAGES = ("sleep2vec", "sleep2vec2", "sleep2expert")


@pytest.mark.parametrize("package_name", PACKAGES)
def test_stage5_export_retains_unknown_epochs_but_excludes_padding(package_name):
    inference_mod = importlib.import_module(f"{package_name}.sleep2vec_inference")
    args = argparse.Namespace(is_multilabel=False, is_classification=True, label_name="stage5")
    batch = {
        "id": ["sample-a", "sample-b"],
        "metadata": {"path": ["a.npz", "b.npz"]},
        "token_start": torch.tensor([0, 7]),
        "length": torch.tensor([3, 2]),
    }
    classes = torch.tensor([[0, 1, 4, 2, 3], [2, 3, 1, 0, 4]])
    logits = torch.nn.functional.one_hot(classes, num_classes=5).float() * 3
    targets = torch.tensor([[0, -1, 4, -1, -1], [-1, -1, -1, -1, -1]])

    records = inference_mod.extract_prediction_records(args, batch, logits, targets)
    rows = inference_mod.build_prediction_rows(records)

    assert rows[0]["prediction_full"] == [0, 1, 4]
    assert rows[0]["token_lengths"] == [3]
    assert rows[0]["token_starts"] == [0]
    assert rows[0]["groundtruth"] == [0, 4]
    assert rows[0]["prediction"] == [0, 4]
    assert rows[0]["n_predictions"] == 2
    assert rows[0]["prob_0"] == pytest.approx(torch.softmax(logits[0, [0, 2]], dim=-1)[:, 0].tolist())
    assert rows[1]["prediction_full"] == [2, 3]
    assert rows[1]["token_lengths"] == [2]
    assert rows[1]["token_starts"] == [7]
    assert rows[1]["groundtruth"] == rows[1]["prediction"] == rows[1]["prob_0"] == []
    assert rows[1]["n_predictions"] == 0


@pytest.mark.parametrize("package_name", PACKAGES)
def test_stage5_full_export_orders_windows_and_deduplicates_ddp_padding(package_name):
    inference_mod = importlib.import_module(f"{package_name}.sleep2vec_inference")
    args = argparse.Namespace(is_multilabel=False, is_classification=True, label_name="stage5")
    batch = {
        "id": ["night-3", "night-5", "night-0"],
        "metadata": {"path": ["night.npz"] * 3},
        "token_start": torch.tensor([3, 5, 0]),
        "length": torch.tensor([2, 1, 3]),
    }
    classes = torch.tensor([[3, 4, 0], [2, 0, 0], [0, 1, 2]])
    logits = torch.nn.functional.one_hot(classes, num_classes=5).float() * 3
    targets = torch.tensor([[-1, 4, -1], [-1, -1, -1], [0, -1, 2]])
    records = inference_mod.extract_prediction_records(args, batch, logits, targets)

    rows = inference_mod.build_prediction_rows([*records, records[0]])

    assert len(rows) == 1
    assert rows[0]["prediction_full"] == [0, 1, 2, 3, 4, 2]
    assert rows[0]["token_starts"] == [0, 3, 5]
    assert rows[0]["token_lengths"] == [3, 2, 1]
    assert rows[0]["n_windows"] == 3
    assert rows[0]["prediction"] == rows[0]["groundtruth"] == [0, 2, 4]


@pytest.mark.parametrize("package_name", PACKAGES)
def test_stage5_exports_entirely_unlabeled_test_epoch_to_csv(package_name, tmp_path):
    finetuning_cls = importlib.import_module(f"{package_name}.sleep2vec_finetuning").Sleep2vecFinetuning
    results_mod = importlib.import_module(f"{package_name}.results")
    module = finetuning_cls.__new__(finetuning_cls)
    torch.nn.Module.__init__(module)
    csv_path = tmp_path / "predictions.csv"
    module.args = argparse.Namespace(
        label_name="stage5",
        device="cpu",
        is_classification=True,
        is_seq=True,
        output_dim=5,
        inference_prediction_csv_path=str(csv_path),
    )
    module._stage_outputs = {"test": []}
    module._prediction_records = {"test": []}
    module.model_averager = None
    logits = torch.nn.functional.one_hot(torch.tensor([[3, 4]]), num_classes=5).float()
    module.model = lambda _batch: logits
    batch = {
        "id": ["night"],
        "metadata": {"path": ["night.npz"]},
        "token_start": torch.tensor([0]),
        "length": torch.tensor([2]),
        "tokens": {"stage5": torch.tensor([[-1, -1]])},
    }

    module.test_step(batch, 0)
    module.on_test_epoch_end()
    results_mod.save_prediction_csv(module.prediction_rows, str(csv_path), module.args)

    with csv_path.open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["path"] == "night.npz"
    assert json.loads(row["prediction_full"]) == [3, 4]
    assert json.loads(row["token_lengths"]) == [2]
    assert json.loads(row["prediction"]) == json.loads(row["groundtruth"]) == []
    assert int(row["n_predictions"]) == 0
