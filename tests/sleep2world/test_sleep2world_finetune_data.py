import csv
import pickle

import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from sleep2vec2.data.default_dataset import SampleIndex as ForeignIndex
from sleep2world.data.collate import collate_nights
from sleep2world.data.loaders import build_finetune_dataloaders
from sleep2world.data.night_dataset import NightDataset

CHANNELS = dict(
    channel_names=["ppg", "accel", "ecg"],
    channel_input_dims={"ppg": 2, "accel": 1, "ecg": 1},
    channel_aliases={"ppg": "pulse"},
    input_channels=["ppg", "accel"],
    max_tokens=32,
)


@pytest.mark.parametrize("use_preset", [False, True])
def test_labelled_nights_trim_remap_and_batch(tmp_path, use_preset, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    rows = []
    for name, split, site, n, labels in [
        ("train", "train", "northern-clinic", 4, [0, 1, 2, 3]),
        ("val1", "val", "northern-clinic", 6, [0, 1, 2, 3, 4]),
        ("val2", "val", "northern-clinic", 3, [4, -1, 2]),
        ("no_accel", "val", "northern-clinic", 3, [0, 1, 2]),
        ("no_stage", "val", "northern-clinic", 3, None),
        ("too_short", "val", "northern-clinic", 5, [1, 2, 3]),
        ("other", "val", "southern-clinic", 4, [0, 1, 2, 3]),
        ("test", "test", "southern-clinic", 3, [4, 3, 2]),
    ]:
        path = tmp_path / f"{name}.npz"
        arrays = {"pulse": np.arange(n * 2), "ecg": np.arange(n)}
        if name != "no_accel":
            arrays["accel"] = np.arange(n)
        if labels is not None:
            arrays["stage5"] = np.asarray(labels).reshape(-1, 1)
        np.savez(path, **arrays)
        rows.append(dict(path=str(path), duration=30 * n, split=split, source=site, visit=name))

    index = tmp_path / "index.csv"
    preset = tmp_path / "preset.pkl"
    if use_preset:
        # A pretraining preset can omit stage5 from the channels it scanned.
        payload = {"available_channels": ["ppg", "ecg"]}
        records = [
            ForeignIndex(i, row["path"], 0, row["duration"] // 30, payload.copy(), row) for i, row in enumerate(rows)
        ]
        preset.write_bytes(pickle.dumps(records))
    else:
        with index.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    train, val, test = build_finetune_dataloaders(
        **CHANNELS,
        index=None if use_preset else index,
        preset_path=preset if use_preset else None,
        train_dataset_names=["north"],
        test_dataset_names=["south"],
        batch_size=2,
        num_workers=0,
        load_test=True,
        label_name="stage4",
        is_seq=True,
        is_classification=True,
    )
    assert all(not loader.pin_memory for loader in (train, val, test))
    assert isinstance(train.sampler, RandomSampler)
    assert isinstance(val.sampler, SequentialSampler)
    assert len(train.dataset) == len(test.dataset) == 1
    assert test.dataset[0]["metadata"]["visit"] == "test"

    batch = next(iter(val))
    assert [record.metadata["visit"] for record in val.dataset.data] == ["val1", "val2"]
    assert batch["path"] == [str(tmp_path / "val1.npz"), str(tmp_path / "val2.npz")]
    assert batch["source"] == ["northern-clinic"] * 2
    assert batch["length"].tolist() == [5, 3]
    torch.testing.assert_close(batch["labels"], torch.tensor([[0, 1, 1, 2, 3], [3, -1, 1, -1, -1]]))
    assert batch["available_channel_mask"].tolist() == [[True, True, False]] * 2
    assert list(batch["tokens"]) == CHANNELS["input_channels"]
    for name in CHANNELS["input_channels"]:
        assert torch.equal(batch["tokens"][name], torch.cat([sample["tokens"][name] for sample in val.dataset]))
    assert "views" not in batch


@pytest.mark.parametrize(
    ("name", "classification", "value", "expected"),
    [
        ("sex", True, "Female", 0),
        ("custom_bin", True, "X", 1),
        ("age", False, "38.75", 38.75),
        ("custom_cont", False, -3.5, -3.5),
    ],
)
def test_metadata_targets_from_foreign_preset(tmp_path, name, classification, value, expected):
    path = tmp_path / "night.npz"
    np.savez(path, pulse=np.arange(6), accel=np.arange(3), ecg=np.arange(3))
    payload = {"available_channels": ["ppg", "accel", "ecg"]}
    metadata = {"split": "test", "source": "clinic-C", name: value}
    records = [
        ForeignIndex("old-id", str(path), 0, 3, payload, metadata),
        ForeignIndex("other-site", str(path), 0, 3, payload, {**metadata, "source": "other", name: None}),
    ]
    preset = tmp_path / "preset.pkl"
    preset.write_bytes(pickle.dumps(records))
    dataset = NightDataset(
        **CHANNELS,
        split="test",
        sources=["clinic"],
        load_preset_path=preset,
        label_name=name,
        is_classification=classification,
    )
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["id"] == "old-id"
    assert set(sample["tokens"]) == {"ppg", "accel"}
    torch.testing.assert_close(sample["labels"], torch.tensor(expected))
    assert sample["metadata"]["path"] == str(path)


def test_binary_csv_column_uses_numeric_labels(tmp_path):
    index = tmp_path / "numeric.csv"
    with index.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split", "duration", "condition"])
        for i, value in enumerate(["1.00", "0.00"]):
            path = tmp_path / f"{i}.npz"
            np.savez(path, pulse=np.arange(4), accel=np.arange(2))
            writer.writerow([path, "train", 60, value])
    dataset = NightDataset(**CHANNELS, split="train", index=index, label_name="condition", is_classification=True)
    batch = collate_nights(list(dataset), CHANNELS["channel_names"])
    torch.testing.assert_close(batch["labels"], torch.tensor([1, 0]))
    assert batch["source"] == [str(index), str(index)]


@pytest.mark.parametrize(
    ("name", "classification", "value"),
    [("sex", True, "unknown"), ("age", False, None), ("custom", True, 3), ("custom", True, "1.00")],
)
def test_bad_metadata_fails_during_construction(tmp_path, name, classification, value):
    path = tmp_path / "night.npz"
    np.savez(path, pulse=np.arange(6), accel=np.arange(3))
    metadata = {"split": "val"}
    if value is not None:
        metadata[name] = value
    record = ForeignIndex(1, str(path), 0, 3, {"available_channels": ["ppg", "accel"]}, metadata)
    preset = tmp_path / "preset.pkl"
    preset.write_bytes(pickle.dumps([record]))
    with pytest.raises(
        ValueError, match=f"invalid or missing '{name}' labels for 1/1 samples after split/source filtering"
    ):
        NightDataset(
            **CHANNELS, split="val", load_preset_path=preset, label_name=name, is_classification=classification
        )
