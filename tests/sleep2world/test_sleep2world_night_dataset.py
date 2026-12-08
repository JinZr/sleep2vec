from dataclasses import replace
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from sleep2vec2.data.default_dataset import SampleIndex as ForeignSampleIndex
from sleep2world.config import load_pretrain_config
from sleep2world.data.loaders import build_pretrain_dataloaders
from sleep2world.data.night_dataset import NightDataset, SampleIndex

DATA_ARGS = {
    "channel_names": ["ecg", "breath"],
    "channel_input_dims": {"ecg": 2, "breath": 3},
    "channel_aliases": {"breath": "psg_breath"},
    "max_tokens": 6,
}
PRETRAIN_CONFIG = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_pretrain.yaml"


@pytest.fixture
def night_index(tmp_path):
    rows = []
    for name, duration, split, signals in [
        ("paired", 240, "train", {"ecg": np.arange(16), "psg_breath": np.arange(15)[:, None] + 100}),
        ("single", 115, "train", {"ecg": np.arange(12) + 20}),
        ("mismatched", 180, "train", {"ecg": np.arange(12), "breath": np.arange(6)}),
        ("empty", 120, "train", {"unused": np.arange(8)}),
        ("heldout", 120, "val", {"breath": np.arange(12)}),
    ]:
        path = tmp_path / f"{name}.npz"
        np.savez(path, **signals)
        rows.append({"path": str(path), "duration": duration, "split": split})
    path = tmp_path / "index.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_csv_nights_and_preset_round_trip(night_index, tmp_path):
    preset = tmp_path / "train.pkl"
    dataset = NightDataset(**DATA_ARGS, index=night_index, split="train", save_preset_path=preset)
    restored = NightDataset(**DATA_ARGS, load_preset_path=preset, split="train")
    assert restored.data == dataset.data
    records = {Path(record.path).stem: (record, restored[i]) for i, record in enumerate(restored.data)}
    assert set(records) == {"paired", "single"}

    paired, sample = records["paired"]
    assert (paired.start, paired.end) == (0, 6)
    assert paired.payload["available_channels"] == ["ecg", "breath"]
    assert (sample["id"], sample["length"]) == (paired.id, 5)
    torch.testing.assert_close(sample["tokens"]["ecg"], torch.arange(10, dtype=torch.float32).view(5, 2))
    torch.testing.assert_close(sample["tokens"]["breath"], torch.arange(100, 115, dtype=torch.float32).view(5, 3))
    single, sample = records["single"]
    assert (single.start, single.end) == (0, 3)
    assert single.payload["available_channels"] == ["ecg"]
    assert set(sample["tokens"]) == {"ecg"}
    torch.testing.assert_close(sample["tokens"]["ecg"], torch.arange(20, 26, dtype=torch.float32).view(3, 2))


def test_sleep2vec2_preset_and_reject_windowed_records(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, psg_breath=np.arange(12))
    night = ForeignSampleIndex("night-id", str(path), 0, 4, {"available_channels": ["breath"]}, {"split": "train"})
    preset = tmp_path / "old.pkl"
    preset.write_bytes(pickle.dumps([night]))
    restored = NightDataset(**DATA_ARGS, load_preset_path=preset, split="train")
    assert isinstance(restored.data[0], SampleIndex)
    sample = restored[0]
    assert sample["id"] == "night-id"
    torch.testing.assert_close(sample["tokens"]["breath"], torch.arange(12, dtype=torch.float32).view(4, 3))

    for invalid in ([night, replace(night, id="another")], [replace(night, start=1)], [replace(night, end=7)]):
        preset.write_bytes(pickle.dumps(invalid))
        with pytest.raises(ValueError):
            NightDataset(**DATA_ARGS, load_preset_path=preset, split="train")


def test_loaders_collate_mixed_nights(night_index):
    views_cfg = replace(load_pretrain_config(PRETRAIN_CONFIG).data.views, channel_groups={"all": ["ecg", "breath"]})
    train, val = build_pretrain_dataloaders(
        **DATA_ARGS,
        views_cfg=views_cfg,
        index=night_index,
        preset_path=None,
        batch_size=2,
        num_workers=0,
        val_num_workers=0,
    )
    assert isinstance(train.sampler, RandomSampler) and train.drop_last
    assert isinstance(val.sampler, SequentialSampler) and not val.drop_last
    assert not train.persistent_workers and not val.persistent_workers
    assert train.pin_memory == val.pin_memory == torch.cuda.is_available()
    batch = next(iter(train))
    assert batch["length"].dtype == torch.long
    assert batch["available_channel_mask"].dtype == torch.bool
    assert sorted(batch["length"].tolist()) == [3, 5]
    expected = {sample["id"]: sample for sample in train.dataset}
    assert set(batch["id"]) == expected.keys()
    for i, sample_id in enumerate(batch["id"]):
        sample = expected[sample_id]
        for c, name in enumerate(DATA_ARGS["channel_names"]):
            length = sample["length"]
            present = name in sample["tokens"]
            assert batch["length"][i] == length
            assert batch["available_channel_mask"][i, c].item() == present
            tokens = batch["tokens"][name]
            assert tokens.shape == (2, 5, DATA_ARGS["channel_input_dims"][name])
            if present:
                torch.testing.assert_close(tokens[i, :length], sample["tokens"][name])
            assert not tokens[i, length if present else 0 :].any()
    heldout = next(iter(val))
    assert heldout["available_channel_mask"].tolist() == [[False, True]]
    assert heldout["length"].tolist() == [4]
    assert heldout["views"]["night"].tolist() == [0] * (1 + views_cfg.num_crops)


def test_persistent_workers_redraw_training_views_and_repeat_validation_views(tmp_path):
    path = tmp_path / "night.npz"
    np.savez(path, ecg=np.arange(64))
    preset = tmp_path / "nights.pkl"
    records = [
        SampleIndex(split, str(path), 0, 32, {"available_channels": ["ecg"]}, {"split": split})
        for split in ("train", "val")
    ]
    preset.write_bytes(pickle.dumps(records))
    views_cfg = replace(
        load_pretrain_config(PRETRAIN_CONFIG).data.views,
        hidden_block_tokens=[1, 3],
        crop_tokens=[4, 12],
        channel_groups={"all": ["ecg"]},
    )
    train, val = build_pretrain_dataloaders(
        **{**DATA_ARGS, "max_tokens": 32},
        views_cfg=views_cfg,
        index=None,
        preset_path=preset,
        batch_size=1,
        num_workers=1,
        val_num_workers=1,
    )
    assert train.persistent_workers and val.persistent_workers
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        (first_train,) = train
        (second_train,) = train
        assert not torch.equal(first_train["views"]["visible_pos"], second_train["views"]["visible_pos"])
        (first_val,) = val
        (second_val,) = val
        torch.testing.assert_close(first_val["views"], second_val["views"])
