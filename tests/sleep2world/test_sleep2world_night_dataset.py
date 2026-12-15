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
from sleep2world.data.collate import collate_nights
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


def test_loaders_collate_mixed_nights(night_index, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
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
    assert train.prefetch_factor is None and val.prefetch_factor is None
    assert not train.pin_memory and not val.pin_memory
    batch = next(iter(train))
    assert "probe_labels" not in batch and "probe_labels" not in train.dataset[0]
    assert "probe_events" not in batch and "probe_events" not in train.dataset[0]
    assert batch["length"].dtype == torch.long
    assert batch["available_channel_mask"].dtype == torch.bool
    assert sorted(batch["length"].tolist()) == [3, 5]
    expected = {sample["id"]: sample for sample in train.dataset}
    assert set(batch["id"]) == expected.keys()
    samples = [expected[sample_id] for sample_id in batch["id"]]
    assert batch["length"].tolist() == [sample["length"] for sample in samples]
    assert list(batch["tokens"]) == DATA_ARGS["channel_names"]
    for c, name in enumerate(DATA_ARGS["channel_names"]):
        assert batch["available_channel_mask"][:, c].tolist() == [name in sample["tokens"] for sample in samples]
        assert torch.equal(
            batch["tokens"][name], torch.cat([sample["tokens"][name] for sample in samples if name in sample["tokens"]])
        )
    heldout = next(iter(val))
    assert list(heldout["tokens"]) == ["breath"]
    assert heldout["available_channel_mask"].tolist() == [[False, True]]
    assert heldout["length"].tolist() == [4]
    assert heldout["views"]["night"].tolist() == [0] * (1 + views_cfg.num_crops)


@pytest.mark.parametrize("name", ["ahi", "sex", "age", "unknown"])
def test_probe_rejects_non_staging_task_before_reading_index(tmp_path, name):
    with pytest.raises(ValueError, match=f"built-in staging task.*{name}"):
        NightDataset(**DATA_ARGS, index=tmp_path / "unused.csv", split="train", probe_label_name=name)


@pytest.mark.parametrize(
    ("label", "expected"),
    [("stage5", [0, 2, 3, 4, -1]), ("stage4", [0, 1, 2, 3, -1]), ("stage3", [0, 1, 1, 2, -1])],
)
def test_probe_labels_follow_signal_lengths_and_preserve_nights(tmp_path, label, expected):
    rows = []
    for split in ("train", "val"):
        for name, length, stages in [
            ("missing", 4, None),
            ("short", 3, [4, -2]),
            ("long", 5, [0, 2, 3, 4, 5, 1, 0]),
        ]:
            path = tmp_path / f"{split}-{name}.npz"
            np.savez(path, ecg=np.arange(2 * length), **({"stage5": stages} if stages is not None else {}))
            rows.append({"path": str(path), "duration": 180, "split": split})
    index = tmp_path / "index.csv"
    pd.DataFrame(rows).to_csv(index, index=False)
    cfg = replace(load_pretrain_config(PRETRAIN_CONFIG).data.views, channel_groups={"ecg": ["ecg"]})
    loaders = build_pretrain_dataloaders(
        **DATA_ARGS,
        views_cfg=cfg,
        index=index,
        preset_path=None,
        probe_label_name=label,
        batch_size=3,
        num_workers=0,
        val_num_workers=0,
    )
    for loader in loaders:
        samples = list(loader.dataset)
        assert [sample["length"] for sample in samples] == [4, 3, 5]
        labels = [[-1] * 4, [expected[3], -1, -1], expected]
        for sample, values in zip(samples, labels):
            assert torch.equal(sample["probe_labels"], torch.tensor(values))
        (batch,) = loader
        assert batch["probe_labels"].dtype == torch.long
        rows_by_id = {sample["id"]: values for sample, values in zip(samples, labels)}
        for night_id, row in zip(batch["id"], batch["probe_labels"]):
            values = rows_by_id[night_id]
            assert row.tolist() == values + [-1] * (5 - len(values))


def test_probe_events_follow_signal_windows_without_requiring_metadata_or_filtering_nights(tmp_path):
    ah = np.tile([-1.0, 0.0, 1.0], 21)
    arousal = np.arange(120, dtype=np.uint8) % 2
    np.savez(tmp_path / "long.npz", ecg=np.arange(8), stage5=[0, 1, 2, 3], arousal_coarse=arousal[:, None])
    np.savez(tmp_path / "short.npz", ecg=np.arange(6), ah_event=ah)
    np.savez(tmp_path / "missing.npz", ecg=np.arange(4))
    records = [
        SampleIndex(name, str(tmp_path / f"{name}.npz"), 0, 3, {"available_channels": ["ecg"]}, {"split": split})
        for split in ("train", "val")
        for name in ("long", "short", "missing")
    ]
    preset = tmp_path / "nights.pkl"
    preset.write_bytes(pickle.dumps(records))
    loaders = build_pretrain_dataloaders(
        **DATA_ARGS,
        views_cfg=replace(load_pretrain_config(PRETRAIN_CONFIG).data.views, channel_groups={"ecg": ["ecg"]}),
        index=None,
        preset_path=preset,
        probe_label_name="stage5",
        probe_events=("arousal_coarse", "ah_event"),
        batch_size=3,
        num_workers=0,
        val_num_workers=0,
    )
    for loader in loaders:
        (batch,) = loader
        assert set(batch["id"]) == {"long", "short", "missing"}
        long, short, missing = (batch["id"].index(name) for name in ("long", "short", "missing"))
        assert batch["length"][[long, short, missing]].tolist() == [3, 3, 2]
        assert batch["probe_labels"][long].tolist() == [0, 1, 2]
        ar = batch["probe_events"]["arousal_coarse"]
        assert torch.equal(ar[long], torch.tensor(arousal[:90]).view(3, 30))
        assert (ar[[short, missing]] == -1).all()
        events = batch["probe_events"]["ah_event"]
        assert torch.equal(events[short].flatten()[:63], torch.tensor(ah))
        assert (events[short].flatten()[63:] == -1).all()
        assert (events[[long, missing]] == -1).all()


@pytest.mark.parametrize(
    ("name", "values"),
    [("arousal_coarse", [-1]), ("ah_event", [0.5]), ("ah_event", np.zeros((30, 2)))],
)
def test_probe_rejects_malformed_events_only_when_enabled(night_index, name, values):
    np.savez(night_index.parent / "heldout.npz", ecg=np.arange(6), **{name: values})
    args = dict(**DATA_ARGS, split="val", index=night_index)
    assert NightDataset(**args)[0]["length"] == 3
    with pytest.raises(ValueError, match=name):
        NightDataset(**args, probe_events=(name,))[0]


def test_adaptation_loaders_filter_unpaired_nights_in_both_splits(tmp_path, caplog):
    records = [
        SampleIndex(name, str(tmp_path / f"{name}.npz"), 0, 3, {"available_channels": names}, {"split": split})
        for split in ("train", "val")
        for name, names in [("paired", ["ecg", "breath"]), ("listed_only", ["ecg"]), ("legacy_only", ["breath"])]
    ]
    preset = tmp_path / "nights.pkl"
    preset.write_bytes(pickle.dumps(records))
    np.savez(tmp_path / "paired.npz", ecg=np.arange(6), breath=np.arange(9))
    views_cfg = replace(
        load_pretrain_config(PRETRAIN_CONFIG).data.views,
        channel_groups={"legacy": ["breath"]},
        single_channel_view_ratio=0.0,
    )
    with caplog.at_level("INFO"):
        train, val = build_pretrain_dataloaders(
            **DATA_ARGS,
            views_cfg=views_cfg,
            index=None,
            preset_path=preset,
            new_channels=["ecg"],
            batch_size=1,
            num_workers=0,
            val_num_workers=0,
        )
    for split, loader in [("train", train), ("val", val)]:
        assert f"Adaptation {split} dropped 2 of 3 nights" in caplog.text
        (batch,) = loader
        assert batch["id"] == ["paired"]
        assert batch["views"]["channel_mask"].tolist() == [[True, False]] * (views_cfg.num_crops + 1)


def test_adaptation_index_filters_after_scan_and_rejects_an_empty_split(night_index):
    train = NightDataset(**DATA_ARGS, index=night_index, split="train", new_channels=["ecg"])
    assert [Path(record.path).stem for record in train.data] == ["paired"]
    with pytest.raises(ValueError, match="No val nights.*listed channel.*legacy channel"):
        NightDataset(**DATA_ARGS, index=night_index, split="val", new_channels=["ecg"])


def test_collate_casts_each_present_channel_to_float32():
    first = torch.tensor([[100_001], [100_003]], dtype=torch.int64)
    second = torch.tensor([[0.125]], dtype=torch.float16)
    samples = [
        {"id": i, "length": len(signal), "tokens": {"ecg": signal}, "labels": torch.tensor(i), "metadata": {"path": i}}
        for i, signal in enumerate((first, second))
    ]
    batch = collate_nights(samples, ["breath", "ecg"])
    assert list(batch) == ["id", "length", "tokens", "available_channel_mask", "labels", "path", "source"]
    assert list(batch["tokens"]) == ["ecg"]
    assert batch["tokens"]["ecg"].dtype == torch.float32
    assert torch.equal(batch["tokens"]["ecg"], torch.cat((first.float(), second.float())))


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
    assert train.prefetch_factor == 1 and val.prefetch_factor == 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        (first_train,) = train
        (second_train,) = train
        assert not torch.equal(first_train["views"]["visible_pos"], second_train["views"]["visible_pos"])
        (first_val,) = val
        (second_val,) = val
        torch.testing.assert_close(first_val["views"], second_val["views"])
