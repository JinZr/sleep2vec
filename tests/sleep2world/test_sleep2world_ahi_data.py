import csv
import logging
import pickle

import numpy as np
import pytest
import torch

from sleep2vec2.data.default_dataset import SampleIndex as ForeignIndex
from sleep2world.data.collate import collate_nights
from sleep2world.data.night_dataset import NightDataset
from sleep2world.sleep2world_finetuning import _arousal_coarse_record


def _dataset(*, index=None, load_preset_path=None, label_name="ahi"):
    return NightDataset(
        channel_names=["ppg", "ecg"],
        channel_input_dims={"ppg": 2, "ecg": 1},
        channel_aliases={},
        input_channels=["ppg"],
        label_name=label_name,
        is_seq=True,
        is_classification=True,
        max_tokens=10,
        split="val",
        index=index,
        load_preset_path=load_preset_path,
    )


@pytest.mark.parametrize("from_preset", [False, True])
def test_ahi_batch_uses_event_frames_stages_and_npz_scalars(tmp_path, caplog, from_preset):
    rows = []
    signals = {
        "first": (5, np.arange(120, dtype=np.float32) % 2, [1, 2, 3, 4, -1]),
        "second": (3, np.zeros(90, dtype=np.float32), [2, 0]),
        "unlabelled": (3, np.full(90, -1.0), [1, 1, 1]),
        "unlabelled_after_trim": (3, np.repeat([-1, -1, 1], 30), [2, 2]),
        "mismatched": (5, np.zeros(150), [1, 1]),
    }
    for i, (name, (length, events, stages)) in enumerate(signals.items()):
        path = tmp_path / f"{name}.npz"
        np.savez(
            path,
            ppg=np.arange(length * 2),
            ecg=np.arange(length),
            ah_event=events,
            stage5=stages,
            ahi=float(i),
            tst=float(i + 1),
        )
        rows.append(
            {"path": str(path), "source": "clinic", "split": "val", "duration": length * 30, "ahi": 99, "tst": 99}
        )

    with caplog.at_level(logging.INFO):
        if from_preset:
            records = [
                ForeignIndex(
                    row["path"], row["path"], 0, row["duration"] // 30, {"available_channels": ["ppg", "ecg"]}, row
                )
                for row in rows
            ]
            preset = tmp_path / "preset.pkl"
            preset.write_bytes(pickle.dumps(records))
            dataset = _dataset(load_preset_path=preset)
        else:
            index = tmp_path / "index.csv"
            with index.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            dataset = _dataset(index=index)
    assert f"[Skip] Built-in AHI sample {rows[2]['path']} has no valid ah_event labels. Meta:" in caplog.text
    assert len(dataset) == 2
    assert dataset[0]["metadata"]["ahi"] == 0.0
    assert dataset[1]["metadata"]["tst"] == 2.0

    samples = list(dataset)
    batch = collate_nights(samples, ["ppg", "ecg"])
    assert batch["length"].tolist() == [4, 2]
    assert batch["path"] == [row["path"] for row in rows[:2]]
    assert batch["source"] == ["clinic", "clinic"]
    assert list(batch["tokens"]) == ["ppg"]
    assert torch.equal(batch["tokens"]["ppg"], torch.cat([sample["tokens"]["ppg"] for sample in samples]))
    assert batch["available_channel_mask"].tolist() == [[True, False]] * 2
    expected = torch.full((2, 4, 30), -1.0)
    expected[0] = torch.from_numpy(signals["first"][1]).reshape(4, 30)
    expected[1, :2] = 0.0
    torch.testing.assert_close(batch["labels"], expected)
    torch.testing.assert_close(batch["stage5"], torch.tensor([[1, 2, 3, 4], [2, 0, -1, -1]]))
    torch.testing.assert_close(batch["ahi"], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(batch["tst"], torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize(("field", "value"), [("ahi", -1), ("tst", 0), ("ahi", np.nan), ("tst", [1.0])])
def test_invalid_ahi_npz_scalar_rejects_only_night(tmp_path, field, value):
    path = tmp_path / "invalid.npz"
    scalars = {"ahi": 0, "tst": 1, field: value}
    np.savez(path, ppg=np.ones(6), ah_event=np.zeros(90), stage5=np.ones(3), **scalars)
    row = ForeignIndex("night", str(path), 0, 3, {"available_channels": ["ppg"]}, {"split": "val"})
    preset = tmp_path / "preset.pkl"
    preset.write_bytes(pickle.dumps([row]))
    with pytest.raises(ValueError, match="No valid samples remain for the Built-in AHI contract"):
        _dataset(load_preset_path=preset)


@pytest.mark.parametrize("from_preset", [False, True])
def test_ahi_excludes_recordings_beyond_indexed_window(tmp_path, caplog, from_preset):
    capped = tmp_path / "long.npz"
    fits = tmp_path / "fits.npz"
    for path, seconds in [(capped, 330), (fits, 329)]:
        np.savez(path, ppg=np.ones(22), stage5=np.ones(11), ah_event=np.zeros(seconds), ahi=3.0, tst=2.0)
    if from_preset:
        preset = tmp_path / "nights.pkl"
        records = [ForeignIndex(path.stem, str(path), 0, 10, {}, {"split": "val"}) for path in (capped, fits)]
        preset.write_bytes(pickle.dumps(records))
        source = {"load_preset_path": preset}
        long_id = capped.stem
    else:
        index = tmp_path / "index.csv"
        with index.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "split", "duration"])
            writer.writerows([(capped, "val", 300), (fits, "val", 330)])
        source = {"index": index}
        long_id = str(capped)

    with caplog.at_level(logging.INFO):
        ahi = _dataset(**source)
    assert [record.path for record in ahi.data] == [str(fits)]
    assert ahi[0]["length"] == 10
    assert (
        f"[Skip] Built-in AHI sample {long_id} has 11 complete ah_event tokens but its window ends at 10."
        in caplog.text
    )

    stage = _dataset(**source, label_name="stage5")
    assert stage.data[0].path == str(capped)
    assert stage[0]["length"] == 10
    torch.testing.assert_close(stage[0]["labels"], torch.ones(10, dtype=torch.long))


def test_arousal_coarse_retains_full_tokens_and_counts_before_forecast_mask(tmp_path):
    events = np.zeros(95, dtype=np.uint8)
    events[27:34] = 1  # One event crosses a token boundary.
    events[72:75] = 1
    events[91:94] = 1  # Entirely in the discarded remainder.
    column = np.ones((60, 1), dtype=np.uint8)
    index = tmp_path / "index.csv"
    with index.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split", "duration", "tst"])
        for name, labels, tst in (("first", events, 2.25), ("second", column, 1.99999999)):
            path = tmp_path / f"{name}.npz"
            np.savez(path, ppg=np.ones(2 * (len(labels) // 30)), arousal_coarse=labels, tst=tst)
            writer.writerow([path, "val", len(labels), 99])
    batch = collate_nights(list(_dataset(index=index, label_name="arousal_coarse")), ["ppg"])
    assert batch["length"].tolist() == [3, 2]
    assert batch["tst"].tolist() == [2.25, 1.99999999]
    assert "stage5" not in batch
    expected = torch.full((2, 3, 30), -1.0)
    expected[0] = torch.from_numpy(events[:90].reshape(3, 30))
    expected[1, :2] = 1.0
    assert torch.equal(batch["labels"], expected)
    valid_seconds = torch.arange(90) >= 60
    record = _arousal_coarse_record(batch, 0, 3, valid_seconds, torch.zeros_like(expected))
    assert record["true_event_count_full_night"] == 2
    assert record["token_start"] == 2
    np.testing.assert_array_equal(record["truth"], events[60:90])


def test_arousal_coarse_skips_invalid_npz_and_explains_empty_dataset(tmp_path, caplog):
    events = np.zeros(90, dtype=np.uint8)
    bad = {
        "missing_events": {"tst": 2},
        "missing_tst": {"arousal_coarse": events},
        "zero_tst": {"arousal_coarse": events, "tst": 0},
        "nan_tst": {"arousal_coarse": events, "tst": np.nan},
        "non_scalar_tst": {"arousal_coarse": events, "tst": [2]},
        "nonbinary": {"arousal_coarse": np.repeat(2, 90), "tst": 2},
        "multichannel": {"arousal_coarse": np.ones((90, 4)), "tst": 2},
        "longer_than_window": {"arousal_coarse": np.zeros(120), "tst": 2},
        "invalid_trailing_second": {"arousal_coarse": np.append(events, 1.0 + 1e-12), "tst": 2},
    }
    index = tmp_path / "index.csv"
    with index.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split", "duration"])
        for name, fields in bad.items():
            path = tmp_path / f"{name}.npz"
            np.savez(path, ppg=np.ones(6), **fields)
            writer.writerow([path, "val", 90])
    with (
        caplog.at_level(logging.INFO),
        pytest.raises(ValueError, match="Expected NPZ keys 'arousal_coarse' and scalar 'tst'"),
    ):
        _dataset(index=index, label_name="arousal_coarse")
    assert all(f"[Skip] Error loading {tmp_path / name}.npz" in caplog.text for name in bad)
    valid_path = tmp_path / "valid.npz"
    np.savez(valid_path, ppg=np.ones(6), arousal_coarse=np.zeros(90, dtype=float), tst=2)
    with index.open("a", newline="") as stream:
        csv.writer(stream).writerow([valid_path, "val", 90])
    dataset = _dataset(index=index, label_name="arousal_coarse")
    assert [record.path for record in dataset.data] == [str(valid_path)]
