import csv
import logging
import pickle

import numpy as np
import pytest
import torch

from sleep2vec2.data.default_dataset import SampleIndex as ForeignIndex
from sleep2world.data.collate import collate_nights
from sleep2world.data.night_dataset import NightDataset


def _ahi_dataset(*, index=None, load_preset_path=None):
    return NightDataset(
        channel_names=["ppg", "ecg"],
        channel_input_dims={"ppg": 2, "ecg": 1},
        channel_aliases={},
        input_channels=["ppg"],
        label_name="ahi",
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
            dataset = _ahi_dataset(load_preset_path=preset)
        else:
            index = tmp_path / "index.csv"
            with index.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            dataset = _ahi_dataset(index=index)
    assert f"[Skip] Built-in AHI sample {rows[2]['path']} has no valid ah_event labels. Meta:" in caplog.text
    assert len(dataset) == 2
    assert dataset[0]["metadata"]["ahi"] == 0.0
    assert dataset[1]["metadata"]["tst"] == 2.0

    batch = collate_nights(list(dataset), ["ppg", "ecg"], {"ppg": 2, "ecg": 1})
    assert batch["length"].tolist() == [4, 2]
    assert batch["path"] == [row["path"] for row in rows[:2]]
    assert batch["source"] == ["clinic", "clinic"]
    assert set(batch["tokens"]) == {"ppg", "ecg"}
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
        _ahi_dataset(load_preset_path=preset)
