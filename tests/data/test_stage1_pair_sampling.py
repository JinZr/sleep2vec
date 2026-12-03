from importlib import import_module
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from torch.utils.data.distributed import DistributedSampler


@pytest.mark.parametrize("namespace", ["sleep2vec", "sleep2vec2", "sleep2expert"])
def test_stage1_loaders_build_pairs_from_each_split(namespace, tmp_path):
    data_package = "data" if namespace == "sleep2vec" else f"{namespace}.data"
    sample_index = import_module(f"{data_package}.default_dataset").SampleIndex
    get_pretrain_dataloader = import_module(f"{namespace}.utils").get_pretrain_dataloader
    adapt_config = import_module(f"{namespace}.config").AdaptConfig(new_channels=["ppg", "actigraphy"])
    initial_pair_probs = import_module(f"{namespace}.sleep2vec_adaptation").initial_pair_probs_for_phase

    channel_names = ["eeg", "ppg", "ecg", "actigraphy", "emg"]
    records = [
        ("train", ("eeg", "ppg"), [(0, 2)]),
        ("train", ("ppg", "actigraphy"), [(0, 2), (2, 3)]),
        ("train", ("eeg", "ecg"), [(0, 2)]),
        ("val", ("ecg", "actigraphy"), [(0, 2), (2, 3)]),
        ("val", ("eeg", "ecg"), [(0, 2)]),
    ]
    samples = []
    for record_id, (split, channels, windows) in enumerate(records):
        path = tmp_path / f"{record_id}.npz"
        np.savez(
            path,
            **{
                channel: np.arange(3, dtype=np.float32) + 100 * record_id + 10 * channel_names.index(channel)
                for channel in channels
            },
        )
        for start, end in windows:
            samples.append(
                sample_index(
                    id=record_id,
                    path=str(path),
                    start=start,
                    end=end,
                    payload={"available_channels": list(channels)},
                    metadata={"source": "demo", "path": str(path), "split": split, "age": 40, "sex": 1},
                )
            )
    preset = tmp_path / "train_val.pickle"
    with preset.open("wb") as handle:
        pickle.dump(samples, handle)

    args = SimpleNamespace(
        phase="stage1",
        channel_names=channel_names,
        channel_input_dims=dict.fromkeys(channel_names, 1),
        train_pair_probs=initial_pair_probs("stage1", channel_names=channel_names, adapt_config=adapt_config),
        pretrain_preset_path=preset,
        pretrain_data_index=None,
        mask_rate=0.0,
        max_tokens=2,
        allow_missing_channels=True,
        min_channels=2,
        batch_size=1,
        num_workers=0,
        device="cpu",
    )
    train, val = get_pretrain_dataloader(args)
    assert train.batch_sampler.get_pair_pool_sizes() == {("eeg", "ppg"): 1, ("ppg", "actigraphy"): 2}
    assert train.batch_sampler.get_target_distribution() == {("eeg", "ppg"): 0.5, ("ppg", "actigraphy"): 0.5}
    assert len(train) == 3
    assert val.batch_sampler.pairs == [("ecg", "actigraphy")]

    for loader, split in ((train, "train"), (val, "val")):
        for batch in loader:
            record_id = batch["id"][0]
            start, length = int(batch["token_start"][0]), int(batch["length"][0])
            record_split, channels, windows = records[record_id]
            assert record_split == split
            assert (start, start + length) in windows
            assert set(batch["pair"]) == set(batch["tokens"]) == set(channels)
            for channel, tokens in batch["tokens"].items():
                base = 100 * record_id + 10 * channel_names.index(channel)
                assert tokens[0, :, 0].tolist() == list(range(base + start, base + start + length))
    assert [batch["length"].item() for batch in val] == [2, 1]

    rebuilt = type(val.batch_sampler)(
        DistributedSampler(val.dataset, num_replicas=2, rank=1, shuffle=False),
        batch_size=1,
    )
    assert rebuilt.pairs == val.batch_sampler.pairs
    assert list(rebuilt) == [[(1, ("ecg", "actigraphy"))]]

    for phase in (None, "stage2"):
        args.phase = phase
        args.train_pair_probs = (
            None if phase is None else initial_pair_probs(phase, channel_names=channel_names, adapt_config=adapt_config)
        )
        with pytest.raises(ValueError, match="Configured pairs have empty sample pools"):
            get_pretrain_dataloader(args)
