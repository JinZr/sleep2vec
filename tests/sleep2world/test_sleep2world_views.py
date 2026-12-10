from dataclasses import replace
import zlib

import pytest
import torch

from sleep2world.config import ViewsConfig
from sleep2world.data.collate import collate_nights
from sleep2world.data.views import ViewGenerator

CHANNELS = ["ppg", "ecg", "breath"]


@pytest.fixture
def views_cfg():
    return ViewsConfig(
        whole_night_hidden_ratio=[0.5, 0.75],
        hidden_block_tokens=[2, 4],
        num_crops=3,
        crop_tokens=[4, 9],
        crop_start_at_zero_ratio=0.3,
        crop_hidden_ratio=[0.15, 0.35],
        future_tokens=[2, 6],
        single_channel_view_ratio=0.25,
        channel_groups={"cardiac": ["ppg", "ecg"]},
        val_seed=17,
    )


def test_visible_channels_and_time_targets(views_cfg):
    lengths = torch.tensor([1, 5, 43])
    available = torch.tensor([[False, False, True], [True, False, True], [True, True, True]])
    generator = ViewGenerator(views_cfg, CHANNELS)
    count = 1 + views_cfg.num_crops
    for seed in range(24):
        rngs = [torch.Generator().manual_seed(seed + b) for b in range(len(lengths))]
        views = generator.generate(lengths, available, rngs)
        assert views["night"].tolist() == [b for b in range(3) for _ in range(count)]
        assert views["is_crop"].tolist() == [False, True, True, True] * 3
        assert views["channel_mask"].dtype == views["is_crop"].dtype == torch.bool
        for i, b in enumerate(views["night"].tolist()):
            length = lengths[b].item()
            channels = views["channel_mask"][i]
            assert channels.any() and not (channels & ~available[b]).any()
            if channels.sum() > 1:
                assert channels.tolist() == [True, True, False]
            start, end = views["crop_start"][i].item(), views["crop_end"][i].item()
            assert 0 <= start < end <= length
            n_visible, n_target = views["visible_len"][i], views["target_len"][i]
            assert n_visible >= 1
            visible = views["visible_pos"][i, :n_visible].tolist()
            targets = views["target_pos"][i, :n_target].tolist()
            horizons = views["target_horizon"][i, :n_target].tolist()
            assert not views["visible_pos"][i, n_visible:].any()
            assert not views["target_pos"][i, n_target:].any()
            assert visible == sorted(set(visible))
            assert targets == sorted(set(targets))
            assert set(visible).isdisjoint(targets)
            hidden = [p for p, k in zip(targets, horizons) if k == 0]
            future = [p for p, k in zip(targets, horizons) if k != 0]
            assert sorted(visible + hidden) == list(range(start, end))
            if not views["is_crop"][i]:
                assert (start, end) == (0, length) and not future
                lo, hi = views_cfg.whole_night_hidden_ratio
                assert min(length - 1, round(lo * length)) <= len(hidden) <= round(hi * length) + 4
            else:
                lo, hi = views_cfg.crop_tokens
                assert min(lo, length) <= end - start <= min(hi, length)
                if end == length:
                    assert not future
                else:
                    k = horizons[-1]
                    assert k in views_cfg.future_tokens
                    assert horizons == [0] * len(hidden) + [k] * len(future)
                    assert future == list(range(end, min(end + k, length)))


@pytest.mark.parametrize("single", [0.0, 1.0])
def test_channel_sampling_modes_and_fixed_seed(views_cfg, single):
    cfg = replace(views_cfg, single_channel_view_ratio=single, crop_start_at_zero_ratio=1.0)
    generator = ViewGenerator(cfg, CHANNELS)
    lengths, available = torch.tensor([20]), torch.ones(1, 3, dtype=torch.bool)
    first = generator.generate(lengths, available, [torch.Generator().manual_seed(93)])
    second = generator.generate(lengths, available, [torch.Generator().manual_seed(93)])
    for key in first:
        assert torch.equal(first[key], second[key])
    assert not first["crop_start"].any()
    if single:
        assert (first["channel_mask"].sum(dim=1) == 1).all()
    else:
        assert first["channel_mask"].tolist() == [[True, True, False]] * (cfg.num_crops + 1)


def test_pretraining_views_match_original_seeded_draw(views_cfg):
    generator = ViewGenerator(replace(views_cfg, num_crops=1), CHANNELS)
    rng = torch.Generator().manual_seed(93)
    views = generator.generate(torch.tensor([7]), torch.ones(1, 3, dtype=torch.bool), [rng])
    assert torch.randint(2**31, (4,), generator=rng).tolist() == [165451594, 1054437896, 1011886544, 1788211721]
    assert {key: value.tolist() for key, value in views.items()} == {
        "night": [0, 0],
        "is_crop": [False, True],
        "channel_mask": [[True, False, False], [True, True, False]],
        "visible_pos": [[5, 6], [0, 0]],
        "visible_len": [2, 1],
        "target_pos": [[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 5, 6]],
        "target_len": [5, 6],
        "target_horizon": [[0, 0, 0, 0, 0, 0], [0, 0, 0, 6, 6, 6]],
        "crop_start": [0, 0],
        "crop_end": [7, 4],
    }


@pytest.mark.parametrize("single", [0.0, 1.0])
@pytest.mark.parametrize("deterministic", [False, True])
def test_adaptation_views_require_available_listed_channels(views_cfg, single, deterministic):
    config = replace(
        views_cfg, single_channel_view_ratio=single, channel_groups={"mixed": ["ppg", "ecg"], "legacy": ["ecg"]}
    )
    generator = ViewGenerator(config, CHANNELS, new_channels=["ppg", "breath"])
    samples = [
        {"id": index, "length": 12, "tokens": {name: torch.ones(12, 1) for name in names}}
        for index, names in enumerate((CHANNELS, ["ecg", "breath"]))
    ]
    views = collate_nights(samples, CHANNELS, generator, deterministic=deterministic)["views"]
    first = views["channel_mask"][views["night"] == 0]
    if single:
        assert (first.sum(dim=1) == 1).all() and not first[:, 1].any()
    else:
        assert first.tolist() == [[True, True, False]] * (config.num_crops + 1)
    # Only breath is eligible on the second night. It belongs to no group.
    assert views["channel_mask"][views["night"] == 1].tolist() == [[False, False, True]] * (config.num_crops + 1)
    if deterministic:
        repeated = collate_nights(samples, CHANNELS, generator, deterministic=True)["views"]
        assert all(torch.equal(value, repeated[key]) for key, value in views.items())


def test_validation_views_follow_night_across_batches(views_cfg):
    generator = ViewGenerator(views_cfg, CHANNELS)
    night = {"id": "night-12", "length": 15, "tokens": {"ecg": torch.ones(15, 1), "ppg": torch.ones(15, 1)}}
    other = {"id": "night-33", "length": 60, "tokens": {"breath": torch.ones(60, 1)}}
    solo = collate_nights([night], CHANNELS, generator, deterministic=True)["views"]
    seed = views_cfg.val_seed + zlib.crc32(night["id"].encode())
    expected = generator.generate(
        torch.tensor([15]), torch.tensor([[True, True, False]]), [torch.Generator().manual_seed(seed)]
    )
    for key in expected:
        assert torch.equal(solo[key], expected[key])
    mixed = collate_nights([other, night], CHANNELS, generator, deterministic=True)["views"]
    v = 1 + views_cfg.num_crops
    for key in ("is_crop", "crop_start", "crop_end", "visible_len", "target_len", "channel_mask"):
        assert torch.equal(solo[key], mixed[key][v:])
    for i in range(v):
        for key, count in (
            ("visible_pos", "visible_len"),
            ("target_pos", "target_len"),
            ("target_horizon", "target_len"),
        ):
            n = solo[count][i]
            assert torch.equal(solo[key][i, :n], mixed[key][v + i, :n])
