from dataclasses import replace
from pathlib import Path
import pickle
import zlib

import numpy as np
import pytest
import torch

from sleep2world.config import ViewsConfig, load_pretrain_config
from sleep2world.data.collate import collate_nights
from sleep2world.data.loaders import build_pretrain_dataloaders
from sleep2world.data.night_dataset import SampleIndex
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


@pytest.fixture
def ten_second_cfg():
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_cross_modal_10s_pretrain.yaml"
    return load_pretrain_config(path).data.views


def test_ten_second_windows_align_signals_stages_and_events(tmp_path, ten_second_cfg):
    records = []
    for name, length in [("long", 17), ("short", 2)]:
        path = tmp_path / f"{name}.npz"
        channels = CHANNELS if name == "long" else CHANNELS[1:]
        signals = {ch: np.arange(length * 30 * (i + 1)) for i, ch in enumerate(CHANNELS) if ch in channels}
        np.savez(path, **signals, stage5=np.arange(length) % 5, ah_event=(np.arange(length * 30) % 13 == 0))
        for split in ["train", "val"]:
            records.append(SampleIndex(name, str(path), 0, length, {"available_channels": channels}, {"split": split}))
    preset = tmp_path / "nights.pkl"
    preset.write_bytes(pickle.dumps(records))
    train, val = build_pretrain_dataloaders(
        channel_names=CHANNELS,
        channel_input_dims={"ppg": 30, "ecg": 60, "breath": 90},
        channel_aliases={},
        max_tokens=17,
        views_cfg=ten_second_cfg,
        train_window_tokens=15,
        index=None,
        preset_path=preset,
        probe_label_name="stage5",
        probe_events=("ah_event",),
        batch_size=2,
        num_workers=0,
        val_num_workers=0,
    )
    starts = set()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12345)
        for loader in [train] * 5 + [val]:
            batch = next(iter(loader))
            long, short = batch["id"].index("long"), batch["id"].index("short")
            width = 5 if loader is train else 17
            assert batch["length"][[long, short]].tolist() == [width * 3, 6]
            start = int(batch["tokens"]["ppg"][0, 0])
            assert start % 30 == 0 and start + width * 30 <= 17 * 30
            if loader is train:
                starts.add(start)
            else:
                assert start == 0
            seconds = torch.arange(start, start + width * 30)
            assert torch.equal(batch["tokens"]["ppg"], seconds.view(-1, 10))
            for channel, rate in [("ecg", 2), ("breath", 3)]:
                parts = [torch.arange(60 * rate), torch.arange(start * rate, (start + width * 30) * rate)]
                assert torch.equal(
                    batch["tokens"][channel], torch.cat(parts if short == 0 else parts[::-1]).view(-1, rate * 10)
                )
            assert torch.equal(batch["probe_labels"][long], seconds[::30] // 30 % 5)
            assert torch.equal(batch["probe_events"]["ah_event"][long], (seconds % 13 == 0).view(-1, 10))
            assert (batch["probe_labels"][short, 2:] == -1).all()
            assert (batch["probe_events"]["ah_event"][short, 6:] == -1).all()
    assert len(starts) > 1


def test_ten_second_masks_and_full_future_blocks(ten_second_cfg):
    generator = ViewGenerator(ten_second_cfg, CHANNELS)
    lengths = torch.tensor([3, 6, 33, 1080])
    available = torch.ones(len(lengths), len(CHANNELS), dtype=torch.bool)
    seen = set()
    for seed in range(12):
        views = generator.generate(lengths, available, [torch.Generator().manual_seed(seed + b) for b in range(4)])
        for b, n in enumerate(lengths.tolist()):
            gaps = views["waveform_mask"][b, :n]
            assert not views["waveform_mask"][b, n:].any()
            assert ((gaps.sum(1) >= 1) & (gaps.sum(1) <= 3)).all()
            assert (torch.diff(gaps.int(), dim=1, prepend=torch.zeros(n, 1, dtype=torch.int)) == 1).sum(1).eq(1).all()
            rows = torch.where(views["night"] == b)[0]
            row = rows[0]
            hidden = views["target_pos"][row, : views["target_len"][row]]
            if n >= 6:
                assert 0.15 <= len(hidden) / n <= 0.20
            else:
                assert len(hidden) == 1
            assert not (hidden[6:] - hidden[:-6] == 6).any()
            for row in rows[2::2]:
                start, end = views["crop_start"][row], views["crop_end"][row]
                assert torch.equal(views["visible_pos"][row, : views["visible_len"][row]], torch.arange(start, end))
                k = int(views["target_len"][row])
                if n == 3:
                    assert k == 0
                    continue
                seen.add(k)
                assert k in ten_second_cfg.future_tokens and 0 <= start < end <= n - k
                assert views["target_horizon"][row, :k].tolist() == [k] * k
                assert torch.equal(views["target_pos"][row, :k], torch.arange(end, end + k))
    assert seen == set(ten_second_cfg.future_tokens)


def test_ten_second_waveform_masks_follow_night_without_changing_temporal_views(ten_second_cfg):
    night, other = [
        {"id": i, "length": n, "tokens": {ch: torch.ones(n, 6) for ch in CHANNELS}} for i, n in enumerate([13, 25])
    ]
    generator = ViewGenerator(ten_second_cfg, CHANNELS)
    solo = collate_nights([night], CHANNELS, generator, deterministic=True)["views"]
    mixed = collate_nights([other, night], CHANNELS, generator, deterministic=True)["views"]
    assert torch.equal(solo["waveform_mask"][0], mixed["waveform_mask"][1, :39])
    shorter = ViewGenerator(replace(ten_second_cfg, waveform_mask_seconds=[1, 1]), CHANNELS)
    changed = collate_nights([night], CHANNELS, shorter, deterministic=True)["views"]
    assert (changed["waveform_mask"].sum(-1) == 1).all()
    assert not torch.equal(solo["waveform_mask"], changed["waveform_mask"])
    assert all(torch.equal(value, changed[key]) for key, value in solo.items() if key != "waveform_mask")


def test_cls_window_pairs_share_time_but_draw_independent_gaps_without_repeating_the_long_views():
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_cls_10s_pretrain.yaml"
    cfg = load_pretrain_config(path).data.views
    names = ["breath", "heartbeat", "spo2"]
    generator = ViewGenerator(cfg, names)
    nights = [
        {"id": i, "length": n, "tokens": {ch: torch.ones(n, 120) for ch in channels}}
        for i, (n, channels) in enumerate([(19, names), (9, names[1:]), (1, names[:1])])
    ]
    batch = collate_nights(nights, names, generator, deterministic=True)
    views = batch["views"]
    assert "stream" not in views and "pair_channels" not in views
    assert views["night"].tolist() == [i for i in range(3) for _ in range(1 + cfg.num_crops)]
    assert not (views["channel_mask"] & ~batch["available_channel_mask"][views["night"]]).any()
    assert views["cls_valid"].tolist() == [True, True, False]
    assert len(set(views["cls_channels"][0].tolist())) == 2
    assert set(views["cls_channels"][1].tolist()) == {1, 2}
    assert views["cls_channels"][2].tolist() == [0, 0]
    starts = views["cls_start"]
    assert (starts >= 0).all() and (starts[:2] + cfg.cls_window_tokens <= batch["length"][:2]).all()
    assert starts[2] == 0
    masks = views["waveform_mask"]
    assert not torch.equal(masks[0, 0], masks[0, 1])
    assert not masks[2, :, 3:].any()
    for i, n in enumerate(batch["length"]):
        seconds = masks[i, :, :n].sum(-1)
        assert ((seconds >= 1) & (seconds <= 3)).all()
    solo = collate_nights(nights[1:2], names, generator, deterministic=True)["views"]
    for key in ("cls_channels", "cls_start", "waveform_mask"):
        assert torch.equal(solo[key][0], views[key][1])
    longer = ViewGenerator(replace(cfg, cls_window_tokens=8), names)
    changed = collate_nights(nights, names, longer, deterministic=True)["views"]
    for key in ("visible_pos", "target_pos", "channel_mask", "target_horizon"):
        assert torch.equal(changed[key], views[key])


@pytest.fixture
def dense_cfg():
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_dense_cls_10s_pretrain.yaml"
    return load_pretrain_config(path).data


def test_dense_cls_uses_one_batch_pair_and_independent_masks_without_corrupting_signals(dense_cfg):
    generator = ViewGenerator(dense_cfg.views, CHANNELS)
    samples = [
        {"id": i, "length": n, "tokens": {ch: torch.arange(n * 30).reshape(n, 30) for ch in names}}
        for i, (n, names) in enumerate([(190, CHANNELS), (80, CHANNELS[1:])])
    ]
    train = collate_nights(samples, CHANNELS, generator, train_window_tokens=dense_cfg.train_window_tokens)
    assert train["length"].tolist() == [540, 240]
    assert train["views"]["dense_mask"].shape == (2, 2, 540)
    val = collate_nights(samples, CHANNELS, generator, deterministic=True)
    assert val["length"].tolist() == [570, 240]
    for name in CHANNELS:
        expected = torch.cat([s["tokens"][name] for s in samples if name in s["tokens"]]).reshape(-1, 10)
        assert torch.equal(val["tokens"][name], expected)
    views = val["views"]
    repeated = collate_nights(samples, CHANNELS, generator, deterministic=True)["views"]
    assert all(torch.equal(value, repeated[key]) for key, value in views.items())
    pair = views["dense_channels"]
    assert pair.shape == (2, 2) and pair.dtype == torch.long
    assert set(pair[0].tolist()) == {1, 2} and torch.equal(pair[0], pair[1])
    mask = views["dense_mask"]
    assert mask.shape == (2, 2, 570) and mask.dtype == torch.bool
    assert not mask[1, :, 240:].any()
    for b, n in enumerate(val["length"]):
        assert not torch.equal(mask[b, 0, :n], mask[b, 1, :n])
        assert 0.10 < mask[b, :, :n].float().mean() < 0.20
    unmasked = ViewGenerator(replace(dense_cfg.views, mask_rate=0.0), CHANNELS)
    clean = collate_nights(samples, CHANNELS, unmasked, deterministic=True)["views"]
    assert not clean["dense_mask"].any()
    assert all(torch.equal(value, clean[key]) for key, value in views.items() if key != "dense_mask")


def test_dense_cls_clean_forecasts_alternate_sides_with_complete_future_blocks(dense_cfg):
    generator = ViewGenerator(dense_cfg.views, CHANNELS)
    lengths = torch.tensor([3, 6, 540])
    available = torch.ones(3, 3, dtype=torch.bool)
    first_sides, horizons, pairs = set(), set(), set()
    for seed in range(20):
        rngs = [torch.Generator().manual_seed(seed + i) for i in range(3)]
        views = generator.generate(lengths, available, rngs)
        assert views["night"].tolist() == [0] * 3 + [1] * 3 + [2] * 3
        assert views["is_crop"].all() and "pair_channels" not in views and "waveform_mask" not in views
        pair = views["dense_channels"]
        pairs.add(tuple(pair[0].tolist()))
        side = (views["stream"] - 2 * views["night"]).reshape(3, 3)
        assert ((side == 0) | (side == 1)).all() and (side[:, 1:] != side[:, :-1]).all()
        first_sides.update(side[:, 0].tolist())
        selected = pair.flatten()[views["stream"]]
        assert torch.equal(views["channel_mask"], selected[:, None] == torch.arange(3))
        for row, night in enumerate(views["night"]):
            start, end = views["crop_start"][row], views["crop_end"][row]
            k = int(views["target_len"][row])
            assert 0 <= start < end <= lengths[night] - k
            assert torch.equal(views["visible_pos"][row, : views["visible_len"][row]], torch.arange(start, end))
            assert torch.equal(views["target_pos"][row, :k], torch.arange(end, end + k))
            assert views["target_horizon"][row, :k].tolist() == [k] * k
            if night == 0:
                assert k == 0
            else:
                horizons.add(k)
    assert first_sides == {0, 1}
    assert horizons == set(dense_cfg.views.future_tokens)
    assert pairs == {(a, b) for a in range(3) for b in range(3) if a != b}


def test_dense_cls_requires_two_channels_shared_across_nights(dense_cfg):
    available = torch.tensor([[True, True, False], [False, True, True]])
    with pytest.raises(ValueError, match="two common channels"):
        ViewGenerator(dense_cfg.views, CHANNELS).generate(torch.tensor([30, 30]), available, [None, None])


def test_two_second_training_redraws_four_aligned_windows_and_keeps_whole_validation(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_dense_cls_2s_pretrain.yaml"
    cfg = load_pretrain_config(path)
    samples = []
    for i, n in enumerate([53, 2]):
        seconds = torch.arange(30 * n)
        samples.append(
            {
                "id": i,
                "length": n,
                "tokens": {"ecg": seconds.view(n, 30), "spo2": seconds.repeat_interleave(4).view(n, 120)},
                "probe_labels": torch.arange(n) % 5,
                "probe_events": {"ah_event": (seconds % 13 == 0).to(torch.int8).view(n, 30)},
            }
        )
    monkeypatch.setattr("sleep2world.data.loaders.NightDataset", lambda **kwargs: samples)
    train, val = build_pretrain_dataloaders(
        channel_names=["ecg", "spo2"],
        channel_input_dims={"ecg": 30, "spo2": 120},
        channel_aliases={},
        max_tokens=53,
        views_cfg=cfg.data.views,
        token_seconds=cfg.model.backbone.token_seconds,
        train_window_tokens=cfg.data.train_window_tokens,
        train_windows_per_night=cfg.data.train_windows_per_night,
        numeric_channels=tuple(ch.name for ch in cfg.model.channels if ch.normalization),
        index=None,
        preset_path=None,
        batch_size=2,
        num_workers=0,
        val_num_workers=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12345)
        batches = list(train)
    assert not train.drop_last
    assert len(batches) == len(train) == 4
    assert len(val) == 1
    starts = []
    for batch in batches:
        long, short = batch["id"].index(0), batch["id"].index(1)
        assert batch["length"][[long, short]].tolist() == [600, 30]
        start = int(batch["tokens"]["ecg"][30 * long, 0])
        assert start % 30 == 0 and start + 1200 <= 53 * 30
        starts.append(start)
        seconds = torch.arange(start, start + 1200)
        window = slice(30 * long, 30 * long + 600)
        assert torch.equal(batch["tokens"]["ecg"][window], seconds.view(-1, 2))
        assert torch.equal(batch["tokens"]["spo2"][window], seconds.repeat_interleave(4).view(-1, 8))
        assert torch.equal(batch["probe_events"]["ah_event"][long], (seconds % 13 == 0).view(-1, 2))
        assert torch.equal(batch["probe_labels"][long], seconds[::30] // 30 % 5)
        assert (batch["probe_labels"][short, 2:] == -1).all()
        assert (batch["probe_events"]["ah_event"][short, 30:] == -1).all()
        views = batch["views"]
        assert not views["dense_mask"][views["dense_channels"] == 1].any()
        assert views["dense_mask"][views["dense_channels"] == 0].any()
    assert len(set(starts)) > 1
    whole = next(iter(val))
    assert whole["length"].tolist() == [53 * 15, 30]
    assert torch.equal(whole["tokens"]["ecg"][: 53 * 15], torch.arange(53 * 30).view(-1, 2))


@pytest.mark.parametrize("nights,batch_size,world", [(7, 2, 2), (19, 4, 4), (13, 4, 4), (7, 3, 3)])
def test_window_sampler_keeps_tail_without_self_negatives(monkeypatch, nights, batch_size, world):
    from sleep2world.data.loaders import _NightWindowSampler

    draws = []
    sampler = _NightWindowSampler(range(nights), 4, batch_size)
    for rank in range(world):
        monkeypatch.setattr("sleep2world.data.loaders.get_rank_world_size", lambda: (rank, world))
        part = list(sampler)
        assert len(part) == len(sampler) == (4 * nights + world - 1) // world
        assert part == list(sampler)
        for i in range(0, len(part), batch_size):
            assert len(set(part[i : i + batch_size])) == min(batch_size, len(part) - i)
        draws.extend(part)
    counts = np.bincount(draws, minlength=nights)
    assert (counts >= 4).all()
    assert int(counts.sum()) - nights * 4 < world
    sampler.set_epoch(1)
    assert list(sampler) != part
