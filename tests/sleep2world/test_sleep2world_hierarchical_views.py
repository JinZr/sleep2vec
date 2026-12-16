from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from sleep2world.checkpoints import checkpoint_model_config
from sleep2world.config import (
    _build_model_config,
    load_adapt_config,
    load_finetune_config,
    load_predictor_config,
    load_pretrain_config,
)
from sleep2world.data.collate import collate_nights
from sleep2world.data.views import ViewGenerator

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sleep2world" / "sleep2world_hierarchical_pretrain.yaml"
SINGLE_SLOT = CONFIG.with_name("sleep2world_hierarchical_single_slot_pretrain.yaml")
CLS_ONLY_PLOTS = {"cls_alignment", "sigreg", "masked_prediction", "future_prediction", "temporal_diagnostics"}


@pytest.mark.parametrize(
    "path,slot_width", [(CONFIG, 256), (CONFIG.with_name("sleep2world_hierarchical_large_pretrain.yaml"), 768)]
)
def test_hierarchy_joint_objectives_and_probe_channels(path, slot_width):
    cfg = load_pretrain_config(path)
    hierarchy = cfg.model.backbone.hierarchy
    assert hierarchy.num_slots == 4
    assert cfg.model.backbone.hidden_size == 4 * slot_width == 64 * cfg.model.backbone.num_attention_heads
    assert {ch.tokenizer.out_dim for ch in cfg.model.channels} == {slot_width}
    assert cfg.data.views.fixed_channels == cfg.probe.input_channels == ["breath", "heartbeat"]
    assert cfg.data.views.frames_per_token == hierarchy.frames_per_token == 120
    assert cfg.probe.teacher.chunk_tokens == 1
    assert cfg.probe.teacher.tasks == cfg.probe.predictor.tasks == ["stage5", "arousal_coarse", "ah_event"]
    assert cfg.probe.predictor.lead_tokens == [1, 4, 20, 60]
    assert not cfg.data.views.disjoint_history_channels
    assert not cfg.data.views.mixed_alignment_pairs
    disabled = {name for name, plot in vars(cfg.eval_visualizations).items() if not plot.enabled}
    assert disabled == CLS_ONLY_PLOTS | {"waveform_reconstruction", "single_channel_heatmap"}
    assert _build_model_config(checkpoint_model_config(cfg.model)) == cfg.model
    assert cfg.loss.waveform is None
    assert {key: value.weight for key, value in vars(cfg.loss).items() if value is not None} == {
        "state": 1,
        "future": 1,
        "local": 0.25,
        "observation": 0.25,
        "alignment": 0.1,
    }


def test_single_slot_adds_waveform_and_changes_whole_night_masking():
    cfg = load_pretrain_config(SINGLE_SLOT)
    large = load_pretrain_config(CONFIG.with_name("sleep2world_hierarchical_large_pretrain.yaml"))
    backbone = cfg.model.backbone
    assert backbone.hierarchy.num_slots == 1
    assert (backbone.hidden_size, backbone.num_hidden_layers, backbone.num_attention_heads) == (1024, 16, 16)
    assert backbone.config_overrides == {"intermediate_size": 4096}
    assert [ch.name for ch in cfg.model.channels] == [ch.name for ch in large.model.channels]
    assert {ch.tokenizer.out_dim for ch in cfg.model.channels} == {1024}
    assert _build_model_config(checkpoint_model_config(cfg.model)) == cfg.model
    assert cfg.model.predictor == large.model.predictor
    assert cfg.data.views == replace(
        large.data.views,
        whole_night_hidden_ratio=[0.30, 0.50],
        hidden_block_tokens=[2, 10],
        disjoint_history_channels=True,
        mixed_alignment_pairs=True,
    )
    assert cfg.loss.waveform.weight == 0.05
    assert cfg.loss.waveform.difference_weight == 0.25
    assert replace(cfg.loss, waveform=None) == large.loss
    assert cfg.probe == large.probe
    assert {name for name, plot in vars(cfg.eval_visualizations).items() if not plot.enabled} == CLS_ONLY_PLOTS


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("model.backbone.hierarchy.num_slots", 3, "num_attention_heads"),
        ("model.backbone.hierarchy.observation_tokens", 7, "observation_tokens"),
        ("model.backbone.hidden_size", 512, "tokenizer.out_dim"),
        ("data.views.local_mask_frames", [1, 121], "local_mask_frames"),
        ("data.views.context_tokens", [4, 2], "context_tokens"),
        ("data.views.future_tokens", [4, 4, 60], "future_tokens"),
        ("data.views.future_tokens", [20, 4, 60], "future_tokens"),
        ("data.views.fixed_channels", ["absent"], "fixed_channels"),
        ("data.views.fixed_channels", None, "fixed_channels"),
        ("data.views.mixed_alignment_pairs", "false", "mixed_alignment_pairs"),
        ("data.views.mixed_alignment_pairs", 1, "mixed_alignment_pairs"),
        ("data.views.frames_per_token", 120, "frames_per_token"),
        ("data.views.num_crops", 3, "num_crops"),
        ("loss.future", None, "loss.future"),
        ("loss.state.sigma_floor", 0, "loss.state.sigma_floor"),
        ("loss.alignment.temperature", 0, "loss.alignment.temperature"),
        ("loss.contrastive", {}, "loss.contrastive"),
        ("loss.waveform", {"weight": 0.05, "difference_weight": 0.25}, "loss.waveform"),
        ("eval_visualizations.waveform_reconstruction", {"enabled": True}, "requires loss.waveform"),
        ("probe.input_channels", [], "probe.input_channels"),
        ("probe.input_channels", ["breath", "absent"], "probe.input_channels"),
        ("probe.input_channels", ["breath", "breath"], "probe.input_channels"),
    ],
)
def test_hierarchy_rejects_incompatible_choices(tmp_path, key, value, error):
    _assert_rejected(tmp_path, CONFIG, key, value, error)


def _assert_rejected(tmp_path, source, key, value, error):
    raw = yaml.safe_load(source.read_text())
    path = tmp_path / "config.yaml"
    *parents, name = key.split(".")
    block = raw
    for part in parents:
        block = block[part]
    if value is None:
        del block[name]
    else:
        block[name] = value
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("data.views.disjoint_history_channels", "false"),
        ("data.views.disjoint_history_channels", None),
        ("data.views.local_mask_frames", [1, 120]),
        ("loss.waveform", None),
        ("loss.waveform.weight", 0),
        ("loss.waveform.difference_weight", -0.1),
        ("loss.waveform.difference_weight", None),
        ("eval_visualizations.waveform_reconstruction.enabled", "true"),
        ("eval_visualizations.single_channel_heatmap.enabled", "false"),
    ],
)
def test_single_slot_requires_explicit_history_and_waveform_settings(tmp_path, key, value):
    _assert_rejected(tmp_path, SINGLE_SLOT, key, value, key)


def test_disjoint_histories_share_time_and_partition_actual_channels():
    cfg = replace(load_pretrain_config(SINGLE_SLOT).data.views, mixed_alignment_pairs=False)
    names = ["breath", "eeg_original", "heartbeat", "spo2"]
    available = torch.tensor([[True, False, True, True], [True, True, True, True]])
    lengths = torch.tensor([300, 137])

    def generate(config):
        return ViewGenerator(config, names).generate(
            lengths, available, [torch.Generator().manual_seed(b) for b in range(2)]
        )

    disjoint = generate(cfg)
    original = generate(replace(cfg, disjoint_history_channels=False))
    for key, value in disjoint.items():
        if key != "channel_mask":
            assert torch.equal(value, original[key])
    masks = disjoint["channel_mask"]
    assert torch.equal(masks[2::4], torch.tensor([[False, False, False, True], [False, True, False, True]]))
    assert torch.equal(masks[3::4], torch.tensor([[True, False, True, False]] * 2))
    assert torch.equal(original["channel_mask"][2::4], available)
    other = disjoint["view_type"] != 2
    assert torch.equal(masks[other], original["channel_mask"][other])
    for key in ("visible_pos", "target_pos", "target_horizon"):
        assert torch.equal(disjoint[key][2::4], disjoint[key][3::4])
    available[0, 3] = False
    with pytest.raises(ValueError, match="disjoint_history_channels.*fixed_channels"):
        generate(cfg)


def test_mixed_alignment_requires_four_configured_and_available_channels(tmp_path):
    raw = yaml.safe_load(SINGLE_SLOT.read_text())
    raw["model"]["channels"] = raw["model"]["channels"][:3]
    raw["data"]["views"]["channel_groups"] = {"all": [c["name"] for c in raw["model"]["channels"]]}
    path = tmp_path / "three.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="mixed_alignment_pairs.*four model.channels"):
        load_pretrain_config(path)
    cfg = load_pretrain_config(SINGLE_SLOT).data.views
    generator = ViewGenerator(cfg, ["heartbeat", "eeg_original", "breath", "spo2"])
    available = torch.tensor([[True, True, True, True], [True, False, True, True]])
    with pytest.raises(ValueError, match="mixed_alignment_pairs.*four available channels"):
        generator.generate(torch.tensor([100, 150]), available, [torch.Generator(), torch.Generator()])


def test_mixed_alignment_preserves_all_prediction_views_and_night_determinism():
    cfg = load_pretrain_config(SINGLE_SLOT).data.views
    names = ["heartbeat", "eeg_original", "breath", "spo2", "ppg"]
    lengths = torch.tensor([210, 337])
    available = torch.tensor([[True, True, True, True, True], [True, True, True, False, True]])
    mixed = ViewGenerator(cfg, names)
    original = ViewGenerator(replace(cfg, mixed_alignment_pairs=False), names)
    for seed in range(10):
        views = mixed.generate(lengths, available, [torch.Generator().manual_seed(seed + i) for i in range(2)])
        before = original.generate(lengths, available, [torch.Generator().manual_seed(seed + i) for i in range(2)])
        pair = views.pop("alignment_channel_mask")
        assert views.keys() == before.keys()
        for name, value in before.items():
            assert torch.equal(views[name], value)
        alone = mixed.generate(lengths[1:], available[1:], [torch.Generator().manual_seed(seed + 1)])
        assert torch.equal(pair[1], alone["alignment_channel_mask"][0])


def test_mixed_alignment_balances_pair_types_and_uses_only_disjoint_available_channels():
    cfg = load_pretrain_config(SINGLE_SLOT).data.views
    names = ["heartbeat", "breath", "spo2", "eeg_original", "ppg", "ecg_original", "emg_original"]
    available = torch.tensor([[True, True, True, True, False, True, True]] * 1800)
    generators = [torch.Generator().manual_seed(i) for i in range(len(available))]
    views = ViewGenerator(cfg, names).generate(torch.full((len(available),), 3), available, generators)
    pair = views["alignment_channel_mask"]
    assert pair.dtype == torch.bool
    left, right = pair.unbind(1)
    assert not (left & right).any()
    assert not ((left | right) & ~available).any()
    a, b = left.sum(1), right.sum(1)
    singles = (a == 1) & (b == 1)
    one_many = (a == 1) & (b > 1)
    many_many = (a > 1) & (b > 1)
    assert (singles | one_many | many_many).all()
    assert torch.equal((left | right)[~singles], available[~singles])
    for kind in (singles, one_many, many_many):
        assert abs(kind.float().mean() - 1 / 3) < 0.05
    for size in (2, 3, 4):
        assert abs((a[many_many] == size).float().mean() - 1 / 3) < 0.08
    for side in (left, right):
        frequencies = side[singles].float().mean(0)
        assert (frequencies[available[0]] - 1 / 6).abs().max() < 0.06


def test_hierarchical_encoder_config_is_shared_with_finetuning(tmp_path):
    model = yaml.safe_load(CONFIG.read_text())["model"]
    model["backbone"].pop("chunk_attention")
    raw = yaml.safe_load(CONFIG.with_name("sleep2world_large_finetune_stage5_ppg.yaml").read_text())
    raw["model"].update(channels=model["channels"], backbone=model["backbone"])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_finetune_config(path).model.backbone.hierarchy == load_pretrain_config(CONFIG).model.backbone.hierarchy
    model["channels"][0]["input_dim"] = 119
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="heartbeat.input_dim"):
        load_finetune_config(path)


def test_hierarchy_is_opt_in_and_does_not_change_standalone_predictor_inputs(tmp_path):
    path = tmp_path / "config.yaml"
    raw = yaml.safe_load(CONFIG.with_name("sleep2world_large_pretrain.yaml").read_text())
    raw["probe"] = {"teacher": {"tasks": ["stage5"]}, "input_channels": ["heartbeat"]}
    path.write_text(yaml.safe_dump(raw))
    assert load_pretrain_config(path).probe.input_channels == ["heartbeat"]
    for plot in ("hierarchy", "single_channel_heatmap"):
        raw["eval_visualizations"] = {plot: {"enabled": True}}
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match=f"eval_visualizations.{plot}"):
            load_pretrain_config(path)
    _assert_rejected(
        tmp_path,
        CONFIG.with_name("sleep2world_large_pretrain.yaml"),
        "data.views.mixed_alignment_pairs",
        True,
        "mixed_alignment_pairs",
    )
    raw = yaml.safe_load(CONFIG.with_name("sleep2world_predictor_ar_k256.yaml").read_text())
    raw["probe"]["input_channels"] = ["heartbeat"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="probe.input_channels"):
        load_predictor_config(path)
    raw = yaml.safe_load(CONFIG.read_text())
    raw["adapt"] = {"new_channels": ["breath"]}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="adapt"):
        load_adapt_config(path)


@pytest.mark.parametrize("source", [CONFIG, SINGLE_SLOT])
def test_disabling_monitors_keeps_the_same_training_views(tmp_path, source):
    raw = yaml.safe_load(source.read_text())
    raw.pop("probe")
    raw.pop("eval_visualizations")
    path = tmp_path / "no_monitors.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_pretrain_config(path)
    assert cfg.data.views == load_pretrain_config(source).data.views
    assert not cfg.eval_visualizations.waveform_reconstruction.enabled


def test_history_views_share_a_strict_cutoff_and_clean_future_bands():
    cfg = load_pretrain_config(CONFIG).data.views
    names = ["breath", "heartbeat", "eeg_original"]
    generator = ViewGenerator(cfg, names)
    lengths = torch.tensor([1, 9, 70, 120, 410])
    available = torch.tensor([[True, True, b % 2 == 0] for b in range(len(lengths))])
    for seed in range(5):
        views = generator.generate(lengths, available, [torch.Generator().manual_seed(seed + b) for b in range(5)])
        assert "alignment_channel_mask" not in views
        assert views["view_type"].tolist() == [0, 1, 2, 3] * 5
        assert views["night"].tolist() == [b for b in range(5) for _ in range(4)]
        assert (views["visible_len"] > 0).all()
        for b, length in enumerate(lengths.tolist()):
            whole, local, full, fixed = range(b * 4, b * 4 + 4)
            masks = views["channel_mask"][whole : fixed + 1]
            assert masks.any(1).all() and not (masks & ~available[b]).any()
            assert torch.equal(masks[2], available[b])
            assert masks[3].tolist() == [True, True, False]
            assert not torch.equal(masks[1], masks[2])
            visible = views["visible_pos"][whole, : views["visible_len"][whole]]
            hidden = views["target_pos"][whole, : views["target_len"][whole]]
            assert torch.cat((visible, hidden)).sort().values.tolist() == list(range(length))
            assert not views["target_horizon"][whole].any()
            assert len(hidden) > 0 or length == 1
            end = views["crop_end"][full].item()
            start = views["crop_start"][full].item()
            if length >= 120:
                assert 60 <= end - start <= 240 and end + 60 <= length
            history = list(range(start, end))
            future = list(range(end, min(end + 60, length)))
            for i in (full, fixed):
                assert views["visible_pos"][i, : views["visible_len"][i]].tolist() == history
                assert views["target_pos"][i, : views["target_len"][i]].tolist() == future
                assert (
                    views["target_horizon"][i, : len(future)].tolist()
                    == ([4] * 4 + [20] * 16 + [60] * 40)[: len(future)]
                )
            assert views["target_len"][local] == 0
            assert views["visible_pos"][local, : views["visible_len"][local]].tolist() == history[-20:]
            mask = views["local_mask"][b]
            for row in mask[: len(history)]:
                indices = row.nonzero().flatten()
                assert 1 <= len(indices) <= 8 and (indices.diff() == 1).all()
            assert not mask[len(history) :].any()


def test_validation_local_masks_and_cutoff_follow_night_and_require_fixed_inputs():
    cfg = replace(load_pretrain_config(CONFIG).data.views, context_tokens=[5, 10], future_tokens=[2, 4])
    names = ["heartbeat", "eeg_original", "breath"]
    generator = ViewGenerator(cfg, names)
    tokens = {name: torch.randn(20, 1) for name in names}
    sample = {"id": 77, "tokens": tokens, "length": 20}
    solo = collate_nights([sample], names, generator, deterministic=True)["views"]
    mixed = collate_nights([{**sample, "id": 2}, sample], names, generator, deterministic=True)["views"]
    assert torch.equal(mixed["local_mask"][1], solo["local_mask"][0])
    for key in ("crop_start", "crop_end", "visible_len", "target_len", "channel_mask"):
        assert torch.equal(mixed[key][4:], solo[key])
    del tokens["heartbeat"]
    with pytest.raises(ValueError, match="data.views.fixed_channels.*heartbeat"):
        collate_nights([sample], names, generator)
