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
    assert cfg.probe.chunk_tokens == 1 and cfg.probe.events == ["arousal_coarse", "ah_event"]
    assert cfg.probe.forecast.lead_tokens == [1, 4, 20, 60]
    assert all(plot.enabled for plot in vars(cfg.eval_visualizations).values())
    assert _build_model_config(checkpoint_model_config(cfg.model)) == cfg.model
    assert {key: value.weight for key, value in vars(cfg.loss).items()} == {
        "state": 1,
        "future": 1,
        "local": 0.25,
        "observation": 0.25,
        "alignment": 0.1,
    }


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
        ("data.views.frames_per_token", 120, "frames_per_token"),
        ("data.views.num_crops", 3, "num_crops"),
        ("loss.future", None, "loss.future"),
        ("loss.state.sigma_floor", 0, "loss.state.sigma_floor"),
        ("loss.alignment.temperature", 0, "loss.alignment.temperature"),
        ("loss.contrastive", {}, "loss.contrastive"),
        ("probe.input_channels", [], "probe.input_channels"),
        ("probe.input_channels", ["breath", "absent"], "probe.input_channels"),
        ("probe.input_channels", ["breath", "breath"], "probe.input_channels"),
    ],
)
def test_hierarchy_rejects_incompatible_choices(tmp_path, key, value, error):
    raw = yaml.safe_load(CONFIG.read_text())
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
    raw["probe"] = {"label_name": "stage5", "input_channels": ["heartbeat"]}
    path.write_text(yaml.safe_dump(raw))
    assert load_pretrain_config(path).probe.input_channels == ["heartbeat"]
    raw["eval_visualizations"] = {"hierarchy": {"enabled": True}}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="eval_visualizations.hierarchy"):
        load_pretrain_config(path)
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


def test_disabling_monitors_keeps_the_same_training_views(tmp_path):
    raw = yaml.safe_load(CONFIG.read_text())
    raw.pop("probe")
    raw.pop("eval_visualizations")
    path = tmp_path / "no_monitors.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_pretrain_config(path).data.views == load_pretrain_config(CONFIG).data.views


def test_history_views_share_a_strict_cutoff_and_clean_future_bands():
    cfg = load_pretrain_config(CONFIG).data.views
    names = ["breath", "heartbeat", "eeg_original"]
    generator = ViewGenerator(cfg, names)
    lengths = torch.tensor([1, 9, 70, 120, 410])
    available = torch.tensor([[True, True, b % 2 == 0] for b in range(len(lengths))])
    for seed in range(5):
        views = generator.generate(lengths, available, [torch.Generator().manual_seed(seed + b) for b in range(5)])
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
