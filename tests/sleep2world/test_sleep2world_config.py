from argparse import Namespace
from itertools import takewhile
from pathlib import Path

import pytest
import yaml

from sleep2world.common import apply_finetune_config, apply_task_flags, dump_cli_args_yaml
from sleep2world.config import (
    DenseCLSLossConfig,
    DenseCLSViewsConfig,
    TaskConfig,
    load_adapt_config,
    load_codebook_config,
    load_finetune_config,
    load_predictor_config,
    load_pretrain_config,
)
from utils.check_configs import check_config_file

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "sleep2world" / "sleep2world_large_pretrain.yaml"
TEN_SECOND_PATH = CONFIG_PATH.with_name("sleep2world_cross_modal_10s_pretrain.yaml")
CLS_PATH = CONFIG_PATH.with_name("sleep2world_cls_10s_pretrain.yaml")
DENSE_CLS_PATH = CONFIG_PATH.with_name("sleep2world_dense_cls_10s_pretrain.yaml")
TWO_SECOND_PATH = CONFIG_PATH.with_name("sleep2world_dense_cls_2s_pretrain.yaml")
CODEBOOK_PATH = CONFIG_PATH.with_name("sleep2world_large_codebook.yaml")
PREDICTOR_PATH = CONFIG_PATH.with_name("sleep2world_predictor_continuous.yaml")
AR_PREDICTOR_PATH = CONFIG_PATH.with_name("sleep2world_predictor_ar_k256.yaml")
FINETUNE_PATH = CONFIG_PATH.with_name("sleep2world_large_finetune_stage5_ppg.yaml")
FORECAST_PATH = CONFIG_PATH.with_name("sleep2world_large_finetune_forecast_stage5_eeg.yaml")
INFILL_PATH = CONFIG_PATH.with_name("sleep2world_large_finetune_infill_age_ppg.yaml")
FORECAST_PROBE = {
    "tasks": ["stage5", "ah_event"],
    "context_tokens": 60,
    "lead_tokens": [4, 20, 60],
    "attention": "full",
    "train_targets_per_night": 4,
    "val_targets_per_night": 32,
}


@pytest.mark.parametrize("path", sorted(CONFIG_PATH.parent.glob("*.yaml")), ids=lambda path: path.name)
def test_example_config_header(path):
    headings = [
        "# Purpose:",
        "# Run with:",
        "# Fixed by contract:",
        "# Example starting values:",
        "# Resulting checkpoint:",
    ]
    header = takewhile(lambda line: line.startswith("#"), path.read_text().splitlines())
    assert [line for line in header if line in headings] == headings


def test_codebook_comparisons_and_optional_subject_metadata(tmp_path):
    config = load_codebook_config(CODEBOOK_PATH)
    assert config.codebook.num_codes == [64, 128, 256, 1024]
    assert config.codebook.normalization == ["none", "l2"]
    assert config.codebook.tokens_per_night == 64
    assert config.data.max_tokens == 1535
    assert config.data.subject_column is None
    raw = yaml.safe_load(CODEBOOK_PATH.read_text())
    raw["data"]["subject_column"] = "participant"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_codebook_config(path).data.subject_column == "participant"


@pytest.mark.parametrize(
    ("block", "key", "value"),
    [
        ("codebook", "num_codes", 128),
        ("codebook", "num_codes", []),
        ("codebook", "num_codes", [1]),
        ("codebook", "num_codes", [32.5]),
        ("codebook", "num_codes", [32, 32]),
        ("codebook", "normalization", "none"),
        ("codebook", "normalization", []),
        ("codebook", "normalization", ["unknown"]),
        ("codebook", "normalization", ["l2", "l2"]),
        ("codebook", "tokens_per_night", 0),
        ("data", "max_tokens", 0),
        ("data", "subject_column", True),
        ("data", "subject_column", " "),
        ("data", "input_channels", ["ppg"]),
    ],
)
def test_invalid_codebook_config(tmp_path, block, key, value):
    raw = yaml.safe_load(CODEBOOK_PATH.read_text())
    raw[block][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"{block}.{key}"):
        load_codebook_config(path)


def test_codebook_requires_explicit_sampling_and_takes_model_from_checkpoint(tmp_path):
    raw = yaml.safe_load(CODEBOOK_PATH.read_text())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**raw, "model": {}}))
    with pytest.raises(ValueError, match="Unknown key config.model"):
        load_codebook_config(path)
    del raw["codebook"]["tokens_per_night"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Missing required key codebook.tokens_per_night"):
        load_codebook_config(path)


def test_predictor_examples_share_encoder_contexts_and_probe_settings():
    continuous = load_predictor_config(PREDICTOR_PATH)
    check_config_file(PREDICTOR_PATH)
    assert vars(continuous.model.generation) == {"mode": "nar"}
    assert continuous.model.predictor == load_pretrain_config(CONFIG_PATH).model.predictor
    assert continuous.data.context_tokens == [60, 240]
    assert continuous.data.future_tokens == 60
    assert continuous.probe.predictor.context_tokens == 240
    assert continuous.probe.predictor.lead_tokens == [4, 20, 60]
    assert continuous.probe.predictor.tasks == ["stage5", "arousal_coarse", "ah_event"]
    assert vars(continuous.loss) == {"name": "smooth_l1", "beta": 1.0, "sigma_floor": 0.05}
    for name, plot in vars(continuous.eval_visualizations).items():
        assert plot.enabled == (not name.startswith("probe_codebook_"))
    for k in (256, 1024):
        path = CONFIG_PATH.with_name(f"sleep2world_predictor_k{k}.yaml")
        check_config_file(path)
        config = load_predictor_config(path)
        assert (config.model, config.data, config.probe) == (continuous.model, continuous.data, continuous.probe)
        assert vars(config.loss) == {"name": "codebook", "num_codes": k, "normalization": "l2"}
        assert all(plot.enabled for plot in vars(config.eval_visualizations).values())

        ar_path = CONFIG_PATH.with_name(f"sleep2world_predictor_ar_k{k}.yaml")
        check_config_file(ar_path)
        ar = load_predictor_config(ar_path)
        assert ar.model.generation.mode == "ar"
        assert ar.model.generation.num_samples == 8
        assert ar.model.predictor == config.model.predictor
        assert (ar.loss, ar.data, ar.probe) == (config.loss, config.data, config.probe)
        assert ar.eval_visualizations.probe_ar_trajectories.enabled
        assert ar.eval_visualizations.probe_ar_error_accumulation.enabled
        assert ar.eval_visualizations.probe_ar_dynamics.enabled


def _check_invalid_predictor_setting(tmp_path, config, setting, value):
    raw = yaml.safe_load(config.read_text())
    *parents, field = setting.split(".")
    node = raw
    for key in parents:
        node = node[key]
    if value is None:
        del node[field]
    else:
        node[field] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=setting):
        load_predictor_config(path)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("model.channels", []),
        ("model.predictor.num_hidden_layers", None),
        ("model.generation", None),
        ("model.generation.mode", None),
        ("model.generation.mode", "automatic"),
        ("model.generation.num_samples", 8),
        ("model.generation", {"mode": "ar", "num_samples": 8}),
        ("data.context_tokens", [30, 12]),
        ("data.context_tokens", [0, 60]),
        ("data.future_tokens", [4, 20, 60]),
        ("data.windows_per_night", 0),
        ("data.max_tokens", 299),
        ("data.val_seed", None),
        ("loss.name", "l2"),
        ("loss.beta", None),
        ("loss.sigma_floor", 0),
        ("loss.num_codes", 256),
        ("probe.label_name", "stage5"),
        ("probe.events", ["ah_event"]),
        ("probe.forecast", FORECAST_PROBE),
        ("probe.predictor.tasks", ["stage3", "ah_event", "arousal_coarse"]),
        ("probe.predictor.tasks", ["stage5", "ah_event"]),
        ("probe.predictor.tasks", ["stage5", "ah_event", "arousal_coarse", "ah_event"]),
        ("probe.train_nights", 0),
        ("probe.predictor.context_tokens", 1500),
        ("probe.predictor.attention", "causal"),
        ("probe.predictor.lead_tokens", [61]),
        ("eval_visualizations.probe_forecast", None),
        ("eval_visualizations.probe_forecast_events.enabled", "false"),
        ("eval_visualizations.probe_forecast_timeline.enabled", None),
        ("eval_visualizations.probe_codebook_distribution.enabled", True),
        ("eval_visualizations.probe_codebook_uncertainty.enabled", True),
        ("eval_visualizations.probe_ar_trajectories", {"enabled": False}),
    ],
)
def test_predictor_requires_explicit_compatible_choices(tmp_path, setting, value):
    _check_invalid_predictor_setting(tmp_path, PREDICTOR_PATH, setting, value)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("model.generation.mode", None),
        ("model.generation.num_samples", None),
        ("model.generation.num_samples", 0),
        ("model.generation.num_samples", True),
        ("eval_visualizations.probe_ar_trajectories", None),
        ("eval_visualizations.probe_ar_error_accumulation", None),
        ("eval_visualizations.probe_ar_dynamics", None),
        ("eval_visualizations.probe_ar_dynamics", {"enabled": "false"}),
    ],
)
def test_ar_requires_explicit_sampling_and_visualizations(tmp_path, setting, value):
    _check_invalid_predictor_setting(tmp_path, AR_PREDICTOR_PATH, setting, value)


@pytest.mark.parametrize("field,value", [("num_codes", 1), ("normalization", None), ("beta", 1.0)])
def test_codebook_predictor_rejects_incompatible_loss_fields(tmp_path, field, value):
    raw = yaml.safe_load(CONFIG_PATH.with_name("sleep2world_predictor_k256.yaml").read_text())
    raw["loss"][field] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"loss.{field}"):
        check_config_file(path, "sleep2world")


def test_large_pretrain_config():
    config = load_pretrain_config(CONFIG_PATH)
    assert config.probe is None
    channels = [channel.name for channel in config.model.channels]
    assert channels == [
        "heartbeat",
        "breath",
        "eeg_original",
        "ecg_original",
        "eog_original",
        "emg_original",
        "spo2",
        "resp_original",
        "resp_nasal_original",
        "ppg",
        "actigraphy",
    ]
    assert config.data.views.channel_groups == {
        "wearable": ["ppg", "actigraphy", "spo2", "heartbeat"],
        "cardio_respiratory": ["ecg_original", "heartbeat", "breath", "resp_original", "resp_nasal_original", "spo2"],
        "neuro": ["eeg_original", "eog_original", "emg_original"],
        "full": channels,
    }
    assert config.data.max_tokens == 1535
    assert config.model.predictor.hidden_size == 384
    assert config.loss.prediction.sigma_floor == 0.05
    assert config.eval_visualizations.contrastive_heatmap.enabled is False
    assert config.eval_visualizations.probe_event_curves.enabled is False
    assert config.eval_visualizations.probe_event_timeline.enabled is False
    assert config.eval_visualizations.probe_forecast.enabled is False
    assert config.averaging.params["use_for_eval"] is False


def test_adaptation_extends_the_pretraining_schema(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["adapt"] = {"new_channels": ["ppg", "actigraphy"]}
    raw["probe"] = {"teacher": {"tasks": ["stage3"], "chunk_tokens": 4}}
    path = tmp_path / "adapt.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_adapt_config(path)
    base = load_pretrain_config(CONFIG_PATH)
    assert config.adapt.new_channels == ["ppg", "actigraphy"]
    assert config.probe.teacher.tasks == ["stage3"]
    assert config.probe.teacher.chunk_tokens == 4
    assert (config.model, config.loss, config.data, config.averaging) == (
        base.model,
        base.loss,
        base.data,
        base.averaging,
    )
    with pytest.raises(ValueError, match="adapt"):
        load_pretrain_config(path)
    with pytest.raises(ValueError, match="adapt"):
        load_adapt_config(CONFIG_PATH)


def test_pretrain_probe_config(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    path = tmp_path / "probe.yaml"
    raw["probe"] = {"teacher": {"tasks": ["stage5"]}}
    raw["eval_visualizations"] = {"contrastive_heatmap": {"enabled": True}, "probe_feature_planes": {"enabled": False}}
    path.write_text(yaml.safe_dump(raw))
    config = load_pretrain_config(path)
    assert config.probe.teacher.tasks == ["stage5"]
    assert config.probe.teacher.chunk_tokens is None
    assert config.probe.label_sources() == ("stage5", [])
    assert config.probe.predictor is None
    assert config.eval_visualizations.contrastive_heatmap.enabled is True
    assert config.eval_visualizations.probe_feature_planes.enabled is False

    raw["eval_visualizations"]["contrastive_heatmap"]["enabled"] = "false"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"eval_visualizations\.contrastive_heatmap\.enabled"):
        load_pretrain_config(path)


@pytest.mark.parametrize("attention", ["full", "causal"])
def test_forecast_probe_with_matched_leads_for_pretraining_and_adaptation(tmp_path, attention):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["data"]["max_tokens"] = 120
    forecast = {**FORECAST_PROBE, "attention": attention}
    raw["probe"] = {"teacher": {"tasks": ["stage3", "ah_event"], "chunk_tokens": 1}, "predictor": forecast}
    raw["eval_visualizations"] = {"probe_forecast": {"enabled": True}}
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_pretrain_config(path)
    assert vars(config.probe.predictor) == forecast
    assert config.probe.teacher.chunk_tokens == 1 and config.probe.teacher.tasks == ["stage3", "ah_event"]
    assert config.probe.label_sources() == ("stage5", ["ah_event"])
    assert config.eval_visualizations.probe_forecast.enabled
    raw["adapt"] = {"new_channels": ["ppg"]}
    path.write_text(yaml.safe_dump(raw))
    assert load_adapt_config(path).probe == config.probe


@pytest.mark.parametrize("name", FORECAST_PROBE)
def test_forecast_probe_requires_explicit_settings(tmp_path, name):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["probe"] = {"predictor": {k: v for k, v in FORECAST_PROBE.items() if k != name}}
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"Missing required key probe.predictor.{name}"):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("seed", 123),
        ("attention", "chunk1"),
        ("context_tokens", 0),
        ("lead_tokens", 4),
        ("lead_tokens", []),
        ("lead_tokens", [4, 4]),
        ("lead_tokens", [True]),
        ("lead_tokens", [4, 0]),
        ("train_targets_per_night", -1),
        ("val_targets_per_night", 1.5),
    ],
)
def test_invalid_forecast_probe_settings(tmp_path, setting, value):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["probe"] = {"predictor": {**FORECAST_PROBE, setting: value}}
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"probe.predictor.{setting}"):
        load_pretrain_config(path)


def test_forecast_probe_needs_room_for_history_and_longest_lead(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["data"]["max_tokens"] = 119
    raw["probe"] = {"predictor": FORECAST_PROBE}
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="probe.predictor.*data.max_tokens"):
        load_pretrain_config(path)


def test_forecast_visualization_requires_forecast_probe(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["probe"] = {"teacher": {"tasks": ["stage5"]}}
    raw["eval_visualizations"] = {"probe_forecast": {"enabled": True}}
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="eval_visualizations.probe_forecast.enabled requires probe.predictor"):
        load_pretrain_config(path)


@pytest.mark.parametrize("plot", ["probe_event_curves", "probe_event_timeline"])
def test_event_plot_config(tmp_path, plot):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["probe"] = {"teacher": {"tasks": ["stage5", "arousal_coarse", "ah_event"], "chunk_tokens": 1}}
    raw["eval_visualizations"] = {plot: {"enabled": True}}
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_pretrain_config(path)
    assert getattr(config.eval_visualizations, plot).enabled
    assert config.eval_visualizations.probe_feature_planes.enabled
    raw["eval_visualizations"][plot]["enabled"] = "false"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"eval_visualizations.{plot}.enabled"):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    ("block", "error"),
    [
        ({}, "probe requires teacher or predictor"),
        ({"label_name": "stage5"}, "Unknown key probe.label_name"),
        ({"events": ["ah_event"]}, "Unknown key probe.events"),
        ({"chunk_tokens": 1}, "Unknown key probe.chunk_tokens"),
        ({"forecast": FORECAST_PROBE}, "Unknown key probe.forecast"),
        ({"teacher": {}}, "Missing required key probe.teacher.tasks"),
        ({"teacher": {"tasks": ["stage5"], "bins": 96}}, "Unknown key probe.teacher.bins"),
        ({"teacher": {"tasks": ["stage5"], "chunk_tokens": 0}}, "probe.teacher.chunk_tokens"),
        ({"teacher": {"tasks": ["stage5"], "chunk_tokens": True}}, "probe.teacher.chunk_tokens"),
        ({"teacher": {"tasks": ["stage5"], "chunk_tokens": None}}, "probe.teacher.chunk_tokens"),
        ({"teacher": {"tasks": "ah_event"}}, "probe.teacher.tasks"),
        ({"teacher": {"tasks": []}}, "probe.teacher.tasks"),
        ({"teacher": {"tasks": ["ahi"]}}, "probe.teacher.tasks"),
        ({"teacher": {"tasks": ["stage_transition"]}}, "probe.teacher.tasks"),
        ({"teacher": {"tasks": ["ah_event", "ah_event"]}}, "probe.teacher.tasks"),
        ({"teacher": {"tasks": ["stage4", "stage5"]}}, "probe.teacher.tasks"),
        ({"predictor": {**FORECAST_PROBE, "tasks": ["respiratory_onset"]}}, "probe.predictor.tasks"),
        ({"predictor": {**FORECAST_PROBE, "window_tokens": 10}}, "probe.predictor.window_tokens"),
    ],
)
def test_pretrain_rejects_invalid_probe_block(tmp_path, block, error):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["probe"] = block
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    ("block", "error"),
    [
        ({}, "new_channels"),
        ({"new_channels": []}, "non-empty"),
        ({"new_channels": "ppg"}, "list"),
        ({"new_channels": ["ppg", "ppg"]}, "duplicates"),
        ({"new_channels": ["unconfigured"]}, "unconfigured"),
        ({"new_channels": ["ppg"], "init_from": "old"}, "init_from"),
    ],
)
def test_adaptation_rejects_invalid_channel_selection(tmp_path, block, error):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["adapt"] = block
    path = tmp_path / "adapt.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_adapt_config(path)


def test_adaptation_requires_a_legacy_channel(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["adapt"] = {"new_channels": [channel["name"] for channel in raw["model"]["channels"]]}
    path = tmp_path / "adapt.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="legacy channel"):
        load_adapt_config(path)


def test_optional_backbone_chunk_policies(tmp_path):
    assert load_pretrain_config(CONFIG_PATH).model.backbone.chunk_attention is None
    assert load_finetune_config(FINETUNE_PATH).model.backbone.chunk_tokens is None
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["model"]["backbone"]["chunk_attention"] = {"full_attention_ratio": 0.5, "chunk_tokens": [1, 8]}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    policy = load_pretrain_config(path).model.backbone.chunk_attention
    assert policy.full_attention_ratio == 0.5 and policy.chunk_tokens == [1, 8]
    raw["adapt"] = {"new_channels": ["ppg"]}
    path.write_text(yaml.safe_dump(raw))
    assert load_adapt_config(path).model.backbone.chunk_attention == policy
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    raw["model"]["backbone"]["chunk_tokens"] = 3
    path.write_text(yaml.safe_dump(raw))
    assert load_finetune_config(path).model.backbone.chunk_tokens == 3


@pytest.mark.parametrize(
    ("source", "loader", "key", "value"),
    [
        (CONFIG_PATH, load_pretrain_config, "causal", False),
        (FINETUNE_PATH, load_finetune_config, "causal", True),
        (CONFIG_PATH, load_pretrain_config, "chunk_tokens", 2),
        (FINETUNE_PATH, load_finetune_config, "chunk_attention", None),
        (FINETUNE_PATH, load_finetune_config, "chunk_tokens", None),
        (FINETUNE_PATH, load_finetune_config, "chunk_tokens", 0),
        (FINETUNE_PATH, load_finetune_config, "chunk_tokens", True),
    ],
)
def test_backbone_rejects_invalid_mode_or_chunk_size(tmp_path, source, loader, key, value):
    raw = yaml.safe_load(source.read_text())
    raw["model"]["backbone"][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"model.backbone.{key}"):
        loader(path)


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {"chunk_tokens": [2, 4]},
        {"full_attention_ratio": 0},
        {"full_attention_ratio": 0, "chunk_tokens": [2, 4], "causal": True},
        {"full_attention_ratio": 1, "chunk_tokens": [2, 4]},
        {"full_attention_ratio": -0.1, "chunk_tokens": [2, 4]},
        {"full_attention_ratio": False, "chunk_tokens": [2, 4]},
        {"full_attention_ratio": 0, "chunk_tokens": [2, 1]},
        {"full_attention_ratio": 0, "chunk_tokens": [1]},
        {"full_attention_ratio": 0, "chunk_tokens": [0, 2]},
        {"full_attention_ratio": 0, "chunk_tokens": [1, 2.5]},
    ],
)
def test_pretrain_rejects_invalid_chunk_attention(tmp_path, policy):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["model"]["backbone"]["chunk_attention"] = policy
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.backbone.chunk_attention"):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    ("source", "loader"), [(CONFIG_PATH, load_pretrain_config), (FINETUNE_PATH, load_finetune_config)]
)
def test_model_channels_reject_duplicate_names(tmp_path, source, loader):
    raw = yaml.safe_load(source.read_text())
    channels = raw["model"]["channels"]
    channels.extend(channels[:2])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"model\.channels.*duplicate") as exc:
        loader(path)
    assert "heartbeat" in str(exc.value) and "breath" in str(exc.value)


def test_missing_future_tokens(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    del raw["data"]["views"]["future_tokens"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="future_tokens"):
        load_pretrain_config(path)


def test_ema_teacher_required(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["model_averaging"]["params"]["enabled"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"model_averaging\.params\.enabled"):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    ("source", "loader"), [(CONFIG_PATH, load_pretrain_config), (FINETUNE_PATH, load_finetune_config)]
)
def test_ema_rejects_configurable_state_prefix(tmp_path, source, loader):
    raw = yaml.safe_load(source.read_text())
    raw["model_averaging"]["params"]["state_prefix"] = "teacher"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"Unknown key model_averaging\.params\.state_prefix"):
        loader(path)


@pytest.mark.parametrize(
    ("source", "loader"), [(CONFIG_PATH, load_pretrain_config), (FINETUNE_PATH, load_finetune_config)]
)
@pytest.mark.parametrize("value", [None, "false"])
def test_enabled_ema_requires_explicit_boolean_eval_policy(tmp_path, source, loader, value):
    raw = yaml.safe_load(source.read_text())
    params = raw["model_averaging"]["params"]
    if value is None:
        del params["use_for_eval"]
    else:
        params["use_for_eval"] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"model_averaging\.params\.use_for_eval"):
        loader(path)


def test_disabled_finetune_ema_does_not_require_eval_policy(tmp_path):
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    raw["model_averaging"]["params"] = {"enabled": False}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_finetune_config(path).averaging.params == {"enabled": False}


def test_unknown_data_mask_rate(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["data"]["mask_rate"] = 0.15
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="mask_rate"):
        load_pretrain_config(path)


@pytest.mark.parametrize("field", ["hidden_block_tokens", "crop_tokens"])
def test_view_lengths_must_be_positive_at_load(tmp_path, field):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["data"]["views"][field][0] = 0
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=field):
        load_pretrain_config(path)


def test_large_finetune_config():
    cfg = load_finetune_config(FINETUNE_PATH)
    pretrain_model = load_pretrain_config(CONFIG_PATH).model
    assert cfg.model.backbone == pretrain_model.backbone
    assert cfg.model.channels == pretrain_model.channels
    assert cfg.data.input_channels == ["ppg"]
    assert cfg.model.head.temporal_agg.name == "mean"
    assert cfg.finetune.task.output_dim == 5 and cfg.finetune.task.is_seq
    assert {name for name in cfg.finetune.tuning.groups if cfg.finetune.tuning.trains(name)} == {
        "head",
        "encoder",
        "fusion",
    }
    assert cfg.averaging.params["use_for_eval"] is True


@pytest.mark.parametrize(
    ("block", "key", "value", "error"),
    [
        (("model", "head"), "channel_agg", {"name": "mean"}, "channel_agg"),
        (("data",), "data_channel_names", ["ppg"], "data_channel_names"),
        (("model",), "projection", {}, "projection"),
        (("data",), "input_channels", ["unknown"], "input_channels"),
        (("data",), "input_channels", ["ppg", "ppg"], "duplicates"),
        (("finetune", "tuning"), "preset", "custom", "requires every group"),
        (("finetune", "tuning", "groups"), "head", {"train": False}, "must train the head"),
        (("finetune", "tuning", "groups"), "predictor", {"train": True}, "Unknown key"),
    ],
)
def test_reject_finetune_config(tmp_path, block, key, value, error):
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    target = raw
    for part in block:
        target = target[part]
    target[key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_finetune_config(path)


def test_finetune_can_disable_ema_and_override_learning_rate(tmp_path):
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    raw["model_averaging"]["params"]["enabled"] = False
    raw["finetune"]["tuning"] = {"preset": "head_only", "groups": {"fusion": {"train": True, "lr_scale": 0.25}}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_finetune_config(path)
    assert cfg.averaging.params["enabled"] is False
    assert cfg.finetune.tuning.trains("fusion") and cfg.finetune.tuning.lr_scale("fusion") == 0.25
    assert not cfg.finetune.tuning.trains("encoder")


def test_forecast_example_uses_pretrain_predictor_and_eeg():
    args = Namespace(config=FORECAST_PATH, label_name="stage5")
    bundle, model = apply_finetune_config(args)
    assert model.predictor == load_pretrain_config(CONFIG_PATH).model.predictor
    assert args.input_channels == ["eeg_original"]
    assert model.forecast.train_context_tokens == [60, 240]
    assert model.forecast.lead_tokens == 20
    assert model.forecast.readout == "last"
    assert args.forecast_context_tokens == model.forecast.eval_context_tokens == 60
    assert {name for name, group in bundle.finetune.tuning.groups.items() if group.train} == {"head"}


def test_ahi_forecast_example_uses_pretrain_predictor_and_ppg():
    args = Namespace(
        config=FORECAST_PATH.with_name("sleep2world_large_finetune_forecast_ahi_ppg.yaml"), label_name="ahi"
    )
    bundle, model = apply_finetune_config(args)
    assert model.predictor == load_pretrain_config(CONFIG_PATH).model.predictor
    assert args.input_channels == ["ppg"] and args.output_dim == 30
    assert model.forecast.train_context_tokens == [60, 240]
    assert args.forecast_context_tokens == 60 and model.forecast.lead_tokens == 4
    assert args.monitor == "val_ahi_event_f1" and args.monitor_mod == "max"
    assert {name for name, group in bundle.finetune.tuning.groups.items() if group.train} == {"head"}


@pytest.mark.parametrize("key", ["forecast", "predictor"])
def test_forecast_and_predictor_are_required_together(tmp_path, key):
    raw = yaml.safe_load(FORECAST_PATH.read_text())
    del raw["model"][key]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.predictor is required"):
        load_finetune_config(path)


@pytest.mark.parametrize("label", ["age", "custom_scalar"])
def test_infill_accepts_whole_night_labels_with_pretrained_predictor(label):
    args = Namespace(config=INFILL_PATH, label_name=label)
    bundle, model = apply_finetune_config(args)
    assert args.input_channels == ["ppg"] and not args.is_seq and args.output_dim == 1
    assert model.infill.readout == "predicted" and model.forecast is None
    assert model.predictor == load_pretrain_config(CONFIG_PATH).model.predictor
    assert "predictor" in bundle.finetune.tuning.groups
    assert {name for name, group in bundle.finetune.tuning.groups.items() if group.train} == {"head"}


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("readout", "last"),
        ("readout", None),
        ("train_hidden_ratio", None),
        ("train_hidden_ratio", [0.5]),
        ("train_hidden_ratio", [0, 0.75]),
        ("train_hidden_ratio", [0.5, 1]),
        ("train_hidden_ratio", [0.5, 0.1]),
        ("train_hidden_ratio", ["0.5", 0.75]),
        ("train_hidden_block_tokens", None),
        ("train_hidden_block_tokens", [2]),
        ("train_hidden_block_tokens", [0, 2]),
        ("train_hidden_block_tokens", [2, 1]),
        ("train_hidden_block_tokens", [1, 2.5]),
        ("eval_block_tokens", None),
        ("eval_block_tokens", True),
        ("eval_block_tokens", 0),
        ("unknown", 1),
    ],
)
def test_infill_requires_valid_mask_policy(tmp_path, field, invalid):
    raw = yaml.safe_load(INFILL_PATH.read_text())
    block = raw["model"]["infill"]
    if invalid is None:
        del block[field]
    else:
        block[field] = invalid
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"model.infill.{field}"):
        load_finetune_config(path)


def test_infill_modes_require_exact_predictor_and_tuning_groups(tmp_path):
    raw = yaml.safe_load(INFILL_PATH.read_text())
    path = tmp_path / "modes.yaml"
    raw["model"]["forecast"] = yaml.safe_load(FORECAST_PATH.read_text())["model"]["forecast"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_finetune_config(path)
    del raw["model"]["forecast"]
    predictor = raw["model"].pop("predictor")
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.predictor is required"):
        load_finetune_config(path)
    raw["model"]["infill"]["readout"] = "visible"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_finetune_config(path)
    assert cfg.model.predictor is None and "predictor" not in cfg.finetune.tuning.groups
    raw["finetune"]["tuning"]["groups"] = {"predictor": {"train": True}}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Unknown key finetune.tuning.groups.predictor"):
        load_finetune_config(path)
    raw["model"]["predictor"] = predictor
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.predictor is required"):
        load_finetune_config(path)


@pytest.mark.parametrize("label", ["stage3", "stage4", "stage5", "ahi", "arousal_coarse"])
def test_infill_rejects_resolved_sequence_tasks(tmp_path, label):
    raw = yaml.safe_load(INFILL_PATH.read_text())
    raw["finetune"].pop("task", None)
    path = tmp_path / "infill.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="model.infill requires a whole-night label"):
        apply_finetune_config(Namespace(config=path, label_name=label))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("train_context_tokens", [5]),
        ("train_context_tokens", [8, 4]),
        ("train_context_tokens", [True, 3]),
        ("eval_context_tokens", 0),
        ("lead_tokens", None),
        ("readout", None),
        ("readout", "first"),
    ],
)
def test_forecast_bounds_and_required_keys(tmp_path, key, value):
    raw = yaml.safe_load(FORECAST_PATH.read_text())
    if value is None:
        del raw["model"]["forecast"][key]
    else:
        raw["model"]["forecast"][key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"model.forecast.{key}"):
        load_finetune_config(path)


@pytest.mark.parametrize("label", ["age", "sex", "custom"])
def test_forecast_rejects_unsupported_labels(label):
    with pytest.raises(ValueError, match="only supports stage3, stage4, stage5, ahi and arousal_coarse"):
        apply_finetune_config(Namespace(config=FORECAST_PATH, label_name=label))


def test_forecast_custom_tuning_requires_predictor(tmp_path):
    raw = yaml.safe_load(FORECAST_PATH.read_text())
    groups = {key: {"train": True} for key in ("head", "encoder", "fusion", "tokenizers")}
    raw["finetune"]["tuning"] = {"preset": "custom", "groups": groups}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="requires every group.*predictor"):
        load_finetune_config(path)
    groups["predictor"] = {"train": True, "lr_scale": 0.5}
    path.write_text(yaml.safe_dump(raw))
    tuning = load_finetune_config(path).finetune.tuning
    assert tuning.trains("predictor") and tuning.lr_scale("predictor") == 0.5


def test_apply_stage_config_keeps_model_channels_and_deployment_subset(tmp_path):
    args = Namespace(
        config=FINETUNE_PATH,
        label_name="stage5",
        forecast_context_tokens=None,
        forecast_train_targets=16,
        forecast_window_batch_size=256,
    )
    bundle, model = apply_finetune_config(args)
    assert args.channel_names == [ch.name for ch in model.channels]
    assert args.input_channels == ["ppg"] and len(args.channel_names) == 11
    assert args.finetune_tuning is bundle.finetune.tuning
    assert args.output_dim == 5 and args.label_source_name == "stage5"
    assert args.monitor == "val_accuracy" and args.monitor_mod == "max"
    recorded = yaml.safe_load(dump_cli_args_yaml(args, tmp_path / "cli_args.yaml").read_text())
    assert not any(key.startswith("forecast_") for key in recorded)


def test_custom_labels_require_explicit_scalar_or_binary_task():
    args = Namespace(label_name="custom")
    with pytest.raises(ValueError, match="Define finetune.task"):
        apply_task_flags(args)
    with pytest.raises(ValueError, match="binary labels"):
        apply_task_flags(args, TaskConfig("classification", 3, False, "val_accuracy", "max"))
    with pytest.raises(ValueError, match="built-in sequence"):
        apply_task_flags(args, TaskConfig("regression", 1, True, "val_mae", "min"))
    apply_task_flags(args, TaskConfig("regression", 1, False, "val_mae", "min"))
    assert args.label_source_name == "custom" and args.output_dim == 1
    assert not args.is_seq and not args.is_classification


@pytest.mark.parametrize(("label", "head"), [("stage5", "regression"), ("age", "classification")])
def test_finetune_head_must_match_resolved_task(tmp_path, label, head):
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    del raw["finetune"]["task"]
    raw["model"]["head"]["name"] = head
    path = tmp_path / "finetune.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"model\.head\.name"):
        apply_finetune_config(Namespace(config=path, label_name=label))


def test_ahi_config_binds_built_in_event_task(tmp_path):
    path = FINETUNE_PATH.with_name("sleep2world_large_finetune_ahi_ppg.yaml")
    args = Namespace(config=path, label_name="ahi")
    bundle, model = apply_finetune_config(args)
    assert model.channels == load_pretrain_config(CONFIG_PATH).model.channels
    assert bundle.data.input_channels == ["ppg"]
    assert args.is_seq and args.is_multilabel and args.output_dim == 30
    assert args.monitor == "val_ahi_pearson" and args.monitor_mod == "max"
    assert args.auxiliary_label_source_names == ["stage5"]
    raw = yaml.safe_load(path.read_text())
    raw["finetune"]["loss"]["pos_weight"] = 2.5
    args.config = tmp_path / "weighted.yaml"
    args.config.write_text(yaml.safe_dump(raw))
    apply_finetune_config(args)
    assert args.pos_weight == [2.5] * 30
    raw["finetune"]["task"]["monitor"] = "val_accuracy"
    args.config.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="val_ahi_pearson"):
        apply_finetune_config(args)


def test_ahi_event_f1_monitor_requires_max(tmp_path):
    raw = yaml.safe_load(FINETUNE_PATH.with_name("sleep2world_large_finetune_ahi_ppg.yaml").read_text())
    raw["finetune"]["task"]["monitor"] = "val_ahi_event_f1"
    args = Namespace(config=tmp_path / "ahi.yaml", label_name="ahi")
    args.config.write_text(yaml.safe_dump(raw))
    apply_finetune_config(args)
    assert args.monitor == "val_ahi_event_f1" and args.monitor_mod == "max"
    raw["finetune"]["task"]["monitor_mod"] = "min"
    args.config.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="monitor_mod must be 'max'"):
        apply_finetune_config(args)


@pytest.mark.parametrize("forecast", [False, True])
def test_coarse_arousal_examples_and_monitor(tmp_path, forecast):
    stem = "forecast_" if forecast else ""
    path = FINETUNE_PATH.with_name(f"sleep2world_large_finetune_{stem}arousal_coarse_ppg.yaml")
    args = Namespace(config=path, label_name="arousal_coarse")
    bundle, model = apply_finetune_config(args)
    assert args.label_source_name == "arousal_coarse" and args.auxiliary_label_source_names == []
    assert args.is_seq and args.is_classification and args.is_multilabel and args.output_dim == 30
    assert (args.monitor, args.monitor_mod) == ("val_arousal_coarse_event_f1", "max")
    assert args.input_channels == ["ppg"]
    if forecast:
        assert model.predictor == load_pretrain_config(CONFIG_PATH).model.predictor
        assert model.forecast.train_context_tokens == [60, 240]
        assert args.forecast_context_tokens == 60 and model.forecast.lead_tokens == 4
        assert {key for key, group in bundle.finetune.tuning.groups.items() if group.train} == {"head"}
    else:
        assert model.forecast is None
    raw = yaml.safe_load(path.read_text())
    args.config = tmp_path / "invalid.yaml"
    for monitor, mode in [("val_accuracy", "max"), ("val_arousal_coarse_event_f1", "min")]:
        raw["finetune"]["task"].update(monitor=monitor, monitor_mod=mode)
        args.config.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="monitor"):
            apply_finetune_config(args)


def test_cross_modal_recipe_keeps_temporal_sampling_and_requires_unambiguous_channels(tmp_path):
    path = CONFIG_PATH.with_name("sleep2world_cross_modal_pretrain.yaml")
    baseline = load_pretrain_config(CONFIG_PATH.with_name("sleep2world_multiscale_pretrain.yaml"))
    cfg = load_pretrain_config(path)
    assert cfg.model.cross_modal and not baseline.model.cross_modal
    assert cfg.model.backbone == baseline.model.backbone
    assert cfg.model.channels == baseline.model.channels
    assert cfg.model.predictor == baseline.model.predictor
    assert cfg.loss == baseline.loss
    assert cfg.probe.input_channels == ["breath", "heartbeat", "eeg_original"]
    assert cfg.probe.teacher.tasks == ["stage5", "ah_event", "arousal_coarse"]
    assert cfg.probe.teacher.chunk_tokens == 1
    assert cfg.probe.label_sources() == ("stage5", ["ah_event", "arousal_coarse"])
    assert vars(cfg.probe.predictor) == {
        **{k: v for k, v in FORECAST_PROBE.items() if k != "lead_tokens"},
        "tasks": ["stage_transition", "respiratory_onset", "respiratory_duration", "respiratory_burden"],
        "window_tokens": 10,
        "token_seconds": 30,
    }
    assert cfg.eval_visualizations.probe_forecast.enabled
    assert vars(cfg.data.views) == {
        name: value
        for name, value in vars(baseline.data.views).items()
        if name not in ("single_channel_view_ratio", "channel_groups")
    }
    raw = yaml.safe_load(path.read_text())
    check = tmp_path / "cfg.yaml"
    for key in ("single_channel_view_ratio", "channel_groups"):
        raw["data"]["views"][key] = getattr(baseline.data.views, key)
        check.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match=key):
            load_pretrain_config(check)
        del raw["data"]["views"][key]
    raw["model"]["cross_modal"] = "false"
    check.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="cross_modal"):
        load_pretrain_config(check)
    raw["model"]["cross_modal"] = True
    del raw["probe"]["input_channels"]
    check.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="input_channels"):
        load_pretrain_config(check)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("lead_tokens", [4, 20, 60]),
        ("context_tokens", 9),
        ("window_tokens", 4),
        ("window_tokens", 10.0),
        ("tasks", ["stage4"]),
        ("tasks", []),
        ("tasks", ["respiratory_burden"] * 2),
    ],
)
def test_clinical_forecast_requires_five_minute_windows_and_labels(tmp_path, setting, value):
    raw = yaml.safe_load(CONFIG_PATH.with_name("sleep2world_cross_modal_pretrain.yaml").read_text())
    raw["probe"]["predictor"][setting] = value
    path = tmp_path / "clinical.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="probe.predictor"):
        load_pretrain_config(path)


def test_ten_second_recipe_preserves_recording_schema_and_probe_duration():
    check_config_file(TEN_SECOND_PATH)
    cfg = load_pretrain_config(TEN_SECOND_PATH)
    old = load_pretrain_config(CONFIG_PATH.with_name("sleep2world_cross_modal_pretrain.yaml"))
    assert cfg.model.cross_modal
    assert cfg.data.max_tokens == old.data.max_tokens == 1535
    assert [(c.name, c.input_dim) for c in cfg.model.channels] == [(c.name, c.input_dim) for c in old.model.channels]
    seconds = cfg.model.backbone.token_seconds
    assert seconds == cfg.probe.predictor.token_seconds == 10
    assert cfg.data.train_window_tokens * seconds == 3 * 3600
    assert cfg.probe.predictor.context_tokens * seconds == 1800
    assert cfg.probe.predictor.window_tokens * seconds == 300
    assert cfg.probe.label_sources() == old.probe.label_sources()
    views = cfg.data.views
    assert [n * seconds for n in views.future_tokens] == [30, 60, 120, 300]
    assert views.whole_night_hidden_ratio == [0.15, 0.2] and views.hidden_block_tokens == [1, 6]
    assert views.crop_hidden_ratio == [0, 0] and views.waveform_mask_seconds == [1, 3]
    assert cfg.loss.contrastive.guard_band_tokens * seconds == 300
    assert cfg.loss.future.weight == 1 and cfg.loss.masked.weight == cfg.loss.contrastive.weight == 0.25
    assert cfg.loss.waveform.weight == 0.05 and cfg.eval_visualizations.waveform_reconstruction.enabled


def test_dense_cls_recipe_preserves_probes_and_only_two_objectives():
    check_config_file(DENSE_CLS_PATH)
    cfg = load_pretrain_config(DENSE_CLS_PATH)
    baseline = load_pretrain_config(CLS_PATH)
    assert cfg.model.channels == baseline.model.channels
    assert cfg.model.predictor == baseline.model.predictor
    assert cfg.model.projection.name == "dense_cls"
    assert (cfg.model.projection.hidden_dim, cfg.model.projection.out_dim) == (768, 128)
    assert not cfg.model.cross_modal and not cfg.model.backbone.channel_film
    assert cfg.model.backbone.token_seconds == 10 and cfg.data.train_window_tokens == 540
    views = cfg.data.views
    assert isinstance(views, DenseCLSViewsConfig)
    assert views.mask_rate == 0.15 and views.num_crops == 3
    assert views.crop_tokens == [180, 540] and views.crop_start_at_zero_ratio == 0.25
    assert views.future_tokens == [3, 6, 12, 30] and views.val_seed == 0
    assert isinstance(cfg.loss, DenseCLSLossConfig)
    assert set(vars(cfg.loss)) == {"contrastive", "future"}
    assert vars(cfg.loss.contrastive) == {"weight": 1.0, "temperature": 0.2}
    assert cfg.loss.future == baseline.loss.future
    assert cfg.probe == baseline.probe and cfg.averaging == baseline.averaging
    assert {name for name, plot in vars(cfg.eval_visualizations).items() if plot.enabled} == {
        "contrastive_heatmap",
        "future_prediction",
        "temporal_diagnostics",
        "probe_feature_planes",
        "probe_event_curves",
        "probe_event_timeline",
        "probe_forecast",
    }


def test_two_second_dense_recipe_and_downstream_share_channel_units(tmp_path):
    check_config_file(TWO_SECOND_PATH)
    cfg = load_pretrain_config(TWO_SECOND_PATH)
    seconds = cfg.model.backbone.token_seconds
    assert seconds == cfg.probe.predictor.token_seconds == 2
    assert cfg.model.backbone.channel_film and cfg.model.projection.name == "dense_cls"
    assert cfg.data.train_windows_per_night == 4
    assert cfg.data.train_window_tokens * seconds == 20 * 60
    assert cfg.probe.predictor.window_tokens * seconds == 300
    assert cfg.probe.predictor.context_tokens * seconds == 900
    assert cfg.loss.rfp.weight > 0 and cfg.loss.rfp.ridge > 0
    assert {c.name: vars(c.normalization) for c in cfg.model.channels if c.normalization} == {
        "spo2": {"unit": "percent", "center": 95, "scale": 5},
        "heartbeat": {"unit": "rr_seconds", "center": 70, "scale": 30},
    }

    pretrain = yaml.safe_load(TWO_SECOND_PATH.read_text())["model"]
    del pretrain["backbone"]["chunk_attention"]
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    raw["model"].update(backbone=pretrain["backbone"], channels=pretrain["channels"])
    raw["data"]["input_channels"] = ["heartbeat", "spo2"]
    path = tmp_path / "offline.yaml"
    path.write_text(yaml.safe_dump(raw))
    downstream = load_finetune_config(path)
    assert downstream.model.channels == cfg.model.channels
    assert downstream.model.backbone.token_seconds == seconds and downstream.model.backbone.channel_film


@pytest.mark.parametrize("block,key", [("data", "train_windows_per_night"), ("loss", "rfp")])
def test_two_second_recipe_requires_sampling_and_rfp(tmp_path, block, key):
    raw = yaml.safe_load(TWO_SECOND_PATH.read_text())
    del raw[block][key]
    path = tmp_path / "dense.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"Missing required key {block}.{key}"):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("model.backbone.channel_film", False),
        ("model.projection.name", "cls"),
        ("data.train_window_tokens", 603),
        ("data.train_windows_per_night", 0),
        ("loss.rfp.ridge", 0),
        ("loss.rfp.weight", float("inf")),
        ("channel.input_dim", 121),
        ("channel.tokenizer.name", "multiscale_cnn_pool"),
        ("channel.normalization", None),
        ("channel.normalization.unit", "percent"),
        ("channel.normalization.unit", "bpm"),
        ("channel.normalization.center", float("nan")),
        ("channel.normalization.scale", 0),
    ],
)
def test_two_second_recipe_rejects_invalid_config(tmp_path, setting, value):
    raw = yaml.safe_load(TWO_SECOND_PATH.read_text())
    block = raw
    *parents, name = setting.split(".")
    for key in parents:
        block = raw["model"]["channels"][0] if key == "channel" else block[key]
    block[name] = value
    path = tmp_path / "dense.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=setting.removeprefix("channel.")):
        load_pretrain_config(path)


@pytest.mark.parametrize("recipe,per_epoch", [(DENSE_CLS_PATH, 3), (TWO_SECOND_PATH, 15)])
def test_dense_cls_reserves_one_extra_position(tmp_path, recipe, per_epoch):
    raw = yaml.safe_load(recipe.read_text())
    positions = raw["model"]["backbone"]["config_overrides"]
    positions["max_position_embeddings"] = raw["data"]["max_tokens"] * per_epoch
    path = tmp_path / "dense_cls.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="max_position_embeddings"):
        load_pretrain_config(path)
    positions["max_position_embeddings"] += 1
    path.write_text(yaml.safe_dump(raw))
    load_pretrain_config(path)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("model.backbone.token_seconds", 30),
        ("model.backbone.channel_film", True),
        ("model.cross_modal", True),
        ("model.projection.out_dim", 0),
        ("data.train_window_tokens", 541),
        ("data.views.mask_rate", 1.0),
        ("data.views.mask_rate", -0.1),
        ("data.views.num_crops", 0),
        ("data.views.crop_tokens", [540, 180]),
        ("data.views.crop_start_at_zero_ratio", 1.1),
        ("data.views.future_tokens", [3, 3]),
        ("data.views.val_seed", "0"),
        ("data.views.channel_groups", {}),
        ("data.views.cls_window_tokens", 6),
        ("loss.contrastive.temperature", 0),
        ("loss.contrastive.weight", float("inf")),
        ("loss.contrastive.anchors_per_night", 32),
        ("loss.masked", {"weight": 1.0}),
        ("loss.sigreg", {"weight": 0.02}),
        ("eval_visualizations.cls_alignment", {"enabled": True}),
        ("eval_visualizations.waveform_reconstruction", {"enabled": True}),
    ],
)
def test_dense_cls_rejects_invalid_or_inert_settings(tmp_path, setting, value):
    raw = yaml.safe_load(DENSE_CLS_PATH.read_text())
    block = raw
    *parents, key = setting.split(".")
    for name in parents:
        block = block[name]
    block[key] = value
    path = tmp_path / "dense_cls.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=setting):
        load_pretrain_config(path)


def test_cls_recipe_keeps_temporal_coverage_and_offline_encoder(tmp_path):
    check_config_file(CLS_PATH)
    cfg = load_pretrain_config(CLS_PATH)
    baseline = load_pretrain_config(TEN_SECOND_PATH)
    assert cfg.model.projection.name == "cls" and cfg.model.backbone.channel_film
    assert not cfg.model.cross_modal and not baseline.model.backbone.channel_film
    assert all(ch.tokenizer.name == "sundial2" for ch in cfg.model.channels)
    assert cfg.data.views.cls_window_tokens * cfg.model.backbone.token_seconds == 60
    assert cfg.data.train_window_tokens == baseline.data.train_window_tokens
    assert all(getattr(cfg.data.views, key) == value for key, value in vars(baseline.data.views).items())
    assert cfg.probe == baseline.probe
    assert cfg.loss.alignment.weight == 0.98 and cfg.loss.sigreg.weight == 0.002
    assert cfg.loss.sigreg.num_projections == 256
    assert cfg.loss.temporal_variance.weight == 0.1 and cfg.loss.temporal_variance.gamma == 0.2
    assert cfg.eval_visualizations.temporal_diagnostics.enabled
    assert cfg.loss.masked.weight == 1 and cfg.loss.future.weight == 0.25 and cfg.loss.waveform.weight == 0.05
    for plot in ("cls_alignment", "sigreg", "waveform_reconstruction", "masked_prediction", "future_prediction"):
        assert getattr(cfg.eval_visualizations, plot).enabled
    assert cfg.eval_visualizations.contrastive_heatmap.enabled
    contrastive = cfg.loss.contrastive
    assert contrastive.weight == 0.05 and contrastive.temperature == 0.1
    assert contrastive.anchors_per_night == contrastive.within_night_negatives == 32
    assert contrastive.cross_night_negatives == 0
    assert contrastive.guard_band_tokens * cfg.model.backbone.token_seconds == 300

    model = yaml.safe_load(CLS_PATH.read_text())["model"]
    del model["backbone"]["chunk_attention"]
    raw = yaml.safe_load(FINETUNE_PATH.read_text())
    raw["model"].update(backbone=model["backbone"], channels=model["channels"])
    path = tmp_path / "offline.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_finetune_config(path).model.backbone.channel_film


def test_cls_contrastive_heatmap_requires_optional_token_loss(tmp_path):
    raw = yaml.safe_load(CLS_PATH.read_text())
    path = tmp_path / "cls.yaml"
    del raw["loss"]["contrastive"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="contrastive_heatmap.enabled requires loss.contrastive"):
        load_pretrain_config(path)
    del raw["eval_visualizations"]["contrastive_heatmap"]
    path.write_text(yaml.safe_dump(raw))
    cfg = load_pretrain_config(path)
    assert cfg.loss.contrastive is None and not cfg.eval_visualizations.contrastive_heatmap.enabled


def test_cls_contrastive_requires_explicit_zero_cross_night_negatives(tmp_path):
    raw = yaml.safe_load(CLS_PATH.read_text())
    del raw["loss"]["contrastive"]["cross_night_negatives"]
    path = tmp_path / "cls.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Missing required key loss.contrastive.cross_night_negatives"):
        load_pretrain_config(path)


def test_cls_temporal_diagnostics_are_independent_of_variance_loss(tmp_path):
    raw = yaml.safe_load(CLS_PATH.read_text())
    path = tmp_path / "cls.yaml"
    del raw["loss"]["temporal_variance"]
    path.write_text(yaml.safe_dump(raw))
    cfg = load_pretrain_config(path)
    assert cfg.loss.temporal_variance is None and cfg.eval_visualizations.temporal_diagnostics.enabled
    del raw["eval_visualizations"]["temporal_diagnostics"]
    path.write_text(yaml.safe_dump(raw))
    cfg = load_pretrain_config(path)
    assert cfg.loss.temporal_variance is None and not cfg.eval_visualizations.temporal_diagnostics.enabled


@pytest.mark.parametrize("block,key", [("loss", "temporal_variance"), ("eval_visualizations", "temporal_diagnostics")])
def test_temporal_variance_and_diagnostics_require_cls(tmp_path, block, key):
    raw = yaml.safe_load(TEN_SECOND_PATH.read_text())
    raw[block][key] = yaml.safe_load(CLS_PATH.read_text())[block][key]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"{block}.{key}"):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    "setting,value,error",
    [
        ("model.backbone.channel_film", "true", "channel_film"),
        ("model.backbone.channel_film", False, "channel_film"),
        ("model.cross_modal", True, "cross_modal"),
        ("data.views.cls_window_tokens", 0, "cls_window_tokens"),
        ("data.views.cls_window_tokens", 1081, "cls_window_tokens"),
        ("data.views.single_channel_view_ratio", -0.1, "single_channel_view_ratio"),
        ("loss.alignment.weight", 0, "loss.alignment.weight"),
        ("loss.sigreg.num_projections", 0, "num_projections"),
        ("loss.temporal_variance", {"gamma": 0.2}, "Missing required key loss.temporal_variance.weight"),
        ("loss.temporal_variance", {"weight": 0.1}, "Missing required key loss.temporal_variance.gamma"),
        ("loss.temporal_variance.weight", 0, "loss.temporal_variance.weight"),
        ("loss.temporal_variance.gamma", -1, "loss.temporal_variance.gamma"),
        ("loss.temporal_variance.weight", float("nan"), "loss.temporal_variance.weight"),
        ("loss.temporal_variance.gamma", float("inf"), "loss.temporal_variance.gamma"),
        ("loss.contrastive", {}, "Missing required key loss.contrastive.weight"),
        ("loss.contrastive.weight", 0, "loss.contrastive.weight"),
        ("loss.contrastive.weight", float("inf"), "loss.contrastive.weight"),
        ("loss.contrastive.temperature", 0, "loss.contrastive.temperature"),
        ("loss.contrastive.temperature", float("inf"), "loss.contrastive.temperature"),
        ("loss.contrastive.cross_night_negatives", 1, "loss.contrastive.cross_night_negatives"),
        ("loss.contrastive.cross_night_negatives", False, "loss.contrastive.cross_night_negatives"),
        ("loss.contrastive.within_night_negatives", 0, "loss.contrastive.within_night_negatives"),
        ("loss.rfp", {}, "Unknown key loss.rfp"),
    ],
)
def test_cls_recipe_rejects_conflicting_branches_and_invalid_scales(tmp_path, setting, value, error):
    raw = yaml.safe_load(CLS_PATH.read_text())
    block = raw
    *parents, name = setting.split(".")
    for key in parents:
        block = block[key]
    block[name] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_pretrain_config(path)


@pytest.mark.parametrize(
    "setting,value,error",
    [
        ("model.backbone.token_seconds", 5, "token_seconds"),
        ("model.backbone.config_overrides.max_position_embeddings", 4604, "max_position_embeddings"),
        ("model.cross_modal", False, "cross-modal pretraining"),
        ("data.train_window_tokens", 1081, "train_window_tokens"),
        ("data.train_window_tokens", 4608, "train_window_tokens"),
        ("data.train_window_tokens", 207, "probe.predictor.*train_window_tokens"),
        ("data.views.hidden_block_tokens", [2, 6], "hidden_block_tokens"),
        ("data.views.whole_night_hidden_ratio", [0, 0.2], "whole_night_hidden_ratio"),
        ("data.views.whole_night_hidden_ratio", [0.2, 0.9], "whole_night_hidden_ratio"),
        ("data.views.waveform_mask_seconds", [1, 10], "waveform_mask_seconds"),
        ("data.views.crop_hidden_ratio", [0, 0.25], "crop_hidden_ratio"),
        ("loss.masked.weight", 0, "loss.masked.weight"),
        ("loss.future.smooth_l1_beta", 0, "loss.future.smooth_l1_beta"),
        ("loss.contrastive.cross_night_negatives", 0, "loss.contrastive.cross_night_negatives"),
        ("loss.prediction", {}, "Unknown key loss.prediction"),
        ("probe.predictor.window_tokens", 10, "window_tokens"),
        ("probe.predictor.context_tokens", 181, "context_tokens"),
        ("probe.predictor.token_seconds", 10, "Unknown key probe.predictor.token_seconds"),
    ],
)
def test_ten_second_pretrain_rejects_inconsistent_timing_and_loss(tmp_path, setting, value, error):
    raw = yaml.safe_load(TEN_SECOND_PATH.read_text())
    block = raw
    *parents, name = setting.split(".")
    for key in parents:
        block = block[key]
    block[name] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_pretrain_config(path)


def test_ten_second_offline_finetune_checks_tokenizer_and_backbone(tmp_path):
    pretrain = yaml.safe_load(TEN_SECOND_PATH.read_text())["model"]
    backbone = pretrain["backbone"]
    del backbone["chunk_attention"]
    cfg = yaml.safe_load(FINETUNE_PATH.read_text())
    cfg["model"].update(backbone=backbone, channels=pretrain["channels"])
    path = tmp_path / "finetune.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert load_finetune_config(path).model.backbone.token_seconds == 10
    channel = cfg["model"]["channels"][0]
    channel["input_dim"] = 60
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="input_dim"):
        load_finetune_config(path)
    channel["input_dim"] = 120
    kwargs = channel["tokenizer"]["kwargs"]
    for key, invalid in (("observation_tokens", 6), ("frames_per_token", 120), ("local_dim", 0)):
        original = kwargs[key]
        kwargs[key] = invalid
        path.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match=key):
            load_finetune_config(path)
        kwargs[key] = original
    for source in (FORECAST_PATH, INFILL_PATH):
        cfg = yaml.safe_load(source.read_text())
        cfg["model"]["backbone"] = backbone
        path.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match="10-second finetuning"):
            load_finetune_config(path)
