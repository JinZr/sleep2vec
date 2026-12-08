from pathlib import Path

import pytest
import yaml

from sleep2world.config import load_pretrain_config

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "sleep2world" / "sleep2world_large_pretrain.yaml"


def test_large_pretrain_config():
    config = load_pretrain_config(CONFIG_PATH)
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
    assert config.averaging.params["use_for_eval"] is False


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
