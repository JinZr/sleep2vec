from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sleep2world.config import TokenizerConfig, load_finetune_config, load_pretrain_config
from sleep2world.downstream_model import Sleep2worldDownstreamModel
from sleep2world.pretrain_model import Sleep2worldPretrainModel


@pytest.fixture
def models():
    configs = Path(__file__).resolve().parents[2] / "configs/sleep2world"
    pretrain = load_pretrain_config(configs / "sleep2world_large_pretrain.yaml").model
    finetune = load_finetune_config(configs / "sleep2world_large_finetune_stage5_ppg.yaml").model
    channels = [replace(ch, input_dim=4, tokenizer=TokenizerConfig("linear", 8)) for ch in pretrain.channels[:2]]
    backbone = replace(
        pretrain.backbone,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        config_overrides={"max_position_embeddings": 8, "intermediate_size": 16},
    )
    predictor = replace(
        pretrain.predictor, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16
    )
    projection = replace(pretrain.projection, hidden_dim=8, out_dim=4)
    return (
        replace(pretrain, channels=channels, backbone=backbone, predictor=predictor, projection=projection),
        replace(finetune, channels=channels, backbone=backbone),
    )


@pytest.mark.parametrize("is_seq,output_dim", [(True, 5), (False, 1)])
@torch.no_grad()
def test_downstream_predictions_use_only_input_channels_and_valid_tokens(models, is_seq, output_dim):
    _, config = models
    model = Sleep2worldDownstreamModel(config, output_dim=output_dim, is_seq=is_seq).eval()
    first, second = (ch.name for ch in config.channels)
    batch = {
        "tokens": {name: torch.randn(2, 5, 4) for name in (first, second)},
        "available_channel_mask": torch.tensor([[False, True], [False, True]]),
        "length": torch.tensor([5, 2]),
    }
    backbone = model.backbone
    positions = torch.arange(5).expand(2, -1)
    valid = positions < batch["length"][:, None]
    channel_mask = batch["available_channel_mask"]
    channel_tokens = [
        tokenizer(batch["tokens"][name].masked_fill(~channel_mask[:, i, None, None], 0))
        for i, (name, tokenizer) in enumerate(backbone.tokenizer_mapping.items())
    ]
    fused = backbone.fusion(torch.stack(channel_tokens, dim=2), channel_mask)
    hidden = backbone.encoder(
        inputs_embeds=backbone.embedding_projection(fused), position_ids=positions, attention_mask=valid
    ).last_hidden_state
    with patch.object(backbone.tokenizer_mapping[first], "forward") as absent:
        result = model(batch)
        absent.assert_not_called()
    assert result.shape == ((2, 5, output_dim) if is_seq else (2, output_dim))
    if is_seq:
        torch.testing.assert_close(result[valid], model.head(hidden)[valid])
    else:
        means = torch.stack([hidden[0].mean(dim=0), hidden[1, :2].mean(dim=0)])
        torch.testing.assert_close(result, model.head(means))

    batch["tokens"][first] = torch.randn_like(batch["tokens"][first])
    torch.testing.assert_close(model(batch), result, rtol=0, atol=0)
    batch["tokens"][second][1, 2:] = torch.randn_like(batch["tokens"][second][1, 2:])
    changed = model(batch)
    if is_seq:
        torch.testing.assert_close(changed[valid], result[valid], rtol=0, atol=0)
    else:
        torch.testing.assert_close(changed, result, rtol=0, atol=0)


def test_pretraining_state_names_survive_encoder_split(models):
    pretrain, _ = models
    keys = Sleep2worldPretrainModel(pretrain).state_dict().keys()
    assert {
        "tokenizer_mapping.heartbeat.proj.weight",
        "fusion.channel_embedding.weight",
        "embedding_projection.weight",
        "encoder.encoder.layer.0.attention.self_attention.query.weight",
        "proj_head.fc1.weight",
        "predictor.mask_token",
    } <= keys
    assert {key.split(".")[0] for key in keys} == {
        "tokenizer_mapping",
        "fusion",
        "embedding_projection",
        "encoder",
        "proj_head",
        "predictor",
    }


@pytest.fixture
def checkpoint(models):
    pretrain, _ = models
    student = Sleep2worldPretrainModel(pretrain).state_dict()
    return {
        "state_dict": {
            **{f"model.{key}": value for key, value in student.items()},
            **{f"ema_model.{key}": value + 1 for key, value in student.items()},
        },
        "model_config": asdict(pretrain),
    }


def test_backbone_loads_all_and_only_ema_encoder_weights(tmp_path, models, checkpoint):
    _, finetune = models
    path = tmp_path / "teacher.ckpt"
    torch.save(checkpoint, path)
    model = Sleep2worldDownstreamModel(finetune, output_dim=5, is_seq=True)
    model.load_pretrained_backbone(path)
    for key, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, checkpoint["state_dict"][f"ema_model.{key}"], rtol=0, atol=0)


@pytest.mark.parametrize("mismatch", ["missing_ema", "channels", "backbone", "missing_weight"])
def test_backbone_rejects_incompatible_checkpoint(tmp_path, models, checkpoint, mismatch):
    _, finetune = models
    state = checkpoint["state_dict"]
    stashed = checkpoint["model_config"]
    if mismatch == "missing_ema":
        checkpoint["state_dict"] = {key: value for key, value in state.items() if key.startswith("model.")}
        error, match = ValueError, r"ema_model\."
    elif mismatch == "channels":
        stashed["channels"].reverse()
        error, match = ValueError, "channels"
    elif mismatch == "backbone":
        stashed["backbone"]["attention_backend"] = "eager"
        error, match = ValueError, "backbone"
    else:
        del state["ema_model.fusion.query"]
        error, match = RuntimeError, "fusion.query"
    path = tmp_path / "incompatible.ckpt"
    torch.save(checkpoint, path)
    model = Sleep2worldDownstreamModel(finetune, output_dim=5, is_seq=True)
    with pytest.raises(error, match=match):
        model.load_pretrained_backbone(path)
