from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sleep2world.checkpoints import checkpoint_model_config, load_adapt_init_weights, validate_downstream_checkpoint
from sleep2world.config import (
    ForecastConfig,
    ForecastProbeConfig,
    InfillConfig,
    TokenizerConfig,
    load_finetune_config,
    load_pretrain_config,
)
from sleep2world.downstream_model import Sleep2worldDownstreamModel
from sleep2world.forecast_probe import forecast_features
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
    dense = {name: torch.randn(2, 5, 4) for name in (first, second)}
    length = torch.tensor([5, 2])
    positions = torch.arange(5).expand(2, -1)
    valid = positions < length[:, None]
    batch = {
        "tokens": {second: dense[second][valid]},
        "available_channel_mask": torch.tensor([[False, True], [False, True]]),
        "length": length,
    }
    backbone = model.backbone
    channel_mask = batch["available_channel_mask"]
    channel_tokens = [
        tokenizer(dense[name].masked_fill(~channel_mask[:, i, None, None], 0))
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


@pytest.mark.parametrize("chunk", [None, 1, 3])
@torch.no_grad()
def test_downstream_sequence_logits_follow_chunk_boundaries(models, chunk):
    _, config = models
    config.backbone = replace(config.backbone, chunk_tokens=chunk)
    model = Sleep2worldDownstreamModel(config, output_dim=5, is_seq=True).eval()
    signal = torch.randn(6, 4)
    batch = {
        "tokens": {config.channels[0].name: signal},
        "available_channel_mask": torch.tensor([[True, False]]),
        "length": torch.tensor([6]),
    }
    original = model(batch)
    signal[4:].neg_()
    changed = model(batch)
    assert torch.equal(changed[:, :3], original[:, :3]) == (chunk is not None)
    assert torch.equal(changed[:, 3], original[:, 3]) == (chunk == 1)
    assert not torch.equal(changed[:, 4:], original[:, 4:])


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
def cls_models(models):
    pretrain, finetune = models
    channels = [
        replace(ch, input_dim=120 * i, tokenizer=TokenizerConfig("sundial2", 6))
        for i, ch in enumerate(pretrain.channels, 1)
    ]
    backbone = replace(pretrain.backbone, num_hidden_layers=2, token_seconds=10, channel_film=True)
    projection = replace(pretrain.projection, name="cls")
    return (
        replace(pretrain, channels=channels, backbone=backbone, projection=projection),
        replace(finetune, channels=channels, backbone=backbone),
    )


def test_local_cls_reads_only_visible_samples_of_its_own_channel(cls_models):
    model = Sleep2worldPretrainModel(cls_models[0]).eval()
    mask = torch.zeros(2, 2, 6, 10, dtype=torch.bool)
    mask[:, 0, :, 1:3] = True
    mask[:, 1, :, 7:8] = True
    batch = {
        "tokens": {"heartbeat": torch.randn(8, 40), "breath": torch.randn(11, 80)},
        "length": torch.tensor([8, 3]),
        "available_channel_mask": torch.tensor([[True, True], [False, True]]),
        "views": {
            "cls_channels": torch.tensor([[1, 0], [1, 1]]),
            "cls_start": torch.tensor([1, 0]),
            "cls_valid": torch.tensor([True, False]),
            "waveform_mask": mask,
        },
    }
    features, records = model.encode_local_views(batch, 6)
    assert records[0][4].tolist() == [0] * 6
    assert records[1][4].tolist() == [0] * 6 + [1] * 3
    assert not features[1, 1].any()
    for _, output, _, _, _ in records:
        grad = torch.autograd.grad(
            output.square().mean(), model.encoder.encoder.layer[0].output.dense.weight, retain_graph=True
        )[0]
        assert grad.abs().sum() > 0
    grad = torch.autograd.grad(model.proj_head(features).square().mean(), model.proj_head.query)[0]
    assert grad.abs().sum() > 0
    with torch.no_grad():
        batch["tokens"]["heartbeat"][1:7, 28:32] += 5
        batch["tokens"]["breath"][1:7, 8:24] += 5
        batch["tokens"]["breath"][7] += torch.randn(80)
        same, perturbed = model.encode_local_views(batch, 6)
        assert torch.equal(features, same)
        for before, after in zip(records, perturbed, strict=True):
            assert torch.equal(before[1], after[1])
            assert not torch.equal(before[2], after[2])
        model.proj_head.query.neg_()
        changed, decoded = model.encode_local_views(batch, 6)
        assert not torch.equal(features, changed)
        assert all(torch.equal(a[1], b[1]) for a, b in zip(records, decoded, strict=True))
        batch["tokens"]["heartbeat"][2, 0] += 10
        heartbeat_change, _ = model.encode_local_views(batch, 6)
        assert torch.equal(changed[:, 0], heartbeat_change[:, 0])
        assert not torch.equal(changed[0, 1], heartbeat_change[0, 1])


def test_forecast_uses_only_selected_film_and_history_under_autocast(cls_models):
    model = Sleep2worldPretrainModel(cls_models[0]).train()
    batch = {
        "tokens": {"heartbeat": torch.randn(8, 40), "breath": torch.randn(8, 80)},
        "length": torch.tensor([8]),
        "available_channel_mask": torch.tensor([[True, True]]),
        "views": {
            "night": torch.tensor([0]),
            "is_crop": torch.tensor([True]),
            "visible_pos": torch.arange(4)[None],
            "visible_len": torch.tensor([4]),
            "channel_mask": torch.tensor([[False, True]]),
            "target_pos": torch.arange(4, 8)[None],
            "target_len": torch.tensor([4]),
        },
    }
    with torch.autocast("cpu", dtype=torch.bfloat16):
        future = model.predict_views(model.encode_views(batch), batch["views"])
    future.float().square().mean().backward()
    grad = model.fusion.channel_film.grad
    assert not grad[0].any()
    assert grad[1].isfinite().all() and grad[1].abs().sum((1, 2)).gt(0).all()
    assert model.proj_head.query.grad is None
    model.eval()
    with torch.no_grad():
        reference = model.predict_views(model.encode_views(batch), batch["views"])
        model.fusion.channel_film[0].normal_()
        model.proj_head.query.normal_()
        batch["tokens"]["heartbeat"].normal_()
        batch["tokens"]["breath"][4:].normal_()
        assert torch.equal(reference, model.predict_views(model.encode_views(batch), batch["views"]))


@torch.no_grad()
def test_channel_film_averages_selected_channels_and_transfers_to_downstream(cls_models, tmp_path):
    pretrain, finetune = cls_models
    teacher = Sleep2worldPretrainModel(pretrain).eval()
    batch = {
        "tokens": {"heartbeat": torch.randn(6, 40), "breath": torch.randn(12, 80)},
        "length": torch.tensor([6, 6]),
        "available_channel_mask": torch.tensor([[True, True], [False, True]]),
    }
    inputs, positions, valid = teacher.night_inputs(batch)
    bare = teacher.encoder(inputs_embeds=inputs, position_ids=positions, attention_mask=valid)
    assert torch.equal(teacher.encode_night(batch), bare.last_hidden_state)
    film = teacher.fusion.channel_film
    film.normal_()
    actual = teacher.encode_night(batch)
    expected = teacher.encoder(
        inputs_embeds=inputs,
        position_ids=positions,
        attention_mask=valid,
        channel_film=torch.stack((film.mean(0), film[1])),
    )
    assert torch.equal(actual, expected.last_hidden_state)
    film[0].zero_()
    changed = teacher.encode_night(batch)
    assert not torch.equal(actual[0], changed[0])
    assert torch.equal(actual[1], changed[1])

    path = tmp_path / "cls.ckpt"
    state = {f"ema_model.{name}": tensor for name, tensor in teacher.state_dict().items()}
    torch.save({"model_config": checkpoint_model_config(pretrain), "state_dict": state}, path)
    model = Sleep2worldDownstreamModel(finetune, output_dim=5, is_seq=True).eval()
    model.load_pretrained_backbone(path)
    raw = {name: value.reshape(len(value) // 3, -1) for name, value in batch["tokens"].items()}
    scores = model({**batch, "tokens": raw, "length": batch["length"] // 3})
    torch.testing.assert_close(scores, model.head(changed.unflatten(1, (-1, 3)).mean(2)))


@pytest.fixture
def forecast_config(models):
    pretrain, finetune = models
    return replace(
        finetune,
        predictor=pretrain.predictor,
        forecast=ForecastConfig(readout="last", train_context_tokens=[2, 4], eval_context_tokens=3, lead_tokens=2),
    )


@pytest.mark.parametrize("attention,chunk", [("full", None), ("causal", 1)])
@torch.no_grad()
def test_forecast_probe_matches_downstream_and_uses_only_the_history(models, forecast_config, attention, chunk):
    teacher = Sleep2worldPretrainModel(models[0]).eval()
    config = ForecastProbeConfig(3, [1, 3], attention, 1, 1, ["stage5"])
    first, second = (ch.name for ch in models[0].channels)
    batch = {
        "tokens": {first: torch.randn(8, 4), second: torch.randn(15, 4)},
        "available_channel_mask": torch.tensor([[True, True], [False, True]]),
        "length": torch.tensor([8, 7]),
    }
    night = torch.tensor([0, 1])
    target = torch.tensor([7, 6])
    inputs = teacher.night_inputs(batch)[0]
    for lead in config.lead_tokens:
        downstream = Sleep2worldDownstreamModel(
            replace(
                forecast_config,
                backbone=replace(forecast_config.backbone, chunk_tokens=chunk),
                forecast=replace(forecast_config.forecast, lead_tokens=lead),
            ),
            output_dim=5,
            is_seq=True,
        ).eval()
        downstream.backbone.load_state_dict(
            {k: v for k, v in teacher.state_dict().items() if not k.startswith(("predictor.", "proj_head."))}
        )
        downstream.predictor.load_state_dict(teacher.predictor.state_dict())
        expected = downstream.predict_future(batch, night, target, torch.full_like(night, 3), all_leads=True)
        last, pred = forecast_features(teacher, inputs, night, target, config, lead)
        torch.testing.assert_close(pred, expected, atol=1e-6, rtol=1e-5)
        endpoint = downstream.predict_future(batch, night, target, torch.full_like(night, 3))
        torch.testing.assert_close(pred[:, -1], endpoint, atol=1e-6, rtol=1e-5)
        end = target - lead
        visible = end[:, None] - torch.arange(2, -1, -1)
        mask = torch.ones_like(visible, dtype=torch.bool)
        history = teacher.encode_inputs(inputs[night[:, None], visible], visible, mask, chunk)
        assert torch.equal(last, history[:, -1])
        changed = {k: torch.randn_like(x) for k, x in batch["tokens"].items()}
        changed[first][visible[0]] = batch["tokens"][first][visible[0]]
        rows = torch.cat((visible[0], visible[1] + 8))
        changed[second][rows] = batch["tokens"][second][rows]
        perturbed = teacher.night_inputs({**batch, "tokens": changed})[0]
        actual = forecast_features(teacher, perturbed, night, target, config, lead)
        assert torch.equal(actual[0], last) and torch.equal(actual[1], pred)


@pytest.mark.parametrize("chunk", [None, 2])
@torch.no_grad()
def test_forecast_windows_match_pretraining_views_and_exclude_future(models, forecast_config, tmp_path, chunk):
    pretrain, _ = models
    teacher = Sleep2worldPretrainModel(pretrain).eval()
    path = tmp_path / "teacher.ckpt"
    torch.save(
        {
            "model_config": asdict(pretrain),
            "state_dict": {f"ema_model.{k}": v for k, v in teacher.state_dict().items()},
        },
        path,
    )
    forecast_config.backbone = replace(forecast_config.backbone, chunk_tokens=chunk)
    model = Sleep2worldDownstreamModel(forecast_config, output_dim=5, is_seq=True).eval()
    model.load_pretrained_backbone(path)
    first, second = (ch.name for ch in pretrain.channels)
    batch = {
        "tokens": {first: torch.randn(8, 4), second: torch.randn(14, 4)},
        "available_channel_mask": torch.tensor([[True, True], [False, True]]),
        "length": torch.tensor([8, 6]),
    }
    night = torch.tensor([0, 1, 0])
    targets = torch.tensor([5, 5, 7])
    contexts = torch.tensor([3, 4, 2])
    together = model.predict_future(batch, night, targets, contexts)
    for i, visible in enumerate(([1, 2, 3], [0, 1, 2, 3], [4, 5])):
        n = night[i : i + 1]
        views = {
            "night": n,
            "visible_pos": torch.tensor([visible]),
            "visible_len": contexts[i : i + 1],
            "is_crop": torch.tensor([True]),
            "channel_mask": batch["available_channel_mask"][n],
            "target_pos": torch.tensor([[visible[-1] + 1, visible[-1] + 2]]),
            "target_len": torch.tensor([2]),
        }
        full_hidden = teacher.encode_views({**batch, "views": views})
        if chunk is not None:
            views["chunk_tokens"] = torch.tensor([chunk])
        hidden = teacher.encode_views({**batch, "views": views})
        expected = teacher.predict_views(hidden, views)[:, -1]
        single = model.predict_future(batch, n, targets[i : i + 1], contexts[i : i + 1])
        torch.testing.assert_close(single, expected, rtol=0, atol=0)
        actual_logits = model(batch, n, targets[i : i + 1], contexts[i : i + 1])
        torch.testing.assert_close(actual_logits, model.head(expected), rtol=0, atol=0)
        torch.testing.assert_close(together[i : i + 1], single, rtol=1e-5, atol=1e-5)
        if chunk is not None and i == 0:
            # Absolute window [1, 2, 3] crosses the block boundary at position 2.
            assert not torch.equal(actual_logits, model.head(teacher.predict_views(full_hidden, views)[:, -1]))

    original = model(batch, night[:1], targets[:1], contexts[:1])
    for tokens in batch["tokens"].values():
        tokens[4:8] = torch.randn_like(tokens[4:8])
    assert torch.equal(model(batch, night[:1], targets[:1], contexts[:1]), original)
    batch["tokens"][first][2] = torch.randn(4)
    assert not torch.equal(model(batch, night[:1], targets[:1], contexts[:1]), original)


@pytest.mark.parametrize("infill_readout", [None, "predicted", "visible"])
def test_pretrained_init_loads_ema_weights_for_configured_readout(
    tmp_path, checkpoint, forecast_config, infill_readout
):
    config = forecast_config
    if infill_readout is not None:
        config = replace(
            config,
            forecast=None,
            infill=InfillConfig(infill_readout, [0.25, 0.75], [1, 4], 2),
            predictor=config.predictor if infill_readout == "predicted" else None,
        )
    model = Sleep2worldDownstreamModel(config, output_dim=5, is_seq=infill_readout is None)
    assert hasattr(model, "predictor") == (infill_readout != "visible")
    head = {key: value.clone() for key, value in model.head.state_dict().items()}
    path = tmp_path / "teacher.ckpt"
    torch.save(checkpoint, path)
    model.load_pretrained_backbone(path)
    for key, value in model.state_dict().items():
        if key.startswith("head."):
            expected = head[key.removeprefix("head.")]
        else:
            expected = checkpoint["state_dict"][f"ema_model.{key.removeprefix('backbone.')}"]
        assert torch.equal(value, expected), key


@pytest.mark.parametrize("mismatch", ["predictor_config", "missing_predictor", "extra_predictor", "missing_encoder"])
def test_forecast_requires_matching_complete_ema(tmp_path, checkpoint, forecast_config, mismatch):
    state = checkpoint["state_dict"]
    if mismatch == "predictor_config":
        checkpoint["model_config"]["predictor"]["num_attention_heads"] = 1
        error, match = ValueError, "predictor"
    elif mismatch == "missing_predictor":
        del state["ema_model.predictor.mask_token"]
        error, match = RuntimeError, "mask_token"
    elif mismatch == "extra_predictor":
        state["ema_model.predictor.extra"] = torch.tensor(0)
        error, match = RuntimeError, "extra"
    else:
        del state["ema_model.fusion.query"]
        error, match = RuntimeError, "fusion.query"
    path = tmp_path / "teacher.ckpt"
    torch.save(checkpoint, path)
    model = Sleep2worldDownstreamModel(forecast_config, output_dim=5, is_seq=True)
    with pytest.raises(error, match=match):
        model.load_pretrained_backbone(path)


def test_downstream_checkpoint_matches_forecast_mode_predictor_and_lead(models, forecast_config):
    _, plain = models
    checkpoint = {"model_config": asdict(forecast_config)}
    validate_downstream_checkpoint(
        checkpoint, replace(forecast_config, forecast=replace(forecast_config.forecast, eval_context_tokens=1))
    )
    with pytest.raises(ValueError, match="forecast mode"):
        validate_downstream_checkpoint(checkpoint, plain)
    with pytest.raises(ValueError, match="forecast mode"):
        validate_downstream_checkpoint({"model_config": asdict(plain)}, forecast_config)
    with pytest.raises(ValueError, match="predictor"):
        validate_downstream_checkpoint(
            checkpoint, replace(forecast_config, predictor=replace(forecast_config.predictor, num_attention_heads=1))
        )
    with pytest.raises(ValueError, match="readout"):
        validate_downstream_checkpoint(
            checkpoint, replace(forecast_config, forecast=replace(forecast_config.forecast, readout="all"))
        )
    with pytest.raises(ValueError, match="lead_tokens"):
        validate_downstream_checkpoint(
            checkpoint, replace(forecast_config, forecast=replace(forecast_config.forecast, lead_tokens=1))
        )


def test_downstream_checkpoint_matches_infill_readout_and_predictor(models):
    pretrain, plain = models
    infill = InfillConfig("predicted", [0.5, 0.75], [10, 40], 20)
    predicted = replace(plain, infill=infill, predictor=pretrain.predictor)
    visible = replace(plain, infill=replace(infill, readout="visible"))
    checkpoint = {"model_config": asdict(predicted)}
    other_policy = replace(infill, train_hidden_ratio=[0.1, 0.5], train_hidden_block_tokens=[1, 2], eval_block_tokens=1)
    validate_downstream_checkpoint(checkpoint, replace(predicted, infill=other_policy))
    with pytest.raises(ValueError, match="infill mode"):
        validate_downstream_checkpoint(checkpoint, plain)
    plain_checkpoint = {"model_config": asdict(plain)}
    del plain_checkpoint["model_config"]["infill"]
    with pytest.raises(ValueError, match="infill mode"):
        validate_downstream_checkpoint(plain_checkpoint, predicted)
    with pytest.raises(ValueError, match="infill.readout"):
        validate_downstream_checkpoint(checkpoint, visible)
    with pytest.raises(ValueError, match="model.predictor"):
        validate_downstream_checkpoint(
            checkpoint, replace(predicted, predictor=replace(pretrain.predictor, num_attention_heads=1))
        )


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


@pytest.mark.parametrize("forecast", [False, True])
@pytest.mark.parametrize(
    "bounds,chunk,warn",
    [
        (None, None, False),
        (None, 2, True),
        ([2, 4], None, False),
        ([2, 4], 1, True),
        ([2, 4], 2, False),
        ([2, 4], 4, False),
        ([2, 4], 5, True),
    ],
)
def test_downstream_ema_init_allows_chunk_changes(
    tmp_path, models, checkpoint, forecast_config, forecast, bounds, chunk, warn, caplog
):
    config = forecast_config if forecast else models[1]
    config = replace(config, backbone=replace(config.backbone, chunk_tokens=chunk))
    saved = checkpoint["model_config"]["backbone"]
    saved.pop("chunk_tokens", None)
    if bounds is None:
        saved.pop("chunk_attention", None)
    else:
        saved["chunk_attention"] = {"full_attention_ratio": 0.5, "chunk_tokens": bounds}
    path = tmp_path / "teacher.ckpt"
    torch.save(checkpoint, path)
    model = Sleep2worldDownstreamModel(config, output_dim=5, is_seq=True)
    model.load_pretrained_backbone(path)
    assert torch.equal(model.backbone.fusion.query, checkpoint["state_dict"]["ema_model.fusion.query"])
    assert len(caplog.records) == int(warn)
    if warn:
        assert caplog.records[0].levelname == "WARNING"
        assert f"chunk_tokens={chunk}" in caplog.records[0].message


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


@pytest.mark.parametrize(
    ("mismatch", "error"),
    [
        ("channel", "heartbeat"),
        ("backbone", "backbone"),
        ("predictor", "predictor"),
        ("projection", "projection"),
        ("dropped", "heartbeat"),
        ("unlisted", "new"),
        ("missing", "fusion.query"),
        ("missing_buffer", "proj_head.bn1.num_batches_tracked"),
        ("unexpected", "extra"),
        ("dtype", "dtype.*fusion.channel_embedding.weight"),
        ("student_only", "ema_model"),
    ],
)
def test_adaptation_requires_compatible_complete_ema(tmp_path, models, checkpoint, mismatch, error):
    config, _ = models
    stored = checkpoint["model_config"]
    state = checkpoint["state_dict"]
    if mismatch == "channel":
        stored["channels"][0]["alias"] = "different"
    elif mismatch == "backbone":
        stored["backbone"]["hidden_size"] += 1
    elif mismatch == "predictor":
        stored["predictor"]["num_hidden_layers"] += 1
    elif mismatch == "projection":
        stored["projection"]["out_dim"] += 1
    elif mismatch == "dropped":
        config = replace(config, channels=config.channels[1:])
    elif mismatch == "unlisted":
        config = replace(config, channels=[*config.channels, replace(config.channels[0], name="new")])
    elif mismatch == "missing":
        del state["ema_model.fusion.query"]
    elif mismatch == "missing_buffer":
        del state["ema_model.proj_head.bn1.num_batches_tracked"]
    elif mismatch == "unexpected":
        state["ema_model.extra"] = torch.zeros(1)
    elif mismatch == "dtype":
        key = "ema_model.fusion.channel_embedding.weight"
        state[key] = state[key].bfloat16()
    else:
        checkpoint["state_dict"] = {key: value for key, value in state.items() if key.startswith("model.")}
    path = tmp_path / "base.ckpt"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match=error):
        load_adapt_init_weights(Sleep2worldPretrainModel(config), path, config, ["breath"])
