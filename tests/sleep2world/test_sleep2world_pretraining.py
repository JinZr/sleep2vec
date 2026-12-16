from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pytorch_lightning.loggers import WandbLogger
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from sleep2vec2.config import load_model_config
from sleep2vec2.pretrain_model import Sleep2vecPretrainModel
from sleep2world.averagings.ema import EmaModelAverager
from sleep2world.callbacks import pair_acc_logger
from sleep2world.checkpoints import checkpoint_model_config, load_adapt_init_weights, load_pretrain_init_weights
from sleep2world.config import (
    AdaptConfig,
    AdaptConfigBundle,
    ChunkAttentionConfig,
    EvalVisualizationPlotConfig,
    EvalVisualizationsConfig,
    FinetuneModelConfig,
    ForecastProbeConfig,
    HeadConfig,
    ModelAveragingConfig,
    ProbeConfig,
    TeacherProbeConfig,
    TemporalAggConfig,
    load_adapt_config,
    load_finetune_config,
    load_pretrain_config,
)
from sleep2world.data.collate import collate_nights
from sleep2world.data.views import ViewGenerator
from sleep2world.downstream_model import Sleep2worldDownstreamModel
from sleep2world.forecast_probe import ClinicalForecastProbe, ForecastProbe, clinical_targets, sample_targets
from sleep2world.losses import (
    ContrastiveSample,
    latent_prediction_loss,
    sample_contrastive_pairs,
    teacher_sigma,
    token_info_nce,
)
from sleep2world.modules.channel_fusion import ChannelSetFusion
from sleep2world.modules.tokenizers import MultiscalePoolTokenizer
from sleep2world.pretrain_model import Sleep2worldEncoder, Sleep2worldPretrainModel
from sleep2world.probe import EventProbe, StageProbe
from sleep2world.sleep2world_adaptation import Sleep2worldAdaptation
from sleep2world.sleep2world_modelling import Sleep2worldPretraining


@pytest.fixture
def bundle(tmp_path):
    source = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_pretrain.yaml"
    raw = yaml.safe_load(source.read_text())
    model = raw["model"]
    model["channels"] = model["channels"][:2]
    for ch in model["channels"]:
        ch.update(input_dim=4, tokenizer={"name": "linear", "out_dim": 8})
    model["backbone"].update(
        hidden_size=12,
        num_hidden_layers=1,
        num_attention_heads=3,
        config_overrides={"max_position_embeddings": 32, "intermediate_size": 24},
    )
    model["projection"].update(hidden_dim=12, out_dim=6)
    model["predictor"].update(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    raw["data"]["views"].update(
        channel_groups={"both": ["breath", "heartbeat"]},
        single_channel_view_ratio=0,
        num_crops=2,
        crop_tokens=[4, 4],
        hidden_block_tokens=[1, 1],
        crop_start_at_zero_ratio=1,
        crop_hidden_ratio=[0.25, 0.25],
        whole_night_hidden_ratio=[0.25, 0.25],
        future_tokens=[2, 6],
    )
    raw["loss"]["contrastive"].update(
        anchors_per_night=4, within_night_negatives=2, cross_night_negatives=3, guard_band_tokens=1
    )
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_pretrain_config(path)


def _samples(bundle, lengths=(11, 9), available=None):
    rng = torch.Generator().manual_seed(17)
    return [
        {
            "id": f"night-{i}",
            "length": length,
            "tokens": {
                ch.name: torch.randn(length, ch.input_dim, generator=rng)
                for ch in bundle.model.channels
                if available is None or ch.name in available[i]
            },
        }
        for i, length in enumerate(lengths)
    ]


def _batch(bundle, samples=None):
    names = [ch.name for ch in bundle.model.channels]
    if samples is None:
        samples = _samples(bundle)
    # Keep horizon 6 unobserved so the epoch aggregate exercises an empty horizon.
    views = ViewGenerator(replace(bundle.data.views, future_tokens=[2]), names)
    return collate_nights(samples, names, views, deterministic=True)


@pytest.fixture
def module(bundle):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return Sleep2worldPretraining(SimpleNamespace(lr=0.003, weight_decay=0.01, warmup_steps=0), bundle)


def test_multiscale_pool_preserves_six_ordered_intervals_and_token_boundaries(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_multiscale_pretrain.yaml"
    cfg = load_pretrain_config(path)
    assert cfg.model.backbone.hierarchy is None and cfg.loss.contrastive.weight == 0.25
    assert cfg.model.backbone.chunk_attention.chunk_tokens == [1, 20]
    for channel in cfg.model.channels:
        assert channel.tokenizer.name == "multiscale_cnn_pool" and channel.tokenizer.out_dim == 768
        assert channel.tokenizer.kwargs == dict(frames_per_token=120, local_dim=128, observation_tokens=6)

    torch.manual_seed(37)
    tokenizer = MultiscalePoolTokenizer(120, 8, "cpu", frames_per_token=120, local_dim=4, observation_tokens=6)
    monkeypatch.setattr(tokenizer, "_tokens_per_block", 2)
    x = torch.randn(1, 3, 120)
    output = tokenizer(x)
    features = tokenizer.cnn.local_features(x[0]).reshape(-1, 6, 20, 4)
    bins = (features * tokenizer.cnn.pool.weight[:, 0].T).sum(2) + tokenizer.cnn.pool.bias
    expected = tokenizer.norm(tokenizer.projection(bins.flatten(1)))
    torch.testing.assert_close(output[0], expected)
    upstream = torch.randn_like(expected)
    params = tuple(tokenizer.parameters())
    actual_grads = torch.autograd.grad(output[0], params, upstream)
    reference_grads = torch.autograd.grad(expected, params, upstream)
    for grad, reference in zip(actual_grads, reference_grads, strict=True):
        torch.testing.assert_close(grad, reference)
    with torch.no_grad():
        x[0, 1] = x[0, 1].flip(0)
        changed = tokenizer(x)
        torch.testing.assert_close(changed[:, :1], output[:, :1])
        assert not torch.allclose(changed[:, 1], output[:, 1])
        torch.testing.assert_close(changed[:, 2], output[:, 2])


def test_multiscale_standard_pretraining_uses_only_prediction_and_contrastive_losses(bundle):
    torch.manual_seed(42)
    for ch, dim in zip(bundle.model.channels, [120, 3840], strict=True):
        ch.input_dim = dim
        ch.tokenizer = replace(
            ch.tokenizer,
            name="multiscale_cnn_pool",
            kwargs=dict(frames_per_token=120, local_dim=8, observation_tokens=6),
        )
    bundle.model.backbone.chunk_attention = ChunkAttentionConfig(0.5, [1, 20])
    module = Sleep2worldPretraining(SimpleNamespace(), bundle)
    batch = _batch(bundle, _samples(bundle, available=[{"breath", "heartbeat"}, {"heartbeat"}]))
    assert isinstance(module.model.fusion, ChannelSetFusion)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = module.shared_step(batch, 0, "train")
    torch.testing.assert_close(loss, metrics["train_pred_loss"] + 0.25 * metrics["train_contrastive_loss"])
    assert loss.isfinite() and "train_waveform_loss" not in metrics
    loss.backward()
    for tokenizer in module.model.tokenizer_mapping.values():
        for layer in (*tokenizer.cnn.filters, tokenizer.cnn.pool, tokenizer.projection):
            assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0
    for part in (module.model.fusion, module.model.encoder, module.model.predictor, module.model.proj_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters())


def test_fusion_uses_only_visible_channels():
    fusion = ChannelSetFusion(feature_dim=8, num_channels=2).eval()
    x = torch.randn(1, 3, 2, 8)
    mask = torch.tensor([[True, False]])
    expected = fusion(x, mask)
    assert expected.isfinite().all()
    x[:, :, 1] += torch.arange(8) * 100
    torch.testing.assert_close(fusion(x, mask), expected, rtol=0, atol=0)
    x[:, :, 0] += torch.arange(8) * 100
    assert not torch.allclose(fusion(x, mask), expected)
    with pytest.raises(ValueError):
        fusion(x, torch.zeros_like(mask))


@torch.no_grad()
def test_encoder_and_predictor_ignore_hidden_times_channels_and_padding(bundle):
    model = Sleep2worldPretrainModel(bundle.model).eval()
    batch = _batch(bundle)
    views = batch["views"]
    row = 1
    views["channel_mask"][row] = torch.tensor([False, True])
    positions = views["visible_pos"][row, : views["visible_len"][row]]
    hidden = torch.ones(batch["length"][0], dtype=torch.bool)
    hidden[positions] = False

    def outputs():
        h = model.encode_views(batch)
        pred = model.predictor(h, views["visible_pos"], views["visible_len"], views["target_pos"], views["target_len"])
        return h[row, : views["visible_len"][row]], pred[row, : views["target_len"][row]]

    before = outputs()
    hidden_times = torch.where(hidden)[0]
    for tokens in batch["tokens"].values():
        tokens[hidden_times] += 100 * torch.arange(1, 5)
    batch["tokens"]["heartbeat"][: len(hidden)] += 200 * torch.arange(1, 5)
    for actual, expected in zip(outputs(), before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    h = model.encode_views(batch)
    n = views["visible_len"][row]
    assert n < h.shape[1]
    h[row, n:] += 400 * torch.arange(h.shape[-1])
    pred = model.predictor(h, views["visible_pos"], views["visible_len"], views["target_pos"], views["target_len"])
    torch.testing.assert_close(pred[row, : views["target_len"][row]], before[1], rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_chunked_nights_attend_within_blocks_and_exclude_later_blocks(bundle, backend):
    model = Sleep2worldPretrainModel(
        replace(bundle.model, backbone=replace(bundle.model.backbone, attention_backend=backend))
    ).eval()
    samples = _samples(bundle, available=[["heartbeat", "breath"], ["breath"]])
    batch = _batch(bundle, samples)
    for signal in samples[0]["tokens"].values():
        signal[2].neg_()
    changed = _batch(bundle, samples)
    for chunk in (1, 2, 3):
        original = model.encode_night(batch, chunk_tokens=chunk)
        perturbed = model.encode_night(changed, chunk_tokens=chunk)
        # Position 2 first becomes visible to positions 0 and 1 with a three-token block.
        assert torch.equal(perturbed[0, :2], original[0, :2]) == (chunk < 3)
        assert not torch.equal(perturbed[0, 2], original[0, 2])
        assert torch.equal(perturbed[1], original[1])
    full = model.encode_night(batch)
    assert torch.equal(model.encode_night(batch, chunk_tokens=int(batch["length"].max())), full)
    assert not torch.equal(full[0, :2], model.encode_night(changed)[0, :2])


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_mixed_chunk_views_follow_absolute_positions_and_ignore_padding(bundle, backend):
    model = Sleep2worldPretrainModel(
        replace(bundle.model, backbone=replace(bundle.model.backbone, attention_backend=backend))
    ).eval()
    bundle.data.views = replace(bundle.data.views, crop_start_at_zero_ratio=0, crop_tokens=[3, 6])
    samples = _samples(bundle)
    batch = _batch(bundle, samples)
    views = batch["views"]
    full = model.encode_views(batch)
    width = int(batch["length"].max())
    chunks = views["chunk_tokens"] = torch.tensor([width, 1, 3, 1, 1, width])
    encoded = model.encode_views(batch)
    positions, lengths = views["visible_pos"], views["visible_len"]
    valid = torch.arange(positions.size(1)) < lengths[:, None]
    assert torch.equal(encoded[chunks == width], full[chunks == width])

    # A zero-padded query before a crop's first absolute block has no legal key.
    shorter_crop = views["is_crop"] & (lengths < lengths[views["is_crop"]].max())
    assert (shorter_crop & (positions[:, 0] // chunks > 0)).any()
    assert torch.isfinite(encoded).all()
    for signal in samples[0]["tokens"].values():
        signal[6:].neg_()
    perturbed = model.encode_views({**_batch(bundle, samples), "views": views})
    first_night = views["night"][:, None] == 0
    past_blocks = positions // chunks[:, None] < 6 // chunks[:, None]
    assert (valid & first_night & past_blocks & (chunks[:, None] == 3)).any()
    assert torch.equal(perturbed[valid & (past_blocks | ~first_night)], encoded[valid & (past_blocks | ~first_night)])
    assert not torch.equal(perturbed[valid & first_night], encoded[valid & first_night])

    # Reordering the real slots and changing the padded keys preserves the same physical-time outputs.
    for pos, hidden, length in zip(positions, encoded, lengths.tolist()):
        pos[:length] = pos[:length].flip(0)
        hidden[:length] = hidden[:length].flip(0)
    positions[~valid] = 6
    torch.testing.assert_close(model.encode_views(batch)[valid], encoded[valid], rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_predictor_keeps_bidirectional_attention(bundle):
    model = Sleep2worldPretrainModel(bundle.model).eval()
    # A hidden target between two visible positions can use the later visible state.
    visible = torch.randn(1, 2, bundle.model.backbone.hidden_size)
    args = (torch.tensor([[0, 3]]), torch.tensor([2]), torch.tensor([[1]]), torch.tensor([1]))
    original = model.predictor(visible, *args)
    visible[:, 1].neg_()
    assert not torch.equal(model.predictor(visible, *args), original)


def _dense_tokens(samples, channels):
    width = max(sample["length"] for sample in samples)
    dense = {ch.name: torch.zeros(len(samples), width, ch.input_dim, dtype=torch.float32) for ch in channels}
    for row, sample in enumerate(samples):
        for name, raw in sample["tokens"].items():
            dense[name][row, : sample["length"]] = raw
    return dense


def _raw_encode(model, dense, night, positions, channels):
    features = []
    for index, (name, tokenizer) in enumerate(model.tokenizer_mapping.items()):
        raw = dense[name][night, positions]
        features.append(tokenizer(raw.masked_fill(~channels[index], 0)))
    fused = model.fusion(torch.stack(features, dim=2), channels[None])
    return model.encoder(
        inputs_embeds=model.embedding_projection(fused),
        position_ids=positions,
        attention_mask=torch.ones_like(positions, dtype=torch.bool),
    ).last_hidden_state


def test_compact_batch_matches_dense_gather_outputs_and_gradients(bundle, monkeypatch):
    config = bundle.model
    samples = _samples(bundle, lengths=(7, 11, 5), available=[["heartbeat"], ["breath"], ["heartbeat", "breath"]])
    inputs = [raw.requires_grad_() for sample in samples for raw in sample["tokens"].values()]
    batch = _batch(bundle, samples)
    dense_batch = {**batch, "tokens": _dense_tokens(samples, config.channels)}
    student = Sleep2worldPretrainModel(config).eval()
    head = HeadConfig("regression", None, 0.1, TemporalAggConfig("mean"))
    downstream = Sleep2worldDownstreamModel(
        FinetuneModelConfig(config.channels, config.backbone, head), output_dim=1, is_seq=False
    ).eval()
    parameters = [*student.parameters(), *downstream.parameters()]

    def forward_and_gradients(batch):
        night = student.encode_night(batch)
        views = student.encode_views(batch)
        predictions = student.predict_views(views, batch["views"])
        outputs = (night, views, predictions, downstream(batch))
        loss = sum(output.square().sum() for output in outputs)
        return outputs, torch.autograd.grad(loss, parameters + inputs, allow_unused=True)

    def dense_tokenize(self, batch, time_mask):
        channels = []
        for i, (name, tokenizer) in enumerate(self.tokenizer_mapping.items()):
            nights, times = (batch["available_channel_mask"][:, i, None] & time_mask).nonzero(as_tuple=True)
            features = torch.zeros(*time_mask.shape, tokenizer.feature_dim)
            if nights.numel():
                raw = batch["tokens"][name][nights, times]
                features[nights, times] = tokenizer(raw.unsqueeze(0)).squeeze(0)
            channels.append(features)
        return torch.stack(channels, dim=2)

    actual, actual_grads = forward_and_gradients(batch)
    monkeypatch.setattr(Sleep2worldEncoder, "_tokenize", dense_tokenize)
    expected, expected_grads = forward_and_gradients(dense_batch)
    for output, reference in zip(actual, expected, strict=True):
        assert torch.equal(output, reference)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        if reference is None:
            assert grad is None
        else:
            assert torch.equal(grad, reference)


@torch.no_grad()
def test_shared_step_and_encodings_match_raw_token_reference(module, bundle, monkeypatch):
    module.eval()
    samples = _samples(bundle, available=[["heartbeat", "breath"], ["breath"]])
    batch = _batch(bundle, samples)
    dense = _dense_tokens(samples, bundle.model.channels)
    views = batch["views"]
    views["channel_mask"][1, 1] = False
    raw_nights = []
    teacher_hidden = module.ema_model.encode_night(batch)
    for night, n in enumerate(batch["length"].tolist()):
        pos = torch.arange(n)[None]
        ref = _raw_encode(module.ema_model, dense, night, pos, batch["available_channel_mask"][night])
        torch.testing.assert_close(teacher_hidden[night, :n], ref[0])
        raw_nights.append(ref[0])

    student = module.model
    hidden = student.encode_views(batch)
    predictions = student.predict_views(hidden, views)
    raw_views = []
    for row, night in enumerate(views["night"].tolist()):
        n, t = views["visible_len"][row], views["target_len"][row]
        pos = views["visible_pos"][row, :n][None]
        ref = _raw_encode(student, dense, night, pos, views["channel_mask"][row])
        pred = student.predictor(ref, pos, n[None], views["target_pos"][row, :t][None], t[None])
        torch.testing.assert_close(hidden[row, :n], ref[0])
        torch.testing.assert_close(predictions[row, :t], pred[0])
        raw_views.append(ref[0])

    projections = []
    with student.proj_head.register_forward_hook(lambda _, args, output: projections.append(output)):
        actual = module.shared_step(batch, 5, "val")
        monkeypatch.setattr(module.ema_model, "encode_night", lambda _: pad_sequence(raw_nights, batch_first=True))
        monkeypatch.setattr(student, "encode_views", lambda _: pad_sequence(raw_views, batch_first=True))
        monkeypatch.setattr(
            student,
            "predict_views",
            lambda hidden, v: student.predictor(
                hidden, v["visible_pos"], v["visible_len"], v["target_pos"], v["target_len"]
            ),
        )
        reference = module.shared_step(batch, 5, "val")
    actual_projection, reference_projection = projections
    assert actual_projection.size(0) == int(views["visible_len"].sum())
    torch.testing.assert_close(actual_projection, reference_projection)
    torch.testing.assert_close(actual, reference, equal_nan=True)


@pytest.mark.parametrize("groups", ["both", "whole", "crop"])
@torch.no_grad()
def test_student_encoder_and_predictor_use_group_widths(module, bundle, groups):
    # Whole-night rows have both more visible slots and more targets than crops.
    batch = _batch(bundle, _samples(bundle, lengths=(20, 13)))
    views = batch["views"]
    if groups != "both":
        selected = views["is_crop"] == (groups == "crop")
        views = batch["views"] = {name: value[selected] for name, value in views.items()}
    if groups == "whole":
        views["target_pos"] = views["target_pos"][:, :0]
        views["target_len"].zero_()

    model = module.model.eval()
    encoder_shapes, predictor_shapes = [], []
    with (
        model.encoder.register_forward_pre_hook(
            lambda _, args, kwargs: encoder_shapes.append(tuple(kwargs["position_ids"].shape)), with_kwargs=True
        ),
        model.predictor.register_forward_pre_hook(
            lambda _, args: predictor_shapes.append((args[0].size(0), args[0].size(1), args[3].size(1)))
        ),
    ):
        hidden = model.encode_views(batch)
        prediction = model.predict_views(hidden, views)
    expected = [
        (int(mask.sum()), int(views["visible_len"][mask].max()), int(views["target_len"][mask].max()))
        for mask in [~views["is_crop"], views["is_crop"]]
        if mask.any()
    ]
    assert sorted(encoder_shapes) == sorted([(rows, visible) for rows, visible, _ in expected])
    assert sorted(predictor_shapes) == sorted(expected)
    assert torch.isfinite(prediction).all()


@pytest.mark.parametrize("available", [[["breath"], ["heartbeat", "breath"]], [["breath"], ["breath"]]])
@torch.no_grad()
def test_tokenizers_receive_only_requested_night_tokens(module, bundle, available):
    samples = _samples(bundle, available=available)
    batch = _batch(bundle, samples)
    model = module.model.eval()
    views = batch["views"]
    for encode in (model.encode_night, model.encode_views):
        if encode == model.encode_night:
            times = [torch.arange(n) for n in batch["length"]]
        else:
            times = []
            for night in range(len(batch["length"])):
                seen = [
                    pos[:n]
                    for pos, n, owner in zip(views["visible_pos"], views["visible_len"], views["night"])
                    if owner == night
                ]
                times.append(torch.cat(seen).unique())
        calls = {name: [] for name in model.tokenizer_mapping}
        with ExitStack() as stack:
            for name, tokenizer in model.tokenizer_mapping.items():
                stack.enter_context(
                    tokenizer.register_forward_pre_hook(lambda _, args, name=name: calls[name].append(args[0]))
                )
            encode(batch)
        for name in model.tokenizer_mapping:
            expected = [
                sample["tokens"][name][pos]
                for sample, pos in zip(samples, times, strict=True)
                if name in sample["tokens"]
            ]
            if not expected:
                assert calls[name] == []
            else:
                (actual,) = calls[name]
                assert torch.equal(actual.squeeze(0), torch.cat(expected))


@torch.no_grad()
def test_encode_night_and_views_under_cpu_autocast(module, bundle):
    model = module.model.eval()
    batch = _batch(bundle, _samples(bundle, available=[["breath"], ["breath"]]))

    def encode_and_predict():
        night = model.encode_night(batch)
        hidden = model.encode_views(batch)
        prediction = model.predict_views(hidden, batch["views"])
        return night, hidden, prediction

    expected = encode_and_predict()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = encode_and_predict()
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value.float(), reference, atol=0.03, rtol=0.03)


@torch.no_grad()
def test_student_chunk_sampling_preserves_teacher_and_validation_pairs(module, bundle, monkeypatch):
    module.eval()
    module.val_seed = 0
    batch = _batch(bundle)
    chunks, teacher_states, pairs = [], [], []
    encode_views = module.model.encode_views
    encode_night = module.ema_model.encode_night

    def student(inputs):
        chunks.append(inputs["views"].get("chunk_tokens"))
        return encode_views(inputs)

    def teacher(inputs):
        encoded = encode_night(inputs)
        teacher_states.append(encoded)
        return encoded

    def sample(*args, **kwargs):
        result = sample_contrastive_pairs(*args, **kwargs)
        pairs.append(vars(result))
        return result

    monkeypatch.setattr(module.model, "encode_views", student)
    monkeypatch.setattr(module.ema_model, "encode_night", teacher)
    monkeypatch.setattr("sleep2world.sleep2world_modelling.sample_contrastive_pairs", sample)
    _, baseline = module.shared_step(batch, 0, "val")
    assert chunks == [None]
    module.model_config.backbone.chunk_attention = ChunkAttentionConfig(full_attention_ratio=0.5, chunk_tokens=[1, 3])
    rng = torch.get_rng_state()
    _, first = module.shared_step(batch, 0, "val")
    _, second = module.shared_step(batch, 0, "val")
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(chunks[1], chunks[2])
    full = chunks[1] >= batch["length"].max()
    assert full.any() and (~full).any()
    assert ((chunks[1][~full] >= 1) & (chunks[1][~full] <= 3)).all()
    for name in baseline:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0, equal_nan=True)
        if any(key in name for key in ("teacher_sigma", "persist_loss", "night_mean_loss")):
            torch.testing.assert_close(first[name], baseline[name], rtol=0, atol=0, equal_nan=True)
    assert all(torch.equal(state, teacher_states[0]) for state in teacher_states[1:])
    assert all(torch.equal(row[key], value) for key, value in pairs[0].items() for row in pairs[1:])

    with torch.random.fork_rng(devices=[]):
        for seed in (0, 1):
            torch.manual_seed(seed)
            module.shared_step(batch, 0, "train")
        assert not torch.equal(chunks[-2], chunks[-1])
    assert "chunk_tokens" not in batch["views"]


def test_optimizer_step_updates_student_and_ema(module, bundle):
    module.trainer = SimpleNamespace(estimated_stepping_batches=10, global_step=0)
    module.on_fit_start()
    module.on_train_start()
    optimizers, _ = module.configure_optimizers()
    optimizer = optimizers[0]
    student = module.model
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {
        id(p) for p in student.parameters() if p.requires_grad
    }
    module.train()
    batch = _batch(bundle)
    before = module.ema_model.embedding_projection.weight.detach().clone()
    loss, metrics = module.shared_step(batch, 0, "train")
    assert torch.isfinite(loss)
    assert not module.ema_model.training
    assert {
        "train_pred_loss",
        "train_contrastive_loss",
        "train_contrastive_acc",
        "train_loss",
        "train_teacher_sigma_mean",
        "train_teacher_sigma_floor_frac",
        "train_pred_skill_h2",
    } <= metrics.keys()
    torch.testing.assert_close(loss, metrics["train_pred_loss"] + 0.25 * metrics["train_contrastive_loss"])
    loss.backward()
    for part in (
        *student.tokenizer_mapping.values(),
        student.fusion,
        student.embedding_projection,
        student.encoder,
        student.predictor,
        student.proj_head,
    ):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in part.parameters())
    assert all(p.grad is None and not p.requires_grad for p in module.ema_model.parameters())
    optimizer.step()
    module.trainer.global_step += 1
    module.on_train_batch_end(loss, batch, 0)
    updated = module.ema_model.embedding_projection.weight
    assert not torch.equal(updated, before)
    assert not torch.equal(updated, student.embedding_projection.weight)


@torch.no_grad()
def _run_batches(batch_steps: list[int], *, start_step: int = 0):
    """Feed batch-end hooks; the student weights only change when global_step advances (an optimizer step)."""
    student = torch.nn.Linear(2, 1, bias=False)
    student.weight.zero_()
    cfg = ModelAveragingConfig(name="ema", params={"enabled": True, "base_momentum": 0.9, "use_for_eval": False})
    averager = EmaModelAverager(cfg, student)
    trainer = SimpleNamespace(estimated_stepping_batches=100, global_step=0)
    averager.on_fit_start(trainer)
    trainer.global_step = start_step
    averager.on_train_start(trainer)
    for global_step in batch_steps:
        trainer.global_step = global_step
        student.weight.fill_(float(global_step))
        averager.on_train_batch_end(trainer=trainer, global_step=global_step)
    return averager.averaged_model


def test_averager_updates_once_per_optimizer_step_under_gradient_accumulation():
    # accumulate_grad_batches=3: global_step only advances on every third batch.
    accumulated = _run_batches([0, 0, 1, 1, 1, 2, 2, 2, 3])
    stepwise = _run_batches([1, 2, 3])

    torch.testing.assert_close(accumulated.weight, stepwise.weight)
    assert not torch.equal(stepwise.weight, torch.zeros_like(stepwise.weight))


def test_averager_does_not_update_before_first_optimizer_step_after_resume():
    # Resumed at optimizer step 10 with accumulation: batches before the next step must not touch the average.
    before_step = _run_batches([10, 10], start_step=10)
    torch.testing.assert_close(before_step.weight, torch.zeros_like(before_step.weight))

    resumed = _run_batches([10, 10, 11], start_step=10)
    direct = _run_batches([11], start_step=10)
    torch.testing.assert_close(resumed.weight, direct.weight)


@torch.no_grad()
def test_projection_batchnorm_ignores_padding_and_validation_sampling_is_repeatable(module, bundle, monkeypatch):
    batch = _batch(bundle)
    module.train()
    encode_views = module.model.encode_views

    def perturb_padding(batch):
        hidden = encode_views(batch)
        pad = torch.arange(hidden.size(1)) >= batch["views"]["visible_len"][:, None]
        hidden[pad] += 200 * torch.arange(hidden.size(-1))
        return hidden

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        _, before = module.shared_step(batch, 0, "train")
        monkeypatch.setattr(module.model, "encode_views", perturb_padding)
        torch.manual_seed(15)
        _, after = module.shared_step(batch, 0, "train")
    torch.testing.assert_close(after["train_contrastive_loss"], before["train_contrastive_loss"], rtol=0, atol=0)

    module.eval()
    first, first_metrics = module.shared_step(batch, 4, "val")
    second, second_metrics = module.shared_step(batch, 4, "val")
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(first_metrics, second_metrics, rtol=0, atol=0, equal_nan=True)


def test_disabled_ema_rejected(bundle):
    bundle.averaging.params["enabled"] = False
    with pytest.raises(ValueError, match="EMA"):
        Sleep2worldPretraining(SimpleNamespace(), bundle)


def _probe_training_nights():
    x = torch.tensor(
        [
            [[3, 0], [2, 1], [0, 3], [1, 2], [-3, -3], [-2, -3]],
            [[4, -1], [3, 1], [-1, 4], [0, 2], [-3, -2], [99, 99]],
        ],
        dtype=torch.float32,
    )
    stages = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, -1]])
    return x, stages


def _assert_rgb_image(image):
    assert image.dtype == np.uint8
    assert image.ndim == 3 and image.shape[2] == 3 and min(image.shape[:2]) > 0


def test_probe_matches_ridge_and_covariance_from_saved_features():
    x, labels = _probe_training_nights()
    x = x * torch.tensor([1.25, 0.875])
    probe = StageProbe("stage3")
    probe.reset("cpu", 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        probe.accumulate(x.bfloat16(), labels)
    probe.fit()
    samples = x[labels >= 0].double()
    z = F.pad(samples, (0, 1), value=1)
    targets = F.one_hot(labels[labels >= 0], 3).double()
    penalty = 1e-4 * samples.square().sum() / 2
    expected = torch.linalg.solve(z.T @ z + torch.diag(z.new_tensor([penalty, penalty, 0])), z.T @ targets)
    torch.testing.assert_close(probe.weights, expected)
    covariance = torch.cov(samples.T, correction=0)
    eig = torch.linalg.eigvalsh(covariance)
    torch.testing.assert_close(probe.effective_rank, eig.sum().square() / eig.square().sum())
    torch.testing.assert_close(probe.planes[1].T @ covariance @ probe.planes[1], eig.flip((0,)).diag())
    within = samples - (targets @ ((targets.T @ samples) / targets.sum(0)[:, None]))
    pooled = within.T @ within / len(z)
    identity = torch.eye(2, dtype=z.dtype)
    regularized = pooled + 1e-4 * pooled.trace() / 2 * identity
    lda = probe.planes[0]
    torch.testing.assert_close(lda.T @ regularized @ lda, identity, atol=1e-12, rtol=1e-12)
    probe.score(x, labels)
    metrics = probe.metrics()
    for name in ("accuracy", "macro_f1", "kappa"):
        assert metrics[f"val_probe_stage3_{name}"].item() == 1.0
    assert probe.histograms.sum((2, 3)).tolist() == [[4, 4, 3], [4, 4, 3]]
    _assert_rgb_image(probe.image(7, metrics))


@pytest.mark.parametrize("case", ["all_stages", "missing_and_outside", "single_bin"])
def test_probe_renders_five_stage_planes(case):
    centers = torch.tensor([[-2, 2], [0, 2], [2, 0], [0, -2], [-2, 0]], dtype=torch.float32)
    offsets = torch.tensor([[-0.2, 0.1], [0.2, -0.1], [0.1, 0.2], [-0.1, -0.2]])
    features = centers[:, None] + offsets
    labels = torch.arange(5)[:, None].expand(5, 4).clone()
    probe = StageProbe("stage5")
    probe.reset("cpu", 2)
    probe.accumulate(features, labels)
    probe.fit()
    if case == "missing_and_outside":
        labels[3] = -1
        features[4] += 1000
    elif case == "single_bin":
        features[2] = centers[2]
    probe.score(features, labels)
    if case == "missing_and_outside":
        assert probe.confusion.sum(dim=1).tolist() == [4, 4, 4, 0, 4]
        assert probe.histograms.sum(dim=(2, 3)).tolist() == [[4, 4, 4, 0, 0]] * 2
    elif case == "single_bin":
        assert probe.histograms[:, 2].sum(dim=(1, 2)).tolist() == [4, 4]
        assert probe.histograms[:, 2].count_nonzero(dim=(1, 2)).tolist() == [1, 1]
    else:
        assert probe.histograms.sum(dim=(2, 3)).tolist() == [[4] * 5] * 2
    _assert_rgb_image(probe.image(7, probe.metrics()))


def test_probe_image_preserves_matplotlib_rcparams():
    import matplotlib as mpl

    x, labels = _probe_training_nights()
    probe = StageProbe("stage3")
    probe.reset("cpu", 2)
    probe.accumulate(x, labels)
    probe.fit()
    probe.score(x, labels)
    with mpl.rc_context({"font.size": 17.5, "axes.linewidth": 2.75, "xtick.direction": "in"}):
        before = mpl.rcParams.copy()
        probe.image(7, probe.metrics())
        assert mpl.rcParams.copy() == before


def test_probe_merged_nights_match_single_accumulator():
    x, labels = _probe_training_nights()
    combined, left, right = (StageProbe("stage3") for _ in range(3))
    for probe in (combined, left, right):
        probe.reset("cpu", 2)
    combined.accumulate(x, labels)
    left.accumulate(x[:1], labels[:1])
    right.accumulate(x[1:], labels[1:])
    assert torch.equal(left.gram + right.gram, combined.gram)
    assert torch.equal(left.sums + right.sums, combined.sums)


def test_probe_products_retain_terms_below_fp32_precision():
    x = torch.tensor([[[4096.0, 1.0], [2**-14, -1.0]]], dtype=torch.bfloat16)
    probe = StageProbe("stage3")
    probe.reset("cpu", 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        probe.accumulate(x, torch.tensor([[0, 0]]))
    # Both increments are representable in FP64 but disappear if the products are accumulated in FP32.
    assert probe.gram[0, 0].item() == 4096**2 + 2**-28
    assert probe.sums[0, 0].item() == 4096 + 2**-14


@pytest.mark.parametrize(("amplitude", "rank"), [(0.9999, 0), (1.0, 1), (1.0001, 1)])
def test_probe_retains_variance_at_per_coordinate_floor(amplitude, rank):
    # At amplitude 1, uncentered energy per token is exactly 4,000,000 and the sole eigenvalue is 1.
    x = torch.tensor([1999, 63, 5, 2], dtype=torch.float64).repeat(2, 1)
    x[:, -1] += torch.tensor([-amplitude, amplitude], dtype=x.dtype)
    probe = StageProbe("stage3")
    probe.reset("cpu", 4)
    probe.accumulate(x[None], torch.tensor([[0, 1]]))
    probe.fit()
    assert probe.effective_rank.item() == rank


def test_probe_scales_preserve_whitening_metrics_and_plane_coverage(monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    x, labels = _probe_training_nights()
    samples = x[labels >= 0].double().repeat_interleave(2, dim=0)
    labels = labels[labels >= 0].repeat_interleave(2)
    # The offset raises the variance floor enough to discard the third coordinate but preserve its within-class trace.
    extra = samples.new_tensor([0.025, 120]).repeat(len(samples), 1)
    extra[::2, 0] *= -1
    samples = torch.cat((samples, extra), dim=1)
    val = torch.cat((samples.new_tensor([[3, 0], [-3, -3], [5, 5], [20, 20]]), extra[:4]), dim=1)
    targets = F.one_hot(labels, 3).double()
    within = samples - targets @ ((targets.T @ samples) / targets.sum(0)[:, None])
    pooled = within.T @ within / len(samples)
    identity = torch.eye(4, dtype=samples.dtype)
    regularized = pooled + 1e-4 * pooled.trace() / 4 * identity
    annotations = []
    draw = FigureCanvasAgg.draw

    def capture_labels(canvas):
        annotations[:] = [ax.get_ylabel() for ax in canvas.figure.axes if ax.get_ylabel()]
        return draw(canvas)

    monkeypatch.setattr(FigureCanvasAgg, "draw", capture_labels)
    for scale in (1, 30, 0.03):
        probe = StageProbe("stage3")
        probe.reset("cpu", 4)
        probe.accumulate(scale * samples[None], labels[None])
        probe.fit()
        lda = probe.planes[0]
        torch.testing.assert_close(lda.T @ (scale**2 * regularized) @ lda, identity[:2, :2], atol=1e-10, rtol=1e-10)
        probe.score(scale * val[None], torch.tensor([[0, 2, 1, 0]]))
        metrics = probe.metrics()
        width = probe.high[0] - probe.low[0]
        fraction = probe.histograms.sum(dim=(1, 2, 3)) / probe.confusion.sum()
        torch.testing.assert_close(fraction, torch.tensor([0.5, 0.75]))
        if scale == 1:
            reference_metrics, reference_width = metrics, width
            probe.image(0, metrics)
            assert annotations == [
                "Stage-separating plane (LDA)\n50.0% of tokens in range",
                "Largest-variance plane (PCA)\n75.0% of tokens in range",
            ]
            probe.fit()
            probe.image(0, probe.metrics())
            assert annotations == [
                "Stage-separating plane (LDA)\nN/A of tokens in range",
                "Largest-variance plane (PCA)\nN/A of tokens in range",
            ]
        else:
            torch.testing.assert_close(metrics, reference_metrics)
            torch.testing.assert_close(width, reference_width)


def test_probe_confusion_scores_classes_with_true_support():
    x, labels = _probe_training_nights()
    probe = StageProbe("stage5")
    probe.reset("cpu", 2)
    probe.accumulate(x, labels)
    probe.fit()
    assert torch.count_nonzero(probe.weights[:, 3:]) == 0
    probe.score(x[:1, [0, 0, 2, 4, 4]], torch.tensor([[0, 0, 0, 1, 1]]))
    assert probe.confusion[:2].tolist() == [[2, 1, 0, 0, 0], [0, 0, 2, 0, 0]]
    metrics = probe.metrics()
    assert metrics["val_probe_stage5_accuracy"].item() == pytest.approx(2 / 5)
    assert metrics["val_probe_stage5_macro_f1"].item() == pytest.approx(0.4)
    assert metrics["val_probe_stage5_kappa"].item() == pytest.approx(2 / 17)


@pytest.mark.parametrize(("value", "jitter"), [([0.0, 0.0], 0), ([0.37, -0.9], 0), ([0.37, -0.9], 1e-6)])
def test_probe_scores_collapsed_features(value, jitter):
    x = torch.tensor(value).expand(2, 11, -1)
    if jitter:
        x = x * (1 + jitter * torch.randn(x.shape, generator=torch.Generator().manual_seed(29)))
    labels = torch.tensor([[0] * 11, [1] * 6 + [-1] * 5])
    probe = StageProbe("stage3")
    probe.reset("cpu", 2)
    probe.accumulate(x, labels)
    probe.fit()
    if value == [0.0, 0.0]:
        assert torch.count_nonzero(probe.weights[:-1]) == 0
        torch.testing.assert_close(probe.weights[-1], torch.tensor([11, 6, 0], dtype=torch.float64) / 17)
    probe.score(x, labels)
    metrics = probe.metrics()
    assert metrics["train_teacher_effective_rank"].item() == 0
    assert metrics["val_probe_stage3_accuracy"].item() == pytest.approx(11 / 17)
    assert metrics["val_probe_stage3_macro_f1"].item() == pytest.approx(11 / 28)
    assert metrics["val_probe_stage3_kappa"].item() == pytest.approx(0)
    assert probe.histograms.sum(dim=(1, 2, 3)).tolist() == [17, 17]
    assert torch.equal(probe.high, torch.ones_like(probe.high))
    assert torch.equal(probe.low, -probe.high)
    _assert_rgb_image(probe.image(0, metrics))


def test_probe_preserves_one_varying_direction_with_constant_offset():
    offset = torch.tensor([0.37, -0.9, 1.1, 2.8])
    direction = torch.tensor([1.0, 2.0, -1.0, 0.5])
    t = torch.linspace(-1, 1, 93).reshape(3, 31, 1)
    x = offset + t * direction
    labels = torch.arange(3)[:, None].expand(3, 31)
    probe = StageProbe("stage3")
    probe.reset("cpu", 4)
    probe.accumulate(x, labels)
    probe.fit()
    probe.score(x, labels)
    metrics = probe.metrics()
    assert metrics["train_teacher_effective_rank"].item() == pytest.approx(1)
    for plane in probe.planes:
        coords = (x.double() - probe.mean) @ plane
        assert coords[..., 0].std() > 0.1
        assert coords[..., 1].std() < 1e-5
    assert probe.high[:, 1].tolist() == [1.0, 1.0]
    assert probe.low[:, 1].tolist() == [-1.0, -1.0]
    assert probe.confusion.sum().item() == labels.numel()
    _assert_rgb_image(probe.image(0, metrics))


def test_probe_effective_rank_of_isotropic_gaussian():
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(8, 128, 4, generator=rng)
    labels = torch.randint(3, (8, 128), generator=rng)
    probe = StageProbe("stage3")
    probe.reset("cpu", 4)
    probe.accumulate(x, labels)
    probe.fit()
    assert probe.effective_rank.item() == pytest.approx(4, rel=0.02)


def test_probe_refuses_epoch_without_scored_training_tokens():
    x, labels = _probe_training_nights()
    probe = StageProbe("stage3")
    probe.reset("cpu", 2)
    probe.accumulate(x, torch.full_like(labels, -1))
    with pytest.raises(
        ValueError, match=r"^probe\.teacher\.tasks\.stage3: no scored labels were seen in this training epoch\.$"
    ):
        probe.fit()


def test_event_probe_fits_per_second_and_pools_scores_across_nights():
    probe = EventProbe("ah_event")
    probe.reset("cpu", 1)
    x = torch.tensor([[[-1.0], [1.0], [99.0]]], requires_grad=True)
    labels = torch.zeros(1, 3, 30, dtype=torch.int8)
    labels[0, 0, :15] = 1
    labels[0, 1, 15:] = 1
    labels[0, 2, -1] = -1  # A partially scored token cannot contribute to the shared fit.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        probe.accumulate(x, labels)
    probe.fit()
    assert not probe.weights.requires_grad
    torch.testing.assert_close(probe.weights[0], torch.tensor([-1.0] * 15 + [1.0] * 15).double() / 2.0002)
    torch.testing.assert_close(probe.weights[1], torch.full((30,), 0.5, dtype=torch.float64))
    probe.score(x, labels)
    probe.score(torch.zeros_like(x), torch.zeros_like(labels))
    # The 30 positives outrank all negatives, including 90 tied scores from the other night.
    assert probe.metrics() == {"val_probe_ah_event_auprc": 1.0, "val_probe_ah_event_auroc": 1.0}
    probe.reset("cpu", 1)
    probe.accumulate(x, torch.full_like(labels, -1))
    with pytest.raises(ValueError, match="ah_event.*no scored labels"):
        probe.fit()


def test_event_probe_pools_ranks_before_computing_auc(monkeypatch):
    probe = EventProbe("arousal_coarse")
    probe.reset("cpu", 1)
    x = torch.tensor([[[-1.0], [1.0]]])
    labels = torch.tensor([0, 1], dtype=torch.int8).view(1, 2, 1).expand(-1, -1, 30)
    probe.accumulate(x, labels)
    probe.fit()
    probe.score(x[:, :1], labels[:, :1])
    assert all(value.isnan() for value in probe.metrics().values())

    def gather(records, gathered, dst):
        gathered[0] = records
        gathered[1] = [(np.ones((1, 30), dtype=np.int8), np.ones((1, 30)))]

    monkeypatch.setattr("sleep2world.probe.get_rank_world_size", lambda: (0, 2))
    monkeypatch.setattr(torch.distributed, "gather_object", gather)
    broadcast = Mock()
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    assert probe.metrics() == {"val_probe_arousal_coarse_auprc": 1.0, "val_probe_arousal_coarse_auroc": 1.0}
    broadcast.assert_called_once()
    assert broadcast.call_args.args[0].tolist() == [1.0, 1.0]


def test_staging_probe_logs_metrics_without_changing_training(bundle, monkeypatch):
    samples = _samples(bundle)
    for sample in samples:
        sample["probe_labels"] = torch.tensor([0, 2, 4])[torch.arange(sample["length"]) % 3]
        events = torch.zeros(sample["length"], 30, dtype=torch.int8)
        events[::2, 5:12] = 1
        sample["probe_events"] = {"arousal_coarse": events, "ah_event": events.roll(1, dims=0)}
    batch = _batch(bundle, samples)
    probe_metrics = {
        "val_probe_stage3_macro_f1",
        "val_probe_stage3_kappa",
        "val_probe_stage3_accuracy",
        "train_teacher_effective_rank",
    }

    def run(config, image_keys=()):
        torch.manual_seed(177)
        model = Sleep2worldPretraining(SimpleNamespace(), config)
        logger = Mock(spec=WandbLogger)
        model.trainer = SimpleNamespace(
            val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=37
        )
        logged = {}
        monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
        encode = model.ema_model.encode_night
        calls = Mock(wraps=encode)
        monkeypatch.setattr(model.ema_model, "encode_night", calls)
        model.train()
        model.on_train_epoch_start()
        loss = model.training_step(batch, 0)
        loss.backward()
        gradients = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        model.eval()
        with torch.no_grad():
            model.on_validation_epoch_start()
            model.validation_step(batch, 0)
            model.on_validation_epoch_end()
        groups = model.channel_probes.get("", {})
        if 2 not in groups:
            assert [call.kwargs for call in calls.call_args_list] == [{}, {}]
        else:
            expected_calls = [] if model.forecast_probe else [{}, {"chunk_tokens": 2}] * 2
            assert [call.kwargs for call in calls.call_args_list] == expected_calls
            expected = StageProbe("stage3", feature_planes=False)
            expected.reset("cpu", config.model.backbone.hidden_size)
            with torch.no_grad():
                chunk_states = encode(batch, chunk_tokens=2)
            labels = batch["probe_labels"] // 2
            expected.accumulate(chunk_states, labels)
            expected.fit()
            expected.score(chunk_states, labels)
            assert not torch.equal(expected.gram, groups[None]["stage3"].gram)
            assert torch.equal(expected.gram, groups[2]["stage3"].gram)
            assert torch.equal(expected.confusion, groups[2]["stage3"].confusion)
        assert logger.log_image.call_count == len(image_keys)
        assert {call.kwargs["key"] for call in logger.log_image.call_args_list} == set(image_keys)
        for call in logger.log_image.call_args_list:
            assert call.kwargs["step"] == 37
            images = call.kwargs["images"]
            assert len(images) == (len(samples) if call.kwargs["key"] == "val_probe_event_timeline" else 1)
            for image in images:
                _assert_rgb_image(image)
        return loss.detach(), logged, gradients, model.state_dict().keys(), torch.get_rng_state()

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            reference = run(bundle)
            probe_config = replace(bundle, probe=ProbeConfig(teacher=TeacherProbeConfig(["stage3"])))
            stage_plane = "val_probe_stage3_feature_planes"
            actual = run(probe_config, [stage_plane])
            chunk_probe = ProbeConfig(teacher=TeacherProbeConfig(["stage3"], chunk_tokens=2))
            chunked = run(replace(bundle, probe=chunk_probe), [stage_plane])
            events_probe = ProbeConfig(
                teacher=TeacherProbeConfig(["stage3", "arousal_coarse", "ah_event"], chunk_tokens=2)
            )
            events_config = replace(bundle, probe=events_probe)
            with_events = run(
                events_config,
                [stage_plane, "val_probe_arousal_coarse_feature_planes", "val_probe_ah_event_feature_planes"],
            )
            no_planes = EvalVisualizationsConfig(probe_feature_planes=EvalVisualizationPlotConfig(enabled=False))
            events_scalar_only = run(replace(events_config, eval_visualizations=no_planes))
            forecast = replace(
                events_probe, predictor=ForecastProbeConfig(3, [1, 2], "full", 3, 6, events_probe.teacher.tasks)
            )
            forecast_config = replace(bundle, probe=forecast, eval_visualizations=no_planes)
            matched = run(forecast_config)
            plotted = run(
                replace(
                    forecast_config,
                    eval_visualizations=replace(no_planes, probe_forecast=EvalVisualizationPlotConfig(enabled=True)),
                ),
                ["val_probe_forecast"],
            )
            curves = run(
                replace(
                    events_config,
                    eval_visualizations=replace(
                        no_planes, probe_event_curves=EvalVisualizationPlotConfig(enabled=True)
                    ),
                ),
                ["val_probe_arousal_coarse_curves", "val_probe_ah_event_curves"],
            )
            timeline = run(
                replace(
                    events_config,
                    eval_visualizations=replace(
                        no_planes, probe_event_timeline=EvalVisualizationPlotConfig(enabled=True)
                    ),
                ),
                ["val_probe_event_timeline"],
            )
            scalar_only = run(replace(probe_config, eval_visualizations=no_planes))
    finally:
        torch.set_num_threads(threads)
    loss, logged, gradients, keys, rng = actual
    assert torch.equal(loss, reference[0])
    assert logged.keys() - reference[1].keys() == probe_metrics
    assert scalar_only[1].keys() == logged.keys()
    assert chunked[1].keys() - logged.keys() == {
        "val_probe_stage3_chunk2_macro_f1",
        "val_probe_stage3_chunk2_kappa",
        "val_probe_stage3_chunk2_accuracy",
        "train_teacher_chunk2_effective_rank",
    }
    for result in (chunked, events_scalar_only, with_events, curves, timeline, matched, plotted):
        assert torch.equal(result[0], loss) and torch.equal(result[4], rng)
        assert result[3] == keys and result[2].keys() == gradients.keys()
        assert all(torch.equal(result[2][name], grad) for name, grad in gradients.items())
    for result in (with_events, curves, timeline):
        torch.testing.assert_close(result[1], events_scalar_only[1], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(matched[1], plotted[1], rtol=0, atol=0, equal_nan=True)
    for name, value in events_scalar_only[1].items():
        torch.testing.assert_close(matched[1][name], value, rtol=0, atol=0, equal_nan=True)
    for key in (
        "stage3_forecast_lead1_macro_f1",
        "ah_event_copy_lead2_night_auroc",
        "arousal_coarse_offline_matched_night_auprc",
    ):
        assert np.isfinite(matched[1][f"val_probe_{key}"])
    assert matched[1]["val_probe_ah_event_lead2_onset_tokens"] == 0
    assert np.isnan(matched[1]["val_probe_ah_event_forecast_lead2_onset_night_auroc"])
    for name, value in chunked[1].items():
        torch.testing.assert_close(with_events[1][name], value, rtol=0, atol=0, equal_nan=True)
    for name in logged:
        torch.testing.assert_close(chunked[1][name], logged[name], rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(scalar_only[1][name], logged[name], equal_nan=True)
    assert all(logged[name].isfinite() for name in probe_metrics)
    for name, value in reference[1].items():
        torch.testing.assert_close(logged[name], value, rtol=0, atol=0, equal_nan=True)
    assert gradients.keys() == reference[2].keys()
    assert all(torch.equal(grad, reference[2][name]) for name, grad in gradients.items())
    assert keys == reference[3]
    assert torch.equal(rng, reference[4])


@torch.no_grad()
def test_event_probes_fit_independently_and_ignore_distributed_padding(bundle, monkeypatch):
    config = replace(
        bundle, probe=ProbeConfig(teacher=TeacherProbeConfig(["stage5", "arousal_coarse", "ah_event"], chunk_tokens=1))
    )
    model = Sleep2worldPretraining(SimpleNamespace(), config)
    logged = {}
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    slots = torch.arange(8)
    labels = {
        "arousal_coarse": (slots % 2).to(torch.int8)[:, None].expand(-1, 30),
        "ah_event": (slots // 2 % 2).to(torch.int8)[:, None].expand(-1, 30),
    }
    samples = _samples(bundle, lengths=[8, 8, 8])
    for i, sample in enumerate(samples):
        sample["probe_labels"] = slots % 5
        sample["probe_events"] = {name: 1 - y if i == 0 else y for name, y in labels.items()}
    sampler = DistributedSampler(samples, num_replicas=2, rank=1, shuffle=False)
    assert list(sampler) == [1, 0]  # Night 0 is a padded duplicate with deliberately inverted labels.
    loader = DataLoader(samples, batch_size=2, sampler=sampler, collate_fn=lambda rows: _batch(bundle, rows))
    model.trainer = SimpleNamespace(val_dataloaders=loader, global_rank=1)
    train = _batch(bundle, samples[1:])
    train["probe_labels"][0] = -1
    train["probe_events"]["ah_event"][0] = -1
    train["probe_events"]["arousal_coarse"][1] = -1

    def encode(batch, chunk_tokens=None):
        hidden = torch.zeros(len(batch["id"]), 8, bundle.model.backbone.hidden_size)
        hidden[:, :, 0] = 2 * (slots % 2) - 1
        hidden[:, :, 1] = 2 * (slots // 2 % 2) - 1
        if chunk_tokens == 1:
            hidden[:, :, 0] *= -1
            if model.training:
                hidden[:, :, 1] *= -1  # Only the causal AH readout reverses on validation.
        return hidden

    monkeypatch.setattr(model.ema_model, "encode_night", encode)
    model.train()
    model.on_train_epoch_start()
    model.training_step(train, 0)
    model.eval()
    model.on_validation_epoch_start()
    model.validation_step(next(iter(loader)), 0)
    model.on_validation_epoch_end()
    for event in labels:
        for suffix in ("", "_chunk1"):
            prefix = f"val_probe_{event}{suffix}"
            reversed_scores = event == "ah_event" and suffix == "_chunk1"
            assert logged[f"{prefix}_auroc"].item() == (0.0 if reversed_scores else 1.0)
            assert logged[f"{prefix}_auprc"].item() == (0.5 if reversed_scores else 1.0)


@torch.no_grad()
def test_staging_probe_counts_each_distributed_validation_night_once(bundle, monkeypatch):
    config = replace(bundle, probe=ProbeConfig(teacher=TeacherProbeConfig(["stage5"], chunk_tokens=2)))
    model = Sleep2worldPretraining(SimpleNamespace(), config).eval()
    monkeypatch.setattr(model, "log_dict", lambda *args, **kwargs: None)
    samples = _samples(bundle, lengths=[5] * 223)
    nights = torch.arange(len(samples))
    stages = torch.arange(5)
    features = torch.zeros(len(samples), 5, bundle.model.backbone.hidden_size)
    features[:, :, :5] = F.one_hot((nights[:, None] + stages) % 5, 5)
    features[:, :, 5] = nights[:, None]
    for i, sample in enumerate(samples):
        sample.update(id=i, probe_labels=(i // 5 + stages) % 5)
    monkeypatch.setattr(model.ema_model, "encode_night", lambda batch, chunk_tokens=None: features[batch["id"]])
    model.on_train_epoch_start()
    offline = model.channel_probes[""][None]["stage5"]
    chunked = model.channel_probes[""][2]["stage5"]
    offline.accumulate(features[:1], stages[None])
    chunked.accumulate(features[:1], stages[None])

    seen = []
    score = offline.score

    def record_and_score(x, labels):
        seen.extend(x[:, 0, 5].long().tolist())
        score(x, labels)

    monkeypatch.setattr(offline, "score", record_and_score)

    def validate(sampler=None):
        loader = DataLoader(samples, batch_size=17, sampler=sampler, collate_fn=lambda rows: _batch(bundle, rows))
        model.trainer = SimpleNamespace(val_dataloaders=loader)
        model.on_validation_epoch_start()
        for batch_idx, batch in enumerate(loader):
            model.validation_step(batch, batch_idx)
        assert torch.equal(chunked.confusion, offline.confusion)
        return offline.confusion.clone()

    reference = validate()
    assert seen == nights.tolist()
    assert reference.sum() == 223 * 5
    for world_size in (2, 4):
        seen.clear()
        combined = torch.zeros_like(reference)
        for rank in range(world_size):
            combined += validate(DistributedSampler(samples, num_replicas=world_size, rank=rank, shuffle=False))
        assert sorted(seen) == nights.tolist()
        assert torch.equal(combined, reference)

    sampler = DistributedSampler(samples, num_replicas=2, rank=0, shuffle=True)
    model.trainer.val_dataloaders = DataLoader(samples, sampler=sampler)
    with pytest.raises(ValueError, match="shuffle"):
        model.on_validation_epoch_start()


@torch.no_grad()
def test_validation_pair_heatmap_uses_ordered_actual_masks_and_counts_each_night_once(bundle, monkeypatch):
    plots = EvalVisualizationsConfig(contrastive_heatmap=EvalVisualizationPlotConfig(enabled=True))
    config = replace(bundle, eval_visualizations=plots)
    model = Sleep2worldPretraining(SimpleNamespace(), config).eval()
    monkeypatch.setattr(model, "log_dict", Mock())
    monkeypatch.setattr(model, "log", Mock())
    # All logits tie, so only anchors without a valid negative win.
    monkeypatch.setattr(model.model.proj_head, "forward", lambda x: torch.ones(len(x), 2))
    anchor = torch.tensor([0, 0, 1, 2, 3, 3])
    positive = torch.tensor([1, 1, 0, 1, 4, 5])
    zero = torch.zeros_like(anchor)
    correct = torch.tensor([False, True, True, True, True, False])
    sample = ContrastiveSample(anchor, zero, positive, zero, zero[:, None], zero[:, None], ~correct[:, None])
    monkeypatch.setattr("sleep2world.sleep2world_modelling.sample_contrastive_pairs", lambda *args, **kwargs: sample)
    samples = _samples(bundle, lengths=[9, 9, 9])
    channels = [ch.name for ch in bundle.model.channels]
    callbacks = []
    trainers = []
    for rank in range(2):
        sampler = DistributedSampler(samples, num_replicas=2, rank=rank, shuffle=False)
        loader = DataLoader(samples, batch_size=2, sampler=sampler, collate_fn=lambda items: _batch(bundle, items))
        trainer = SimpleNamespace(val_dataloaders=loader, is_global_zero=rank == 0, global_rank=rank)
        model.trainer = trainer
        callback = pair_acc_logger.PairAccLoggerCallback(channels)
        callback.on_validation_epoch_start(trainer, model)
        model.on_validation_epoch_start()
        batch = next(iter(loader))
        batch["views"]["channel_mask"] = torch.tensor(
            [[True, False], [False, True], [True, True], [True, True], [True, False], [True, True]]
        )
        outputs = model.validation_step(batch, 0)
        assert torch.equal(outputs["correct"], correct)
        callback.on_validation_batch_end(trainer, model, outputs, batch, 0)
        callbacks.append(callback)
        trainers.append(trainer)

    def gather(shards, local):
        shards[:] = [local, callbacks[1]._pair_counts]

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(pair_acc_logger, "is_torch_distributed_ready", lambda: True)
    monkeypatch.setattr(pair_acc_logger.wandb, "run", object())
    monkeypatch.setattr(pair_acc_logger.wandb, "Image", lambda figure: figure)
    wandb_log = Mock()
    monkeypatch.setattr(pair_acc_logger.wandb, "log", wandb_log)
    render = Mock(wraps=pair_acc_logger.render_pair_acc_heatmap)
    monkeypatch.setattr(pair_acc_logger, "render_pair_acc_heatmap", render)
    model.trainer = trainers[0]
    callbacks[0].on_validation_epoch_end(trainers[0], model)
    wandb_log.assert_called_once()
    assert "val_pair_acc_matrix" in wandb_log.call_args.args[0]
    matrix, counts, names = render.call_args.args
    cells = {(names[i], names[j]): (count, matrix[i, j]) for (i, j), count in np.ndenumerate(counts) if count}
    assert cells == {
        ("heartbeat", "breath"): (4, 0.5),
        ("breath", "heartbeat"): (2, 1.0),
        ("heartbeat+breath", "breath"): (2, 1.0),
        # Only rank 0's second night counts. Rank 1's second night is sampler padding.
        ("heartbeat+breath", "heartbeat"): (1, 1.0),
        ("heartbeat+breath", "heartbeat+breath"): (1, 0.0),
    }
    assert np.isnan(matrix[counts == 0]).all()
    logged = {call.args[0]: call.args[1] for call in model.log.call_args_list}
    assert logged == {f"val_pair_acc/{a}__{b}": acc for (a, b), (_, acc) in cells.items()}
    figure = wandb_log.call_args.args[0]["val_pair_acc_matrix"]
    annotations = {label.get_text() for label in figure.axes[0].texts}
    assert {"0.500\nn=4", "0.000\nn=1", "—\nn=0"} <= annotations


def test_pair_heatmap_separates_long_channel_labels_and_contains_axis_titles():
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.pyplot as plt

    full = "heartbeat+breath+eeg_original+ecg_original+eog_original+emg_original+spo2+resp_original+resp_nasal_original"
    names = [
        "breath",
        "ecg_original",
        "eeg_original",
        "eeg_original+eog_original+emg_original",
        "emg_original",
        "eog_original",
        "heartbeat",
        "heartbeat+breath+ecg_original+spo2+resp_original+resp_nasal_original",
        full,
        full + "+ppg",
        "heartbeat+spo2",
        "heartbeat+spo2+ppg",
        "ppg",
        "resp_nasal_original",
        "resp_original",
        "spo2",
    ]
    counts = np.ones((len(names), len(names)), dtype=int)
    fig = pair_acc_logger.render_pair_acc_heatmap(np.eye(len(names)), counts, names)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        y_ticks = [label.get_window_extent(renderer) for label in fig.axes[0].get_yticklabels()]
        assert len(y_ticks) == len(names)
        for i, (upper, lower) in enumerate(zip(y_ticks, y_ticks[1:])):
            assert lower.y1 <= upper.y0, f"Overlapping y labels: {names[i]} and {names[i + 1]}"
        title_boxes = [patch for patch in fig.patches if isinstance(patch, FancyBboxPatch)]
        assert len(title_boxes) == 2
        for patch in title_boxes:
            bounds = patch.get_window_extent(renderer)
            assert fig.bbox.contains(bounds.x0, bounds.y0) and fig.bbox.contains(bounds.x1, bounds.y1)
    finally:
        plt.close(fig)


@pytest.fixture
def pretrain_checkpoint(module):
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    return checkpoint


@torch.no_grad()
def test_init_reordered_channels_preserves_night_and_view_encodings(module, bundle, pretrain_checkpoint, tmp_path):
    path = tmp_path / "source.ckpt"
    torch.save(pretrain_checkpoint, path)
    reordered = replace(bundle.model, channels=bundle.model.channels[::-1])
    dest = Sleep2worldPretrainModel(reordered).eval()
    result = load_pretrain_init_weights(dest, path)
    assert result.missing_keys == result.unexpected_keys == []
    source = module.ema_model.eval()
    assert torch.equal(dest.fusion.channel_embedding.weight, source.fusion.channel_embedding.weight.flip(0))
    samples = _samples(bundle, available=[["breath", "heartbeat"], ["breath"]])
    original_batch = _batch(bundle, samples)
    reordered_batch = _batch(replace(bundle, model=reordered), samples)
    torch.testing.assert_close(
        dest.encode_night(reordered_batch), source.encode_night(original_batch), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        dest.encode_views(reordered_batch), source.encode_views(original_batch), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("change", ["same", "add", "drop"])
def test_init_preserves_weights_and_reports_unmatched_channels(module, bundle, pretrain_checkpoint, tmp_path, change):
    path = tmp_path / "source.ckpt"
    torch.save(pretrain_checkpoint, path)
    source = module.ema_model.state_dict()
    first, second = bundle.model.channels
    channels = {"same": [first, second], "add": [first, replace(first, name="new"), second], "drop": [second]}[change]
    dest = Sleep2worldPretrainModel(replace(bundle.model, channels=channels))
    fresh = {key: value.clone() for key, value in dest.state_dict().items()}
    result = load_pretrain_init_weights(dest, path)
    weights = dest.state_dict()
    ids = "fusion.channel_embedding.weight"
    source_names = [ch.name for ch in bundle.model.channels]
    for key, value in weights.items():
        if key == ids and change != "same":
            for index, ch in enumerate(channels):
                reference = source[ids][source_names.index(ch.name)] if ch.name in source_names else fresh[ids][index]
                assert torch.equal(value[index], reference), ch.name
        else:
            assert torch.equal(value, source[key] if key in source else fresh[key]), key
    missing = weights.keys() - source.keys()
    unexpected = source.keys() - weights.keys()
    if change == "add":
        missing.add(f"{ids}[new]")
    if change == "drop":
        unexpected.add(f"{ids}[{first.name}]")
    assert set(result.missing_keys) == missing
    assert set(result.unexpected_keys) == unexpected


@pytest.mark.parametrize("metadata", ["missing", "duplicate"])
def test_init_requires_unambiguous_saved_channels(bundle, pretrain_checkpoint, tmp_path, metadata):
    if metadata == "missing":
        del pretrain_checkpoint["model_config"]
    else:
        channels = pretrain_checkpoint["model_config"]["channels"]
        channels[1]["name"] = channels[0]["name"]
    path = tmp_path / "invalid.ckpt"
    torch.save(pretrain_checkpoint, path)
    with pytest.raises(ValueError, match="model_config|channel"):
        load_pretrain_init_weights(Sleep2worldPretrainModel(bundle.model), path)


def test_init_rejects_embedding_only_checkpoint_without_matching_rows(bundle, pretrain_checkpoint, tmp_path):
    key = "ema_model.fusion.channel_embedding.weight"
    pretrain_checkpoint["state_dict"] = {key: pretrain_checkpoint["state_dict"][key]}
    path = tmp_path / "embedding.ckpt"
    torch.save(pretrain_checkpoint, path)
    config = replace(bundle.model, channels=[replace(bundle.model.channels[0], name="new")])
    with pytest.raises(ValueError, match="No weights loaded"):
        load_pretrain_init_weights(Sleep2worldPretrainModel(config), path)


@pytest.mark.parametrize("metadata", ["missing", "reordered"])
def test_resume_rejects_unknown_channel_order_before_ema_fallback(module, pretrain_checkpoint, metadata):
    state = {"model.fusion.channel_embedding.weight": module.model.fusion.channel_embedding.weight.detach()}
    pretrain_checkpoint["state_dict"] = state
    if metadata == "missing":
        del pretrain_checkpoint["model_config"]
    else:
        pretrain_checkpoint["model_config"]["channels"].reverse()
    with pytest.raises(ValueError, match="model_config|channel") as exc:
        module.on_load_checkpoint(pretrain_checkpoint)
    if metadata == "reordered":
        names = [ch.name for ch in module.model_config.channels]
        assert str(names) in str(exc.value) and str(names[::-1]) in str(exc.value)
    assert set(state) == {"model.fusion.channel_embedding.weight"}


@pytest.mark.parametrize("section", ["channels", "backbone", "projection", "predictor"])
def test_pretraining_resume_rejects_changed_model_section(bundle, module, pretrain_checkpoint, section):
    config = deepcopy(bundle)
    if section == "channels":
        config.model.channels[0].tokenizer.kwargs["norm_layer"] = False
    elif section == "projection":
        config.model.projection.kwargs["hidden_dim"] = 16
    else:
        getattr(config.model, section).num_attention_heads = 1
    resumed = Sleep2worldPretraining(module.args, config)
    with pytest.raises(ValueError, match=section):
        resumed.on_load_checkpoint(pretrain_checkpoint)


def test_adaptation_resume_rejects_changed_attention_heads(bundle, module):
    config = AdaptConfigBundle(**vars(bundle), adapt=AdaptConfig([bundle.model.channels[0].name]))
    original = Sleep2worldAdaptation(module.args, config)
    checkpoint = {"state_dict": original.state_dict()}
    original.on_save_checkpoint(checkpoint)
    changed = deepcopy(config)
    changed.model.backbone.num_attention_heads = changed.model.predictor.num_attention_heads = 1
    resumed = Sleep2worldAdaptation(module.args, changed)
    resumed.load_state_dict(checkpoint["state_dict"], strict=True)
    with pytest.raises(ValueError) as exc:
        resumed.on_load_checkpoint(checkpoint)
    assert "backbone" in str(exc.value) and "predictor" in str(exc.value)


@pytest.mark.parametrize("has_teacher", [False, True])
def test_resume_with_matching_channels_preserves_ema_restore(module, pretrain_checkpoint, has_teacher):
    key = "fusion.channel_embedding.weight"
    student = module.model.state_dict()[key]
    teacher = student + 1
    state = {f"model.{key}": student}
    if has_teacher:
        state[f"ema_model.{key}"] = teacher
    pretrain_checkpoint["state_dict"] = state
    assert all("normalization" not in ch for ch in pretrain_checkpoint["model_config"]["channels"])
    module.on_load_checkpoint(pretrain_checkpoint)
    assert torch.equal(state[f"ema_model.{key}"], teacher if has_teacher else student)


def test_sleep2vec2_checkpoint_initializes_shared_components(bundle, tmp_path):
    old_config = checkpoint_model_config(bundle.model)
    del old_config["predictor"]
    old_config["cls"] = {"embedding_type": None, "downstream": "tokens"}
    path = tmp_path / "sleep2vec2.yaml"
    path.write_text(yaml.safe_dump({"model": old_config}))
    source = Sleep2vecPretrainModel(load_model_config(path), device="cpu")
    checkpoint = tmp_path / "source.ckpt"
    torch.save({"state_dict": {f"model.{key}": value for key, value in source.state_dict().items()}}, checkpoint)

    dest = Sleep2worldPretrainModel(bundle.model)
    local = {
        key: value.clone() for key, value in dest.state_dict().items() if key.startswith(("fusion.", "predictor."))
    }
    result = load_pretrain_init_weights(dest, checkpoint, strict=False)
    assert set(result.missing_keys) == local.keys()
    assert set(result.unexpected_keys) == {f"mask_embed.{ch.name}" for ch in bundle.model.channels}
    for name in ("encoder", "tokenizer_mapping", "embedding_projection", "proj_head"):
        torch.testing.assert_close(getattr(dest, name).state_dict(), getattr(source, name).state_dict(), rtol=0, atol=0)
    for key, value in local.items():
        torch.testing.assert_close(dest.state_dict()[key], value, rtol=0, atol=0)

    chunked = replace(
        bundle.model, backbone=replace(bundle.model.backbone, chunk_attention=ChunkAttentionConfig(0.5, [1, 4]))
    )
    result = load_pretrain_init_weights(Sleep2worldPretrainModel(chunked), checkpoint)
    assert set(result.missing_keys) == local.keys()


@pytest.mark.parametrize("stored,current", [(None, None), (None, 4), (4, None), (4, 4), (4, 8)])
def test_chunk_pretraining_checkpoint_init_and_resume(bundle, module, pretrain_checkpoint, tmp_path, stored, current):
    saved = pretrain_checkpoint["model_config"]["backbone"]
    saved.pop("chunk_tokens", None)
    if stored is None:
        saved.pop("chunk_attention", None)
    else:
        saved["chunk_attention"] = {"full_attention_ratio": 0.5, "chunk_tokens": [1, stored]}
    channels = [bundle.model.channels[0].name]
    pretrain_checkpoint["adapt"] = {"new_channels": channels}
    path = tmp_path / "source.ckpt"
    torch.save(pretrain_checkpoint, path)
    attention = ChunkAttentionConfig(0.5, [1, current]) if current is not None else None
    cfg = replace(
        bundle, model=replace(bundle.model, backbone=replace(bundle.model.backbone, chunk_attention=attention))
    )
    pretrain = Sleep2worldPretraining(module.args, cfg)
    result = load_pretrain_init_weights(pretrain.model, path)
    assert result.missing_keys == result.unexpected_keys == []
    adapt = Sleep2worldAdaptation(module.args, AdaptConfigBundle(**vars(cfg), adapt=AdaptConfig(channels)))
    for load in (
        lambda: load_adapt_init_weights(adapt.model, path, cfg.model, channels),
        lambda: pretrain.on_load_checkpoint(pretrain_checkpoint),
        lambda: adapt.on_load_checkpoint(pretrain_checkpoint),
    ):
        with nullcontext() if stored == current else pytest.raises(ValueError, match="backbone"):
            load()


@torch.no_grad()
def test_night_mean_baseline_uses_only_valid_float32_teacher_tokens(module, bundle, monkeypatch):
    module.eval()
    samples = _samples(bundle, lengths=(11, 7))
    names = [ch.name for ch in bundle.model.channels]
    batch = collate_nights(samples, names, ViewGenerator(bundle.data.views, names), deterministic=True)
    views = batch["views"]
    width = bundle.model.backbone.hidden_size
    teacher = torch.full((2, 11, width), 8192, dtype=torch.bfloat16)
    valid = []
    for row, n in enumerate(batch["length"].tolist()):
        teacher[row, :n] = 257 * (row + 1) + torch.arange(n)[:, None].square() + torch.arange(width)
        valid.append(teacher[row, :n].float())
    means = torch.stack([tokens.mean(dim=0) for tokens in valid])
    assert not torch.equal(means[1], teacher[1].float().mean(dim=0))
    assert not torch.equal(means, means.bfloat16().float())
    monkeypatch.setattr(module.ema_model, "encode_night", lambda batch: teacher)
    monkeypatch.setattr(
        module.model,
        "predict_views",
        lambda hidden, views: means[views["night"], None].expand(*views["target_pos"].shape, width),
    )

    cfg = bundle.loss.prediction
    errors, horizons = [], []
    for row, night in enumerate(views["night"].tolist()):
        n = views["target_len"][row]
        positions = views["target_pos"][row, :n]
        sigma = valid[night].std(dim=0, unbiased=False).clamp_min(cfg.sigma_floor)
        residuals = (means[night] - valid[night][positions]) / sigma
        errors.append(
            F.smooth_l1_loss(residuals, torch.zeros_like(residuals), reduction="none", beta=cfg.smooth_l1_beta)
        )
        horizons.append(views["target_horizon"][row, :n])
    errors, horizons = torch.cat(errors), torch.cat(horizons)
    for prefix in ("train", "val"):
        _, metrics = module.shared_step(batch, 0, prefix)
        torch.testing.assert_close(metrics[f"{prefix}_night_mean_loss"], errors.mean())
        assert torch.equal(metrics[f"{prefix}_pred_loss"], metrics[f"{prefix}_night_mean_loss"])
        for k in module.horizons:
            assert (horizons == k).any()
            torch.testing.assert_close(metrics[f"{prefix}_night_mean_loss_h{k}"], errors[horizons == k].mean())
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    module.on_validation_epoch_start()
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    assert logged["val_pred_skill_vs_night_mean"] == 0
    for k in module.horizons:
        assert logged[f"val_pred_skill_vs_night_mean_h{k}"] == 0


@torch.no_grad()
def test_persistence_and_validation_epoch_skill_use_target_position_sums(module, bundle, monkeypatch):
    module.eval()
    batches = [_batch(bundle, _samples(bundle, lengths=[n])) for n in (5, 11)]
    width = bundle.model.backbone.hidden_size
    monkeypatch.setattr(
        module.ema_model,
        "encode_night",
        lambda batch: torch.arange(batch["length"][0], dtype=torch.float32)[None, :, None].expand(1, -1, width),
    )
    monkeypatch.setattr(
        module.model.predictor,
        "forward",
        lambda hidden, visible_pos, visible_len, target_pos, target_len: hidden.new_zeros((*target_pos.shape, width)),
    )
    logged = {}
    monkeypatch.setattr(module, "log", lambda name, value, **kwargs: logged.update({name: value}))
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    pred_sum = persist_sum = mean_sum = 0.0
    n_future = 0
    module.on_validation_epoch_start()
    for i, batch in enumerate(batches):
        length = batch["length"][0].item()
        # Two crops start at 0, end at 4. The last teacher token is 3 in every dimension.
        future = torch.arange(4, min(length, 6), dtype=torch.float32)
        sigma = torch.arange(length, dtype=torch.float32).std(unbiased=False)
        pred = F.smooth_l1_loss(future / sigma, torch.zeros_like(future))
        persist = F.smooth_l1_loss((future - 3) / sigma, torch.zeros_like(future))
        mean_loss = F.smooth_l1_loss((future - (length - 1) / 2) / sigma, torch.zeros_like(future))
        pred_sum += len(future) * pred
        persist_sum += len(future) * persist
        mean_sum += len(future) * mean_loss
        n_future += len(future)
        module.validation_step(batch, i)
    module.on_validation_epoch_end()
    assert logged["val_persist_loss_h2"].item() == pytest.approx((persist_sum / n_future).item())
    assert logged["val_pred_loss_h2"].item() == pytest.approx((pred_sum / n_future).item())
    assert logged["val_pred_skill_h2"].item() == pytest.approx((1 - pred_sum / persist_sum).item())
    assert logged["val_night_mean_loss_h2"].item() == pytest.approx((mean_sum / n_future).item())
    assert logged["val_pred_skill_vs_night_mean_h2"].item() == pytest.approx((1 - pred_sum / mean_sum).item())
    torch.testing.assert_close(logged["val_pred_skill_vs_night_mean"], logged["val_pred_skill_vs_night_mean_h2"])
    torch.testing.assert_close(logged["val_pred_skill"], logged["val_pred_skill_h2"])
    assert torch.isnan(logged["val_pred_skill_h6"])
    assert torch.isnan(logged["val_night_mean_loss_h6"])
    assert torch.isnan(logged["val_pred_skill_vs_night_mean_h6"])


def test_night_mean_logging_preserves_pretraining_metrics_gradients_and_rng(module, bundle):
    # Reconstruct the pre-baseline (5849443e) objective on the same device for a bitwise comparison.
    reference = deepcopy(module).train()
    module.train()
    names = [channel.name for channel in bundle.model.channels]
    batch = collate_nights(
        _samples(bundle, lengths=(11, 7)), names, ViewGenerator(bundle.data.views, names), deterministic=True
    )
    views = batch["views"]
    night = views["night"]
    teacher = reference.ema_model.eval().encode_night(batch)
    raw_sigma = teacher_sigma(teacher, batch["length"])
    sigma = raw_sigma.clamp_min(bundle.loss.prediction.sigma_floor)[night, None]
    target = teacher[night[:, None], views["target_pos"]]
    valid = torch.arange(target.size(1)) < views["target_len"][:, None]
    beta = bundle.loss.prediction.smooth_l1_beta
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(594)
        hidden = reference.model.encode_views(batch)
        predicted = reference.model.predict_views(hidden, views)
        pred_loss = latent_prediction_loss(predicted, target, sigma, valid, beta)
        visible = torch.arange(hidden.size(1)) < views["visible_len"][:, None]
        projected = reference.model.proj_head(hidden[visible])
        z = projected.new_zeros((*visible.shape, projected.size(-1)))
        z[visible] = projected
        cfg = bundle.loss.contrastive
        pairs = sample_contrastive_pairs(
            views["visible_pos"],
            views["visible_len"],
            night,
            views["is_crop"],
            anchors_per_night=cfg.anchors_per_night,
            within_night_negatives=cfg.within_night_negatives,
            cross_night_negatives=cfg.cross_night_negatives,
            guard_band_tokens=cfg.guard_band_tokens,
            generator=None,
        )
        contrastive_loss, accuracy = token_info_nce(z, pairs, cfg.temperature)
        expected_loss = bundle.loss.prediction.weight * pred_loss + cfg.weight * contrastive_loss
        expected_rng = torch.get_rng_state()
        torch.manual_seed(594)
        loss, actual = module.shared_step(batch, 0, "train")
        assert torch.equal(torch.get_rng_state(), expected_rng)

    expected = {
        "train_loss": expected_loss,
        "train_pred_loss": pred_loss,
        "train_contrastive_loss": contrastive_loss,
        "train_contrastive_acc": accuracy,
        "train_teacher_sigma_mean": raw_sigma.mean(),
        "train_teacher_sigma_floor_frac": (raw_sigma < bundle.loss.prediction.sigma_floor).float().mean(),
    }
    persistence = teacher[night, views["crop_end"] - 1][:, None].expand_as(target)
    for k in reference.horizons:
        mask = valid & (views["target_horizon"] == k)
        assert mask.any()
        pred = latent_prediction_loss(predicted, target, sigma, mask, beta)
        persist = latent_prediction_loss(persistence, target, sigma, mask, beta)
        expected[f"train_pred_loss_h{k}"] = pred
        expected[f"train_persist_loss_h{k}"] = persist
        expected[f"train_pred_skill_h{k}"] = (persist - pred) / persist
    assert {key for key in actual if "night_mean" not in key} == expected.keys()
    for key, value in expected.items():
        assert torch.equal(actual[key], value), key
    assert torch.equal(loss, expected_loss)
    loss.backward()
    expected_loss.backward()
    for (name, param), other in zip(module.model.named_parameters(), reference.model.parameters(), strict=True):
        if other.grad is None:
            assert param.grad is None, name
        else:
            assert torch.equal(param.grad, other.grad), name


def _init_adaptation(module, tmp_path, listed):
    raw = yaml.safe_load((tmp_path / "small.yaml").read_text())
    channels = raw["model"]["channels"]
    if "extra" in listed:
        channels.insert(1, {**channels[0], "name": "extra"})
    raw["adapt"] = {"new_channels": listed}
    raw["data"]["views"]["channel_groups"] = {"all": [ch["name"] for ch in channels]}
    raw["model_averaging"]["params"].update(base_momentum=0.73, final_momentum=0.73)
    path = tmp_path / "adapt.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_adapt_config(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        adapt = Sleep2worldAdaptation(module.args, cfg)

    with torch.no_grad():
        module.ema_model.fusion.channel_embedding.weight.add_(0.25)
    checkpoint = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(checkpoint)
    path = tmp_path / "base.ckpt"
    torch.save(checkpoint, path)
    fresh = {k: v.clone() for k, v in adapt.model.state_dict().items()}
    load_adapt_init_weights(adapt.model, path, cfg.model, listed)
    adapt.model_averager.sync_from_student()

    base = module.ema_model.state_dict()
    old_names = list(module.model.tokenizer_mapping)
    for key, value in adapt.model.state_dict().items():
        if key == "fusion.channel_embedding.weight":
            for i, name in enumerate(adapt.model.tokenizer_mapping):
                expected = base[key][old_names.index(name)] if name in old_names else fresh[key][i]
                assert torch.equal(value[i], expected), name
        else:
            assert torch.equal(value, base.get(key, fresh[key])), key
        assert torch.equal(value, adapt.ema_model.state_dict()[key]), key
    return adapt, cfg


@pytest.mark.parametrize("listed", [["breath"], ["extra", "breath"]])
def test_adaptation_updates_only_listed_tokenizers_and_id_rows(module, tmp_path, listed):
    adapt, cfg = _init_adaptation(module, tmp_path, listed)
    adapt.trainer = SimpleNamespace(estimated_stepping_batches=10, global_step=0)
    adapt.on_fit_start()
    adapt.on_train_start()
    adapt.eval()
    adapt.train()
    assert not any(m.training for m in (adapt.model.encoder, adapt.model.predictor, adapt.model.proj_head))
    for name, tokenizer in adapt.model.tokenizer_mapping.items():
        assert tokenizer.training == (name in listed)

    before = {key: value.clone() for key, value in adapt.model.state_dict().items()}
    names = list(adapt.model.tokenizer_mapping)
    rows = [names.index(name) for name in listed]
    legacy_rows = [i for i, name in enumerate(names) if name not in listed]
    embedding = adapt.model.fusion.channel_embedding.weight
    trainable = [embedding] + [p for name in listed for p in adapt.model.tokenizer_mapping[name].parameters()]
    (optimizer,), _ = adapt.configure_optimizers()
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {id(p) for p in trainable}
    assert any(
        group["weight_decay"] > 0 and any(p is embedding for p in group["params"]) for group in optimizer.param_groups
    )
    batch = _batch(cfg)
    assert batch["views"]["channel_mask"].all()
    for step in range(2):
        optimizer.zero_grad()
        loss, _ = adapt.shared_step(batch, step, "train")
        loss.backward()
        assert all(embedding.grad[row].count_nonzero() for row in rows)
        for name in listed:
            assert any(
                p.grad is not None and p.grad.count_nonzero() for p in adapt.model.tokenizer_mapping[name].parameters()
            )
        adapt.on_before_optimizer_step(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=0.01)
        optimizer.step()
        adapt.trainer.global_step += 1
        adapt.on_train_batch_end(loss, batch, step)

        for model in (adapt.model, adapt.ema_model):
            for key, value in model.state_dict().items():
                if key == "fusion.channel_embedding.weight":
                    assert torch.equal(value[legacy_rows], before[key][legacy_rows])
                    assert all(not torch.equal(value[i], before[key][i]) for i in rows)
                elif not key.startswith(tuple(f"tokenizer_mapping.{name}." for name in listed)):
                    assert torch.equal(value, before[key]), key
            for name in listed:
                assert any(
                    not torch.equal(value, before[f"tokenizer_mapping.{name}.{key}"])
                    for key, value in model.tokenizer_mapping[name].state_dict().items()
                )
        assert not torch.equal(adapt.ema_model.fusion.channel_embedding.weight[rows], embedding[rows])

    checkpoint = {"state_dict": adapt.state_dict()}
    adapt.on_save_checkpoint(checkpoint)
    path = tmp_path / "adapt.ckpt"
    torch.save(checkpoint, path)
    joint = Sleep2worldPretraining(module.args, cfg)
    assert joint.state_dict().keys() == checkpoint["state_dict"].keys()
    result = load_pretrain_init_weights(joint.model, path)
    assert result.missing_keys == result.unexpected_keys == []
    teacher = adapt.ema_model.state_dict()
    assert all(torch.equal(value, teacher[key]) for key, value in joint.model.state_dict().items())

    finetune = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_large_finetune_stage5_ppg.yaml"
        ).read_text()
    )
    finetune["model"].update(
        channels=checkpoint["model_config"]["channels"], backbone=checkpoint["model_config"]["backbone"]
    )
    finetune["data"]["input_channels"] = listed
    config_path = tmp_path / "finetune.yaml"
    config_path.write_text(yaml.safe_dump(finetune))
    ft = load_finetune_config(config_path)
    assert ft.data.input_channels == listed
    downstream = Sleep2worldDownstreamModel(ft.model, output_dim=5, is_seq=True)
    downstream.load_pretrained_backbone(path)
    assert all(torch.equal(value, teacher[key]) for key, value in downstream.backbone.state_dict().items())


def test_singleton_adaptation_has_tokenizer_gradient_but_zero_id_gradient(module, tmp_path):
    adapt, cfg = _init_adaptation(module, tmp_path, ["extra"])
    names = list(adapt.model.tokenizer_mapping)
    views = ViewGenerator(replace(cfg.data.views, single_channel_view_ratio=1), names, new_channels=["extra"])
    batch = collate_nights(_samples(cfg), names, views, deterministic=True)
    assert (batch["views"]["channel_mask"].sum(dim=1) == 1).all()
    assert batch["views"]["channel_mask"][:, names.index("extra")].all()
    adapt.trainer = SimpleNamespace(estimated_stepping_batches=10, global_step=0)
    (optimizer,), _ = adapt.configure_optimizers()
    adapt.train()
    tokenizer = adapt.model.tokenizer_mapping["extra"]
    before = {k: v.clone() for k, v in tokenizer.state_dict().items()}
    loss, _ = adapt.shared_step(batch, 0, "train")
    loss.backward()
    assert any(p.grad is not None and p.grad.count_nonzero() for p in tokenizer.parameters())
    assert adapt.model.fusion.channel_embedding.weight.grad.count_nonzero() == 0
    optimizer.step()
    assert any(not torch.equal(value, before[key]) for key, value in tokenizer.state_dict().items())


@torch.no_grad()
def test_adaptation_teacher_sees_only_packed_legacy_tokens(module, tmp_path, monkeypatch):
    adapt, cfg = _init_adaptation(module, tmp_path, ["extra"])
    samples = _samples(
        cfg,
        lengths=(5, 9, 7),
        available=[["extra", "breath"], ["heartbeat", "extra"], ["heartbeat", "breath", "extra"]],
    )
    batch = _batch(cfg, samples)
    legacy = [{**s, "tokens": {k: v for k, v in s["tokens"].items() if k != "extra"}} for s in samples]
    adapt.eval()
    encode = adapt.ema_model.encode_night
    expected = encode(_batch(cfg, legacy))
    targets = []

    def capture(teacher_batch):
        targets.append(encode(teacher_batch))
        return targets[-1]

    monkeypatch.setattr(adapt.ema_model, "encode_night", capture)
    available = batch["available_channel_mask"].clone()
    adapt.shared_step(batch, 0, "val")
    batch["tokens"]["extra"].mul_(-9).add_(23)
    adapt.shared_step(batch, 0, "val")
    assert torch.equal(batch["available_channel_mask"], available)
    assert torch.equal(targets[0], targets[1])
    assert torch.equal(targets[0], expected)


def test_adaptation_resume_requires_matching_listed_channels(module, tmp_path):
    adapt, _ = _init_adaptation(module, tmp_path, ["breath"])
    checkpoint = {"state_dict": adapt.state_dict()}
    adapt.on_save_checkpoint(checkpoint)
    adapt.on_load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="adapt|channel"):
        adapt.on_load_checkpoint({**checkpoint, "adapt": {"new_channels": ["heartbeat"]}})
    with pytest.raises(ValueError, match="adapt"):
        adapt.on_load_checkpoint({k: v for k, v in checkpoint.items() if k != "adapt"})


def test_event_plane_counts_tokens_and_keeps_discriminant_separate_from_residual():
    probe = EventProbe("arousal_coarse", feature_planes=True)
    probe.reset("cpu", 2)
    x, stages = _probe_training_nights()
    labels = torch.zeros(*stages.shape, 30, dtype=torch.int8)
    labels[:, :, -1] = (stages == 1).to(torch.int8)
    labels[1, -1, 0] = -1
    probe.accumulate(x, labels)
    probe.fit()
    assert probe.class_sums[:, -1].tolist() == [7, 4]
    covariance = torch.cov(x[stages >= 0].T.double(), correction=0)
    first, residual = probe.planes[0].T
    assert (first @ covariance @ residual).item() == pytest.approx(0, abs=1e-12)
    assert (residual @ covariance @ residual).item() == pytest.approx(1)
    probe.score(x, labels)
    metrics = probe.metrics()
    assert probe.scored_tokens == 11
    assert probe.histograms.sum(dim=(2, 3)).tolist() == [[7, 4], [7, 4]]
    _assert_rgb_image(probe.image(0, metrics))


def test_event_curves_pool_seconds_and_skip_undefined_validation_epochs():
    from sklearn.metrics import precision_recall_curve, roc_curve

    probe = EventProbe("ah_event", curves=True, feature_planes=True)
    probe.reset("cpu", 2)
    x = torch.zeros(1, 3, 2)
    y = torch.zeros(1, 3, 30, dtype=torch.int8)
    y[0, 0, :3] = 1
    y[0, 2, 20] = -1
    probe.accumulate(x, y)
    probe.fit()
    probe.score(x, y)
    metrics = probe.metrics()
    truth, scores = (a.ravel() for a in probe.records[0])
    pr, roc, rate = probe.curve
    assert rate == pytest.approx(3 / 60)
    np.testing.assert_array_equal(pr, precision_recall_curve(truth, scores)[1::-1])
    np.testing.assert_array_equal(roc, roc_curve(truth, scores)[:2])
    # The first three seconds tie across both tokens. Three of the six top scores are positive.
    assert metrics["val_probe_ah_event_auprc"].item() == pytest.approx(0.5)
    probe.reset("cpu", 2)
    probe.accumulate(x, torch.zeros_like(y))
    probe.fit()
    probe.score(x, torch.zeros_like(y))
    metrics = probe.metrics()
    assert probe.curve is None
    assert all(v.isnan() for v in metrics.values())
    assert torch.isfinite(probe.planes).all()
    _assert_rgb_image(probe.image(1, metrics))


def test_timeline_selection_matches_unshuffled_order_across_ranks(bundle):
    bundle.probe = ProbeConfig(teacher=TeacherProbeConfig(["stage5", "arousal_coarse", "ah_event"]))
    model = Sleep2worldPretraining(SimpleNamespace(), bundle)
    samples = list(range(7))

    def select(sampler):
        model._val_sampler = sampler
        model._timelines = {}
        model._val_nights_seen = 0
        rows = torch.tensor(list(sampler) if sampler is not None else samples)
        for start in range(0, len(rows), 2):
            ids = rows[start : start + 2]
            ar = torch.zeros(len(ids), 2, 30, dtype=torch.int8)
            ar[ids < 2] = -1
            ah = torch.zeros_like(ar)
            ah[ids == 2] = -1
            batch = {
                "probe_labels": ids[:, None].expand(-1, 2),
                "probe_events": {"arousal_coarse": ar, "ah_event": ah},
                "length": torch.tensor([1 if i == 3 else 2 for i in ids]),
            }
            count = len(ids) if sampler is None else max(0, min(len(ids), len(samples[sampler.rank :: 2]) - start))
            for i, (stages, _) in model._select_timelines(batch, count).items():
                assert stages.tolist() == [ids[i].item()] * batch["length"][i].item()
            model._val_nights_seen += len(ids)
        return sorted(model._timelines)

    serial = select(None)
    parts = [select(DistributedSampler(samples, num_replicas=2, rank=r, shuffle=False)) for r in range(2)]
    assert serial == sorted(parts[0] + parts[1])[:3] == [(-2, 3), (-2, 4), (-2, 5)]


def test_event_timeline_preserves_unscored_time_and_matches_pooled_scores():
    from sleep2world.visualization.events import render_event_timeline

    x = torch.tensor([[[-1.0], [0.0], [1.0], [0.0]]])
    y = torch.zeros(1, 4, 30, dtype=torch.int8)
    y[0, 1, 0] = -1
    y[0, 2, -1] = 1
    y[0, 3] = -1  # Batch padding follows the end of the third token.
    timelines = {0: (3, {}), 1: (3, {})}
    stages = [np.array([0, 1, 2]), np.array([-1, 2, 3])]
    for chunk in (None, 1):
        probe = EventProbe("ah_event", chunk_tokens=chunk)
        probe.reset("cpu", 1)
        probe.accumulate(x, y)
        probe.fit()
        probe.score(x.expand(2, -1, -1), torch.cat([y, torch.full_like(y, -1)]), timelines=timelines)
        assert len(probe.records) == 1
        assert np.isnan(timelines[1][1]["ah_event"][1][chunk]).all()
        truth, traces = timelines[0][1]["ah_event"]
        assert np.flatnonzero(truth.ravel() == 1).tolist() == [89]
        trace = traces[chunk]
        assert np.flatnonzero(np.isnan(trace)).tolist() == list(range(30, 60))
        np.testing.assert_array_equal(trace[np.isfinite(trace)], probe.records[0][1].ravel())
    assert set(traces) == {None, 1}
    images = [
        render_event_timeline(1, i, ["W", "N1", "N2", "N3", "REM"], stages[i], t[1]) for i, t in timelines.items()
    ]
    assert images[0].shape == images[1].shape  # W&B combines a night's panels into a fixed-size image list.
    assert not np.array_equal(images[0], images[1])


def test_forecast_sampling_is_paired_stable_and_independent_of_loader_rng():
    config = ForecastProbeConfig(60, [4, 20, 60], "full", 4, 32, ["stage5"])
    ids = ["long", "short", "exact"]
    lengths = torch.tensor([950, 119, 120])
    rng = torch.get_rng_state()

    def draw(epoch, seed=8):
        return sample_targets(ids, lengths, config, val_seed=seed, train_epoch=epoch)

    val, short, exact = draw(None)
    assert not len(short) and exact.tolist() == [119]
    assert len(val.unique()) == 32 and val.min() >= 119 and val.max() < 950
    assert torch.equal(val, sample_targets(ids[:1], lengths[:1], config, val_seed=8, train_epoch=None)[0])
    assert not torch.equal(val, draw(None, seed=9)[0])
    train = draw(2)[0]
    assert len(train.unique()) == 4 and torch.equal(train, draw(2, seed=9)[0])
    assert not torch.equal(train, draw(3)[0])
    assert torch.equal(torch.get_rng_state(), rng)


def test_forecast_probe_fits_matching_targets_excludes_missing_and_padding(bundle):
    config = ProbeConfig(predictor=ForecastProbeConfig(10, [1, 3], "full", 12, 12, ["stage3", "ah_event"]))
    samples = _samples(bundle, lengths=[19, 19, 19])
    for sample in samples:
        sample["probe_labels"] = torch.tensor([0, 2, 4])[torch.arange(19) % 3]
        sample["probe_events"] = {"ah_event": torch.zeros(19, 30, dtype=torch.int8)}
    samples[0]["probe_events"]["ah_event"][13, 8] = 1
    samples[0]["probe_events"]["ah_event"][15, 4] = -1
    samples[0]["probe_labels"][14] = -1
    samples[1]["probe_events"]["ah_event"][:] = -1
    samples[2]["probe_events"]["ah_event"][:] = 1
    batch = _batch(bundle, samples)
    teacher = Sleep2worldPretrainModel(bundle.model).eval()
    probe = ForecastProbe(config, 19, plot=True)
    probe.reset("cpu", bundle.model.backbone.hidden_size)
    inputs, positions, mask = teacher.night_inputs(batch)
    full = teacher.encode_inputs(inputs, positions, mask)
    sigma = teacher_sigma(full, batch["length"])
    args = (teacher, inputs, full, batch, 2, sigma)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        probe.update(*args, train_epoch=0)
    # Targets 12..18 on two real nights. Missing labels differ between tasks.
    for method in probe.methods:
        assert probe.stats["stage3", method][0][-1, -1] == 13
        gram, sums = probe.stats["ah_event", method]
        assert gram[-1, -1] == 6 and sums[0, -1] == 1
    probe.fit()
    assert all(not w.requires_grad for w in probe.weights.values())
    x = full[0, [12, 13, 14, 16, 17, 18]].detach().double()
    z = F.pad(x, (0, 1), value=1)
    ridge = torch.eye(z.size(1), dtype=torch.float64) * (1e-4 * x.square().sum() / x.size(1))
    ridge[-1, -1] = 0
    expected = torch.linalg.solve(z.T @ z + ridge, z[1])
    torch.testing.assert_close(probe.weights["ah_event", "offline_matched"][:, 0], expected)
    frozen = {k: v.clone() for k, v in probe.weights.items()}
    batch["probe_labels"][0, 13] = 4
    with torch.autocast("cpu", dtype=torch.bfloat16):
        probe.update(*args, train_epoch=None)
    assert all(torch.equal(frozen[k], w) for k, w in probe.weights.items())
    # The longest block ends at the first shared target (12). All three paths use the offline head here.
    scores, truth = probe.example
    assert truth.tolist() == [1, 2, 0]
    weights = frozen["stage3", "offline_matched"]
    offline = full[0, 10:13].detach().double() @ weights[:-1] + weights[-1]
    np.testing.assert_allclose(scores[0], offline.numpy())
    assert np.array_equal(scores[1, 0], scores[1, -1])
    assert len(probe.records) == 2
    first = probe.records[0]
    assert first["stage3"].tolist() == [0, 2, -1, 0, 1, 2, 0]
    assert first["ah_event"].tolist() == [0, 1, 0, -1, 0, 0, 0]
    # At lead 1 the event at 13 is first in history for target 14. At lead 3 this happens at 16.
    assert first["ah_event", 1].tolist() == [True, True, False, False, False, False, False]
    assert first["ah_event", 3].tolist() == [True, True, True, True, False, False, False]
    assert not probe.records[1]["ah_event", 1].any()
    metrics = probe.metrics()
    assert metrics["val_probe_ah_event_matched_tokens"] == 6
    assert metrics["val_probe_ah_event_lead3_onset_tokens"] == 3
    assert metrics["val_probe_ah_event_lead3_onset_positive_fraction"] == pytest.approx(1 / 3)
    # Changing stage 13 affects both 13 and 16. Missing stage 14 excludes both 14 and 17.
    assert metrics["val_probe_stage3_lead3_unchanged_tokens"] == 10
    assert metrics["val_probe_stage3_lead3_changed_tokens"] == 2


def test_forecast_metrics_pool_nights_and_reduce_empty_rank(monkeypatch):
    probe = ForecastProbe(ProbeConfig(predictor=ForecastProbeConfig(2, [1], "full", 4, 4, ["stage3", "ah_event"])), 0)
    probe.reset("cpu", 1)
    for gram, _ in probe.stats.values():
        gram.copy_(torch.eye(2))
    probe.fit()
    nights = []
    for y, score in [([0, 1], [0.0, 0.8]), ([0, 1, 1], [0.6, 0.4, 0.3]), ([0], [0.9])]:
        y = np.array(y)
        row = {"stage3": y, "ah_event": y, ("stage3", 1): 1 - y, ("ah_event", 1): np.ones_like(y, dtype=bool)}
        for method in probe.methods:
            row["stage3", method] = 1 - y if method == "copy_lead1" else y
            row["ah_event", method] = np.array(score) if method == "forecast_lead1" else y
        nights.append(row)

    def gather(records, gathered, dst):
        assert len(records) == 0
        gathered[:] = [records, nights]

    monkeypatch.setattr("sleep2world.forecast_probe.get_rank_world_size", lambda: (0, 2))
    monkeypatch.setattr(torch.distributed, "gather_object", gather)
    broadcast = Mock()
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: tensor.add_(1))
    metrics = probe.metrics()
    broadcast.assert_called_once()
    assert metrics["val_probe_ah_event_matched_eligible_nights"] == 2
    assert metrics["val_probe_ah_event_forecast_lead1_night_auroc"] == 0.5
    assert metrics["val_probe_ah_event_forecast_lead1_pooled_auroc"] == pytest.approx(4 / 9)
    assert metrics["val_probe_ah_event_forecast_minus_copy_lead1_onset_night_auroc"] == -0.5
    assert metrics["val_probe_stage3_forecast_minus_copy_lead1_macro_f1"] == 1
    assert metrics["val_probe_stage3_forecast_lead1_kappa"] == 1
    assert metrics["val_probe_stage3_forecast_lead1_recall_NREM"] == 1
    assert metrics["val_probe_stage3_forecast_lead1_predicted_fraction_NREM"] == 0.5
    assert metrics["val_forecast_lead1_variance_ratio"] == 1


def test_forecast_diagnostics_center_per_night_and_ignore_padding():
    probe = ForecastProbe(ProbeConfig(predictor=ForecastProbeConfig(2, [1], "full", 2, 2, ["stage3"])), 0)
    probe.reset("cpu", 1)
    for gram, _ in probe.stats.values():
        gram.copy_(torch.eye(2))
    probe.fit()
    full = torch.tensor([[[1.0], [3.0], [5.0]], [[21.0], [25.0], [-1000.0]]])
    features = {
        "offline_matched": torch.tensor([[1.0], [5.0], [21.0], [25.0]]),
        "forecast_lead1": torch.tensor([[8.0], [10.0], [-10.0], [-8.0]]),
    }
    probe._teacher_distances(full, torch.tensor([3, 2]), torch.tensor([[1.0], [2.0]]))
    probe._forecast_moments(features, [2, 2])
    pred, target, cov = probe.moments[0]
    assert pred / target == 0.25 and cov / pred == 2
    assert probe.distances[0].tolist() == [12, 3]
    together = probe.distances.clone()
    probe.distances.zero_()
    probe._teacher_distances(full[:1], torch.tensor([3]), torch.tensor([[1.0]]))
    # The second night has no complete forecast window on its own. Its valid lag still contributes.
    short = {"length": torch.tensor([2]), "id": ["short"]}
    probe.update(None, None, full[1:, :2], short, 1, torch.tensor([[2.0]]), train_epoch=None)
    assert torch.equal(probe.distances, together)
    with pytest.raises(ValueError, match="no validation night"):
        probe.metrics()


@pytest.fixture
def cross_modal(bundle):
    path = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_cross_modal_pretrain.yaml"
    cfg = load_pretrain_config(path)
    cfg.model = replace(bundle.model, cross_modal=True)
    cfg.model.channels.append(replace(cfg.model.channels[0], name="eeg_original"))
    cfg.data.views = replace(
        cfg.data.views,
        num_crops=2,
        crop_tokens=[4, 4],
        hidden_block_tokens=[1, 1],
        crop_start_at_zero_ratio=1,
        crop_hidden_ratio=[0.25, 0.25],
        future_tokens=[2],
    )
    cfg.loss.contrastive = bundle.loss.contrastive
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield cfg


def test_cross_modal_pairs_share_times_and_exclude_same_channel_positives(cross_modal):
    cfg = replace(cross_modal, probe=None)
    samples = _samples(cfg, available=[["heartbeat", "breath", "eeg_original"], ["breath", "eeg_original"]])
    batch = _batch(cfg, samples)
    views = batch["views"]
    reversed_views = _batch(cfg, samples[::-1])["views"]
    assert torch.equal(views["pair_channels"], reversed_views["pair_channels"].flip(0))
    assert set(views["pair_channels"][1].tolist()) == {1, 2}
    for key in ("night", "visible_pos", "visible_len", "target_pos", "target_len", "crop_end", "target_horizon"):
        assert torch.equal(views[key][::2], views[key][1::2])
    mask = views["channel_mask"]
    assert (mask.sum(1) == 1).all() and not (mask[::2] & mask[1::2]).any()
    assert not (mask & ~batch["available_channel_mask"][views["night"]]).any()
    model = Sleep2worldPretraining(SimpleNamespace(), cfg).eval()
    model.on_validation_epoch_start()
    pairs = {}
    model.shared_step(batch, 0, "val", pair_results=pairs)
    a, b = pairs["anchor_view"], pairs["positive_view"]
    assert len(a) == 2 * cfg.loss.contrastive.anchors_per_night
    assert pairs["valid_nights"] == 2
    assert torch.equal(views["night"][a], views["night"][b])
    assert not (mask[a] & mask[b]).any()
    assert (views["is_crop"][a] | views["is_crop"][b]).all()
    with pytest.raises(ValueError, match="two available channels"):
        _batch(cfg, _samples(cfg, lengths=(8,), available=[["heartbeat"]]))


def test_cross_modal_loss_matches_separate_channel_forwards_and_target_scales(cross_modal):
    cfg = replace(cross_modal, probe=None)
    samples = _samples(cfg, available=[["heartbeat", "breath", "eeg_original"], ["breath", "eeg_original"]])
    batch = _batch(cfg, samples)
    views = batch["views"]
    module = Sleep2worldPretraining(SimpleNamespace(), cfg).eval()
    teacher, student = module.ema_model, module.model
    names = list(student.tokenizer_mapping)
    loss, metrics = module.shared_step(batch, 0, "train")
    loss.backward()
    embedding = student.predictor.target_channel_embedding
    assert embedding.weight.grad[views["pair_channels"].unique()].abs().sum(1).gt(0).all()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(
        any(p.grad is not None and p.grad.abs().sum() for p in student.tokenizer_mapping[names[i]].parameters())
        for i in views["pair_channels"].unique()
    )
    with torch.no_grad():
        # Compute each clean teacher trajectory separately from the original unbatched raw signal.
        full = []
        for sample, pair in zip(samples, views["pair_channels"], strict=True):
            for col in pair:
                name = names[col]
                single = {**sample, "tokens": {name: sample["tokens"][name]}}
                full.append(teacher.encode_night(collate_nights([single], names))[0])
        hidden = student.encode_views(batch)
        separate = []
        for row, night in enumerate(views["night"]):
            pos = views["visible_pos"][row, : views["visible_len"][row]]
            channel = views["channel_mask"][row]
            name = names[channel.long().argmax()]
            raw = samples[night]["tokens"][name][pos]
            features = student.tokenizer_mapping[name](raw[None])
            fused = student.fusion(features[:, :, None].expand(-1, -1, len(names), -1), channel[None])
            encoded = student.encode_inputs(
                student.embedding_projection(fused), pos[None], torch.ones_like(pos[None], dtype=torch.bool)
            )
            torch.testing.assert_close(hidden[row, : len(pos)], encoded[0])
            separate.append(encoded[0])
        errors = [[], []]
        baseline = []
        for row, stream in enumerate(views["stream"]):
            target_pos = views["target_pos"][row, : views["target_len"][row]]
            target = full[stream][target_pos]
            scale = full[stream].std(0, unbiased=False).clamp_min(cfg.loss.prediction.sigma_floor)
            future = target_pos >= views["crop_end"][row]
            last = full[stream][views["crop_end"][row] - 1]
            baseline.append(
                F.smooth_l1_loss((last - target[future]) / scale, torch.zeros_like(target[future]), reduction="none")
            )
            for swap in (0, 1):
                source = row ^ swap
                z = separate[source]
                pred = student.predictor(
                    z[None],
                    views["visible_pos"][source, : len(z)][None],
                    views["visible_len"][source, None],
                    target_pos[None],
                    views["target_len"][row, None],
                    target_channel=views["channel_mask"][row].long().argmax().view(1),
                )[0]
                errors[swap].append(
                    F.smooth_l1_loss((pred - target) / scale, torch.zeros_like(target), reduction="none")
                )
        same, cross = [torch.cat(parts).mean() for parts in errors]
        torch.testing.assert_close(metrics["train_self_pred_loss"], same)
        torch.testing.assert_close(metrics["train_cross_pred_loss"], cross)
        torch.testing.assert_close(metrics["train_persist_loss_h2"], torch.cat(baseline).mean())
        torch.testing.assert_close(
            loss, (same + cross) / 2 + cfg.loss.contrastive.weight * metrics["train_contrastive_loss"]
        )


def test_cross_modal_target_channels_and_checkpoint_order(cross_modal, tmp_path):
    cfg = replace(cross_modal, probe=None)
    paired = Sleep2worldPretraining(SimpleNamespace(), cfg)
    checkpoint = {"state_dict": paired.state_dict()}
    paired.on_save_checkpoint(checkpoint)
    path = tmp_path / "paired.ckpt"
    torch.save(checkpoint, path)
    reordered = Sleep2worldPretrainModel(replace(cfg.model, channels=cfg.model.channels[::-1]))
    load_pretrain_init_weights(reordered, path, strict=True)
    original = paired.ema_model.predictor.target_channel_embedding.weight
    assert torch.equal(reordered.predictor.target_channel_embedding.weight, original.flip(0))
    legacy = Sleep2worldPretrainModel(replace(cfg.model, cross_modal=False))
    extra = set(paired.model.state_dict()) - set(legacy.state_dict())
    assert extra == {"predictor.target_channel_embedding.weight"}
    assert original.numel() == len(cfg.model.channels) * cfg.model.predictor.hidden_size
    paired.on_load_checkpoint(checkpoint)
    del checkpoint["model_config"]["cross_modal"]
    with pytest.raises(ValueError, match="cross_modal"):
        paired.on_load_checkpoint(checkpoint)


@torch.no_grad()
def test_cross_modal_probes_fit_separate_single_channels_and_log_images(cross_modal, monkeypatch):
    cross_modal.probe.predictor = None
    cross_modal.eval_visualizations.probe_forecast.enabled = False
    samples = _samples(cross_modal, lengths=(12, 10, 11))
    for sample in samples:
        sample["probe_labels"] = torch.arange(sample["length"]) % 5
        events = torch.zeros(sample["length"], 30, dtype=torch.int8)
        events[::2, 5:12] = 1
        sample["probe_events"] = {"arousal_coarse": events, "ah_event": events.roll(1, dims=0)}
    batch = _batch(cross_modal, samples)
    model = Sleep2worldPretraining(SimpleNamespace(), cross_modal).eval()
    logger = Mock(spec=WandbLogger)
    model.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=9
    )
    logged = {}
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    model.on_train_epoch_start()
    model.shared_step(batch, 0, "train")
    model.on_validation_epoch_start()
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()
    assert not any(k.startswith("val_probe_") for k in logged)
    keys = {call.kwargs["key"] for call in logger.log_image.call_args_list}
    for name in cross_modal.probe.input_channels:
        selected = [{**s, "tokens": {name: s["tokens"][name]}} for s in samples]
        single = collate_nights(selected, list(model.model.tokenizer_mapping))
        for group in model.channel_probes[name].values():
            stage = group["stage5"]
            events = [group[t] for t in ("ah_event", "arousal_coarse")]
            features = model.ema_model.encode_night(single, chunk_tokens=stage.chunk_tokens)
            expected = StageProbe("stage5", chunk_tokens=stage.chunk_tokens, feature_planes=False)
            expected.reset("cpu", features.size(-1))
            expected.accumulate(features, batch["probe_labels"])
            expected.fit()
            expected.score(features, batch["probe_labels"])
            # The two float32 encoder paths project packed and padded rows, respectively.
            torch.testing.assert_close(stage.gram, expected.gram, rtol=1e-5, atol=1e-5)
            for key, value in expected.metrics().items():
                torch.testing.assert_close(logged[f"{name}/{key}"], value, rtol=1e-5, atol=1e-5)
            for event in events:
                suffix = "_chunk1" if stage.chunk_tokens else ""
                for metric in ("auroc", "auprc"):
                    assert torch.isfinite(logged[f"{name}/val_probe_{event.label_name}{suffix}_{metric}"])
                assert f"{name}/val_probe_{event.label_name}_curves" in keys
        assert f"{name}/val_probe_event_timeline" in keys
        assert f"{name}/val_probe_stage5_feature_planes" in keys
    assert not torch.equal(
        model.channel_probes["breath"][None]["stage5"].gram, model.channel_probes["heartbeat"][None]["stage5"].gram
    )
    for call in logger.log_image.call_args_list:
        assert set(call.kwargs["caption"]) == {call.kwargs["key"].split("/")[0]}
    del samples[0]["tokens"]["heartbeat"]
    with pytest.raises(ValueError, match="heartbeat"):
        model.shared_step(_batch(cross_modal, samples), 0, "train")


def test_clinical_targets_include_transient_stage_changes_and_censor_incomplete_events(cross_modal):
    stages = torch.full((9, 21), 2)
    stages[0, 12:14] = 1
    stages[1, 10:] = 3
    stages[2, 14] = -1
    stages[3, 9] = -1
    events = torch.zeros(9, 630, dtype=torch.int8)
    events[0, 365:383] = events[0, 486:510] = 1
    events[1, 588:611] = 1
    events[2, 588:600] = 1
    events[2, 600:] = -1
    events[3, 295:310] = 1
    events[3, 320:335] = 1
    events[4, 0] = -1
    events[5, 300:311] = 1
    events[6, 599] = -1
    events[7, 301:313] = events[7, 588:] = 1
    batch = {"probe_labels": stages, "probe_events": {"ah_event": events.view(9, 21, 30)}}
    y = clinical_targets(batch, torch.arange(9), torch.full((9,), 19), cross_modal.probe.predictor)
    assert y["stage_transition"].tolist() == [1, 1, -1, -1, 0, 0, 0, 0, 0]
    assert y["respiratory_onset"].tolist() == [1, 1, 1, -1, -1, 1, -1, 1, 0]
    assert y["respiratory_burden"].tolist() == [42, 12, 12, 25, 0, 11, -1, 24, 0]
    assert y["respiratory_duration"].tolist() == [18, 23, -1, 15, -1, 11, -1, 12, -1]


@pytest.mark.parametrize("attention", ["full", "causal"])
@pytest.mark.parametrize("source_name", ["breath", "heartbeat", "eeg_original"])
@torch.no_grad()
def test_clinical_forecast_uses_only_history_and_predicts_all_ten_tokens(cross_modal, attention, source_name):
    cross_modal.probe.predictor = replace(
        cross_modal.probe.predictor,
        context_tokens=10,
        attention=attention,
        train_targets_per_night=1,
        val_targets_per_night=1,
    )
    probe = ClinicalForecastProbe(cross_modal.probe, 0)
    teacher = Sleep2worldPretrainModel(cross_modal.model).eval()
    samples = _samples(cross_modal, lengths=(21, 21))
    night = torch.arange(2)
    target = torch.full_like(night, 20)
    names = list(teacher.tokenizer_mapping)
    source = torch.full((2, 1), names.index(source_name), dtype=torch.long)
    inputs = teacher.night_inputs(_batch(cross_modal, samples), single_channels=source)[0]
    actual = probe._features(teacher, inputs, night, target)
    visible = torch.arange(1, 11).expand(2, -1)
    hidden = teacher.encode_inputs(
        inputs[:, 1:11], visible, torch.ones_like(visible, dtype=torch.bool), 1 if attention == "causal" else None
    )
    assert torch.equal(actual[None], hidden[:, -1])
    for index, dest in enumerate(names):
        lengths = torch.full_like(night, 10)
        block = teacher.predictor(
            hidden, visible, lengths, visible + 10, lengths, target_channel=torch.full_like(night, index)
        )
        assert torch.equal(actual[dest], block.mean(1))
    for sample in samples:
        for name, tokens in sample["tokens"].items():
            start = 11 if name == source_name else 0
            tokens[start:].normal_()
    perturbed = teacher.night_inputs(_batch(cross_modal, samples), single_channels=source)[0]
    after = probe._features(teacher, perturbed, night, target)
    for key in actual:
        assert torch.equal(actual[key], after[key])


@torch.no_grad()
def test_dense_cls_clinical_forecast_reads_only_its_own_clean_history(dense_cls, monkeypatch):
    teacher = Sleep2worldPretrainModel(dense_cls.model).eval()
    probe = ClinicalForecastProbe(dense_cls.probe, 0, same_channel=True)
    batch = _short_token_batch(dense_cls)
    source = "breath"
    channel = torch.full((len(batch["length"]), 1), list(teacher.tokenizer_mapping).index(source))
    inputs = teacher.night_inputs(batch, single_channels=channel)[0]
    width = probe.cfg.window_tokens
    cutoff = 3 + width
    visible = torch.arange(3, cutoff)[None]
    length = torch.tensor([width])
    if teacher.channel_film:
        teacher.fusion.channel_film.normal_(0, 0.1)
    mask = F.one_hot(channel[0], len(teacher.tokenizer_mapping)).bool()
    hidden = teacher.encode_inputs(
        inputs[:1, 3:cutoff], visible, torch.ones_like(visible, dtype=torch.bool), channel_mask=mask
    )
    block = teacher.predictor(hidden, visible, length, visible + width, length)
    predict = Mock(wraps=teacher.predictor.forward)
    monkeypatch.setattr(teacher.predictor, "forward", predict)
    night, target = torch.tensor([0]), torch.tensor([cutoff + width - 1])
    actual = probe._features(teacher, inputs, night, target, source=source)
    predict.assert_called_once()
    assert "target_channel" not in predict.call_args.kwargs
    assert set(actual) == {None, source}
    assert torch.equal(actual[None], hidden[:, -1])
    assert torch.equal(actual[source], block.mean(1))
    for name, tokens in batch["tokens"].items():
        if name == source:
            tokens[:3].normal_()
            tokens[cutoff:].normal_()
        else:
            tokens.normal_()
    perturbed = teacher.night_inputs(batch, single_channels=channel)[0]
    after = probe._features(teacher, perturbed, night, target, source=source)
    for key in actual:
        assert torch.equal(actual[key], after[key])


def test_clinical_forecast_scores_and_images_use_frozen_training_heads(cross_modal, monkeypatch):
    cross_modal.probe.predictor = replace(cross_modal.probe.predictor, context_tokens=10, train_targets_per_night=32)
    samples = _samples(cross_modal, lengths=(32, 32, 32))
    for sample in samples:
        sample["probe_labels"] = torch.full((32,), 2)
        sample["probe_labels"][21:23] = 1
        events = torch.zeros(32, 30, dtype=torch.int8)
        events[21, :16] = 1
        sample["probe_events"] = {"ah_event": events, "arousal_coarse": events.clone()}
    batch = _batch(cross_modal, samples)
    model = Sleep2worldPretraining(SimpleNamespace(), cross_modal).eval()
    logger = Mock(spec=WandbLogger)
    model.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=2, global_step=9
    )
    logged = {}
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    model.on_train_epoch_start()
    model.shared_step(batch, 0, "train")
    probe = model.forecast_probe
    for (src, dest, task), (gram, sums) in probe.stats.items():
        assert not gram.requires_grad and not sums.requires_grad
        if task == "respiratory_duration":
            assert gram[-1, -1] == 30 and sums[0, -1] == 480
    model.on_validation_epoch_start()
    weights = {key: w.clone() for key, w in probe.weights.items()}
    batch["probe_events"]["ah_event"][:, 21, 16:20] = 1
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()
    assert not probe.stats
    assert all(torch.equal(weights[k], v) for k, v in probe.weights.items())
    for src in cross_modal.probe.input_channels:
        for method in ("copy", "to_breath", "to_heartbeat", "to_eeg_original"):
            duration = f"val_forecast_respiratory_duration_5min_{src}_"
            assert logged[duration + "windows"] == 30
            assert logged[duration + method + "_mae_seconds"] == pytest.approx(4)
            for task in ("stage_transition", "respiratory_onset"):
                prefix = f"val_forecast_{task}_5min_{src}_"
                assert logged[prefix + "eligible_nights"] == 3
                assert 0 <= logged[prefix + method + "_night_auprc"] <= 1
    keys = [c.kwargs["key"] for c in logger.log_image.call_args_list if c.kwargs["key"].startswith("val_forecast_")]
    assert keys == ["val_forecast_" + task for task in probe.tasks]


@pytest.mark.parametrize("task", ["stage_transition", "respiratory_burden"])
@torch.no_grad()
def test_clinical_predictor_only_scores_one_task_without_padding_or_unused_labels(cross_modal, monkeypatch, task):
    cross_modal.probe.teacher = None
    cross_modal.probe.predictor = replace(cross_modal.probe.predictor, context_tokens=10, tasks=[task])
    samples = _samples(cross_modal, lengths=(24, 24, 24))
    for sample in samples:
        if task == "stage_transition":
            sample["probe_labels"] = torch.arange(24) // 21
        else:
            sample["probe_events"] = {"ah_event": torch.zeros(24, 30, dtype=torch.int8)}
    model = Sleep2worldPretraining(SimpleNamespace(), cross_modal).eval()
    logger = Mock(spec=WandbLogger)
    sampler = DistributedSampler(samples, num_replicas=2, rank=1, shuffle=False)
    model.trainer = SimpleNamespace(
        val_dataloaders=SimpleNamespace(sampler=sampler),
        loggers=[logger],
        global_rank=0,
        current_epoch=0,
        global_step=1,
    )
    logged = {}
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    model.on_train_epoch_start()
    model.shared_step(_batch(cross_modal, samples), 0, "train")
    model.on_validation_epoch_start()
    model.validation_step(_batch(cross_modal, [samples[i] for i in sampler]), 0)
    model.on_validation_epoch_end()
    assert not any("val_probe_" in key for key in logged)
    assert {key[2] for key in model.forecast_probe.weights} == {task}
    for src in cross_modal.probe.input_channels:
        prefix = f"val_forecast_{task}_5min_{src}_"
        assert logged[prefix + "windows"] == 5
        if task == "stage_transition":
            assert logged[prefix + "positive_fraction"] == pytest.approx(3 / 5)
        else:
            assert logged[prefix + "to_eeg_original_mae_seconds"] == 0
    assert [c.kwargs["key"] for c in logger.log_image.call_args_list] == [f"val_forecast_{task}"]


@torch.no_grad()
def test_teacher_stage_merge_preserves_five_class_transition_targets(cross_modal):
    cross_modal.probe.teacher = TeacherProbeConfig(["stage3"])
    cross_modal.probe.predictor = replace(cross_modal.probe.predictor, context_tokens=10, tasks=["stage_transition"])
    samples = _samples(cross_modal, lengths=(20, 20))
    for sample in samples:
        sample["probe_labels"] = torch.ones(20, dtype=torch.long)
        sample["probe_labels"][10:] = 2  # N1 to N2 remains NREM in stage3.
    batch = _batch(cross_modal, samples)
    model = Sleep2worldPretraining(SimpleNamespace(), cross_modal).eval()
    model.on_train_epoch_start()
    model.shared_step(batch, 0, "train")
    for groups in model.channel_probes.values():
        assert groups[None]["stage3"].sums[:, -1].tolist() == [0, 40, 0]
    for gram, sums in model.forecast_probe.stats.values():
        assert gram[-1, -1] == sums[0, -1] == 2


@torch.no_grad()
def test_independent_event_tasks_without_staging_fit_and_render(bundle, monkeypatch):
    bundle.probe = ProbeConfig(
        teacher=TeacherProbeConfig(["arousal_coarse"], chunk_tokens=1),
        predictor=ForecastProbeConfig(10, [2], "full", 16, 16, ["ah_event"]),
    )
    plots = bundle.eval_visualizations
    plots.probe_feature_planes.enabled = False
    plots.probe_event_timeline.enabled = plots.probe_event_curves.enabled = plots.probe_forecast.enabled = True
    samples = _samples(bundle, lengths=(20, 19))
    for sample in samples:
        labels = torch.zeros(sample["length"], 30, dtype=torch.int8)
        labels[::2, 5:12] = 1
        sample["probe_events"] = {"arousal_coarse": labels, "ah_event": labels.roll(1, dims=0)}
    batch = _batch(bundle, samples)
    model = Sleep2worldPretraining(SimpleNamespace(), bundle).eval()
    logger = Mock(spec=WandbLogger)
    model.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=1
    )
    logged = {}
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    model.on_train_epoch_start()
    model.shared_step(batch, 0, "train")
    model.on_validation_epoch_start()
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()
    assert 0 <= logged["val_probe_arousal_coarse_chunk1_auprc"] <= 1
    assert 0 <= logged["val_probe_ah_event_forecast_lead2_night_auroc"] <= 1
    assert "val_probe_ah_event_auprc" not in logged
    assert not any("stage" in key or "arousal_coarse_forecast" in key for key in logged)
    assert {c.kwargs["key"] for c in logger.log_image.call_args_list} == {
        "val_probe_arousal_coarse_curves",
        "val_probe_event_timeline",
        "val_probe_forecast",
    }


def test_clinical_scoring_keeps_night_denominators_and_undefined_durations(cross_modal):
    probe = ClinicalForecastProbe(cross_modal.probe, 0)
    records = []
    for src in probe.channels:
        for values in ([1, 0], [0, 1], [0, 0]):
            record = {}
            for task in probe.tasks:
                record[task] = np.array([-1, -1] if task == "respiratory_duration" else values)
                for dest in [None, *probe.channels]:
                    record[dest, task] = np.array([0.8, 0.3])
            records.append((src, record))
    metrics = probe._score_records(records)
    prefix = "val_forecast_respiratory_onset_5min_breath_"
    assert metrics[prefix + "windows"] == 6
    assert metrics[prefix + "eligible_nights"] == 2
    assert metrics[prefix + "copy_night_auprc"] == pytest.approx(0.75)
    assert metrics[prefix + "to_heartbeat_pooled_specificity_at_90_sensitivity"] == 0
    assert np.isnan(metrics["val_forecast_respiratory_duration_5min_breath_copy_mae_seconds"])


def test_cross_modal_cnn_reuses_student_views_for_both_predictions_under_autocast(cross_modal, monkeypatch):
    cfg = replace(cross_modal, probe=None)
    cfg.model.backbone.chunk_attention = ChunkAttentionConfig(0.5, [1, 3])
    for ch in cfg.model.channels:
        ch.input_dim = 120
        ch.tokenizer = replace(
            ch.tokenizer,
            name="multiscale_cnn_pool",
            kwargs=dict(frames_per_token=120, local_dim=8, observation_tokens=6),
        )
    model = Sleep2worldPretraining(SimpleNamespace(), cfg)
    batch = _batch(cfg, _samples(cfg, available=[{"breath", "heartbeat"}] * 2))
    enc = Mock(wraps=model.model.encode_views)
    monkeypatch.setattr(model.model, "encode_views", enc)
    unused = model.model.tokenizer_mapping["eeg_original"]
    monkeypatch.setattr(unused, "forward", Mock(side_effect=AssertionError))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = model.shared_step(batch, 0, "train")
    enc.assert_called_once()
    chunks = enc.call_args.args[0]["views"]["chunk_tokens"]
    assert torch.equal(chunks[::2], chunks[1::2])
    assert loss.isfinite()
    loss.backward()
    for name in ("heartbeat", "breath"):
        grad = model.model.tokenizer_mapping[name].cnn.pool.weight.grad
        assert grad.isfinite().all() and grad.abs().sum() > 0
    for p in unused.parameters():
        assert p.grad is None


@pytest.fixture
def ten_seconds(tmp_path):
    return _small_short_token_config(tmp_path, "cross_modal")


@pytest.fixture
def cls_recipe(tmp_path):
    return _small_short_token_config(tmp_path, "cls")


@pytest.fixture(params=[10, 2])
def dense_cls(tmp_path, request):
    return _small_short_token_config(tmp_path, "dense_cls", request.param)


def _small_short_token_config(tmp_path, recipe, seconds=10):
    source = Path(__file__).resolve().parents[2] / f"configs/sleep2world/sleep2world_{recipe}_{seconds}s_pretrain.yaml"
    raw = yaml.safe_load(source.read_text())
    model = raw["model"]
    model["channels"] = model["channels"][:3]
    model["channels"][2]["input_dim"] = 240
    for ch in model["channels"]:
        ch["tokenizer"]["out_dim"] = 8
        if recipe == "cross_modal":
            ch["tokenizer"]["kwargs"]["local_dim"] = 8
    model["backbone"].update(
        hidden_size=12,
        num_hidden_layers=1,
        num_attention_heads=3,
        config_overrides={"max_position_embeddings": 120, "intermediate_size": 24},
    )
    model["projection"].update(hidden_dim=12, out_dim=6)
    model["predictor"].update(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    raw["data"].update(max_tokens=40, train_window_tokens=90)
    raw["data"]["views"].update(crop_tokens=[10, 10], crop_start_at_zero_ratio=1)
    raw["probe"]["predictor"].update(context_tokens=30, train_targets_per_night=32)
    if recipe == "cls":
        raw["data"]["views"]["channel_groups"] = {"all": [ch["name"] for ch in model["channels"]]}
        raw["loss"]["sigreg"]["num_projections"] = 16
        raw["loss"]["contrastive"].update(anchors_per_night=4, within_night_negatives=3, guard_band_tokens=1)
    elif recipe == "dense_cls":
        model["backbone"]["config_overrides"]["max_position_embeddings"] = 40 * (30 // seconds) + 1
        if seconds == 2:
            raw["data"]["train_window_tokens"] = 600
            raw["probe"]["predictor"].update(context_tokens=150, train_targets_per_night=2, val_targets_per_night=4)
    else:
        raw["loss"]["contrastive"].update(
            anchors_per_night=4, within_night_negatives=2, cross_night_negatives=3, guard_band_tokens=1
        )
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_pretrain_config(path)


def _short_token_batch(bundle):
    names = [ch.name for ch in bundle.model.channels]
    samples = _samples(bundle, lengths=(32, 31, 32))
    for sample in samples:
        length = sample["length"]
        sample["probe_labels"] = torch.arange(length) // 7
        events = torch.zeros(length, 30, dtype=torch.int8)
        events[21, 6:22] = 1
        sample["probe_events"] = {"ah_event": events, "arousal_coarse": events.roll(3, dims=0)}
    numeric = [ch.name for ch in bundle.model.channels if ch.normalization is not None]
    return collate_nights(
        samples,
        names,
        ViewGenerator(bundle.data.views, names, numeric_channels=numeric),
        deterministic=True,
        token_seconds=bundle.model.backbone.token_seconds,
    )


@torch.no_grad()
def test_dense_cls_forecast_uses_clean_history_and_matching_unmasked_teacher(dense_cls):
    dense_cls.probe = None
    dense_cls.model.backbone.chunk_attention = None
    module = Sleep2worldPretraining(SimpleNamespace(), dense_cls).eval()
    batch = _short_token_batch(dense_cls)
    views = batch["views"]
    assert (views["crop_end"] == 10).all()
    module.ema_model.embedding_projection.bias.add_(torch.arange(dense_cls.model.backbone.hidden_size))
    if module.token_seconds == 2:
        module.ema_model.fusion.channel_film.normal_(0, 0.1)
        module.model.fusion.channel_film.normal_(0, 0.1)
    calls = []
    module.model.predictor.register_forward_hook(lambda _, args, output: calls.append((args[0], output)))
    _, metrics = module.shared_step(batch, 0, "train")
    history, prediction = calls[0]
    # Encode each unmasked channel separately, including the future, only for the EMA targets.
    targets = torch.empty_like(prediction)
    for channel in views["dense_channels"][0]:
        selected = views["channel_mask"][:, channel]
        assert selected.any()
        mask = torch.zeros_like(batch["available_channel_mask"])
        mask[:, channel] = True
        single = {**batch, "available_channel_mask": mask}
        inputs = module.model.night_inputs(single)
        truncated = module.model.encode_inputs(*(x[:, :10] for x in inputs), channel_mask=mask)
        torch.testing.assert_close(history[selected], truncated[views["night"][selected]])
        teacher = module.ema_model.encode_night(single)
        targets[selected] = teacher[views["night"][selected, None], views["target_pos"][selected]]
    losses = []
    for horizon in views["target_horizon"].unique().tolist():
        if horizon:
            valid = views["target_horizon"] == horizon
            loss = F.smooth_l1_loss(prediction[valid], targets[valid], beta=dense_cls.loss.future.smooth_l1_beta)
            torch.testing.assert_close(metrics[f"train_pred_loss_h{horizon}"], loss)
            losses.append(loss)
    torch.testing.assert_close(metrics["train_future_loss"], torch.stack(losses).mean())

    for raw in batch["tokens"].values():
        raw[10 : batch["length"][0]].normal_(0, 50)
    views["dense_mask"][0].logical_not_()
    _, changed = module.shared_step(batch, 0, "train")
    assert torch.equal(prediction, calls[1][1])
    assert changed["train_future_loss"] != metrics["train_future_loss"]


def test_two_second_numeric_pair_preserves_levels_without_masks_or_rfp(tmp_path, monkeypatch):
    config = _small_short_token_config(tmp_path, "dense_cls", 2)
    config.probe = None
    heartbeat = config.model.channels[0]
    spo2 = replace(
        heartbeat,
        name="spo2",
        alias=None,
        normalization=replace(heartbeat.normalization, unit="percent", center=95, scale=5),
    )
    config.model.channels = [heartbeat, spo2]
    module = Sleep2worldPretraining(SimpleNamespace(), config).eval()
    batch = _short_token_batch(config)
    batch["tokens"]["heartbeat"][:] = torch.tensor([1.0, 0.6]).repeat(4)
    batch["tokens"]["spo2"][:] = torch.tensor([95.0, 100.0]).repeat(4)
    original = deepcopy(batch["tokens"])
    observed = {}
    for name, tokenizer in module.model.tokenizer_mapping.items():
        tokenizer.register_forward_pre_hook(lambda _, args, name=name: observed.update({name: args[0].detach()}))
    rfp = Mock(side_effect=AssertionError("Numeric input used as a waveform"))
    monkeypatch.setattr("sleep2world.sleep2world_modelling.random_feature_loss", rfp)
    assert not batch["views"]["dense_mask"].any()
    loss, metrics = module.shared_step(batch, 0, "train")
    assert metrics["train_rfp_loss"] == 0 and loss.isfinite()
    torch.testing.assert_close(observed["heartbeat"][0, 0], torch.tensor([-1 / 3, 1.0]).repeat(4))
    torch.testing.assert_close(observed["spo2"][0, 0], torch.tensor([0.0, 1.0]).repeat(4))
    torch.testing.assert_close(batch["tokens"], original)
    _, norms = module.shared_step(batch, 0, "diagnostic")
    assert not any("rfp" in k for k in norms)
    rfp.assert_not_called()


@torch.no_grad()
def test_two_second_downstream_retains_normalization_and_pools_fifteen_states(tmp_path):
    bundle = _small_short_token_config(tmp_path, "dense_cls", 2)
    config = bundle.model
    module = Sleep2worldPretraining(SimpleNamespace(), bundle).eval()
    module.ema_model.fusion.channel_film.normal_(0, 0.1)
    head = HeadConfig("classification", None, 0.0, TemporalAggConfig("mean"))
    checkpoint = {"model_config": checkpoint_model_config(config), "state_dict": module.state_dict()}
    path = tmp_path / "teacher.ckpt"
    torch.save(checkpoint, path)
    downstream = Sleep2worldDownstreamModel(
        FinetuneModelConfig(config.channels, replace(config.backbone, chunk_attention=None), head),
        output_dim=5,
        is_seq=True,
    ).eval()
    downstream.load_pretrained_backbone(path)
    raw = collate_nights(_samples(bundle, lengths=(32, 31, 32)), list(module.model.tokenizer_mapping))
    expected = module.ema_model.encode_night(_short_token_batch(bundle)).unflatten(1, (-1, 15)).mean(2)
    torch.testing.assert_close(downstream(raw), downstream.head(expected))
    checkpoint["model_config"]["channels"][0]["normalization"]["scale"] = 20
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="channels"):
        downstream.load_pretrained_backbone(path)


def test_dense_cls_backpropagates_each_configured_objective(dense_cls):
    dense_cls.probe = None
    module = Sleep2worldPretraining(SimpleNamespace(), dense_cls).eval()
    batch = _short_token_batch(dense_cls)
    module._save_gradient_batch(batch)
    _, norms = module.shared_step(module._gradient_batch, 0, "diagnostic")
    for branch in vars(dense_cls.loss):
        assert norms[f"train_grad_norm_{branch}"] > 0
        assert norms[f"train_grad_norm_backbone_{branch}"] > 0
    assert all(param.grad is None for param in module.parameters())
    module.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = module.shared_step(batch, 0, "train")
    for name in ("masked", "waveform", "alignment", "sigreg", "temporal_variance"):
        assert f"train_{name}_loss" not in metrics
    expected = sum(cfg.weight * metrics[f"train_{name}_loss"] for name, cfg in vars(dense_cls.loss).items())
    torch.testing.assert_close(loss, expected)
    loss.backward()
    model = module.model
    if module.token_seconds == 2:
        assert model.fusion.channel_film.grad.isfinite().all()
        assert model.fusion.channel_film.grad.abs().sum() > 0
    else:
        assert "train_rfp_loss" not in metrics
    for param in (
        model.proj_head.cls_token,
        model.proj_head.mask_tokens,
        model.predictor.out_proj.weight,
        model.embedding_projection.weight,
    ):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    assert all(p.grad is None for p in module.ema_model.parameters())


@torch.no_grad()
def test_dense_cls_validation_counts_unpadded_pairs_in_both_heatmap_directions(dense_cls, monkeypatch):
    dense_cls.probe = None
    module = Sleep2worldPretraining(SimpleNamespace(), dense_cls).eval()
    sampler = DistributedSampler(range(5), num_replicas=2, rank=1, shuffle=False)
    module.trainer = SimpleNamespace(
        val_dataloaders=SimpleNamespace(sampler=sampler), loggers=[], global_rank=1, current_epoch=0
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    batch = _short_token_batch(dense_cls)
    names = list(module.model.tokenizer_mapping)
    callback = pair_acc_logger.PairAccLoggerCallback(names)
    module.on_validation_epoch_start()
    outputs = module.validation_step(batch, 0)
    callback.on_validation_batch_end(module.trainer, module, outputs, batch, 0)
    module.on_validation_epoch_end()
    # Two real nights, CLS plus positions both nights have. The third night is sampler padding.
    n = 2 * (1 + int(batch["length"][:2].min()))
    correct = outputs["dense_correct"]
    assert correct.shape == (2, n)
    assert logged["val_contrastive_pairs"] == 2 * n
    torch.testing.assert_close(logged["val_contrastive_acc"], correct.double().mean())
    channels = [(names[i],) for i in batch["views"]["dense_channels"][0]]
    for side in range(2):
        for win in (True, False):
            assert callback._pair_counts[channels[side], channels[1 - side], win] == (correct[side] == win).sum()
    expected = sum(cfg.weight * logged[f"val_{name}_loss"] for name, cfg in vars(dense_cls.loss).items())
    torch.testing.assert_close(logged["val_loss"], expected)
    before = logged.copy()
    for x in batch["tokens"].values():
        x[-batch["length"][-1] :].normal_(0, 30)
    module.on_validation_epoch_start()
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    for key in ("val_future_loss", "val_contrastive_loss", "val_teacher_sigma_mean", "val_student_sigma_mean"):
        torch.testing.assert_close(before[key], logged[key])
    if module.token_seconds == 2:
        assert logged["val_rfp_loss"] > 0
        torch.testing.assert_close(before["val_rfp_loss"], logged["val_rfp_loss"])


@torch.no_grad()
def test_dense_cls_probes_log_independent_channels_and_same_channel_forecasts(dense_cls, monkeypatch):
    module = Sleep2worldPretraining(SimpleNamespace(), dense_cls).eval()
    batch = _short_token_batch(dense_cls)
    logger = Mock(spec=WandbLogger)
    module.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=9
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    module.on_train_epoch_start()
    module.shared_step(batch, 0, "train")
    module.on_validation_epoch_start()
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    images = {c.kwargs["key"] for c in logger.log_image.call_args_list}
    assert {"val_temporal_diagnostics", "val_future_prediction", "val_forecast_respiratory_onset"} <= images
    assert not {"val_cls_alignment", "val_sigreg", "val_masked_prediction", "val_waveform_reconstruction"} & images
    for source in dense_cls.probe.input_channels:
        assert f"{source}/val_probe_stage5_macro_f1" in logged
        assert f"{source}/val_probe_ah_event_chunk1_auprc" in logged
        prefix = f"val_forecast_respiratory_onset_5min_{source}_"
        scores = {key for key in logged if key.startswith(prefix) and key.endswith("_night_auprc")}
        assert scores == {prefix + "copy_night_auprc", prefix + f"to_{source}_night_auprc"}


def test_ten_second_local_waveforms_and_forecasts_cannot_read_hidden_samples(ten_seconds):
    batch = _short_token_batch(ten_seconds)
    model = Sleep2worldPretrainModel(ten_seconds.model).eval()
    views = batch["views"]
    original = list(model.local_waveforms(batch))
    changed = deepcopy(batch)
    for raw in changed["tokens"].values():
        masks = views["waveform_mask"]
        gaps = masks[torch.arange(masks.size(1)) < batch["length"][:, None]]
        raw[gaps.repeat_interleave(raw.size(1) // 10, dim=1)] += 50
    for before, after in zip(original, model.local_waveforms(changed), strict=True):
        assert torch.equal(before[1], after[1])
        assert not torch.equal(before[2], after[2])
    # The first future token shares a raw 30-second epoch with the last history token.
    crops = views["is_crop"]
    assert (views["crop_end"][crops] == 10).all()
    changed = deepcopy(batch)
    for raw in changed["tokens"].values():
        raw[10 : int(batch["length"][0])] += 50

    def predictions(data):
        hidden = model.encode_views(data)
        return (
            model.predict_views(hidden, views)[crops],
            model.predict_views(hidden.unflatten(0, (-1, 2)).flip(1).flatten(0, 1), views)[crops],
        )

    with torch.no_grad():
        for before, after in zip(predictions(batch), predictions(changed), strict=True):
            assert torch.equal(before, after)


def test_ten_second_objectives_reach_shared_cnn_and_checkpoint_pools_to_stage_epochs(ten_seconds, tmp_path):
    ten_seconds.probe = None
    module = Sleep2worldPretraining(SimpleNamespace(), ten_seconds).eval()
    batch = _short_token_batch(ten_seconds)
    module._save_gradient_batch(batch)
    _, gradients = module.shared_step(module._gradient_batch, 0, "diagnostic")
    assert not any("backbone" in key for key in gradients)
    for name in ("masked", "future", "contrastive", "waveform"):
        value = gradients[f"train_grad_norm_{name}"]
        assert torch.isfinite(value) and value > 0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, logs = module.shared_step(batch, 0, "train")
    terms = vars(ten_seconds.loss)
    torch.testing.assert_close(loss, sum(t.weight * logs[f"train_{k}_loss"] for k, t in terms.items()))
    loss.backward()
    assert all(p.grad is None for p in module.ema_model.parameters())
    for part in (module.model.encoder, module.model.predictor, module.model.waveform_heads):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in part.parameters())

    config = ten_seconds.model
    head = HeadConfig("classification", None, 0.0, TemporalAggConfig("mean"))
    checkpoint = {"model_config": checkpoint_model_config(config), "state_dict": module.state_dict()}
    path = tmp_path / "teacher.ckpt"
    torch.save(checkpoint, path)
    downstream = Sleep2worldDownstreamModel(
        FinetuneModelConfig(config.channels, replace(config.backbone, chunk_attention=None), head),
        output_dim=5,
        is_seq=True,
    ).eval()
    downstream.load_pretrained_backbone(path)
    samples = _samples(ten_seconds, lengths=(32, 31, 32))
    raw = collate_nights(samples, list(module.model.tokenizer_mapping))
    expected = module.ema_model.encode_night(batch).unflatten(1, (-1, 3)).mean(2)
    torch.testing.assert_close(downstream(raw), downstream.head(expected))


@torch.no_grad()
def test_ten_second_validation_reports_aligned_probes_horizons_and_waveforms(ten_seconds, monkeypatch):
    module = Sleep2worldPretraining(SimpleNamespace(), ten_seconds).eval()
    batch = _short_token_batch(ten_seconds)
    logger = Mock(spec=WandbLogger)
    module.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=9
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    module.on_train_epoch_start()
    module.shared_step(batch, 0, "train")
    module.on_validation_epoch_start()
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    for channel, groups in module.channel_probes.items():
        index = list(module.model.tokenizer_mapping).index(channel)
        inputs = module.ema_model.night_inputs(batch, single_channels=torch.full((3, 1), index))
        for chunk, group in groups.items():
            features = module.ema_model.encode_inputs(*inputs, chunk_tokens=chunk)
            expected = StageProbe("stage5", feature_planes=False)
            expected.reset("cpu", features.size(-1))
            expected.accumulate(features.unflatten(1, (-1, 3)).mean(2), batch["probe_labels"])
            torch.testing.assert_close(group["stage5"].gram, expected.gram)
            for task in ("ah_event", "arousal_coarse"):
                assert group[task].scored_tokens == batch["length"].sum()
        for dest in module.channel_probes:
            assert logged[f"val_forecast_respiratory_duration_5min_{channel}_to_{dest}_mae_seconds"] < 1e-5
    images = {c.kwargs["key"] for c in logger.log_image.call_args_list}
    assert {"val_waveform_reconstruction", "val_waveform_zoom", "val_waveform_metrics"} <= images
    assert "breath/val_probe_event_timeline" in images and "val_forecast_respiratory_onset" in images
    losses = torch.stack([logged[f"val_pred_loss_h{k}"] for k in module.horizons])
    torch.testing.assert_close(logged["val_future_loss"], losses[losses.isfinite()].mean())
    weighted = sum(t.weight * logged[f"val_{k}_loss"] for k, t in vars(ten_seconds.loss).items())
    torch.testing.assert_close(logged["val_loss"], weighted)


@torch.no_grad()
def test_ten_second_validation_ignores_distributed_padding_in_losses_and_teacher_scale(ten_seconds, monkeypatch):
    ten_seconds.probe = None
    ten_seconds.eval_visualizations.probe_event_timeline.enabled = False
    batch = _short_token_batch(ten_seconds)
    module = Sleep2worldPretraining(SimpleNamespace(), ten_seconds).eval()
    sampler = DistributedSampler(range(5), num_replicas=2, rank=1, shuffle=False)
    module.trainer = SimpleNamespace(
        val_dataloaders=SimpleNamespace(sampler=sampler), loggers=[], global_rank=1, current_epoch=0
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))

    def validate():
        module.on_validation_epoch_start()
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
        real = batch["views"]["night"] < 2
        expected = (batch["views"]["target_horizon"][real] > 0).sum()
        assert module._val_horizon_totals[:, -1].sum() == expected
        return {k: logged[k] for k in ("val_loss", "val_future_loss", "val_waveform_loss", "val_teacher_sigma_mean")}

    expected = validate()
    for raw in batch["tokens"].values():
        raw[-batch["length"][-1] :] = 0
    torch.testing.assert_close(validate(), expected)


@pytest.mark.parametrize(
    "recipe,expected",
    [
        ("cls", [1, 10, 20, 30, 40, 50, 60, 250, 500]),
        ("dense_cls", [1, 10, 20, 30, 40, 50, 60, 250, 500]),
        ("cross_modal", [1, 250, 500]),
    ],
)
def test_gradient_diagnostics_run_once_per_scheduled_optimizer_step(tmp_path, monkeypatch, recipe, expected):
    module = Sleep2worldPretraining(SimpleNamespace(), _small_short_token_config(tmp_path, recipe))
    module.trainer = SimpleNamespace(global_step=0)
    module._gradient_batch = {}
    observed = []
    monkeypatch.setattr(module.model_averager, "on_train_batch_end", Mock())
    monkeypatch.setattr(module, "_log_gradient_diagnostics", lambda: observed.append(module.global_step))
    for i, step in enumerate([0, 1, 1, 2, 9, 10, 10, 20, 30, 40, 50, 60, 61, 70, 100, 249, 250, 250, 500]):
        module.trainer.global_step = step
        module.on_train_batch_end(None, {}, i)
    assert observed == expected


def test_cls_losses_reach_the_encoder_without_teacher_or_infonce(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.loss.contrastive = None
    cls_recipe.eval_visualizations.contrastive_heatmap.enabled = False
    # Force the hinge active even on the tiny random encoder.
    cls_recipe.loss.temporal_variance.gamma = 2.0
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe)
    batch = _short_token_batch(cls_recipe)
    monkeypatch.setattr("sleep2world.sleep2world_modelling.sample_contrastive_pairs", Mock(side_effect=AssertionError))
    module._save_gradient_batch(batch)
    # Rank zero runs this check alone. It cannot wait for the other ranks.
    monkeypatch.setattr("sleep2world.sleep2world_modelling.is_torch_distributed_ready", lambda: True)
    _, norms = module.shared_step(module._gradient_batch, 0, "diagnostic")
    monkeypatch.setattr("sleep2world.sleep2world_modelling.is_torch_distributed_ready", lambda: False)
    terms = {k: v for k, v in vars(cls_recipe.loss).items() if v is not None}
    for name in terms:
        norm = norms[f"train_grad_norm_{name}"]
        assert norm.isfinite() and norm > 0
        backbone = norms[f"train_grad_norm_backbone_{name}"]
        assert backbone.isfinite() and backbone > 0
    assert "train_grad_norm_backbone_contrastive" not in norms
    assert -1 <= norms["train_grad_cosine_backbone_alignment_sigreg"] <= 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, logged = module.shared_step(batch, 0, "train")
    assert "train_contrastive_loss" not in logged and "train_contrastive_acc" not in logged
    torch.testing.assert_close(loss, sum(cfg.weight * logged[f"train_{name}_loss"] for name, cfg in terms.items()))
    loss.backward()
    for param in (module.model.proj_head.query, module.model.fusion.channel_film):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    for part in (module.model.encoder, module.model.waveform_heads, module.model.predictor):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0 for p in part.parameters())
    assert all(p.grad is None for p in module.ema_model.parameters())


def test_cls_token_infonce_reaches_encoder_without_changing_prediction_or_cls_losses(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.loss.temporal_variance.gamma = 2.0
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    batch = _short_token_batch(cls_recipe)
    views = batch["views"]
    views["channel_mask"][:, 0] = ~views["is_crop"]
    views["channel_mask"][:, 1:] = views["is_crop"][:, None]
    cfg = cls_recipe.loss.contrastive
    objective = []

    def capture(states, sample, temperature):
        loss, accuracy = token_info_nce(states, sample, temperature)
        objective.append(loss)
        return loss, accuracy

    monkeypatch.setattr("sleep2world.sleep2world_modelling.token_info_nce", capture)
    module._save_gradient_batch(batch)
    saved = module.model.encoder.embeddings.layer_norm.weight
    saved.grad = torch.ones_like(saved)
    _, norms = module.shared_step(module._gradient_batch, 0, "diagnostic")
    assert torch.equal(saved.grad, torch.ones_like(saved))
    saved.grad = None
    assert all(p.grad is None for p in module.parameters())
    assert norms["train_grad_norm_contrastive"].isfinite() and norms["train_grad_norm_contrastive"] > 0
    params = [p for p in module.model.encoder.parameters() if p.requires_grad]
    grads = torch.autograd.grad(cfg.weight * objective.pop(), params, allow_unused=True)
    expected = torch.cat([g.flatten() for g in grads if g is not None]).norm()
    assert expected > 0
    torch.testing.assert_close(norms["train_grad_norm_backbone_contrastive"], expected)
    angles = [v for k, v in norms.items() if k.startswith("train_grad_cosine_backbone_")]
    assert len(angles) == 21 and all(-1 <= value <= 1 for value in angles)
    assert "train_grad_cosine_backbone_temporal_variance_contrastive" in norms
    encode = Mock(wraps=module.model.encode_views)
    monkeypatch.setattr(module.model, "encode_views", encode)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.manual_seed(14)
        loss, logs = module.shared_step(batch, 0, "train")
        encode.assert_called_once()
        cls_recipe.loss.contrastive = None
        torch.manual_seed(14)
        old, baseline = module.shared_step(batch, 0, "train")
    for key, value in baseline.items():
        if key != "train_loss":
            torch.testing.assert_close(logs[key], value, equal_nan=True)
    assert logs["train_contrastive_pairs"] == 3 * cfg.anchors_per_night
    assert logs["train_contrastive_loss"] > 0
    torch.testing.assert_close(loss - old, cfg.weight * logs["train_contrastive_loss"])
    (infonce,) = objective
    infonce.backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in module.model.encoder.parameters())
    for part in (module.model.proj_head, module.model.predictor):
        assert all(p.grad is None for p in part.parameters())
    assert all(p.grad is None for p in module.ema_model.parameters())


@torch.no_grad()
def test_cls_infonce_validation_uses_real_pairs_and_counts_them_across_batches(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.eval_visualizations.probe_event_timeline.enabled = False
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    module.trainer = SimpleNamespace(val_dataloaders=None, loggers=[], global_rank=0, current_epoch=0)
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    observed = []

    def record(states, sample, temperature, **kwargs):
        values = token_info_nce(states, sample, temperature, **kwargs)
        observed.append((values[0].item(), sample.anchor_view.numel()))
        return values

    monkeypatch.setattr("sleep2world.sleep2world_modelling.token_info_nce", record)
    module.on_validation_epoch_start()
    wins, pairs = 0, 0
    for index, eligible in enumerate((0, 1, 3)):
        batch = _short_token_batch(cls_recipe)
        views = batch["views"]
        active = views["is_crop"] & (views["night"] < eligible)
        views["channel_mask"][:, 0] = ~active
        views["channel_mask"][:, 1:] = active[:, None]
        result = module.validation_step(batch, index)
        assert result["correct"].numel() == eligible * cls_recipe.loss.contrastive.anchors_per_night
        assert (views["night"][result["anchor_view"]] < eligible).all()
        wins += result["correct"].sum()
        pairs += result["correct"].numel()
    module.on_validation_epoch_end()
    assert logged["val_contrastive_pairs"] == pairs
    torch.testing.assert_close(logged["val_contrastive_acc"], wins.double() / pairs)
    assert logged["val_contrastive_loss"] > 0
    assert logged["val_contrastive_loss"].item() == pytest.approx(sum(loss * n for loss, n in observed) / pairs)
    expected = sum(cfg.weight * logged[f"val_{name}_loss"] for name, cfg in vars(cls_recipe.loss).items())
    torch.testing.assert_close(logged["val_loss"], expected)


def test_temporal_variance_only_updates_visible_student_long_view_positions(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.loss.contrastive = None
    cls_recipe.eval_visualizations.contrastive_heatmap.enabled = False
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    batch = _short_token_batch(cls_recipe)
    views = batch["views"]
    hidden = module.model.encode_views(batch).detach().requires_grad_()
    monkeypatch.setattr(module.model, "encode_views", lambda batch: hidden)
    cls_recipe.loss.temporal_variance.gamma = 2
    torch.manual_seed(7)
    loss, metrics = module.shared_step(batch, 0, "train")
    cls_recipe.loss.temporal_variance = None
    torch.manual_seed(7)
    baseline, original = module.shared_step(batch, 0, "train")
    assert "train_temporal_variance_loss" not in original
    long = ~views["is_crop"]
    std = torch.stack(
        [row[:n].std(0, unbiased=False) for row, n in zip(hidden[long], views["visible_len"][long], strict=True)]
    )
    expected = (2 - (std.square() + 1e-8).sqrt()).relu().mean()
    torch.testing.assert_close(metrics["train_student_sigma_mean"], std.mean())
    torch.testing.assert_close(loss - baseline, 0.1 * expected)
    (grad,) = torch.autograd.grad(loss - baseline, hidden)
    real = long[:, None] & (torch.arange(hidden.size(1)) < views["visible_len"][:, None])
    assert not grad[~real].any() and grad[real].norm() > 0
    torch.testing.assert_close(grad, torch.autograd.grad(0.1 * expected, hidden)[0])


@torch.no_grad()
def test_cls_probes_and_objective_images_use_matching_validation_examples(cls_recipe, monkeypatch):
    cls_recipe.loss.contrastive = None
    cls_recipe.eval_visualizations.contrastive_heatmap.enabled = False
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    batch = _short_token_batch(cls_recipe)
    logger = Mock(spec=WandbLogger)
    module.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=9
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    module.on_train_epoch_start()
    module.shared_step(batch, 0, "train")
    module.on_validation_epoch_start()
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    images = {c.kwargs["key"] for c in logger.log_image.call_args_list}
    assert {
        "val_cls_alignment",
        "val_sigreg",
        "val_temporal_diagnostics",
        "val_masked_prediction",
        "val_future_prediction",
        "val_waveform_reconstruction",
        "val_waveform_zoom",
        "val_waveform_metrics",
        "val_forecast_respiratory_onset",
        "breath/val_probe_event_timeline",
    } <= images
    for source in ("breath", "heartbeat", "eeg_original"):
        assert f"{source}/val_probe_stage5_macro_f1" in logged
        assert f"{source}/val_probe_ah_event_chunk1_auprc" in logged
        key = f"val_forecast_respiratory_onset_5min_{source}_"
        assert key + "to_fused_night_auprc" in logged and key + "copy_night_auprc" in logged
        assert key + "to_breath_night_auprc" not in logged
    assert logged["val_cls_pairs"] == 3
    for role in ("student", "teacher"):
        assert logged[f"val_{role}_sigma_mean"] > 0
        assert logged[f"val_temporal_{role}_effective_rank"] >= 1
        assert f"val_temporal_{role}_centered_cosine_300s" in logged
        assert f"val_temporal_{role}_raw_cosine_1800s" not in logged
    assert "val_contrastive_loss" not in logged
    pooled, _ = module.model.encode_local_views(batch, module.cls_window)
    var, mean = torch.var_mean(pooled, dim=0, unbiased=False)
    projected = module.model.proj_head((pooled - mean) / (var + 1e-5).sqrt())
    torch.testing.assert_close(logged["val_alignment_loss"], F.mse_loss(projected[:, 0], projected[:, 1]) / 4)
    expected = sum(cfg.weight * logged[f"val_{name}_loss"] for name, cfg in vars(cls_recipe.loss).items() if cfg)
    torch.testing.assert_close(logged["val_loss"], expected)
    assert expected.isfinite()
    for future, (prediction, target, positions) in module._prediction_examples.items():
        assert len(positions) and prediction.isfinite().all() and target.isfinite().all()
        if future:
            assert len(positions) in module.horizons and (positions.diff() == 1).all()


@torch.no_grad()
def test_cls_validation_without_temporal_options_still_logs_diagnostics_with_five_losses(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.loss.temporal_variance = None
    cls_recipe.loss.contrastive = None
    cls_recipe.eval_visualizations.contrastive_heatmap.enabled = False
    cls_recipe.eval_visualizations.temporal_diagnostics.enabled = False
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    logger = Mock(spec=WandbLogger)
    module.trainer = SimpleNamespace(
        val_dataloaders=None, loggers=[logger], global_rank=0, current_epoch=0, global_step=0
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    module.on_validation_epoch_start()
    module.validation_step(_short_token_batch(cls_recipe), 0)
    module.on_validation_epoch_end()
    assert "val_temporal_variance_loss" not in logged
    assert "val_temporal_student_effective_rank" in logged
    assert "val_temporal_diagnostics" not in {call.kwargs["key"] for call in logger.log_image.call_args_list}
    names = ("alignment", "sigreg", "masked", "future", "waveform")
    expected = sum(getattr(cls_recipe.loss, name).weight * logged[f"val_{name}_loss"] for name in names)
    torch.testing.assert_close(logged["val_loss"], expected)


@torch.no_grad()
def test_cls_validation_removes_padding_and_uses_raw_temporal_residuals(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.eval_visualizations.probe_event_timeline.enabled = False
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    sampler = DistributedSampler(range(5), num_replicas=2, rank=1, shuffle=False)
    module.trainer = SimpleNamespace(
        val_dataloaders=SimpleNamespace(sampler=sampler), loggers=[], global_rank=1, current_epoch=0
    )
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    batch = _short_token_batch(cls_recipe)
    views = batch["views"]

    def validate():
        module.on_validation_epoch_start()
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
        assert logged["val_cls_pairs"] == 2
        assert module._component_totals[-1] == views["target_len"][(views["night"] < 2) & ~views["is_crop"]].sum()
        return {k: logged[f"val_{k}_loss"] for k in vars(cls_recipe.loss)} | {
            k: v for k, v in logged.items() if k.startswith("val_temporal_") or k.endswith("_sigma_mean")
        }

    before = validate()
    for x in batch["tokens"].values():
        x[-batch["length"][-1] :].normal_(0, 30)
    module.prediction_cfg.sigma_floor = 1000
    after = validate()
    torch.testing.assert_close(before, after)
    assert logged["val_teacher_sigma_floor_frac"] == 1
    h = views["target_horizon"]
    mean = torch.stack(
        [logged[f"val_pred_loss_h{k}"] for k in module.horizons if (h[views["night"] < 2] == k).any()]
    ).mean()
    torch.testing.assert_close(after["future"], mean)


@torch.no_grad()
def test_cls_epoch_uses_paired_nights_across_batches_and_handles_single_channel_nights(cls_recipe, monkeypatch):
    cls_recipe.probe = None
    cls_recipe.eval_visualizations.probe_event_timeline.enabled = False
    module = Sleep2worldPretraining(SimpleNamespace(), cls_recipe).eval()
    names = list(module.model.tokenizer_mapping)
    samples = _samples(cls_recipe, lengths=(32, 30, 31), available=[names[:1], names[1:], names[:2]])
    logged = {}
    monkeypatch.setattr(module, "log_dict", lambda values, **kwargs: logged.update(values))
    module.on_validation_epoch_start()
    pairs = []
    for index, sample in enumerate(samples):
        batch = collate_nights([sample], names, ViewGenerator(cls_recipe.data.views, names), deterministic=True)
        module.validation_step(batch, index)
        if index:
            pairs.append(module.model.encode_local_views(batch, module.cls_window)[0])
    module.on_validation_epoch_end()
    assert logged["val_cls_pairs"] == 2
    expected, _, _ = module._cls_objectives(torch.cat(pairs), training=False)
    for term, value in expected.items():
        assert value > 0
        torch.testing.assert_close(logged[f"val_{term}_loss"], value)
