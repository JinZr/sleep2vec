from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from pytorch_lightning.loggers import WandbLogger
import torch
import yaml

from sleep2world.checkpoints import load_pretrained_encoder_state_dict
from sleep2world.codebook import load_frozen_encoder
from sleep2world.config import FinetuneModelConfig, load_pretrain_config
from sleep2world.data.collate import collate_nights
from sleep2world.data.views import ViewGenerator
from sleep2world.hierarchy_diagnostics import single_channel_alignment
from sleep2world.losses import hierarchical_prediction_losses, token_info_nce, waveform_loss, waveform_target
from sleep2world.sleep2world_modelling import Sleep2worldPretraining


@pytest.fixture
def example(tmp_path, monkeypatch, request):
    slots = getattr(request, "param", 2)
    recipe = "hierarchical_single_slot" if slots == 1 else "hierarchical"
    source = Path(__file__).resolve().parents[2] / f"configs/sleep2world/sleep2world_{recipe}_pretrain.yaml"
    raw = yaml.safe_load(source.read_text())
    cfg = raw["model"]
    cfg["channels"] = cfg["channels"][: 4 if slots == 1 else 3]
    for i, ch in enumerate(cfg["channels"]):
        ch.update(input_dim=12 * (i + 1), tokenizer={"name": "multiscale_cnn", "out_dim": 16 // slots})
    cfg["backbone"].update(hidden_size=16, num_attention_heads=4, num_hidden_layers=1)
    cfg["backbone"]["hierarchy"].update(num_slots=slots, frames_per_token=12, observation_tokens=3, local_dim=4)
    if slots == 1:
        cfg["backbone"]["config_overrides"]["intermediate_size"] = 32
    cfg["projection"].update(hidden_dim=12, out_dim=6)
    cfg["predictor"].update(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    raw["loss"]["alignment"].update(
        anchors_per_night=6, within_night_negatives=3, cross_night_negatives=3, guard_band_tokens=1
    )
    raw["data"]["views"].update(
        hidden_block_tokens=[1, 2],
        local_tokens=4,
        local_mask_frames=[1, 3],
        context_tokens=[6, 8],
        future_tokens=[2, 4, 6],
        channel_groups={"pair": ["breath", "heartbeat"], "all": [c["name"] for c in cfg["channels"]]},
    )
    raw["probe"]["predictor"].update(context_tokens=6, lead_tokens=[1, 2, 4, 6], val_targets_per_night=10)
    path = tmp_path / "synthetic.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_pretrain_config(path)
    logger = Mock(spec=WandbLogger)
    logged = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        module = Sleep2worldPretraining(SimpleNamespace(), config)
        module.trainer = SimpleNamespace(
            val_dataloaders=None,
            loggers=[logger],
            global_rank=0,
            global_step=0,
            current_epoch=0,
            estimated_stepping_batches=1000,
        )
        monkeypatch.setattr(module, "log_dict", lambda entries, **kwargs: logged.update(entries))
        names = [c.name for c in config.model.channels]
        samples = []
        for i, n in enumerate([23, 20, 25]):
            event = torch.zeros(n, 30, dtype=torch.int8)
            event[i::3, :5] = 1
            samples.append(
                {
                    "id": str(i),
                    "length": n,
                    "probe_labels": torch.arange(n) % 5,
                    "probe_events": {"ah_event": event, "arousal_coarse": event.roll(1, dims=0)},
                    "tokens": {
                        c.name: torch.randn(n, c.input_dim)
                        for c in config.model.channels
                        if slots == 1 or i != 1 or c.name != "eeg_original"
                    },
                }
            )
        batch = collate_nights(samples, names, ViewGenerator(config.data.views, names), deterministic=True)
        module.on_train_epoch_start()
        yield module, batch, logged, logger


@pytest.mark.parametrize("example", [1], indirect=True)
@pytest.mark.parametrize("with_chunks", [True, False])
def test_alignment_recomputation_keeps_all_history_gradients(example, with_chunks):
    module, batch, _, _ = example
    model = module.model.eval()
    views = batch["views"]
    # Repeat these three real histories to cross the recomputation boundary with a short final group.
    views["alignment_channel_mask"] = views["alignment_channel_mask"].repeat(2, 1, 1)
    for key in ("night", "visible_len", "view_type"):
        views[key] = views[key].repeat(2)
    views["visible_pos"] = views["visible_pos"].repeat(2, 1)
    if with_chunks:
        views["chunk_tokens"] = torch.arange(len(views["night"])) % 4 + 1
    split = model.encode_alignment_history(batch)
    with torch.no_grad():
        whole = model.encode_alignment_history(batch)
    torch.testing.assert_close(split, whole)
    rows = views["view_type"] >= 2
    lengths = views["visible_len"][rows]
    positions = views["visible_pos"][rows, : lengths.max()]
    valid = torch.arange(positions.size(1)) < lengths[:, None]
    inputs, *_ = model._hierarchical_inputs(
        batch, views["night"][rows], positions, valid, views["alignment_channel_mask"].flatten(0, 1)
    )
    chunks = views["chunk_tokens"][rows] if with_chunks else None
    reference = model.encode_inputs(inputs, positions, valid, chunks)[valid]
    direction = torch.randn_like(reference)
    weights = (model.embedding_projection.weight, model.encoder.encoder.layer[0].attention.self_attention.value.weight)
    expected = torch.autograd.grad(reference, weights, direction)
    actual = torch.autograd.grad(split, weights, direction)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("example", [1], indirect=True)
def test_mixed_alignment_routes_gradients_without_replacing_prediction_channels(example):
    module, batch, _, _ = example
    module.eval()
    model = module.model
    views = batch["views"]
    pairs = torch.tensor(
        [[[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 1, 0], [1, 1, 0, 1]], [[1, 0, 1, 0], [0, 1, 0, 1]]],
        dtype=torch.bool,
    )
    views["alignment_channel_mask"] = pairs
    module._save_gradient_batch(batch)
    assert torch.equal(module._gradient_batch["views"]["alignment_channel_mask"], pairs[:2])
    with (
        patch.object(model.proj_head, "forward", wraps=model.proj_head.forward) as project,
        patch.object(model, "predict_views", wraps=model.predict_views) as predict,
        patch("sleep2world.sleep2world_modelling.token_info_nce", wraps=token_info_nce) as nce,
    ):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, metrics = module.shared_step(batch, 0, "train")
    project.assert_called_once()
    features = project.call_args.args[0]
    hidden, used = predict.call_args.args
    assert torch.equal(used["channel_mask"], views["channel_mask"])
    assert torch.equal(used["channel_mask"][3::4], torch.tensor([[True, True, False, False]]).expand(3, -1))
    histories = used["view_type"] >= 2
    changed = used["channel_mask"].clone()
    changed[histories] = pairs.flatten(0, 1)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        reference = model.encode_views({**batch, "views": {**used, "channel_mask": changed}})
        real = torch.arange(hidden.size(1)) < used["visible_len"][:, None]
        torch.testing.assert_close(features, reference[histories[:, None] & real])
    alignment, _ = token_info_nce(*nce.call_args.args)
    torch.testing.assert_close(metrics["train_contrastive_loss"], alignment)
    grad, prediction_grad = torch.autograd.grad(alignment, (features, hidden), allow_unused=True, retain_graph=True)
    assert prediction_grad is None
    for row in grad.split(used["visible_len"][histories].tolist()):
        assert row.abs().sum() > 0
    alignment.backward()
    for tokenizer in model.tokenizer_mapping.values():
        assert tokenizer.frame_projection.weight.grad.abs().sum() > 0


@torch.no_grad()
def test_single_channel_alignment_uses_real_nights_and_only_target_channel_negatives(example):
    module, batch, _, _ = example
    module.eval()
    cfg = replace(module.loss_config.alignment, anchors_per_night=100)
    rng = torch.get_rng_state()
    stats = {k: v.clone() for k, v in module.model.proj_head.named_buffers()}
    with (
        patch.object(module.model, "encode_views", wraps=module.model.encode_views) as encode,
        patch("sleep2world.hierarchy_diagnostics.token_info_nce", wraps=token_info_nce) as nce,
    ):
        wins, counts = single_channel_alignment(module.model, batch, 2, cfg, 13)
    # The third row simulates DDP padding. The second night has no EEG.
    isolated = encode.call_args.args[0]["views"]
    assert "chunk_tokens" not in isolated
    assert (isolated["channel_mask"].sum(1) == 1).all()
    assert isolated["night"].tolist() == [0, 0, 0, 1, 1]
    lengths = batch["views"]["visible_len"][2::4]
    assert torch.equal(isolated["visible_len"], lengths[isolated["night"]])
    assert torch.equal(
        isolated["visible_pos"], batch["views"]["visible_pos"][2::4, : lengths[:2].max()][isolated["night"]]
    )
    first, both = int(lengths[0]), int(lengths[:2].sum())
    assert counts.tolist() == [[0, both, first], [both, 0, first], [first, first, 0]]
    for call in nce.call_args_list:
        sample = call.args[1]
        valid = sample.negative_valid
        assert ((sample.negative_view % 2 == sample.positive_view[:, None] % 2) | ~valid).all()
        assert (sample.positive_slot == sample.anchor_slot).all()
        assert (sample.positive_view // 2 == sample.anchor_view // 2).all()
    assert torch.equal(torch.get_rng_state(), rng)
    for k, v in module.model.proj_head.named_buffers():
        assert torch.equal(v, stats[k])
    changed = deepcopy(batch)
    changed["tokens"]["eeg_original"].normal_()
    again = single_channel_alignment(module.model, changed, 2, cfg, 13)
    assert again[0, 0, 1] == wins[0, 1] and again[0, 1, 0] == wins[1, 0]
    short = replace(cfg, guard_band_tokens=1000)
    assert not single_channel_alignment(module.model, batch, 1, short, 13).any()
    assert not single_channel_alignment(module.model, batch, 0, cfg, 13).any()


@pytest.mark.parametrize("example", [1], indirect=True)
@torch.no_grad()
def test_mixed_validation_keeps_fused_reference_and_isolated_plot_independent(example, monkeypatch):
    module, batch, logged, logger = example
    module.eval()
    module.plot_waveforms = module.plot_hierarchy = module.event_timeline = False
    module.channel_probes.clear()
    module.forecast_probe = None
    module.on_validation_epoch_start()
    module._val_sampler = SimpleNamespace(rank=1, dataset=range(5), num_replicas=2)
    with patch("sleep2world.sleep2world_modelling.token_info_nce", wraps=token_info_nce) as nce:
        original = module.validation_step(batch, 0)
    for call in nce.call_args_list:
        sample = call.args[1]
        assert (batch["views"]["night"][sample.negative_view[sample.negative_valid]] < 2).all()
    counts = module._channel_pairs[1]
    assert (counts + counts.T)[~torch.eye(4, dtype=torch.bool)].eq(12).all()
    assert module._alignment_counts[1].sum() == 12
    local_wins, local_count = module._channel_pairs[:, 0, 1].tolist()

    def reduce(value):
        if value is module._channel_pairs:
            value[:, 0, 1] += torch.tensor([1, 3])

    monkeypatch.setattr("sleep2world.sleep2world_modelling.is_torch_distributed_ready", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    module.on_validation_epoch_end()
    assert logged["val_single_channel_acc/heartbeat__breath"].item() == pytest.approx(
        (local_wins + 1) / (local_count + 3)
    )
    logger.log_image.assert_called_once()
    assert logger.log_image.call_args.kwargs["key"] == "val_single_channel_acc_matrix"
    mixed_loss = logged["val_loss"]
    module.plot_single_channels = False
    module.on_validation_epoch_start()
    module._val_sampler = SimpleNamespace(rank=1, dataset=range(5), num_replicas=2)
    without_plot = module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    assert torch.equal(logged["val_loss"], mixed_loss)
    module.mixed_alignment = False
    module.on_validation_epoch_start()
    module._val_sampler = SimpleNamespace(rank=1, dataset=range(5), num_replicas=2)
    fused = module.validation_step(batch, 0)
    for key in ("anchor_view", "positive_view", "correct"):
        assert torch.equal(original[key], without_plot[key])
        assert torch.equal(original[key], fused[key])


def test_disjoint_future_bands_contribute_equally_and_ignore_padding():
    prediction = torch.tensor([[[1.0], [2.0], [3.0], [3.0], [3.0], [999.0]]], requires_grad=True)
    state, future = hierarchical_prediction_losses(
        prediction,
        torch.zeros_like(prediction),
        torch.ones(1, 1, 1),
        torch.tensor([[True] * 5 + [False]]),
        1.0,
        torch.tensor([[0, 1, 4, 4, 4, 0]]),
        [1, 4, 6],
    )
    assert state.item() == 0.5
    assert future.item() == (1.5 + 2.5) / 2
    (state + future).backward()
    torch.testing.assert_close(prediction.grad.flatten(), torch.tensor([1.0, 0.5, 1 / 6, 1 / 6, 1 / 6, 0.0]))


def test_alignment_projects_only_encoded_history_tokens_and_trains_temporal_attention(example):
    module, batch, _, _ = example
    model = module.model
    with (
        patch.object(model, "predict_views", wraps=model.predict_views) as predict,
        patch.object(model.proj_head, "forward", wraps=model.proj_head.forward) as project,
        patch("sleep2world.sleep2world_modelling.token_info_nce", wraps=token_info_nce) as nce,
    ):
        module.shared_step(batch, 0, "train")
    hidden, views = predict.call_args.args
    histories = views["view_type"] >= 2
    visible = torch.arange(hidden.size(1)) < views["visible_len"][:, None]
    project.assert_called_once()
    assert torch.equal(project.call_args.args[0], hidden[histories[:, None] & visible])

    _, sample, _ = nce.call_args.args
    assert histories[sample.negative_view[sample.negative_valid]].all()
    alignment, _ = token_info_nce(*nce.call_args.args)
    weight = model.encoder.layers[0].temporal.attention.self_attention.value.weight
    hidden_grad, weight_grad = torch.autograd.grad(alignment, (hidden, weight))
    assert not hidden_grad[~histories].any()
    for kind in (2, 3):
        assert hidden_grad[views["view_type"] == kind].abs().sum() > 0
    assert weight_grad.abs().sum() > 0


@pytest.mark.parametrize("example", [2, 1], indirect=True)
def test_joint_losses_gradient_diagnostic_and_wandb(example):
    module, batch, logged, logger = example
    loss = module.training_step(batch, 0)
    terms = ["local", "observation", "contrastive", "state", "future"]
    weights = [0.25, 0.25, 0.1, 1.0, 1.0]
    if module.hierarchy.num_slots == 1:
        terms.append("waveform")
        weights.append(0.05)
    components = torch.stack([logged[f"train_{term}_loss"] for term in terms])
    assert (components > 0).all()
    torch.testing.assert_close(loss, components @ torch.tensor(weights))
    loss.backward()
    for name in ("tokenizer_mapping", "fusion", "encoder", "local_head", "observation_head", "proj_head", "predictor"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(module.model, name).parameters())
    assert all(p.grad is None for p in module.ema_model.parameters())
    if module.hierarchy.num_slots == 1:
        for name in ("breath", "heartbeat"):
            assert module.model.waveform_heads[name].weight.grad.abs().sum() > 0
        assert module.model.waveform_heads["eeg_original"].weight.grad is None

    before = {name: p.grad.clone() for name, p in module.model.named_parameters() if p.grad is not None}
    bn = {name: x.clone() for name, x in module.model.proj_head.named_buffers()}
    probe_stats = module.channel_probes[""][None]["stage5"].gram.clone()
    rng = torch.get_rng_state()
    for step in (249, 250, 250):
        module.trainer.global_step = step
        module.on_train_batch_end(None, batch, 0)
    assert module.model.training and torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(probe_stats, module.channel_probes[""][None]["stage5"].gram)
    for name, buf in module.model.proj_head.named_buffers():
        assert torch.equal(bn[name], buf)
    for name, p in module.model.named_parameters():
        if name in before:
            assert torch.equal(p.grad, before[name])
    logger.log_metrics.assert_called_once()
    gradients = logger.log_metrics.call_args.args[0]
    for name in ("local", "observation", "alignment", "state", "future"):
        assert gradients[f"train_grad_norm_{name}"] > 0
    assert -1 <= gradients["train_grad_cosine_state_future"] <= 1

    module.eval()
    with torch.no_grad():
        module.on_validation_epoch_start()
        pairs = module.validation_step(batch, 0)
        module.on_validation_epoch_end()
    types = batch["views"]["view_type"]
    assert pairs["correct"].numel() > 0
    assert (types[pairs["anchor_view"]] + types[pairs["positive_view"]] == 5).all()
    assert set(types[pairs["anchor_view"]].tolist()) == {2, 3}
    assert all(logged[f"val_{term}_loss"] > 0 for term in terms)
    assert logged["val_loss"].item() == pytest.approx(
        sum(logged[f"val_{term}_loss"] * weight for term, weight in zip(terms, weights, strict=True)).item()
    )
    for suffix in ("", "_chunk1"):
        assert 0 <= logged[f"val_probe_stage5{suffix}_macro_f1"] <= 1
        assert 0 <= logged[f"val_probe_arousal_coarse{suffix}_auprc"] <= 1
        assert 0 <= logged[f"val_probe_ah_event{suffix}_auroc"] <= 1
    for method in ("offline_matched", "copy_lead2", "forecast_lead2"):
        assert 0 <= logged[f"val_probe_stage5_{method}_macro_f1"] <= 1
        assert 0 <= logged[f"val_probe_ah_event_{method}_night_auroc"] <= 1
    assert logged["val_slot_1_effective_rank"] > 0
    keys = {call.kwargs["key"] for call in logger.log_image.call_args_list}
    waveform_keys = {key for key in keys if key.startswith("val_waveform")}
    if module.hierarchy.num_slots == 1:
        assert "val_single_channel_acc_matrix" in keys
        assert "val_single_channel_acc/heartbeat__breath" in logged
        assert "val_single_channel_acc/heartbeat__heartbeat" not in logged
        assert sum(v for k, v in logged.items() if k.startswith("val_alignment_count/")) == len(pairs["correct"])
        assert waveform_keys == {"val_waveform_reconstruction", "val_waveform_zoom", "val_waveform_metrics"}
        assert gradients["train_grad_norm_waveform"] > 0
        assert -1 <= gradients["train_grad_cosine_local_waveform"] <= 1
        assert set(module._waveforms.examples) == {"breath", "heartbeat"}
        for name in ("breath", "heartbeat"):
            for metric in ("mae", "diff_mae", "variance_ratio", "skill"):
                assert torch.isfinite(logged[f"val_waveform_{name}_{metric}"])
    else:
        assert not waveform_keys
        assert "val_single_channel_acc_matrix" not in keys
    assert {
        "train_hierarchy_gradients",
        "val_hierarchy",
        "val_probe_forecast",
        "val_probe_event_timeline",
        "val_probe_ah_event_curves",
        "val_probe_arousal_coarse_curves",
        "val_probe_stage5_feature_planes",
    } <= keys
    for call in logger.log_image.call_args_list:
        if call.kwargs["key"].startswith("val_probe_"):
            assert call.kwargs["caption"] == ["breath + heartbeat"] * len(call.kwargs["images"])


@torch.no_grad()
def test_only_probes_ignore_other_signals(example):
    module, batch, _, _ = example
    module.eval()

    def read(b):
        module.on_train_epoch_start()
        module.shared_step(b, 0, "train")
        stats = [probe.gram.clone() for _, probe in module._probes()]
        stats.extend(gram.clone() for gram, _ in module.forecast_probe.stats.values())
        return module.ema_model.encode_night(b), stats

    full, original = read(batch)
    tokens = {**batch["tokens"], "eeg_original": 50 + batch["tokens"]["eeg_original"]}
    perturbed, updated = read({**batch, "tokens": tokens})
    assert not torch.equal(full, perturbed)
    assert all(torch.equal(old, new) for old, new in zip(original, updated, strict=True))
    assert batch["available_channel_mask"][:, -1].sum() == 2


def test_monitoring_never_changes_the_joint_gradient(example):
    module, batch, _, _ = example
    module.eval()
    rng = torch.get_rng_state()
    loss, _ = module.shared_step(batch, 0, "train")
    loss.backward()
    gradients = [p.grad for p in module.model.parameters()]
    module.zero_grad(set_to_none=True)
    module.channel_probes.clear()
    module.forecast_probe = None
    unlabelled = {key: val for key, val in batch.items() if not key.startswith("probe")}
    torch.set_rng_state(rng)
    other, _ = module.shared_step(unlabelled, 0, "train")
    other.backward()
    assert torch.equal(loss, other)
    for expected, p in zip(gradients, module.model.parameters(), strict=True):
        if expected is None:
            assert p.grad is None
        else:
            assert torch.equal(p.grad, expected)


@pytest.mark.parametrize("example", [2, 1], indirect=True)
def test_hierarchical_teacher_checkpoint_excludes_pretraining_heads(example, tmp_path):
    module, batch, _, _ = example
    payload = {"state_dict": module.state_dict()}
    module.on_save_checkpoint(payload)
    module.on_load_checkpoint(payload)
    path = tmp_path / "epoch.ckpt"
    torch.save(payload, path)
    encoder, config = load_frozen_encoder(path)
    downstream = FinetuneModelConfig(config.channels, config.backbone, head=None)
    encoder.load_state_dict(load_pretrained_encoder_state_dict(path, downstream), strict=True)
    with torch.no_grad():
        expected = module.ema_model.eval().encode_night(batch)
        assert torch.equal(encoder.encode_night(batch), expected)


def test_waveform_loss_uses_visible_scale_and_only_differences_touching_the_gap():
    raw = torch.tensor([[1, 5, 7, 3], [2, 2, 5, 2]], dtype=torch.float32)
    mask = torch.tensor([[False, True, True, False], [False, False, True, False]])
    target = waveform_target(raw, mask)
    torch.testing.assert_close(target, torch.tensor([[-1.0, 3.0, 5.0, 1.0], [0.0, 0.0, 3.0, 0.0]]))
    prediction = torch.tensor([[100.0, 3.5, 3.0, -100.0], [50.0, -25.0, 4.0, 25.0]], requires_grad=True)
    loss = waveform_loss(prediction, target, mask, 0.25)
    amplitude = (0.125 + 1.5 + 0.5) / 3
    difference = (0.5 + 2.5 + 2 + 1 + 1) / 5
    assert loss.item() == pytest.approx(amplitude + 0.25 * difference)
    loss.backward()
    assert not prediction.grad[~mask].any()
    assert prediction.grad[mask].abs().min() > 0


@pytest.mark.parametrize("example", [1], indirect=True)
def test_waveforms_decode_only_masked_inputs_and_balance_native_sampling_rates(example):
    module, batch, _, _ = example
    module.eval()
    views = batch["views"]
    changed = deepcopy(batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        hidden, _, _, waves = module.model.encode_hierarchical_views(batch, module.ema_model)
        losses = []
        for name, samples in (("heartbeat", 1), ("breath", 2)):
            prediction, raw, mask, nights = waves[name]
            assert torch.equal(mask, views["local_mask"].flatten(0, 1).repeat_interleave(samples, dim=1))
            assert torch.equal(nights, torch.arange(3).repeat_interleave(4))
            offsets = batch["length"].cumsum(0) - batch["length"]
            positions = (offsets[:, None] + views["visible_pos"][1::4, :4]).flatten()
            assert torch.equal(raw, batch["tokens"][name][positions])
            changed["tokens"][name][positions] += mask * 5
            losses.append(waveform_loss(prediction, waveform_target(raw, mask), mask, 0.25))
        other, _, _, altered = module.model.encode_hierarchical_views(changed, module.ema_model)
        assert torch.equal(hidden[1::4], other[1::4])
        for name, (prediction, raw, mask, _) in waves.items():
            assert torch.equal(prediction, altered[name][0])
            assert not torch.equal(raw[mask], altered[name][1][mask])
        _, metrics = module.shared_step(batch, 0, "train")
    expected = torch.stack(losses).mean()
    torch.testing.assert_close(metrics["train_waveform_loss"], expected)
    expected.backward()
    assert torch.isfinite(module.model.tokenizer_mapping["breath"].frame_projection.weight.grad).all()
    assert module.model.fusion.query.grad is None
    assert all(p.grad is None for p in module.ema_model.parameters())


@pytest.mark.parametrize("example", [1], indirect=True)
@torch.no_grad()
def test_waveform_validation_excludes_sampler_padding_even_without_images(example):
    module, batch, logged, logger = example
    module.eval()
    module.plot_waveforms = module.plot_hierarchy = module.plot_single_channels = False
    module.channel_probes.clear()
    module.forecast_probe = None
    module.event_timeline = False
    module.on_validation_epoch_start()
    # Second rank sees two real nights and then a padded duplicate.
    module._val_sampler = SimpleNamespace(rank=1, dataset=range(5), num_replicas=2)
    module.validation_step(batch, 0)
    module.on_validation_epoch_end()
    *_, waves = module.model.encode_hierarchical_views(batch, module.ema_model)
    expected = []
    for prediction, raw, mask, nights in waves.values():
        keep = nights < 2
        expected.append(waveform_loss(prediction[keep], waveform_target(raw, mask)[keep], mask[keep], 0.25))
    assert logged["val_waveform_loss"].item() == pytest.approx(torch.stack(expected).mean().item())
    assert not module._waveforms.examples
    logger.log_image.assert_not_called()
