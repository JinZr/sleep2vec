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
from sleep2world.losses import hierarchical_prediction_losses, token_info_nce
from sleep2world.sleep2world_modelling import Sleep2worldPretraining


@pytest.fixture
def example(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_hierarchical_pretrain.yaml"
    raw = yaml.safe_load(source.read_text())
    cfg = raw["model"]
    cfg["channels"] = cfg["channels"][:3]
    for i, ch in enumerate(cfg["channels"]):
        ch.update(input_dim=12 * (i + 1), tokenizer={"name": "multiscale_cnn", "out_dim": 8})
    cfg["backbone"].update(hidden_size=16, num_attention_heads=4, num_hidden_layers=1)
    cfg["backbone"]["hierarchy"].update(num_slots=2, frames_per_token=12, observation_tokens=3, local_dim=4)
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
    raw["probe"]["forecast"].update(context_tokens=6, lead_tokens=[1, 2, 4, 6], val_targets_per_night=10)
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
                        if i != 1 or c.name != "eeg_original"
                    },
                }
            )
        batch = collate_nights(samples, names, ViewGenerator(config.data.views, names), deterministic=True)
        module.on_train_epoch_start()
        yield module, batch, logged, logger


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


def test_joint_losses_gradient_diagnostic_and_wandb(example):
    module, batch, logged, logger = example
    loss = module.training_step(batch, 0)
    terms = ["local", "observation", "contrastive", "state", "future"]
    components = torch.stack([logged[f"train_{term}_loss"] for term in terms])
    assert (components > 0).all()
    torch.testing.assert_close(loss, components @ torch.tensor([0.25, 0.25, 0.1, 1.0, 1.0]))
    loss.backward()
    for name in ("tokenizer_mapping", "fusion", "encoder", "local_head", "observation_head", "proj_head", "predictor"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(module.model, name).parameters())
    assert all(p.grad is None for p in module.ema_model.parameters())

    before = {name: p.grad.clone() for name, p in module.model.named_parameters() if p.grad is not None}
    bn = {name: x.clone() for name, x in module.model.proj_head.named_buffers()}
    probe_stats = module.probe.gram.clone()
    rng = torch.get_rng_state()
    for step in (249, 250, 250):
        module.trainer.global_step = step
        module.on_train_batch_end(None, batch, 0)
    assert module.model.training and torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(probe_stats, module.probe.gram)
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
    for suffix in ("", "_chunk1"):
        assert 0 <= logged[f"val_probe_stage5{suffix}_macro_f1"] <= 1
        assert 0 <= logged[f"val_probe_arousal_coarse{suffix}_auprc"] <= 1
        assert 0 <= logged[f"val_probe_ah_event{suffix}_auroc"] <= 1
    for method in ("offline_matched", "copy_lead2", "forecast_lead2"):
        assert 0 <= logged[f"val_probe_stage5_{method}_macro_f1"] <= 1
        assert 0 <= logged[f"val_probe_ah_event_{method}_night_auroc"] <= 1
    assert logged["val_slot_1_effective_rank"] > 0
    keys = {call.kwargs["key"] for call in logger.log_image.call_args_list}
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
        stats = [probe.gram.clone() for stage, events in module.probe_groups for probe in (stage, *events)]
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
    module.probe = module.forecast_probe = None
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
