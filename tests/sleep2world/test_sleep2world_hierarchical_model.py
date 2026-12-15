from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import yaml

from sleep2world.config import load_pretrain_config
from sleep2world.data.collate import collate_nights
from sleep2world.data.views import ViewGenerator
from sleep2world.pretrain_model import Sleep2worldPretrainModel


@pytest.fixture
def model_and_batch(tmp_path):
    torch.manual_seed(17)
    source = Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_hierarchical_pretrain.yaml"
    raw = yaml.safe_load(source.read_text())
    config = raw["model"]
    config["backbone"].update(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        hierarchy=dict(num_slots=2, local_dim=6, frames_per_token=8, observation_tokens=2),
        config_overrides={"max_position_embeddings": 32, "intermediate_size": 16},
    )
    config["channels"] = config["channels"][:3]
    for channel, width in zip(config["channels"], [8, 8, 16], strict=True):
        channel["input_dim"] = width
        channel["tokenizer"]["out_dim"] = 8
    names = [ch["name"] for ch in config["channels"]]
    config["projection"].update(hidden_dim=16, out_dim=4)
    config["predictor"].update(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    raw["data"]["max_tokens"] = 32
    raw["data"]["views"].update(
        hidden_block_tokens=[1, 2],
        local_tokens=2,
        local_mask_frames=[1, 2],
        context_tokens=[3, 4],
        future_tokens=[1, 2, 3],
        channel_groups={"full": names, "pair": names[:2], "eeg": [names[2]]},
    )
    raw["probe"]["predictor"].update(context_tokens=4, lead_tokens=[1, 2, 3])
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(raw))
    bundle = load_pretrain_config(path)
    samples = [
        dict(
            id=i,
            length=n,
            tokens={ch["name"]: torch.randn(n, ch["input_dim"]) for ch in config["channels"][: 3 - i]},
        )
        for i, n in enumerate((10, 8))
    ]
    generator = ViewGenerator(bundle.data.views, names)
    batch = collate_nights(samples, names, generator, deterministic=True)
    return Sleep2worldPretrainModel(bundle.model).eval(), batch


@torch.no_grad()
def test_slot_identities_steer_attention_only_through_keys(model_and_batch):
    model, _ = model_and_batch
    fusion = model.fusion
    observations = torch.randn(2, 3, 2, 8)
    mask = torch.tensor([[True, True, True], [True, False, True]])
    with patch.object(fusion.attention, "forward", wraps=fusion.attention.forward) as attention:
        fusion(observations, mask)
    _, keys, values = attention.call_args.args
    identity = fusion.channel_embedding.weight[:, None] + fusion.time_embedding.weight
    normalized = fusion.input_norm(observations)
    torch.testing.assert_close(values, normalized.flatten(1, 2))
    torch.testing.assert_close(keys, (normalized + identity).flatten(1, 2))


@torch.no_grad()
def test_hierarchical_initialization_preserves_temporal_variation(model_and_batch):
    model, batch = model_and_batch
    for table in (model.fusion.channel_embedding, model.fusion.time_embedding):
        assert table.weight.std().item() == pytest.approx(0.02, abs=0.012)
    layers = [m for m in model.encoder.layers.modules() if isinstance(m, torch.nn.Linear)]
    assert all(not layer.bias.any() for layer in layers)
    weights = torch.cat([layer.weight.flatten() for layer in layers])
    assert weights.std().item() == pytest.approx(model.encoder.config.initializer_range, rel=0.1)
    hidden = model.encode_night(batch)
    for night, length in zip(hidden, batch["length"], strict=True):
        assert night[:length].std(0, unbiased=False).mean() > 0.05


def test_inter_slot_attention_bounds_sdpa_batch_and_preserves_outputs_and_gradients(model_and_batch):
    model, _ = model_and_batch
    layer = model.encoder.layers[0].double()
    x = torch.randn(1000, 16, 2, 8, dtype=torch.float64, requires_grad=True)
    inputs = (x, layer.inter_slot.attention.self_attention.value.weight)
    upstream = torch.randn_like(x)
    expected = torch.cat([layer(part, None, None) for part in x.chunk(2)])
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    sizes = []
    with layer.inter_slot.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0]))):
        actual = layer(x, None, None)
    assert sum(sizes) == 16000
    assert max(sizes) <= 8192
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream), expected_grads)


@torch.no_grad()
def test_views_never_read_masked_tokens_future_or_excluded_channels(model_and_batch):
    model, batch = model_and_batch
    views = batch["views"]
    hidden = model.encode_views(batch)
    future = model.predict_views(hidden, views)
    masked = deepcopy(batch)
    for tokens in masked["tokens"].values():
        tokens[views["target_pos"][0, : views["target_len"][0]]] += 10
    assert torch.equal(hidden[0], model.encode_views(masked)[0])
    modified = deepcopy(batch)
    cutoff = views["crop_end"][2]
    for tokens in modified["tokens"].values():
        tokens[cutoff : batch["length"][0]].normal_()
    changed = model.encode_views(modified)
    assert torch.equal(hidden[2:4], changed[2:4])
    assert torch.equal(future[2:4], model.predict_views(changed, views)[2:4])
    modified["tokens"]["eeg_original"][:cutoff].normal_()
    changed = model.encode_views(modified)
    assert not torch.equal(hidden[2], changed[2])
    assert torch.equal(hidden[3], changed[3])
    assert torch.equal(future[3], model.predict_views(changed, views)[3])


def test_local_mask_is_applied_before_convolution_and_clean_teacher_targets_are_detached(model_and_batch):
    model, batch = model_and_batch
    teacher = deepcopy(model)
    views = batch["views"]
    # Include a multi-sample frame and the same channels in both nights to exercise compact offsets.
    views["channel_mask"][1] = batch["available_channel_mask"][0]

    def encode(samples):
        with patch.object(model, "encode_inputs", wraps=model.encode_inputs) as encoder:
            outputs = model.encode_hierarchical_views(samples, teacher)
        # The encoder receives the whole night, masked local tokens, then the two histories.
        return (*outputs, encoder.call_args_list[1].args[0])

    hidden, local, observation, waveforms, fused_local = encode(batch)
    assert not waveforms
    with torch.no_grad():
        modified = deepcopy(batch)
        names = list(batch["tokens"])
        expected_local, expected_observations = [], []
        for b, row in enumerate([1, 5]):
            for i in torch.where(views["channel_mask"][row])[0]:
                name = names[i]
                offset = batch["length"][:b].sum()
                for t in range(views["visible_len"][row]):
                    pos = offset + views["visible_pos"][row, t]
                    raw = batch["tokens"][name][pos : pos + 1]
                    mask = views["local_mask"][b, t]
                    modified["tokens"][name][pos].reshape(8, -1)[mask] += 10
                    clean = teacher.tokenizer_mapping[name].local_features(raw)
                    masked = raw.reshape(8, -1).masked_fill(mask[:, None], 0).reshape_as(raw)
                    frames, pooled = model.tokenizer_mapping[name](masked)
                    expected_local.append(
                        F.smooth_l1_loss(model.local_head(frames[:, mask]), clean[:, mask], reduction="none").flatten()
                    )
                    decoded = model.observation_head(pooled)
                    expected_observations.append(
                        F.smooth_l1_loss(decoded, clean.reshape_as(decoded), reduction="none").flatten()
                    )
        torch.testing.assert_close(local, torch.cat(expected_local).mean())
        torch.testing.assert_close(observation, torch.cat(expected_observations).mean())
        hidden2, local2, observation2, _, fused_local2 = encode(modified)
        assert torch.equal(fused_local, fused_local2)
        assert torch.equal(hidden[1::4], hidden2[1::4])
        assert local != local2 and observation != observation2
    (gradient,) = torch.autograd.grad(local, model.tokenizer_mapping["heartbeat"].filters[0].weight, retain_graph=True)
    assert gradient.abs().sum() > 0
    (local + observation + hidden[..., 0].sum()).backward()
    for parameter in (
        model.local_head.weight,
        model.observation_head.weight,
        model.fusion.query,
        model.encoder.layers[0].inter_slot.attention.self_attention.value.weight,
    ):
        assert parameter.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())


@torch.no_grad()
def test_slot_temporal_attention_respects_chunk_and_absolute_position(model_and_batch):
    model, batch = model_and_batch
    changed = deepcopy(batch)
    changed["tokens"]["breath"][1].normal_()
    causal = model.encode_night(batch, chunk_tokens=1)
    assert torch.equal(causal[0, 0], model.encode_night(changed, chunk_tokens=1)[0, 0])
    assert not torch.equal(
        model.encode_night(batch, chunk_tokens=2)[0, 0], model.encode_night(changed, chunk_tokens=2)[0, 0]
    )
    # A downstream view starts mid-chunk. Positions 1 and 2 belong to different absolute chunks.
    view = dict(
        night=torch.tensor([0]),
        is_crop=torch.tensor([True]),
        visible_pos=torch.tensor([[1, 2]]),
        visible_len=torch.tensor([2]),
        channel_mask=torch.tensor([[True, True, False]]),
        chunk_tokens=torch.tensor([2]),
    )
    changed = deepcopy(batch)
    changed["tokens"]["heartbeat"][2].normal_()
    tokenizer = model.tokenizer_mapping["eeg_original"]
    with patch.object(tokenizer, "forward", wraps=tokenizer.forward) as absent:
        original = model.encode_views({**batch, "views": view})
        other = model.encode_views({**changed, "views": view})
        absent.assert_not_called()
    assert torch.equal(original[0, 0], other[0, 0])
    assert not torch.equal(original[0, 1], other[0, 1])


def test_hierarchical_autocast_masked_and_unmasked_views(model_and_batch):
    model, batch = model_and_batch
    teacher = deepcopy(model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        hidden, local, observation, _ = model.encode_hierarchical_views(batch, teacher)
        predictions = model.predict_views(hidden, batch["views"])
        assert torch.isfinite(model.encode_night(batch)).all()
        assert torch.isfinite(predictions).all()
        assert predictions[1::4].count_nonzero() == 0
        loss = local + observation + predictions.square().mean()
    loss.backward()
    assert torch.isfinite(model.fusion.query.grad).all()
    assert model.predictor.out_proj.weight.grad.abs().sum() > 0
