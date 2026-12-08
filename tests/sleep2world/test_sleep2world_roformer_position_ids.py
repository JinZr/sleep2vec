from dataclasses import asdict

import pytest
import torch

from sleep2vec2.backbones import roformer as reference
from sleep2world.backbones.roformer import RoFormerConfig, RoFormerEncoderModel


@pytest.fixture(params=["eager", "sdpa"])
def backend(request):
    return request.param


@pytest.fixture(params=[torch.float32, torch.float64])
def model_and_inputs(backend, request):
    config = RoFormerConfig(
        vocab_size=1,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=8,
        initializer_range=0.2,
        attention_backend=backend,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = RoFormerEncoderModel(config).to(dtype=request.param).eval()
        inputs = torch.randn(2, 8, config.hidden_size, dtype=request.param)
    return model, inputs


@torch.no_grad()
def test_contiguous_positions_match_original_encoder(model_and_inputs):
    model, inputs = model_and_inputs
    original = reference.RoFormerEncoderModel(reference.RoFormerConfig(**asdict(model.config))).to(inputs).eval()
    original.load_state_dict(model.state_dict())
    expected = original(inputs_embeds=inputs).last_hidden_state
    positions = torch.arange(inputs.size(1)).expand(inputs.size(0), -1)

    for ids in (None, positions):
        actual = model(inputs_embeds=inputs, position_ids=ids).last_hidden_state
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_gathered_positions_match_masked_full_night(model_and_inputs):
    model, inputs = model_and_inputs
    positions = torch.tensor([[0, 2, 5, 7], [1, 4, 6, 0]])
    kept_mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    rows = torch.arange(inputs.size(0))[:, None]
    full_mask = torch.zeros(inputs.shape[:2], dtype=torch.bool)
    full_mask[rows, positions] = kept_mask

    full = model(inputs_embeds=inputs, attention_mask=full_mask).last_hidden_state
    kept = model(inputs_embeds=inputs[rows, positions], attention_mask=kept_mask, position_ids=positions)
    torch.testing.assert_close(kept.last_hidden_state[kept_mask], full[rows, positions][kept_mask])
