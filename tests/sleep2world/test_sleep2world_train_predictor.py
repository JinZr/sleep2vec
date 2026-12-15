from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sleep2world.codebook import Codebook
from sleep2world.config import (
    BackboneConfig,
    ChannelConfig,
    CodebookLossConfig,
    PredictorConfig,
    SmoothL1Config,
    TokenizerConfig,
    load_predictor_config,
)
from sleep2world.data.collate import collate_nights
from sleep2world.modules.predictor import AutoregressivePredictor, LatentPredictor
from sleep2world.pretrain_model import Sleep2worldEncoder
from sleep2world.train_predictor import (
    _encoded_batches,
    encode_windows,
    load_book,
    predict_windows,
    predictor_loss,
    rollout_uniforms,
    sample_windows,
)


def test_window_sampling_uses_only_complete_histories_and_futures():
    cfg = load_predictor_config(
        Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_predictor_continuous.yaml"
    )
    cfg.data.context_tokens = [2, 6]
    cfg.data.future_tokens = 3
    cfg.probe.predictor.context_tokens = 4
    cfg.probe.predictor.lead_tokens = [1, 3]
    batch = {"id": ["short", "exact", "long"], "length": torch.tensor([4, 7, 100])}
    alone = {"id": ["long"], "length": batch["length"][2:]}
    for epoch, count in ((None, 32), (0, 4), (1, 4)):
        rows, start, width = sample_windows(batch, cfg, seed=42, epoch=epoch)
        assert 0 not in rows
        assert (start >= width).all() and (start + 3 <= batch["length"][rows]).all()
        long = rows == 2
        assert long.sum() == count
        _, other_start, other_width = sample_windows(alone, cfg, seed=42, epoch=epoch)
        assert torch.equal(start[long], other_start)
        assert torch.equal(width[long], other_width)
        if epoch in (None, 0):
            assert (width == 4).all() and start[rows == 1].tolist() == [4]
            assert start[long].unique().numel() == count
            if epoch is None:
                assert torch.equal(start, sample_windows(batch, cfg, seed=99, epoch=None)[1])
    draws = [sample_windows(alone, cfg, seed=42, epoch=i) for i in range(1, 10)]
    assert torch.cat([w for _, _, w in draws]).unique().tolist() == [2, 3, 4, 5, 6]
    assert not torch.equal(draws[0][1], draws[1][1])


@pytest.mark.parametrize("num_codes", [None, 3])
def test_frozen_encoder_uses_only_history_for_prediction_and_only_predictor_gets_gradients(num_codes):
    channels = [ChannelConfig(name, 4, TokenizerConfig("linear", 8)) for name in ("heartbeat", "breath")]
    backbone = BackboneConfig("roformer", 8, 1, 2, 1, "eager", {"max_position_embeddings": 16, "intermediate_size": 16})
    encoder = Sleep2worldEncoder(channels, backbone).eval().requires_grad_(False)
    predictor = LatentPredictor(8, PredictorConfig(8, 1, 2, 16), "eager", 16).eval()
    if num_codes is not None:
        predictor.out_proj = torch.nn.Linear(8, num_codes)
    samples = [
        {"id": "a", "length": 11, "tokens": {"heartbeat": torch.randn(11, 4), "breath": torch.randn(11, 4)}},
        {"id": "b", "length": 8, "tokens": {"breath": torch.randn(8, 4)}},
    ]
    names = [c.name for c in channels]
    night, start, width = torch.tensor([0, 1]), torch.tensor([7, 5]), torch.tensor([4, 3])
    batch = collate_nights(samples, names)
    full, hidden, history, future = encode_windows(encoder, batch, night, start, width, 3)
    prediction, _ = predict_windows(predictor, hidden, history, width, future, mode="nar")
    last = hidden[torch.arange(len(night)), width - 1]
    ar = AutoregressivePredictor(8, PredictorConfig(8, 2, 2, 16), "eager", 16, 5).eval()
    draws = rollout_uniforms(batch["id"], night, start, 3, 4, 12)
    forecasts = ar.generate(hidden, history, width, future, draws)
    assert future.tolist() == [[7, 8, 9], [5, 6, 7]]
    assert not full.requires_grad and not last.requires_grad
    torch.testing.assert_close(full, encoder.encode_night(batch))
    for row, sample in enumerate(samples):
        left, right = start[row] - width[row], start[row]
        history = {name: token[left:right] for name, token in sample["tokens"].items()}
        cropped = collate_nights([dict(sample, tokens=history, length=int(width[row]))], names)
        torch.testing.assert_close(last[row], encoder.encode_night(cropped)[0, -1])
        for token in sample["tokens"].values():
            token[:left] = torch.randn_like(token[:left])
            token[right:] = torch.randn_like(token[right:])
    with torch.no_grad():
        changed, hidden, history, future = encode_windows(
            encoder, collate_nights(samples, names), night, start, width, 3
        )
        copied = hidden[torch.arange(len(night)), width - 1]
        predicted, _ = predict_windows(predictor, hidden, history, width, future, mode="nar")
        for old, new in zip(forecasts, ar.generate(hidden, history, width, future, draws), strict=True):
            assert torch.equal(old, new)
        assert torch.equal(draws[1:], rollout_uniforms(["b"], torch.tensor([0]), start[1:], 3, 4, 12))
    assert torch.equal(prediction, predicted) and torch.equal(last, copied)
    assert not torch.equal(full[night[:, None], future], changed[night[:, None], future])
    if num_codes is None:
        loss_cfg = SmoothL1Config("smooth_l1", 1.0, 0.05)
        book = None
    else:
        loss_cfg = CodebookLossConfig("codebook", num_codes, "l2")
        book = Codebook(torch.eye(num_codes, 8), "l2", "hash", {}, 42, 3, torch.ones(num_codes))
    loss = predictor_loss(prediction, full, batch["length"], night, future, loss_cfg, book)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(param.grad is None for param in encoder.parameters())
    for weight in (predictor.in_proj.weight, predictor.mask_token, predictor.out_proj.weight):
        assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.abs().sum() > 0


def test_continuous_loss_uses_each_whole_nights_valid_population_sigma_and_floor():
    full = torch.tensor([[[0.0, 0.0], [4, 0], [100, 100]], [[0, 1], [2, 1], [100, 100]]])
    prediction = torch.tensor([[[4.0, 1.25]], [[5, 0]]])
    loss = predictor_loss(
        prediction,
        full,
        torch.tensor([2, 2]),
        torch.tensor([1, 0]),
        torch.tensor([[1], [1]]),
        SmoothL1Config("smooth_l1", 2.0, 0.5),
        None,
    )
    # In window order the scaled residuals are (2, 0.5), (0.5, 0). Padding contributes nothing.
    assert loss.item() == pytest.approx((1 + 0.0625 + 0.0625) / 4)


def test_codebook_loss_classifies_each_future_teacher_token_after_normalization(tmp_path):
    cfg = CodebookLossConfig("codebook", 2, "l2")
    centers = torch.tensor([[0.1, 0.0], [0.8, 0.6]])
    book = Codebook(centers, "l2", "hash", {"backbone": {"hidden_size": 2}}, 42, 2, torch.tensor([1, 1]))
    path = tmp_path / "codes.pt"
    book.save(path)
    actual = load_book(path, cfg, "hash")
    full = torch.tensor([[[-1.0, 0.0], [0.01, 0.0], [-1.0, 0.0]]])
    logits = torch.tensor([[[0.0, 2.0], [1.0, 0.0]]])
    loss = predictor_loss(logits, full, torch.tensor([3]), torch.tensor([0]), torch.tensor([[1, 2]]), cfg, actual)
    # The first target is closer to code 0 before L2 normalization, and to code 1 after it.
    assert loss.item() == pytest.approx((math.log1p(math.exp(-2)) + math.log1p(math.exp(-1))) / 2)
    continuous = SmoothL1Config("smooth_l1", 1.0, 0.05)
    assert load_book(None, continuous, "hash") is None
    with pytest.raises(ValueError, match="SHA-256"):
        load_book(path, cfg, "different")
    with pytest.raises(ValueError, match="codebook"):
        load_book(None, cfg, "hash")
    with pytest.raises(ValueError, match="codebook"):
        load_book(path, continuous, "hash")
    with pytest.raises(ValueError, match="normalization"):
        load_book(path, replace(cfg, normalization="none"), "hash")
    with pytest.raises(ValueError, match="num_codes"):
        load_book(path, replace(cfg, num_codes=3), "hash")
    replace(book, centers=torch.eye(2, 3)).save(path)
    with pytest.raises(ValueError, match="encoder width"):
        load_book(path, cfg, "hash")


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_ar_prefix_mask_matches_cached_generation_and_never_sees_future_codes(backend):
    torch.manual_seed(47)
    predictor = AutoregressivePredictor(8, PredictorConfig(8, 2, 2, 16), backend, 32, 7).eval()
    hidden = torch.randn(2, 4, 8)
    positions = torch.tensor([[2, 3, 4, 5], [10, 11, 0, 0]])
    lengths = torch.tensor([4, 2])
    future = torch.tensor([[6, 7, 8, 9, 10], [12, 13, 14, 15, 16]])
    codes = torch.tensor([[2, 5, 6, 4, 1], [3, 2, 1, 6, 0]])
    output = predictor(hidden, positions, lengths, future, codes[:, :-1])
    for t in range(5):
        # A full teacher-forced pass cannot depend on any code from t onward.
        single = predictor(hidden, positions, lengths, future[:, : t + 1], codes[:, :t])
        torch.testing.assert_close(output[:, t], single[:, -1])
    changed = predictor(hidden, positions, lengths, future, (codes[:, :-1] + 1) % 7)
    torch.testing.assert_close(output[:, 0], changed[:, 0])
    assert not torch.allclose(output[:, 1], changed[:, 1])
    torch.nn.functional.cross_entropy(output.flatten(0, 1), codes.flatten()).backward()
    for param in [
        predictor.mask_token,
        predictor.in_proj.weight,
        predictor.code_embedding.weight,
        predictor.out_proj.weight,
    ]:
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    uniforms = torch.rand(2, 5, 3)
    marginal, greedy, samples = predictor.generate(hidden, positions, lengths, future, uniforms)
    # Replay each generated trajectory without caching, averaging conditional probabilities, not logits.
    paths = torch.cat((greedy.argmax(-1)[:, None], samples), dim=1)
    with torch.no_grad():
        replay = torch.stack(
            [predictor(hidden, positions, lengths, future, path[:, :-1]) for path in paths.unbind(1)], dim=1
        )
    torch.testing.assert_close(replay[:, 0].log_softmax(-1), greedy)
    probs = replay[:, 1:].softmax(-1)
    torch.testing.assert_close(probs.mean(1), marginal.exp())
    assert torch.equal((probs.cumsum(-1) <= uniforms.transpose(1, 2).unsqueeze(-1)).sum(-1), samples)
    hidden[1, 2:] = 17
    actual = predictor.generate(hidden, positions, lengths, future, uniforms)
    for before, after in zip((marginal, greedy, samples), actual, strict=True):
        torch.testing.assert_close(before, after)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        again = predictor.generate(hidden, positions, lengths, future, uniforms)
    torch.testing.assert_close(again[0].exp().sum(-1), torch.ones(2, 5))


def test_larger_encoder_batch_keeps_optimizer_night_groups_and_cropped_inputs():
    cfg = load_predictor_config(
        Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_predictor_ar_k256.yaml"
    )
    cfg.data.context_tokens = [2, 6]
    cfg.data.future_tokens = 3
    channels = [ChannelConfig("heartbeat", 4, TokenizerConfig("linear", 8))]
    backbone = BackboneConfig("roformer", 8, 1, 2, 1, "eager", {"max_position_embeddings": 16, "intermediate_size": 16})
    encoder = Sleep2worldEncoder(channels, backbone).eval().requires_grad_(False)
    samples = [
        dict(id=str(i), tokens={"heartbeat": torch.randn(n, 4)}, length=n) for i, n in enumerate([5, 3, 12, 9, 11])
    ]

    def updates(size):
        batches = (collate_nights(samples[i : i + size], ["heartbeat"]) for i in range(0, len(samples), size))
        result = []
        for batch, full, night, hidden, history, width, future, _ in _encoded_batches(
            batches, 1, SimpleNamespace(seed=42, batch_size=2), cfg, encoder, "cpu"
        ):
            result.append(
                ([batch["id"][i] for i in night], full[night[:, None], future], hidden, history, width, future)
            )
        return result

    small, large = updates(2), updates(4)
    assert [set(x[0]) for x in large] == [{"0"}, {"2", "3"}, {"4"}]
    for expected, actual in zip(small, large, strict=True):
        assert expected[0] == actual[0]
        torch.testing.assert_close(expected[1:], actual[1:])
