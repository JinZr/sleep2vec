from dataclasses import replace
import math
from pathlib import Path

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
from sleep2world.modules.predictor import LatentPredictor
from sleep2world.pretrain_model import Sleep2worldEncoder
from sleep2world.train_predictor import load_book, predict_windows, predictor_loss, sample_windows


def test_window_sampling_uses_only_complete_histories_and_futures():
    cfg = load_predictor_config(
        Path(__file__).resolve().parents[2] / "configs/sleep2world/sleep2world_predictor_continuous.yaml"
    )
    cfg.data.context_tokens = [2, 6]
    cfg.data.future_tokens = 3
    cfg.probe.forecast.context_tokens = 4
    cfg.probe.forecast.lead_tokens = [1, 3]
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
    full, future, last, prediction = predict_windows(encoder, predictor, batch, night, start, width, 3)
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
        changed, _, copied, predicted = predict_windows(
            encoder, predictor, collate_nights(samples, names), night, start, width, 3
        )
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
