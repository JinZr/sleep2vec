import math

import torch

from sleep2world.losses import (
    ContrastiveSample,
    latent_prediction_loss,
    sample_contrastive_pairs,
    teacher_sigma,
    token_info_nce,
)


def test_per_night_population_spread_and_masked_prediction_loss():
    target = torch.tensor([[[0.0, 0.0], [2.0, 4.0], [900.0, 900.0]], [[3.0, 6.0]] * 3])
    raw = teacher_sigma(target, torch.tensor([2, 3]))
    torch.testing.assert_close(raw, torch.tensor([[1.0, 2.0], [0.0, 0.0]]))

    sigma = raw[:1, None, :]
    prediction = torch.tensor([[[2.0, 2.0], [0.0, 0.0], [-1.0, 4.0]]])
    mask = torch.tensor([[True, False, True]])
    target = torch.zeros_like(prediction)
    # Normalised absolute errors are [2, 1] and [1, 2]; smooth L1 at beta=1 gives [1.5, 0.5] twice.
    loss = latent_prediction_loss(prediction, target, sigma, mask, 1.0)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    prediction[:, 1] = 1000
    torch.testing.assert_close(latent_prediction_loss(prediction, target, sigma, mask, 1.0), loss)
    torch.testing.assert_close(latent_prediction_loss(prediction, target, sigma * 2, mask, 1.0), torch.tensor(0.3125))


def test_sampled_pairs_respect_views_nights_and_guard_band():
    # Two whole views in night 0 ensure that same-night overlap alone cannot make a positive.
    length = torch.tensor([12, 10, 6, 1, 1])
    night = torch.tensor([0, 0, 0, 1, 1])
    is_crop = torch.tensor([False, False, True, False, True])
    for seed in range(12):
        rng = torch.Generator().manual_seed(seed)
        pos = torch.zeros(5, 12, dtype=torch.long)
        for row, n in enumerate(length[:3]):
            pos[row, :n] = torch.randperm(12, generator=rng)[:n].sort().values
        sample = sample_contrastive_pairs(
            pos,
            length,
            night,
            is_crop,
            anchors_per_night=5,
            within_night_negatives=4,
            cross_night_negatives=3,
            guard_band_tokens=2,
            generator=rng,
        )
        a, b = sample.anchor_view, sample.positive_view
        t = pos[a, sample.anchor_slot]
        assert torch.equal(night[a].bincount(), torch.tensor([5, 2]))
        assert (a != b).all() and (night[a] == night[b]).all() and (is_crop[a] | is_crop[b]).all()
        assert (sample.anchor_slot < length[a]).all() and (sample.positive_slot < length[b]).all()
        assert torch.equal(t, pos[b, sample.positive_slot])
        for row in range(len(a)):
            vv = sample.negative_view[row]
            ss = sample.negative_slot[row]
            valid = sample.negative_valid[row]
            assert valid.shape == (7,)
            assert (ss[valid] >= 0).all() and (ss[valid] < length[vv[valid]]).all()
            eligible = (pos[b[row], : length[b[row]]] - t[row]).abs() > 2
            assert (valid[:4] == eligible.any()).all()
            if eligible.any():
                assert (vv[:4] == b[row]).all()
                assert ((pos[vv[:4], ss[:4]] - t[row]).abs() > 2).all()
            assert valid[4:].all() and (night[vv[4:]] != night[a[row]]).all()


def test_info_nce_normalizes_ignores_invalid_negatives_and_counts_strict_wins():
    z = torch.tensor([[[3.0, 0.0], [2.0, 0.0]], [[9.0, 0.0], [0.0, 4.0]]])
    sample = ContrastiveSample(
        anchor_view=torch.tensor([0, 0]),
        anchor_slot=torch.tensor([0, 0]),
        positive_view=torch.tensor([1, 1]),
        positive_slot=torch.tensor([0, 0]),
        negative_view=torch.tensor([[1, 0], [0, 1]]),
        negative_slot=torch.tensor([[1, 0], [1, 1]]),
        negative_valid=torch.tensor([[True, False], [True, False]]),
    )
    loss, acc = token_info_nce(z, sample, 0.5)
    torch.testing.assert_close(loss, torch.tensor((math.log1p(math.exp(-2)) + math.log(2)) / 2))
    torch.testing.assert_close(acc, torch.tensor(0.5))
