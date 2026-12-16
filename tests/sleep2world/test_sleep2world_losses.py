import math

import torch

from sleep2world.losses import (
    ContrastiveSample,
    dense_info_nce,
    latent_prediction_loss,
    masked_and_future_losses,
    random_feature_loss,
    sample_contrastive_pairs,
    teacher_sigma,
    temporal_variance,
    token_info_nce,
    waveform_loss,
)


def test_random_feature_loss_matches_two_way_night_held_out_ridge_and_gradients(monkeypatch):
    # Two eligible nights make the support/query split unambiguous in either order.
    monkeypatch.setattr("sleep2world.losses._random_waveform_features", lambda signal, generator: signal)
    rng = torch.Generator().manual_seed(11)
    valid = torch.tensor([[True] * 6, [False] * 6, [True, False, True, True, False, False]])
    states = torch.randn(3, 6, 4, generator=rng, requires_grad=True)
    signals = torch.randn(3, 6, 8, generator=rng)
    lengths = torch.tensor([6, 4, 5])
    packed = signals[torch.arange(6) < lengths[:, None]]
    loss = random_feature_loss(states, packed, lengths, valid, generator=rng, ridge=0.25)

    # The two support sizes exercise the primal and dual systems. Always use primal here.
    errors = []
    for src, dst in ((0, 2), (2, 0)):
        pairs = []
        for values in (states.double(), signals.double()):
            train, test = values[src, valid[src]], values[dst, valid[dst]]
            mean, std = train.mean(0), train.std(0, unbiased=False)
            pairs.append(((train - mean) / std, (test - mean) / std))
        (x, query), (y, target) = pairs
        weights = torch.linalg.solve(x.T @ x / len(x) + 0.25 * torch.eye(4), x.T @ y / len(x))
        errors.append((query @ weights - target).square().mean())
    reference = sum(errors) / 2
    torch.testing.assert_close(loss, reference.float())
    grad = torch.autograd.grad(loss, states)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(reference, states)[0])
    assert not grad[~valid].any() and grad[valid].abs().sum(1).gt(0).all()


def test_random_waveform_supervision_is_local_frozen_reproducible_and_bounded_under_autocast():
    rng = torch.Generator().manual_seed(7)
    for width in (8, 256):
        states = torch.randn(4, 21, 6, generator=rng, dtype=torch.bfloat16, requires_grad=True)
        signals = torch.randn(4, 21, width, generator=rng, requires_grad=True)
        valid = torch.arange(21) < torch.tensor([21, 18, 10, 0])[:, None]
        seed = torch.Generator().manual_seed(9)
        before = torch.get_rng_state()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = random_feature_loss(
                states, signals.flatten(0, 1), torch.full((4,), 21), valid, generator=seed, ridge=1.0
            )
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        assert torch.equal(before, torch.get_rng_state())
        loss.backward()
        assert signals.grad is None and states.grad.isfinite().all()
        assert states.grad.any(-1).sum(1).tolist() == [16, 16, 10, 0]

        with torch.no_grad():
            states[~valid] = float("nan")
            signals[~valid] = float("nan")
            replay = random_feature_loss(
                states, signals.flatten(0, 1), torch.full((4,), 21), valid, generator=seed.manual_seed(9), ridge=1.0
            )
            assert torch.equal(replay, loss)
            assert (
                random_feature_loss(
                    states, signals.flatten(0, 1), torch.full((4,), 21), valid, generator=seed, ridge=1.0
                )
                != loss
            )


def test_random_feature_loss_skips_batches_without_disjoint_nights():
    states = torch.ones(2, 4, 3, requires_grad=True)
    valid = torch.tensor([[True] * 4, [False] * 4])
    loss = random_feature_loss(
        states, torch.ones(8, 8), torch.tensor([4, 4]), valid, generator=torch.Generator(), ridge=1.0
    )
    assert loss == 0
    loss.backward()
    assert not states.grad.any()


def test_temporal_variance_hinge_uses_population_sd_with_equal_night_weight_and_no_padding_gradient():
    states = torch.tensor(
        [[[3.0, 4.0], [3.0, 8.0], [100.0, 100.0]], [[-3.0, 9.0], [-2.0, 9.0], [-1.0, 9.0]]],
        requires_grad=True,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sigma, losses = temporal_variance(states.bfloat16(), [2, 3], gamma=1.0)
    assert not sigma.requires_grad and losses.dtype == torch.float32
    torch.testing.assert_close(sigma, torch.tensor([1.0, math.sqrt(2 / 3) / 2]))
    torch.testing.assert_close(losses, torch.tensor([0.9999, 0.9999 + 1 - math.sqrt(2 / 3 + 1e-8)]) / 2)
    losses.mean().backward()
    assert states.grad.isfinite().all()
    assert not states.grad[0].any() and not states.grad[1, :, 1].any()
    assert states.grad[1, 0, 0] > 0 and states.grad[1, 2, 0] < 0
    assert temporal_variance(states.detach(), [2, 3], gamma=None)[1] is None


def test_ten_second_completion_scales_mse_and_forecast_gives_equal_weight_to_active_horizons():
    # The constant second teacher coordinate needs the floor. Ignore both kinds of padding.
    teacher = torch.tensor([[[-2.0, 0.0], [2.0, 0.0], [1000.0, 1000.0]]])
    sigma = teacher_sigma(teacher, torch.tensor([2]))[:, None].clamp_min(0.05)
    prediction = torch.tensor([[[2.0, 0.1], [2.0, 0.05], [4.0, 0.1], [4.0, 0.1], [1000, 1000]]])
    horizon = torch.tensor([[0, 1, 2, 2, 0]])
    valid = torch.tensor([[True, True, True, True, False]])
    masked, future, blocks = masked_and_future_losses(
        prediction, torch.zeros_like(prediction), sigma, valid, horizon, [1, 2, 3], 1.0
    )
    torch.testing.assert_close(masked, torch.tensor(2.5))
    assert set(blocks) == {1, 2}
    torch.testing.assert_close(future, torch.tensor((0.5 + 1.5) / 2))
    _, future, blocks = masked_and_future_losses(
        prediction, torch.zeros_like(prediction), sigma, valid & (horizon == 0), horizon, [1, 2], 1.0
    )
    assert not blocks and future == 0


def test_ten_second_waveform_smooth_l1_includes_both_boundaries_and_ignores_visible_predictions():
    mask = torch.tensor([[False, True, True, False]])
    pred = torch.tensor([[100.0, 0.5, 2.0, -100.0]])
    loss = waveform_loss(pred, torch.zeros_like(pred), mask, 0.5, smooth_difference=True)
    # Amplitude errors 0.5 and 2, first differences 0.5, 1.5 and -2.
    expected = (0.125 + 1.5) / 2 + 0.5 * (0.125 + 1 + 1.5) / 3
    torch.testing.assert_close(loss, torch.tensor(expected))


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


def test_disjoint_pairs_match_absolute_times_and_draw_only_from_the_positive_view():
    # Views 0 and 1 are disjoint. View 2 overlaps both; view 3 belongs to a different night.
    positions = torch.tensor([[1, 4, 6, 10], [4, 6, 8, 0], [4, 6, 10, 12], [4, 6, 10, 12]])
    channels = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    sample = sample_contrastive_pairs(
        positions,
        torch.tensor([4, 3, 4, 4]),
        torch.tensor([0, 0, 0, 1]),
        torch.tensor([False, True, True, True]),
        anchors_per_night=16,
        within_night_negatives=4,
        cross_night_negatives=0,
        guard_band_tokens=2,
        generator=torch.Generator().manual_seed(17),
        disjoint_channel_mask=channels,
    )
    a, b = sample.anchor_view, sample.positive_view
    pairs = torch.stack((a, sample.anchor_slot, b, sample.positive_slot), dim=1)
    # At time 6 only the reverse direction has a negative outside the inclusive guard band.
    assert sorted(pairs.tolist()) == [[0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 2]]
    assert sample.negative_valid.shape == (3, 4) and sample.negative_valid.all()
    assert (sample.negative_view == b[:, None]).all()
    assert (sample.negative_slot[b == 1] == 2).all()
    times = positions[a, sample.anchor_slot]
    negatives = positions[sample.negative_view, sample.negative_slot]
    assert ((negatives - times[:, None]).abs() > 2).all()


def test_disjoint_pairs_without_eligible_negatives_give_differentiable_zero():
    sample = sample_contrastive_pairs(
        torch.tensor([[3, 4], [3, 4], [3, 9], [3, 9]]),
        torch.tensor([2, 2, 2, 2]),
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([False, True, False, False]),
        anchors_per_night=4,
        within_night_negatives=2,
        cross_night_negatives=0,
        guard_band_tokens=1,
        generator=torch.Generator().manual_seed(1),
        disjoint_channel_mask=torch.eye(2, dtype=torch.bool).repeat(2, 1),
    )
    assert sample.anchor_view.numel() == 0
    z = torch.ones(4, 2, 3, requires_grad=True)
    loss, accuracy, correct = token_info_nce(z, sample, 0.1, return_correct=True)
    assert loss == 0 and accuracy == 0 and correct.numel() == 0
    loss.backward()
    assert torch.equal(z.grad, torch.zeros_like(z))


def test_contrastive_draws_cover_exactly_the_eligible_pools():
    # Night 7 has no pairs; the last crop of night 5 has no overlap with its other views.
    nights = [5, 2, 7, 5, 2, 5]
    crops = [False, False, False, True, True, True]
    rows = [[0, 2, 7, 10], [2, 7, 8], [0], [0, 7, 10], [2, 10], [4]]
    positions = torch.nn.utils.rnn.pad_sequence([torch.tensor(row) for row in rows], batch_first=True)
    lengths = torch.tensor([len(row) for row in rows])
    night, is_crop = torch.tensor(nights), torch.tensor(crops)
    guard = 2
    pools = {}
    for a, anchor in enumerate(rows):
        for b, positive in enumerate(rows):
            if a == b or nights[a] != nights[b] or not (crops[a] or crops[b]):
                continue
            for i, t in enumerate(anchor):
                if t in positive:
                    within = {(b, j) for j, u in enumerate(positive) if abs(t - u) > guard}
                    cross = {(v, j) for v, row in enumerate(rows) if nights[v] != nights[a] for j in range(len(row))}
                    pools[a, i, b, positive.index(t)] = within, cross

    def draw(generator):
        return sample_contrastive_pairs(
            positions,
            lengths,
            night,
            is_crop,
            anchors_per_night=3,
            within_night_negatives=3,
            cross_night_negatives=5,
            guard_band_tokens=guard,
            generator=generator,
        )

    generator = torch.Generator().manual_seed(98)
    first = draw(generator)
    repeat = draw(torch.Generator().manual_seed(98))
    for name, values in vars(first).items():
        assert values.device == positions.device
        assert torch.equal(values, getattr(repeat, name))

    observed = {key: (set(), set()) for key in pools}
    expected_nights = [
        owner for owner in dict.fromkeys(nights) for _ in range(min(3, sum(nights[key[0]] == owner for key in pools)))
    ]
    for _ in range(256):
        sample = draw(generator)
        pairs = list(
            zip(
                sample.anchor_view.tolist(),
                sample.anchor_slot.tolist(),
                sample.positive_view.tolist(),
                sample.positive_slot.tolist(),
                strict=True,
            )
        )
        assert [nights[a] for a, _, _, _ in pairs] == expected_nights
        assert len(set(pairs)) == len(pairs)
        assert sample.negative_valid.all()
        for key, views, slots in zip(pairs, sample.negative_view.tolist(), sample.negative_slot.tolist(), strict=True):
            negatives = list(zip(views, slots, strict=True))
            observed[key][0].update(negatives[:3])
            observed[key][1].update(negatives[3:])
    assert observed == pools


def test_empty_negative_pools_are_invalid_and_no_overlap_gives_no_anchors():
    positions = torch.tensor([[4, 5], [4, 0]])
    options = dict(
        anchors_per_night=8,
        within_night_negatives=2,
        cross_night_negatives=3,
        guard_band_tokens=2,
        generator=torch.Generator().manual_seed(3),
    )
    args = (torch.tensor([2, 1]), torch.tensor([0, 0]), torch.tensor([False, True]))
    sample = sample_contrastive_pairs(positions, *args, **options)
    assert sample.anchor_view.numel() == 2
    assert sample.negative_valid.shape == (2, 5)
    assert not sample.negative_valid.any()
    assert not sample.negative_view.any() and not sample.negative_slot.any()

    positions[1, 0] = 6
    empty = sample_contrastive_pairs(positions, *args, **options)
    assert empty.anchor_view.numel() == 0
    loss, accuracy = token_info_nce(torch.ones(2, 2, 3), empty, temperature=0.1)
    assert loss == 0 and accuracy == 0
    _, _, correct = token_info_nce(torch.ones(2, 2, 3), empty, 0.1, return_correct=True)
    assert correct.dtype == torch.bool and correct.numel() == 0


def test_dense_info_nce_matches_per_position_two_way_loss_gradients_and_valid_queries():
    rng = torch.Generator().manual_seed(17)
    lengths = torch.tensor([3, 0, 1, 4])
    first, second = [
        torch.nn.functional.normalize(torch.randn(4, 5, 8, generator=rng), dim=-1).requires_grad_() for _ in range(2)
    ]
    loss, correct = dense_info_nce(first, second, lengths, 0.2)
    losses, wins = [], []
    for source, target in ((first, second), (second, first)):
        direction = []
        for t in range(5):
            present = torch.where(lengths >= t)[0]
            if len(present) < 2:
                continue
            logits = source[present, t] @ target[present, t].T / 0.2
            losses.append(torch.nn.functional.cross_entropy(logits, torch.arange(len(present)), reduction="none"))
            direction.append((logits >= logits.diagonal()[:, None]).sum(1) == 1)
        wins.append(torch.cat(direction))
    expected = torch.cat(losses).mean()
    torch.testing.assert_close(loss, expected)
    assert correct.shape == (2, 11) and torch.equal(correct, torch.stack(wins))
    # The final time has just one night. Neither it nor padding may affect either direction.
    excluded = torch.arange(5) > lengths[:, None]
    excluded[:, -1] = True
    gradients = torch.autograd.grad(loss, (first, second))
    for grad, ref in zip(gradients, torch.autograd.grad(expected, (first, second)), strict=True):
        torch.testing.assert_close(grad, ref)
        assert not grad[excluded].any()
    with torch.no_grad():
        first[excluded] = 100
        second[excluded] = -100
        changed, changed_correct = dense_info_nce(first, second, lengths, 0.2)
    assert torch.equal(loss, changed) and torch.equal(correct, changed_correct)


def test_dense_info_nce_scores_cls_and_counts_ties_as_misses_under_autocast():
    first = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]])
    second = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, correct = dense_info_nce(first, second, torch.tensor([1, 0]), 1.0)
    expected = (2 * math.log(2) + math.log1p(math.exp(-1)) + math.log1p(math.exp(1))) / 4
    torch.testing.assert_close(loss, torch.tensor(expected))
    assert correct.dtype == torch.bool and correct.tolist() == [[False, False], [True, False]]


def test_dense_info_nce_empty_and_singleton_batches_return_differentiable_zero():
    for size in (0, 1):
        first = torch.ones(size, 3, 1, requires_grad=True)
        second = torch.ones_like(first, requires_grad=True)
        loss, correct = dense_info_nce(first, second, torch.full((size,), 2), 0.1)
        assert loss == 0 and correct.shape == (2, 0) and correct.dtype == torch.bool
        loss.backward()
        for x in (first, second):
            assert torch.equal(x.grad, torch.zeros_like(x))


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
    observed_loss, observed_acc, correct = token_info_nce(z, sample, 0.5, return_correct=True)
    assert torch.equal(loss, observed_loss) and torch.equal(acc, observed_acc)
    assert correct.tolist() == [True, False]

    # Sparse sampling on padded BF16 states must give the same scores and real-token gradients.
    dense = z.bfloat16().requires_grad_()
    padded = torch.nn.functional.pad(dense.detach(), (0, 0, 0, 4), value=300).requires_grad_()
    dense_loss, _ = token_info_nce(dense, sample, 0.5)
    padded_loss, padded_acc, padded_correct = token_info_nce(padded, sample, 0.5, return_correct=True)
    torch.testing.assert_close(padded_loss, loss)
    assert padded_acc == acc and torch.equal(padded_correct, correct)
    dense_loss.backward()
    padded_loss.backward()
    assert dense.grad.abs().sum() > 0 and not padded.grad[:, 2:].any()
    torch.testing.assert_close(padded.grad[:, :2], dense.grad)


def test_cls_midpoint_alignment_and_side_specific_sigreg_match_complex_reference():
    from sleep2world.losses import cls_losses

    z = torch.tensor(
        [[[1.0, 2.0], [0.0, 1.0]], [[2.0, -3.0], [2.0, 0.0]], [[2.0, 2.0], [0.0, 0.0]]], requires_grad=True
    )
    directions = torch.tensor([[2.0, 0.0, 3.0], [0.0, 1.0, 4.0]])
    loss, penalty, projections = cls_losses(z, directions)
    midpoint = z.mean(dim=1, keepdim=True)
    torch.testing.assert_close(loss, (z - midpoint).square().mean())
    t = torch.linspace(0, 3, 17)
    reference = torch.exp(-t.square() / 2)
    values = []
    for side in (0, 1):
        for direction in directions.T:
            projection = z[:, side] @ (direction / direction.norm())
            empirical = torch.exp(1j * projection[:, None] * t).mean(0)
            values.append(640 * torch.trapezoid(reference * (empirical - reference).abs().square(), t))
    torch.testing.assert_close(penalty, torch.stack(values).mean())
    torch.testing.assert_close(projections[:, :, 2], z[:, :, 0] * 0.6 + z[:, :, 1] * 0.8)
    for objective in (loss, penalty):
        grad = torch.autograd.grad(objective, z)[0]
        assert grad.isfinite().all() and grad.abs().sum((0, 2)).gt(0).all()
