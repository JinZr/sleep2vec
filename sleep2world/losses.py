from dataclasses import dataclass

import torch
import torch.nn.functional as F


def teacher_sigma(target, length):
    if target.dtype in (torch.float16, torch.bfloat16):
        target = target.float()
    return torch.stack([row[:n].std(dim=0, unbiased=False) for row, n in zip(target, length.tolist())])


def temporal_variance(hidden, lengths, gamma):
    # Keep the population SD exact for monitoring. Only the training penalty needs a stabilized square root.
    variance = torch.stack([row[:n].float().var(dim=0, unbiased=False) for row, n in zip(hidden, lengths, strict=True)])
    sigma = variance.detach().sqrt().mean(dim=1)
    penalty = None if gamma is None else F.relu(gamma - (variance + 1e-8).sqrt()).mean(dim=1)
    return sigma, penalty


def latent_prediction_loss(prediction, target, sigma, mask, beta):
    if sigma is None:
        residual = prediction[mask].float() - target[mask].float()
    else:
        residual = (prediction[mask] - target[mask]) / sigma.expand_as(prediction)[mask]
    if residual.numel() == 0:
        return residual.sum()
    return F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=beta)


def masked_and_future_losses(prediction, target, sigma, mask, horizon, horizons, beta, *, smooth_masked=False):
    residual = prediction[mask].float() - target[mask].float()
    if sigma is not None:
        residual = residual / sigma.expand_as(prediction)[mask]
    blocks = horizon[mask]
    masked = residual[blocks == 0]
    if smooth_masked and masked.numel():
        infill = F.smooth_l1_loss(masked, torch.zeros_like(masked), beta=beta)
    else:
        infill = masked.square().mean() if masked.numel() else masked.sum()
    # Average complete blocks within each sampled horizon, then give each active horizon one vote.
    future = {}
    for k in horizons:
        errors = residual[blocks == k]
        if errors.numel():
            future[k] = F.smooth_l1_loss(errors, torch.zeros_like(errors), beta=beta)
    return infill, torch.stack(list(future.values())).mean() if future else residual[:0].sum(), future


def cls_losses(projected, directions):
    # LingSante-Pulse, Appendix A.4. Compute each side's characteristic function separately.
    with torch.autocast(device_type=projected.device.type, enabled=False):
        left, right = projected.float().unbind(1)
        alignment = (left - right).square().mean() / 4
        projections = projected.float() @ F.normalize(directions.float(), dim=0)
        t = torch.linspace(0, 3, 17, device=projected.device)
        gaussian = (-0.5 * t.square()).exp()
        phase = projections.unsqueeze(-1) * t
        error = (phase.cos().mean(0) - gaussian).square() + phase.sin().mean(0).square()
        sigreg = 2 * 320 * torch.trapezoid(gaussian * error, t, dim=-1).mean()
    return alignment, sigreg, projections.detach()


@torch.no_grad()
def _random_waveform_features(signal, generator):
    # One fresh set of filters for all support and query tokens of this channel.
    kernels = torch.randn(8, 1, 5, device=signal.device, generator=generator)
    wave = F.leaky_relu(F.conv1d(signal[:, None], kernels, padding=2))
    features = [F.adaptive_avg_pool1d(wave, 4).flatten(1)]

    # Zero padding prevents circular wraparound at the token boundary.
    width = signal.size(1)
    centered = signal - signal.mean(1, keepdim=True)
    amplitude = torch.fft.rfft(centered, n=2 * width).abs()
    correlation = torch.fft.irfft(amplitude.square())[:, :width]
    correlation = correlation / correlation[:, :1].clamp_min(1e-12)
    for values, size in ((amplitude.log1p(), 32), (correlation, 16)):
        weights = torch.randn(values.size(1), size, device=signal.device, generator=generator)
        features.append(F.leaky_relu(values @ weights))
    return torch.cat(features, dim=1)


def random_feature_loss(states, signals, lengths, valid, *, generator, ridge):
    """Predict local waveform measurements across disjoint support and query nights."""
    nights = valid.any(dim=1).nonzero().flatten()
    if len(nights) < 2:
        return states[:0].float().sum()
    nights = nights[torch.randperm(len(nights), device=states.device, generator=generator)]
    # Sample up to 16 visible tokens per night without replacement, even for full-night validation.
    valid = valid[nights]
    keys = torch.rand(valid.shape, device=states.device, generator=generator)
    slots = keys.masked_fill(~valid, -1).topk(min(16, valid.size(1)), dim=1).indices
    rows, cols = valid.gather(1, slots).nonzero(as_tuple=True)
    indices = nights[rows], slots[rows, cols]
    with torch.autocast(device_type=states.device.type, enabled=False):
        # Both selected channels are present in every night, packed in batch order.
        offsets = lengths.cumsum(0) - lengths
        targets = _random_waveform_features(signals[offsets[indices[0]] + indices[1]].float(), generator)
        samples = torch.cat((states[indices].float(), targets), dim=1)
        first = rows < len(nights) // 2
        losses = []
        for support in (first, ~first):
            # Support-only centering fits an unpenalized intercept. Differentiate through the fit.
            std, mean = torch.std_mean(samples[support], dim=0, unbiased=False)
            normalized = (samples - mean) / std.masked_fill(std < 1e-6, 1.0)
            x, y = normalized.split((states.size(-1), targets.size(-1)), dim=1)
            design = x[support]
            dual = len(design) < design.size(1)
            gram = design @ design.T if dual else design.T @ design
            gram.diagonal().add_(len(design) * ridge)
            weights = torch.linalg.solve(gram, y[support] if dual else design.T @ y[support])
            if dual:
                weights = design.T @ weights
            losses.append(F.mse_loss(x[~support] @ weights, y[~support]))
        return torch.stack(losses).mean()


def hierarchical_prediction_losses(prediction, target, sigma, mask, beta, horizon, bands):
    state = latent_prediction_loss(prediction, target, sigma, mask & (horizon == 0), beta)
    # Each lead belongs to one band. Short nights may have no targets in the later bands.
    masks = [mask & (horizon == k) for k in bands]
    errors = [latent_prediction_loss(prediction, target, sigma, selected, beta) for selected in masks]
    active = torch.stack([selected.any() for selected in masks])
    return state, torch.stack(errors).sum() / active.sum().clamp_min(1)


def waveform_target(raw, mask):
    # Only visible samples set the per-channel scale of this token.
    count = (~mask).sum(dim=1, keepdim=True)
    mean = raw.masked_fill(mask, 0).sum(dim=1, keepdim=True) / count
    centered = raw - mean
    std = (centered.masked_fill(mask, 0).square().sum(dim=1, keepdim=True) / count).sqrt()
    return centered / std.masked_fill(std < 1e-6, 1)


def waveform_difference_error(prediction, target, mask):
    # Include both edges of the gap, even if a low-rate channel has just one masked sample.
    error = (prediction - target).masked_fill(~mask, 0)
    return error.diff(dim=1).abs()[mask[:, 1:] | mask[:, :-1]]


def waveform_loss(prediction, target, mask, difference_weight, *, smooth_difference=False):
    amplitude = F.smooth_l1_loss(prediction[mask], target[mask])
    difference = waveform_difference_error(prediction, target, mask)
    if smooth_difference:
        difference = F.smooth_l1_loss(difference, torch.zeros_like(difference))
    return amplitude + difference_weight * difference.mean()


@dataclass
class ContrastiveSample:
    anchor_view: torch.Tensor
    anchor_slot: torch.Tensor
    positive_view: torch.Tensor
    positive_slot: torch.Tensor
    negative_view: torch.Tensor
    negative_slot: torch.Tensor
    negative_valid: torch.Tensor


def _draw_outside_range(start, end, total, count, generator):
    """Draw slots with replacement, excluding [start, end) in each row."""
    pool_size = (total - (end - start))[:, None]
    uniform = torch.rand((start.numel(), count), dtype=torch.float64, device="cpu", generator=generator).to(
        start.device
    )
    rank = (uniform * pool_size).long().minimum((pool_size - 1).clamp_min(0))
    valid = (pool_size > 0).expand_as(rank)
    slots = rank + (rank >= start[:, None]) * (end - start)[:, None]
    return slots.masked_fill(~valid, 0), valid


def sample_contrastive_pairs(
    visible_pos,
    visible_len,
    night,
    is_crop,
    *,
    anchors_per_night,
    within_night_negatives,
    cross_night_negatives,
    guard_band_tokens,
    generator,
    channel_ids=None,
    disjoint_channel_mask=None,
) -> ContrastiveSample:
    device = visible_pos.device
    num_views, width = visible_pos.shape
    valid = torch.arange(width, device=device) < visible_len[:, None]
    assert ((visible_pos[:, 1:] > visible_pos[:, :-1]) | ~valid[:, 1:]).all(), "Visible positions must be increasing."
    view, slot = valid.nonzero(as_tuple=True)
    times = visible_pos[view, slot]
    num_positions = int(times.max()) + 1 if times.numel() else 0
    slot_of = visible_pos.new_full((num_views, num_positions), -1)
    slot_of[view, times] = slot
    visible = slot_of >= 0

    # Each view's possible partners occupy a contiguous range in night order.
    order = night.argsort(stable=True)
    ordered_nights = night[order]
    start = torch.searchsorted(ordered_nights, night)
    end = torch.searchsorted(ordered_nights, night, right=True)
    counts = end - start
    a = torch.arange(num_views, device=device).repeat_interleave(counts)
    offset = torch.arange(a.numel(), device=device) - (counts.cumsum(0) - counts)[a]
    b = order[start[a] + offset]
    eligible = (a != b) & (is_crop[a] | is_crop[b])
    if channel_ids is not None:
        eligible &= channel_ids[a] != channel_ids[b]
    if disjoint_channel_mask is not None:
        eligible &= ~(disjoint_channel_mask[a] & disjoint_channel_mask[b]).any(dim=1)
    a, b = a[eligible], b[eligible]
    pair, pos = (visible[a] & visible[b]).nonzero(as_tuple=True)
    a, b = a[pair], b[pair]
    if disjoint_channel_mask is not None:
        # With only same-view negatives, at least one endpoint must lie outside the guard band.
        first = visible_pos[b, 0]
        last = visible_pos[b, visible_len[b] - 1]
        keep = (pos - first > guard_band_tokens) | (last - pos > guard_band_tokens)
        a, b, pos = a[keep], b[keep], pos[keep]

    # A uniform permutation is uniform within each night. Stable grouping preserves
    # that random order, with nights keyed by their first view in the original batch.
    first_view = order[start[a]]
    shuffle = torch.randperm(a.numel(), generator=generator, device="cpu").to(device)
    grouped = shuffle[first_view[shuffle].argsort(stable=True)]
    counts = first_view.bincount(minlength=num_views)
    rank = torch.arange(grouped.numel(), device=device) - (counts.cumsum(0) - counts)[first_view[grouped]]
    selected = grouped[rank < anchors_per_night]
    a, b, pos = a[selected], b[selected], pos[selected]

    # Counts of earlier visible positions give the two slot boundaries of the guard band.
    prefix = F.pad(visible.cumsum(1), (1, 0))
    lo = prefix[b, (pos - guard_band_tokens).clamp_min(0)]
    hi = prefix[b, (pos + guard_band_tokens + 1).clamp_max(num_positions)]
    within_slot, within_valid = _draw_outside_range(lo, hi, visible_len[b], within_night_negatives, generator)
    within_view = b[:, None].expand_as(within_slot).masked_fill(~within_valid, 0)
    if not cross_night_negatives:
        return ContrastiveSample(a, slot_of[a, pos], b, slot_of[b, pos], within_view, within_slot, within_valid)

    # In the packed list of visible tokens, omit the anchor night's entire range.
    offsets = F.pad(visible_len[order].cumsum(0), (1, 0))
    flat, cross_valid = _draw_outside_range(
        offsets[start[a]], offsets[end[a]], offsets[-1], cross_night_negatives, generator
    )
    packed_view = torch.searchsorted(offsets[1:], flat, right=True)
    cross_view = order[packed_view].masked_fill(~cross_valid, 0)
    cross_slot = (flat - offsets[packed_view]).masked_fill(~cross_valid, 0)
    return ContrastiveSample(
        a,
        slot_of[a, pos],
        b,
        slot_of[b, pos],
        torch.cat((within_view, cross_view), dim=1),
        torch.cat((within_slot, cross_slot), dim=1),
        torch.cat((within_valid, cross_valid), dim=1),
    )


def _unit_vectors(z):
    if z.dtype in (torch.float16, torch.bfloat16):
        z = z.float()
    return F.normalize(z, dim=-1)


def dense_info_nce(first, second, lengths, temperature):
    # Position zero is CLS. Each time position compares only nights present at that position.
    valid = torch.arange(first.size(1), device=first.device)[:, None] <= lengths
    valid &= valid.sum(1, keepdim=True) >= 2
    time, labels = valid.nonzero(as_tuple=True)
    if not labels.numel():
        zero = first[:0].float().sum() + second[:0].float().sum()
        return zero, valid.new_empty((2, 0))

    scores = torch.bmm(first.transpose(0, 1), second.permute(1, 2, 0))
    padding = ~valid[time]
    losses, correct = [], []
    for direction in (scores, scores.transpose(1, 2)):
        logits = direction[time, labels].float()
        logits.div_(temperature).masked_fill_(padding, -torch.inf)
        losses.append(F.cross_entropy(logits, labels))
        values, indices = logits.detach().topk(2, dim=1)
        correct.append((indices[:, 0] == labels) & (values[:, 0] > values[:, 1]))
    return torch.stack(losses).mean(), torch.stack(correct)


def token_info_nce(z, sample, temperature, *, return_correct=False):
    if sample.anchor_view.numel() == 0:
        zero = z[:0].sum()
        if return_correct:
            return zero, zero.detach(), sample.anchor_view.bool()
        return zero, zero.detach()
    # For sparse samples, avoid expanding all padded 1024-D time states to float32.
    sparse = sample.negative_view.numel() + 2 * sample.anchor_view.numel() < z.size(0) * z.size(1)
    if not sparse:
        z = _unit_vectors(z)
    anchors = z[sample.anchor_view, sample.anchor_slot]
    positives = z[sample.positive_view, sample.positive_slot]
    negatives = z[sample.negative_view, sample.negative_slot]
    if sparse:
        anchors, positives, negatives = map(_unit_vectors, (anchors, positives, negatives))
    positive_logits = (anchors * positives).sum(-1, keepdim=True) / temperature
    negative_logits = (anchors[:, None] * negatives).sum(-1) / temperature
    negative_logits = negative_logits.masked_fill(~sample.negative_valid, -torch.inf)
    logits = torch.cat((positive_logits, negative_logits), dim=1)
    loss = F.cross_entropy(logits, torch.zeros_like(sample.anchor_view))
    correct = (positive_logits > negative_logits).all(dim=1)
    accuracy = correct.float().mean()
    if return_correct:
        return loss, accuracy, correct
    return loss, accuracy
