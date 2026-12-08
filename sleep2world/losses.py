from dataclasses import dataclass

import torch
import torch.nn.functional as F


def teacher_sigma(target, length):
    if target.dtype in (torch.float16, torch.bfloat16):
        target = target.float()
    return torch.stack([row[:n].std(dim=0, unbiased=False) for row, n in zip(target, length.tolist())])


def latent_prediction_loss(prediction, target, sigma, mask, beta):
    residual = (prediction[mask] - target[mask]) / sigma.expand_as(prediction)[mask]
    if residual.numel() == 0:
        return residual.sum()
    return F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=beta)


@dataclass
class ContrastiveSample:
    anchor_view: torch.Tensor
    anchor_slot: torch.Tensor
    positive_view: torch.Tensor
    positive_slot: torch.Tensor
    negative_view: torch.Tensor
    negative_slot: torch.Tensor
    negative_valid: torch.Tensor


def _draw_negatives(pool, count, generator):
    if not pool:
        return [(-1, -1)] * count
    indices = torch.randint(len(pool), (count,), generator=generator)
    return [pool[i] for i in indices.tolist()]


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
) -> ContrastiveSample:
    slots = [
        {pos: slot for slot, pos in enumerate(row[:n])} for row, n in zip(visible_pos.tolist(), visible_len.tolist())
    ]
    nights = night.tolist()
    crops = is_crop.tolist()
    pairs = []
    negatives = []
    for night_id in dict.fromkeys(nights):
        views = [v for v, owner in enumerate(nights) if owner == night_id]
        candidates = [
            (a, slot, b, slots[b][pos], pos)
            for a in views
            for b in views
            if a != b and (crops[a] or crops[b])
            for pos, slot in slots[a].items()
            if pos in slots[b]
        ]
        cross_pool = [(v, slot) for v, owner in enumerate(nights) if owner != night_id for slot in slots[v].values()]
        selected = torch.randperm(len(candidates), generator=generator)[:anchors_per_night]
        for i in selected.tolist():
            a, anchor_slot, b, positive_slot, pos = candidates[i]
            pairs.append((a, anchor_slot, b, positive_slot))
            within_pool = [(b, slot) for t, slot in slots[b].items() if abs(t - pos) > guard_band_tokens]
            negatives.append(
                _draw_negatives(within_pool, within_night_negatives, generator)
                + _draw_negatives(cross_pool, cross_night_negatives, generator)
            )

    device = visible_pos.device
    pairs = torch.tensor(pairs, dtype=torch.long, device=device).reshape(-1, 4)
    width = within_night_negatives + cross_night_negatives
    negatives = torch.tensor(negatives, dtype=torch.long, device=device).reshape(-1, width, 2)
    valid = negatives[:, :, 0] >= 0
    negative_view, negative_slot = negatives.clamp_min(0).unbind(-1)
    return ContrastiveSample(*pairs.unbind(-1), negative_view, negative_slot, valid)


def token_info_nce(z, sample, temperature):
    if sample.anchor_view.numel() == 0:
        zero = z[:0].sum()
        return zero, zero.detach()
    if z.dtype in (torch.float16, torch.bfloat16):
        z = z.float()
    z = F.normalize(z, dim=-1)
    anchors = z[sample.anchor_view, sample.anchor_slot]
    positives = z[sample.positive_view, sample.positive_slot]
    negatives = z[sample.negative_view, sample.negative_slot]
    positive_logits = (anchors * positives).sum(-1, keepdim=True) / temperature
    negative_logits = (anchors[:, None] * negatives).sum(-1) / temperature
    negative_logits = negative_logits.masked_fill(~sample.negative_valid, -torch.inf)
    logits = torch.cat((positive_logits, negative_logits), dim=1)
    loss = F.cross_entropy(logits, torch.zeros_like(sample.anchor_view))
    accuracy = (positive_logits > negative_logits).all(dim=1).float().mean()
    return loss, accuracy
