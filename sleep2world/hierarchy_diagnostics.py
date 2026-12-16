from itertools import combinations

import torch
import torch.nn.functional as F

from sleep2world.distributed import get_rank_world_size, is_torch_distributed_ready
from sleep2world.losses import sample_contrastive_pairs, token_info_nce, waveform_difference_error

OBJECTIVES = ("local", "observation", "alignment", "state", "future")
TEMPORAL_LAGS_SECONDS = (10, 60, 300, 1800)


@torch.no_grad()
def _night_dynamics(states, positions, width, token_seconds):
    # Participation ratio of the centered covariance, without an eigendecomposition.
    x = states.double()
    variance, mean = torch.var_mean(x, dim=0, unbiased=False)
    centered = x - mean
    gram = centered.T @ centered if len(x) >= x.size(1) else centered @ centered.T
    rank = gram.trace().square() / gram.square().sum().clamp_min(torch.finfo(gram.dtype).tiny)

    # Leave holes at masked positions so lag always means elapsed time, not packed slot distance.
    vectors = torch.stack((x, centered)).float()
    unit = F.normalize(vectors, dim=-1)
    if positions is not None:
        timeline = unit.new_zeros(2, width, unit.size(-1))
        timeline[:, positions] = unit
        unit = timeline
    valid = unit.ne(0).any(-1)
    values = [torch.stack((variance.sqrt().mean(), rank))]
    counts = [torch.ones_like(values[0])]
    for seconds in TEMPORAL_LAGS_SECONDS:
        lag = seconds // token_seconds
        pairs = valid[:, :-lag] & valid[:, lag:]
        dot = (unit[:, :-lag] * unit[:, lag:]).sum(-1)
        # Only include nights with at least one defined pair for this lag and centering.
        counts.append(pairs.sum(1))
        values.append(dot.sum(1) / counts[-1].clamp_min(1))
    return torch.stack((torch.cat(values), torch.cat(counts) > 0))


class TemporalDiagnostics:
    def __init__(self, device, token_seconds=10):
        self.token_seconds = token_seconds
        self.names = ["sigma_mean", "effective_rank"] + [
            f"{kind}_cosine_{seconds}s" for seconds in TEMPORAL_LAGS_SECONDS for kind in ("raw", "centered")
        ]
        self.totals = torch.zeros(2, 2, len(self.names), device=device, dtype=torch.float64)
        self.loss = torch.zeros(2, device=device, dtype=torch.float64)

    @torch.no_grad()
    def update(self, student, positions, visible_lengths, teacher, lengths, penalty):
        if penalty is not None:
            self.loss[0] += penalty.sum()
            self.loss[1] += len(penalty)
        for i, (visible, length) in enumerate(zip(visible_lengths, lengths, strict=True)):
            self.totals += torch.stack(
                (
                    _night_dynamics(student[i, :visible], positions[i, :visible], length, self.token_seconds),
                    _night_dynamics(teacher[i, :length], None, length, self.token_seconds),
                ),
                dim=1,
            )

    def metrics(self):
        if is_torch_distributed_ready():
            torch.distributed.all_reduce(self.totals)
            torch.distributed.all_reduce(self.loss)
        metrics = {}
        if self.loss[1]:
            metrics["val_temporal_variance_loss"] = self.loss[0] / self.loss[1]
        for role, sums, counts in zip(("student", "teacher"), *self.totals, strict=True):
            for name, value, count in zip(self.names, sums, counts.tolist(), strict=True):
                if count:
                    prefix = "val" if name == "sigma_mean" else "val_temporal"
                    metrics[f"{prefix}_{role}_{name}"] = value / count
        return metrics


@torch.no_grad()
def single_channel_alignment(model, batch, valid_nights, cfg, seed):
    available = batch["available_channel_mask"][:valid_nights]
    channels = available.size(1)
    totals = torch.zeros(2, channels, channels, dtype=torch.long, device=available.device)
    if not valid_nights:
        return totals

    # Reuse V2's clean history, not its channel mask. Keep the original packed batch offsets.
    views = batch["views"]
    history = views["view_type"] == 2
    lengths = views["visible_len"][history][:valid_nights]
    positions = views["visible_pos"][history][:valid_nights, : int(lengths.max())]
    night, channel = available.nonzero(as_tuple=True)
    single = dict(
        night=night,
        is_crop=torch.ones_like(night, dtype=torch.bool),
        visible_pos=positions[night],
        visible_len=lengths[night],
        channel_mask=F.one_hot(channel, channels).bool(),
    )
    hidden = model.encode_views({**batch, "views": single})
    row, slot = (torch.arange(positions.size(1), device=night.device) < lengths[night, None]).nonzero(as_tuple=True)
    projected = model.proj_head(hidden[row, slot])
    z = projected.new_zeros(valid_nights, channels, positions.size(1), projected.size(-1))
    z[night[row], channel[row], slot] = projected

    for a, b in combinations(range(channels), 2):
        common = torch.where(available[:, a] & available[:, b])[0]
        if not len(common):
            continue
        paired = common.repeat_interleave(2)
        sample = sample_contrastive_pairs(
            positions[paired],
            lengths[paired],
            paired,
            torch.ones_like(paired, dtype=torch.bool),
            anchors_per_night=cfg.anchors_per_night,
            within_night_negatives=cfg.within_night_negatives,
            cross_night_negatives=cfg.cross_night_negatives,
            guard_band_tokens=cfg.guard_band_tokens,
            generator=torch.Generator().manual_seed(seed),
        )
        # Both views have identical times. Keep each negative's night and slot but always query the target channel.
        sample.negative_view = 2 * (sample.negative_view // 2) + sample.positive_view[:, None] % 2
        pair = z[common[:, None], [a, b]].flatten(0, 1)
        _, _, correct = token_info_nce(pair, sample, cfg.temperature, return_correct=True)
        eligible = sample.negative_valid.any(1)
        for side, (source, target) in enumerate(((a, b), (b, a))):
            selected = eligible & (sample.anchor_view % 2 == side)
            totals[0, source, target] = (correct & selected).sum()
            totals[1, source, target] = selected.sum()
    return totals


class SlotDiagnostics:
    def __init__(self, num_slots, slot_dim, device):
        self.scatter = torch.zeros(num_slots, slot_dim, slot_dim, dtype=torch.float64, device=device)
        self.cosine = self.scatter.new_zeros(num_slots, num_slots)
        self.count = self.scatter.new_zeros(())

    @torch.no_grad()
    def update(self, hidden, length):
        for night, n in zip(hidden, length.tolist(), strict=True):
            slots = night[:n].reshape(n, *self.scatter.shape[:2]).double()
            unit = F.normalize(slots, dim=-1).transpose(0, 1).flatten(1)
            self.cosine.addmm_(unit, unit.T)
            # Center each night before pooling so between-night offsets cannot hide temporal collapse.
            centered = (slots - slots.mean(0)).transpose(0, 1)
            self.scatter.baddbmm_(centered.transpose(1, 2), centered)
            self.count += n

    def metrics(self):
        if is_torch_distributed_ready():
            for value in (self.count, self.scatter, self.cosine):
                torch.distributed.all_reduce(value)
        cosine = self.cosine / self.count
        eigenvalues = torch.linalg.eigvalsh(self.scatter / self.count).clamp_min(0)
        energy = eigenvalues.sum(-1)
        proportions = eigenvalues / energy[:, None].clamp_min(torch.finfo(eigenvalues.dtype).tiny)
        rank = torch.special.entr(proportions).sum(-1).exp().masked_fill(energy == 0, 0)
        metrics = {}
        for i in range(len(cosine)):
            metrics[f"val_slot_{i + 1}_variance"] = eigenvalues[i].mean()
            metrics[f"val_slot_{i + 1}_effective_rank"] = rank[i]
            for j in range(i, len(cosine)):
                metrics[f"val_slot_cosine_{i + 1}_{j + 1}"] = cosine[i, j]
        return metrics


def _interpolate_gap(target, mask):
    # At a token edge hold the only visible endpoint.
    start = mask.long().argmax(dim=1, keepdim=True)
    end = start + mask.sum(dim=1, keepdim=True)
    left = torch.where(start == 0, end, start - 1)
    right = torch.where(end == target.size(1), left, end)
    x = torch.arange(target.size(1), device=target.device)
    weight = ((x - left) / (right - left).clamp_min(1)).clamp(0, 1)
    return torch.lerp(target.gather(1, left), target.gather(1, right), weight)


class WaveformDiagnostics:
    def __init__(self, channels, device, *, plot, smooth_difference=False):
        self.totals = {name: torch.zeros(11, dtype=torch.float64, device=device) for name in channels}
        self.smooth_difference = smooth_difference
        self.plot = plot
        self.examples = {}

    @torch.no_grad()
    def update(self, name, prediction, target, mask):
        if not len(target):
            return
        if self.plot and name not in self.examples:
            self.examples[name] = tuple(x[0].to("cpu", copy=True).numpy() for x in (target, prediction, mask))
        baseline = _interpolate_gap(target, mask)[mask]
        diff = waveform_difference_error(prediction, target, mask)
        pred, truth = prediction[mask].double(), target[mask].double()
        self.totals[name] += torch.stack(
            (
                pred.new_tensor(pred.numel()),
                F.smooth_l1_loss(pred, truth, reduction="sum"),
                (pred - truth).abs().sum(),
                (baseline - truth).abs().sum(),
                pred.new_tensor(diff.numel()),
                diff.double().sum(),
                pred.sum(),
                pred.square().sum(),
                truth.sum(),
                truth.square().sum(),
                F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="sum"),
            )
        )

    def metrics(self, difference_weight):
        totals = torch.stack(list(self.totals.values()))
        rank, size = get_rank_world_size()
        if size > 1:
            torch.distributed.all_reduce(totals)
        if self.plot and size > 1:
            gathered = [None] * size if rank == 0 else None
            torch.distributed.gather_object(self.examples, gathered, dst=0)
            if rank == 0:
                for examples in gathered:
                    for name, example in examples.items():
                        self.examples.setdefault(name, example)
        metrics = {}
        losses = []
        for name, row in zip(self.totals, totals, strict=True):
            n, smooth, error, linear_error, edges, diff, p, pp, t, tt, smooth_diff = row
            if n == 0:
                continue
            losses.append(smooth / n + difference_weight * (smooth_diff if self.smooth_difference else diff) / edges)
            prefix = f"val_waveform_{name}_"
            metrics[prefix + "mae"] = error / n
            metrics[prefix + "diff_mae"] = diff / edges
            variance = tt - t.square() / n
            metrics[prefix + "variance_ratio"] = (pp - p.square() / n).clamp_min(0) / variance.masked_fill(
                variance <= 0, torch.nan
            )
            metrics[prefix + "skill"] = 1 - error / linear_error.masked_fill(linear_error == 0, torch.nan)
        metrics["val_waveform_loss"] = torch.stack(losses).mean()
        return metrics


def gradient_metrics(losses, parameters, *, backbone=()):
    params = tuple(p for p in parameters if p.requires_grad)
    split = len(params)
    params += tuple(p for p in backbone if p.requires_grad)
    gradients, metrics = {}, {}

    def dot(left, right):
        # The branches need not use all the same parameters. Missing coordinates contribute zero.
        products = [torch.dot(left[p], right[p]) for p in left if p in right]
        return torch.stack(products).sum() if products else params[0].new_zeros(())

    for name, loss in losses.items():
        gradients[name] = {}
        if loss.requires_grad:
            values = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
            gradients[name] = {i: g.flatten().float() for i, g in enumerate(values) if g is not None}
    # One backward pass per objective covers both groups without mixing their gradient scales.
    for prefix, indices in (("", range(split)), ("backbone_", range(split, len(params)))):
        if not indices:
            continue
        group = {name: {i: g for i, g in grads.items() if i in indices} for name, grads in gradients.items()}
        norms = {name: dot(g, g).sqrt() for name, g in group.items()}
        for name, norm in norms.items():
            metrics[f"train_grad_norm_{prefix}{name}"] = norm
        for a, b in combinations(losses, 2):
            metrics[f"train_grad_cosine_{prefix}{a}_{b}"] = dot(group[a], group[b]) / (norms[a] * norms[b])
    return metrics
