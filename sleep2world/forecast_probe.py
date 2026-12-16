import zlib

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
import torch.nn.functional as F

from sleep2world.common import get_probe_stage_names, remap_stage_labels
from sleep2world.config import ClinicalProbeConfig, split_probe_tasks
from sleep2world.distributed import get_rank_world_size
from sleep2world.probe import fit_ridge

TEACHER_LAGS = (1, 4, 20, 60)


def sample_targets(ids, lengths, config, *, val_seed, train_epoch):
    # Draw before looking at any labels. Every lead and readout shares these target positions.
    first = config.context_tokens + config.max_lead - 1
    # Clinical cutoffs and targets both end on complete 30-second stage epochs.
    stride = 30 // config.token_seconds if isinstance(config, ClinicalProbeConfig) else 1
    training = train_epoch is not None
    limit = config.train_targets_per_night if training else config.val_targets_per_night
    seed = torch.initial_seed() if training else val_seed
    indices = []
    for night_id, length in zip(ids, lengths.tolist(), strict=True):
        salt = zlib.crc32(f"forecast/{train_epoch}/{night_id}".encode())
        generator = torch.Generator().manual_seed((seed + salt) % (2**64))
        slots = torch.randperm(len(range(first, length, stride)), generator=generator)[:limit]
        indices.append(slots.sort().values * stride + first)
    return indices


def _forecast_history(teacher, inputs, night, target, config, lead, *, channel_mask=None):
    # Only token-local inputs are shared with the full-night pass. Re-encode each history independently.
    h = config.context_tokens
    chunk = 1 if config.attention == "causal" else None
    end = target[:, None] - lead
    visible = end + torch.arange(1 - h, 1, device=inputs.device)
    future = end + torch.arange(1, lead + 1, device=inputs.device)
    hidden = teacher.encode_inputs(
        inputs[night[:, None], visible],
        visible,
        torch.ones_like(visible, dtype=torch.bool),
        chunk,
        channel_mask=channel_mask,
    )
    return hidden, visible, torch.full_like(night, h), future, torch.full_like(night, lead)


def forecast_features(teacher, inputs, night, target, config, lead):
    history = _forecast_history(teacher, inputs, night, target, config, lead)
    hidden = history[0]
    output = teacher.predictor(*history)
    return hidden[:, -1].clone(), output


def _forecast_windows(batch, count, config, val_seed, train_epoch):
    length = batch["length"][:count]
    selected = sample_targets(batch["id"][:count], length, config, val_seed=val_seed, train_epoch=train_epoch)
    sizes = [len(row) for row in selected]
    if not sum(sizes):
        return None
    target = torch.cat(selected).to(length.device)
    night = torch.arange(count).repeat_interleave(torch.tensor(sizes)).to(length.device)
    return night, target, sizes


def _stage_metrics(y, pred, names):
    n = len(names)
    matrix = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    actual, predicted = matrix.sum(1), matrix.sum(0)
    active = actual > 0
    with np.errstate(invalid="ignore"):
        accuracy = matrix.trace() / matrix.sum()
        expected = (actual @ predicted) / matrix.sum() ** 2
        recall = matrix.diagonal() / actual
        share = predicted / matrix.sum()
        kappa = (accuracy - expected) / (1 - expected)
    return {
        "macro_f1": (2 * matrix.diagonal()[active] / (actual + predicted)[active]).mean() if active.any() else np.nan,
        "accuracy": accuracy,
        "kappa": kappa,
        **{f"recall_{label}": recall[i] for i, label in enumerate(names)},
        **{f"predicted_fraction_{label}": share[i] for i, label in enumerate(names)},
    }


def _event_metrics(truth, scores, nights, prefix, subset):
    def auc(y, x):
        return roc_auc_score(y, x), average_precision_score(y, x)

    metrics = {subset + "positive_fraction": truth.mean() if len(truth) else np.nan}
    eligible = []
    for night in np.unique(nights):
        rows = np.flatnonzero(nights == night)
        y = truth[rows]
        if y.min() != y.max():
            eligible.append(rows)
    metrics[subset + "eligible_nights"] = len(eligible)
    valid = len(truth) and truth.min() != truth.max()
    for method, x in scores.items():
        per_night = [auc(truth[rows], x[rows]) for rows in eligible]
        key = prefix + method + "_"
        metrics[key + "night_auroc"], metrics[key + "night_auprc"] = (
            np.mean(per_night, axis=0) if eligible else (np.nan, np.nan)
        )
        metrics[key + "pooled_auroc"], metrics[key + "pooled_auprc"] = auc(truth, x) if valid else (np.nan, np.nan)
    return metrics


class ForecastProbe:
    def __init__(self, probe_config, val_seed, *, plot=False):
        self.cfg = probe_config.predictor
        self.val_seed = val_seed
        self.plot = plot
        self.tasks = self.cfg.tasks
        self.stage, self.events = split_probe_tasks(self.tasks)
        self.names = get_probe_stage_names(self.stage) if self.stage else None
        self.methods = ["offline_matched"]
        for lead in self.cfg.lead_tokens:
            self.methods.extend((f"copy_lead{lead}", f"forecast_lead{lead}"))

    def reset(self, device, hidden_size):
        self.stats = {}
        for task in self.tasks:
            outputs = len(self.names) if task == self.stage else 1
            for method in self.methods:
                gram = torch.zeros(hidden_size + 1, hidden_size + 1, device=device, dtype=torch.float64)
                self.stats[task, method] = gram, gram.new_zeros(outputs, hidden_size + 1)

    def fit(self):
        self.weights = {key: fit_ridge(*stats, f"probe.predictor {key}") for key, stats in self.stats.items()}
        self.stats.clear()
        self.records = []
        self.example = None
        self.moments = next(iter(self.weights.values())).new_zeros(len(self.cfg.lead_tokens), 3)
        self.distances = self.moments.new_zeros(len(TEACHER_LAGS), 2)

    def _accumulate(self, features, labels):
        for task, y in labels.items():
            valid = y >= 0
            target = F.one_hot(y[valid], len(self.names)) if task == self.stage else y[valid, None]
            for method, hidden in features.items():
                x = F.pad(hidden[valid].double(), (0, 1), value=1)
                gram, sums = self.stats[task, method]
                gram.addmm_(x.T, x)
                sums.addmm_(target.double().T, x)

    def _teacher_distances(self, full, length, sigma):
        for row, n, scale in zip(full, length.tolist(), sigma, strict=True):
            x = row[:n].float()
            for i, lag in enumerate(TEACHER_LAGS):
                if lag < n:
                    delta = (x[lag:] - x[:-lag]) / scale
                    self.distances[i, 0] += delta.square_().mean(-1).sum(dtype=torch.float64)
                    self.distances[i, 1] += n - lag

    def _forecast_moments(self, features, sizes):
        def centered(x):
            return torch.cat([row - row.mean(0) for row in x.double().split(sizes) if len(row)])

        target = centered(features["offline_matched"])
        for i, lead in enumerate(self.cfg.lead_tokens):
            pred = centered(features[f"forecast_lead{lead}"])
            self.moments[i] += torch.stack((pred.square().sum(), target.square().sum(), (pred * target).sum()))

    def _features(self, teacher, inputs, full, stages, night, target, *, plot):
        features = {"offline_matched": full[night, target]}
        for lead in self.cfg.lead_tokens:
            copies, predictions = [], []
            # Bound the number of simultaneous windows even for large validation batches.
            for rows, positions in zip(night.split(128), target.split(128), strict=True):
                last, block = forecast_features(teacher, inputs, rows, positions, self.cfg, lead)
                copies.append(last)
                predictions.append(block[:, -1].clone())
                if plot and self.stage and self.example is None and lead == self.cfg.max_lead:
                    # Decode the complete block with a single common head, separate from the lead-specific scores.
                    future = positions[0] + torch.arange(1 - lead, 1, device=target.device)
                    observed = full[rows[0], future]
                    paths = torch.stack((observed, last[0].expand_as(observed), block[0]))
                    w = self.weights[self.stage, "offline_matched"]
                    scores = paths.double() @ w[:-1] + w[-1]
                    self.example = scores.cpu().numpy(), stages[rows[0], future].cpu().numpy()
            features[f"copy_lead{lead}"] = torch.cat(copies)
            features[f"forecast_lead{lead}"] = torch.cat(predictions)
        return features

    @torch.no_grad()
    def update(self, teacher, inputs, full, batch, count, sigma, *, train_epoch):
        length = batch["length"][:count]
        if train_epoch is None:
            self._teacher_distances(full[:count], length, sigma[:count])
        windows = _forecast_windows(batch, count, self.cfg, self.val_seed, train_epoch)
        if windows is None:
            return
        night, target, sizes = windows
        stages = remap_stage_labels(batch["probe_labels"], self.stage) if self.stage else None
        labels = {self.stage: stages[night, target]} if self.stage else {}
        for name in self.events:
            seconds = batch["probe_events"][name][night, target]
            labels[name] = seconds.amax(-1).masked_fill((seconds < 0).any(-1), -1)

        features = self._features(teacher, inputs, full, stages, night, target, plot=self.plot and train_epoch is None)
        if train_epoch is not None:
            self._accumulate(features, labels)
            return

        self._forecast_moments(features, sizes)
        # Keep only per-target labels and readouts, grouped by night for macro ranking metrics.
        values = dict(labels)
        for (name, method), weights in self.weights.items():
            scores = features[method].double() @ weights[:-1] + weights[-1]
            values[name, method] = scores.argmax(-1) if name == self.stage else scores[:, 0]
        for lead in self.cfg.lead_tokens:
            end = target - lead
            if self.stage:
                values[self.stage, lead] = stages[night, end]
            history = end[:, None] - torch.arange(10, device=length.device)
            for name in self.events:
                seconds = batch["probe_events"][name][night[:, None], history.clamp_min(0)]
                values[name, lead] = (end >= 9) & (seconds == 0).all(dim=(1, 2))
        arrays = {key: value.cpu().numpy() for key, value in values.items()}
        start = 0
        for size in sizes:
            if size:
                self.records.append({key: x[start : start + size] for key, x in arrays.items()})
                start += size

    def _score_records(self, records):
        data = {key: np.concatenate([r[key] for r in records]) for key in records[0]}
        nights = np.repeat(np.arange(len(records)), [len(r[self.tasks[0]]) for r in records])
        metrics = {}
        for task in self.tasks:
            y = data[task]
            valid = y >= 0
            prefix = f"val_probe_{task}_"
            metrics[prefix + "matched_tokens"] = int(valid.sum())
            scores = {method: data[task, method][valid] for method in self.methods}
            if task == self.stage:
                for method, pred in scores.items():
                    result = _stage_metrics(y[valid], pred, self.names)
                    metrics.update({prefix + method + "_" + k: v for k, v in result.items()})
            else:
                metrics.update(_event_metrics(y[valid], scores, nights[valid], prefix, prefix + "matched_"))
            for lead in self.cfg.lead_tokens:
                history = data[task, lead]
                methods = {
                    f"offline_matched_lead{lead}": data[task, "offline_matched"],
                    f"copy_lead{lead}": data[task, f"copy_lead{lead}"],
                    f"forecast_lead{lead}": data[task, f"forecast_lead{lead}"],
                }
                if task == self.stage:
                    masks = {
                        "changed": valid & (history >= 0) & (history != y),
                        "unchanged": valid & (history == y),
                    }
                    compare = ["macro_f1", "changed_macro_f1", "unchanged_macro_f1"]
                    for subset, mask in masks.items():
                        metrics[prefix + f"lead{lead}_{subset}_tokens"] = int(mask.sum())
                        for method, pred in methods.items():
                            key = prefix + f"{method}_{subset}_macro_f1"
                            metrics[key] = _stage_metrics(y[mask], pred[mask], self.names)["macro_f1"]
                else:
                    mask = valid & history
                    key = prefix + f"lead{lead}_onset_"
                    metrics[key + "tokens"] = int(mask.sum())
                    scores = {f"{method}_onset": pred[mask] for method, pred in methods.items()}
                    metrics.update(_event_metrics(y[mask], scores, nights[mask], prefix, key))
                    compare = ["night_auroc", "night_auprc", "onset_night_auroc", "onset_night_auprc"]
                for metric in compare:
                    metrics[prefix + f"forecast_minus_copy_lead{lead}_{metric}"] = (
                        metrics[prefix + f"forecast_lead{lead}_{metric}"]
                        - metrics[prefix + f"copy_lead{lead}_{metric}"]
                    )
        return {key: float(value) for key, value in metrics.items()}

    def metrics(self):
        _, size = get_rank_world_size()
        if size > 1:
            for totals in (self.distances, self.moments):
                torch.distributed.all_reduce(totals)
        metrics = _forecast_metrics(self.records, self._score_records)
        for lag, (total, count) in zip(TEACHER_LAGS, self.distances):
            metrics[f"val_teacher_lag{lag}_distance"] = total / count
        for lead, (pred, target, covariance) in zip(self.cfg.lead_tokens, self.moments):
            metrics[f"val_forecast_lead{lead}_variance_ratio"] = pred / target
            metrics[f"val_forecast_lead{lead}_regression_slope"] = covariance / pred
        return metrics


def _forecast_metrics(records, score_records):
    rank, size = get_rank_world_size()
    if size > 1:
        gathered = [None] * size if rank == 0 else None
        torch.distributed.gather_object(records, gathered, dst=0)
        if rank == 0:
            records = [r for part in gathered for r in part]
    results = [score_records(records) if rank == 0 and records else None]
    if size > 1:
        torch.distributed.broadcast_object_list(results, src=0)
    if results[0] is None:
        raise ValueError("probe.predictor: no validation night covers the context and longest lead.")
    return results[0]


def clinical_targets(batch, night, target, config):
    """Score the five-minute window ending at target. Missing and censored labels use -1."""
    tasks = config.tasks
    labels = {}
    cutoff = target - config.window_tokens
    if "stage_transition" in tasks:
        stride = 30 // config.token_seconds
        positions = cutoff[:, None] // stride + torch.arange(config.window_tokens // stride + 1, device=target.device)
        stages = batch["probe_labels"][night[:, None], positions]
        changed = (stages[:, 1:] != stages[:, :-1]).any(1)
        labels["stage_transition"] = changed.long().masked_fill((stages < 0).any(1), -1)
    if tasks == ["stage_transition"]:
        return labels

    events = batch["probe_events"]["ah_event"].flatten(1)
    start = (cutoff + 1) * config.token_seconds
    seconds = start[:, None] + torch.arange(300, device=target.device)
    future = events[night[:, None], seconds]
    valid = (future >= 0).all(1)
    burden = (future == 1).sum(1)
    if "respiratory_burden" in tasks:
        labels["respiratory_burden"] = burden.masked_fill(~valid, -1)
    if "respiratory_onset" in tasks:
        clear = (events[night[:, None], seconds - 300] == 0).all(1)
        labels["respiratory_onset"] = (burden > 0).long().masked_fill(~(valid & clear), -1)
    if "respiratory_duration" in tasks:
        # Follow the first new onset beyond the window for duration alone.
        previous = events[night[:, None], seconds - 1]
        starts = (previous == 0) & (future == 1)
        first = start + starts.long().argmax(1)
        padded = F.pad(events, (0, 1), value=-1)
        index = torch.arange(padded.size(1), device=target.device)
        stops = torch.where(padded != 1, index, padded.size(1)).flip(1).cummin(1).values.flip(1)
        stop = stops[night, first]
        complete = valid & (previous[:, 0] >= 0) & starts.any(1) & (padded[night, stop] == 0)
        labels["respiratory_duration"] = (stop - first).masked_fill(~complete, -1)
    return labels


class ClinicalForecastProbe:
    def __init__(self, probe_config, val_seed, *, plot=False, fused=False, same_channel=False):
        self.cfg = probe_config.predictor
        self.tasks = self.cfg.tasks
        self.channels = probe_config.input_channels
        self.fused = fused
        self.same_channel = same_channel
        self.val_seed = val_seed
        self.plot = plot

    def destinations(self, source):
        if self.same_channel:
            return [source]
        return ["fused"] if self.fused else self.channels

    def reset(self, device, hidden_size):
        self.stats = {}
        for source in self.channels:
            for dest in [None, *self.destinations(source)]:
                for task in self.tasks:
                    gram = torch.zeros(hidden_size + 1, hidden_size + 1, device=device, dtype=torch.float64)
                    self.stats[source, dest, task] = gram, gram.new_zeros(1, hidden_size + 1)

    def fit(self):
        self.weights = {key: fit_ridge(*stats, f"probe.predictor {key}") for key, stats in self.stats.items()}
        self.stats.clear()
        self.records = []

    def _features(self, teacher, inputs, night, target, *, source=None):
        destinations = self.destinations(source)
        parts = {dest: [] for dest in [None, *destinations]}
        names = list(teacher.tokenizer_mapping)
        for rows, positions in zip(night.split(128), target.split(128), strict=True):
            mask = None
            if self.fused or self.same_channel:
                mask = F.one_hot(torch.full_like(rows, names.index(source)), len(names)).bool()
            history = _forecast_history(
                teacher, inputs, rows, positions, self.cfg, self.cfg.window_tokens, channel_mask=mask
            )
            parts[None].append(history[0][:, -1].clone())
            for dest in destinations:
                if self.fused or self.same_channel:
                    block = teacher.predictor(*history)
                else:
                    channel = torch.full_like(rows, names.index(dest))
                    block = teacher.predictor(*history, target_channel=channel)
                parts[dest].append(block.float().mean(1))
        return {dest: torch.cat(rows) for dest, rows in parts.items()}

    @torch.no_grad()
    def update(self, teacher, inputs, batch, count, source, *, train_epoch):
        windows = _forecast_windows(batch, count, self.cfg, self.val_seed, train_epoch)
        if windows is None:
            return
        night, target, sizes = windows
        labels = clinical_targets(batch, night, target, self.cfg)
        values = dict(labels)
        for dest, hidden in self._features(teacher, inputs, night, target, source=source).items():
            x = F.pad(hidden.double(), (0, 1), value=1)
            for task, y in labels.items():
                key = source, dest, task
                if train_epoch is not None:
                    valid = y >= 0
                    gram, sums = self.stats[key]
                    rows = x[valid]
                    gram.addmm_(rows.T, rows)
                    sums.addmm_(y[valid].double()[None], rows)
                else:
                    values[dest, task] = (x @ self.weights[key])[:, 0]
        if train_epoch is None:
            arrays = {k: v.cpu().numpy() for k, v in values.items()}
            offset = 0
            for size in sizes:
                if size:
                    self.records.append((source, {k: v[offset : offset + size] for k, v in arrays.items()}))
                    offset += size

    def _score_records(self, records):
        metrics = {}
        for source in self.channels:
            rows = [record for channel, record in records if channel == source]
            data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
            nights = np.repeat(np.arange(len(rows)), [len(r[self.tasks[0]]) for r in rows])
            for task in self.tasks:
                valid = data[task] >= 0
                truth = data[task][valid]
                prefix = f"val_forecast_{task}_5min_{source}_"
                metrics[prefix + "windows"] = int(valid.sum())
                scores = {"copy": data[None, task][valid]}
                scores.update({f"to_{dest}": data[dest, task][valid] for dest in self.destinations(source)})
                if task in ("stage_transition", "respiratory_onset"):
                    metrics.update(_event_metrics(truth, scores, nights[valid], prefix, prefix))
                    if task == "respiratory_onset":
                        for name, score in scores.items():
                            specificity = np.nan
                            if len(np.unique(truth)) == 2:
                                fpr, tpr, _ = roc_curve(truth, score, drop_intermediate=False)
                                specificity = 1 - fpr[tpr >= 0.9][0]
                            metrics[prefix + name + "_pooled_specificity_at_90_sensitivity"] = specificity
                else:
                    for name, score in scores.items():
                        seconds = np.maximum(score, 0)
                        if task == "respiratory_burden":
                            seconds = seconds.clip(max=300)
                        metrics[prefix + name + "_mae_seconds"] = (
                            np.abs(seconds - truth).mean() if len(truth) else np.nan
                        )
        return {key: float(value) for key, value in metrics.items()}

    def metrics(self):
        return _forecast_metrics(self.records, self._score_records)
