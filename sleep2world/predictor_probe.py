import numpy as np
import torch
import torch.nn.functional as F

from sleep2world.codebook_evaluation import code_profiles
from sleep2world.common import get_probe_stage_names
from sleep2world.config import split_probe_tasks
from sleep2world.forecast_probe import _stage_metrics
from sleep2world.probe import fit_ridge


def _night_ranking(y, scores):
    """One night, ranking the final axis. Integrate once per distinct threshold, including ties."""
    scores = np.where(y >= 0, scores, -np.inf)
    order = np.argsort(-scores, axis=-1)
    values = np.take_along_axis(scores, order, axis=-1)
    truth = np.take_along_axis(np.broadcast_to(y, scores.shape), order, axis=-1)
    ends = values != np.concatenate((values[..., 1:], np.full_like(values[..., :1], np.inf)), axis=-1)
    tp = np.maximum.accumulate(np.where(ends, (truth == 1).cumsum(-1), 0), axis=-1)
    fp = np.maximum.accumulate(np.where(ends, (truth == 0).cumsum(-1), 0), axis=-1)
    pos, neg = tp[..., -1], fp[..., -1]
    dpos, dneg = np.diff(tp, prepend=0), np.diff(fp, prepend=0)
    auc = ((tp - dpos / 2) * dneg).sum(-1) / np.maximum(pos * neg, 1)
    ap = (dpos * tp / np.maximum(tp + fp, 1)).sum(-1) / np.maximum(pos, 1)
    return np.where((pos * neg > 0)[..., None], np.stack((auc, ap), axis=-1), np.nan)


def _event_scores(records, task, methods, *, onset):
    nights = []
    for record in records:
        y = record[task]
        if onset:
            y = np.where(record[task, "onset"][:, None], y, -1)
        scores = np.stack([record[task, key] for key in methods])
        # Index zero pools window/lead pairs within this night. The rest rank windows separately at each lead.
        overall = _night_ranking(y.ravel(), scores.reshape(len(methods), -1))
        per_lead = _night_ranking(y.T, scores.transpose(0, 2, 1))
        nights.append(np.concatenate([overall[:, None], per_lead], axis=1))
    eligible = np.isfinite(np.stack(nights)[:, 0, :, 0]).sum(0)
    with np.errstate(invalid="ignore"):
        return np.nansum(nights, axis=0) / eligible[:, None], eligible


def _dynamics(stages, classes):
    """Count only contiguous scored stretches within a single window and trajectory."""
    length = stages.shape[-1]
    x = stages.reshape(-1, length)
    valid = x >= 0
    adjacent = valid[:, :-1] & valid[:, 1:]
    pairs = x[:, :-1][adjacent] * classes + x[:, 1:][adjacent]
    counts = np.bincount(pairs, minlength=classes**2).reshape(classes, classes)
    switches = ((x[:, :-1] != x[:, 1:]) & adjacent).sum(1)
    first = np.flatnonzero(np.column_stack((np.ones(len(x), dtype=bool), x[:, :-1] != x[:, 1:])))
    runs = np.diff(first, append=x.size)[valid.ravel()[first]]
    missing = np.cumsum(~valid, axis=1)
    agreement = []
    for lag in range(1, length):
        scored = valid[:, :-lag] & (missing[:, :-lag] == missing[:, lag:])
        same = (x[:, :-lag] == x[:, lag:]) & scored
        agreement.append(same.sum() / scored.sum() if scored.any() else np.nan)
    with np.errstate(invalid="ignore"):
        transitions = counts / counts.sum(1, keepdims=True)
        switch_rate = switches.sum() / adjacent.sum()
    return dict(
        transitions=transitions,
        switches=switches[valid.all(1)],
        runs=runs,
        agreement=agreement,
        switch_rate=switch_rate,
    )


class PredictorProbe:
    """Shared-across-leads readouts fitted after each epoch, with no predictor gradients."""

    def __init__(self, cfg, book):
        self.cfg = cfg
        self.book = book
        self.stage, self.events = split_probe_tasks(cfg.probe.predictor.tasks)
        self.names = get_probe_stage_names(self.stage)
        self.methods = ["offline", "copy", "forecast"]
        if book is not None:
            self.methods.append("expected_center")
        self.ar = cfg.model.generation.mode == "ar"
        if self.ar:
            self.methods.append("greedy")
            self.stage_counts = torch.zeros(len(book.centers), len(self.names), dtype=torch.long)
        self.stats = {}
        self.records = []
        self.examples = []
        self.code_stats = []

    def _accumulate(self, labels, features):
        for task, y in labels.items():
            valid = y >= 0
            target = F.one_hot(y[valid], len(self.names)) if task == self.stage else y[valid].unsqueeze(-1)
            for method, values in features.items():
                x = F.pad(values[valid].double(), (0, 1), value=1)
                if (task, method) not in self.stats:
                    size = x.shape[-1]
                    self.stats[task, method] = x.new_zeros(size, size), x.new_zeros(target.shape[1], size)
                gram, sums = self.stats[task, method]
                gram.addmm_(x.T, x)
                sums.addmm_(target.double().T, x)

    @torch.inference_mode()
    def fit(self):
        if not self.stats:
            raise ValueError("No complete training windows for predictor probes.")
        self.weights = {key: fit_ridge(*pair, f"predictor probe {key}") for key, pair in self.stats.items()}
        if self.ar:
            # Each code is drawn as its most frequent stage on scored training windows only.
            counts = self.stage_counts
            self.code_stages = counts.argmax(1).masked_fill(counts.sum(1) == 0, -1).to(torch.int8).numpy()
        self.stats.clear()

    def _record_codes(self, logits, probs, target, greedy, teacher_forced):
        counts = self.book.cluster_counts.to(logits.device).double()
        prior = counts / counts.sum()
        entropy = torch.special.entr(probs).sum(-1)
        best = logits.topk(min(20, len(prior)), dim=-1).indices
        static = prior.topk(best.shape[-1]).indices
        stats = {
            "nll": -logits.float().log_softmax(-1).gather(-1, target[..., None]).squeeze(-1),
            "prior_nll": -prior.log()[target],
            "entropy": entropy,
            "effective_codes": entropy.exp(),
            "confidence": probs.amax(-1),
        }
        if self.ar:
            for name, scores in (("greedy", greedy), ("teacher_forced", teacher_forced)):
                stats[name + "_nll"] = -scores.float().log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
            stats["nll_gap"] = stats["nll"] - stats["teacher_forced_nll"]
        for k in (1, 5, 20):
            if k <= len(prior):
                stats[f"top{k}_accuracy"] = (best[..., :k] == target[..., None]).any(-1)
                stats[f"prior_top{k}_accuracy"] = (static[:k] == target[..., None]).any(-1)
        self.code_stats.append({name: value.cpu().numpy() for name, value in stats.items()})

    @torch.inference_mode()
    def update(
        self,
        batch,
        night,
        future,
        last,
        offline,
        prediction,
        *,
        train,
        greedy=None,
        sampled_codes=None,
        teacher_forced=None,
    ):
        if not len(night):
            return
        labels = {self.stage: batch["probe_labels"][night[:, None], future]}
        for task in self.events:
            seconds = batch["probe_events"][task][night[:, None], future]
            labels[task] = seconds.amax(-1).masked_fill((seconds < 0).any(-1), -1)
        features = {"offline": offline, "copy": last[:, None].expand_as(offline), "forecast": prediction}
        if self.book is not None:
            with torch.autocast(prediction.device.type, enabled=False):
                probs = prediction.float().softmax(-1)
                features["forecast"] = probs
                features["expected_center"] = probs @ self.book.centers.to(probs.device)
                if self.ar:
                    features["greedy"] = greedy.float().softmax(-1)
                if self.ar or not train:
                    codes = self.book.assign(offline)
                if not train:
                    self._record_codes(prediction, probs, codes, greedy, teacher_forced)
        if train:
            if self.ar:
                profile = code_profiles(codes, {self.stage: labels[self.stage]}, len(self.book.centers))
                self.stage_counts += profile[self.stage].cpu()
            self._accumulate(labels, features)
            return

        values = dict(labels)
        for (task, method), w in self.weights.items():
            score = features[method].double() @ w[:-1] + w[-1]
            values[task, method] = score if task == self.stage else score.squeeze(-1)
        history = future[:, :1] - torch.arange(1, 11, device=night.device)
        for task in self.events:
            seconds = batch["probe_events"][task][night[:, None], history.clamp_min(0)]
            values[task, "onset"] = (history[:, -1] >= 0) & (seconds == 0).all(dim=(1, 2))
        arrays = {key: value.cpu().numpy() for key, value in values.items()}
        if self.ar:
            paths = torch.cat((codes[:, None], greedy.argmax(-1)[:, None], sampled_codes), dim=1)
            arrays["paths"] = self.code_stages[paths.cpu().numpy()]
        ids = night.cpu().numpy()
        for index in np.unique(ids):
            indices = np.flatnonzero(ids == index)
            record = {key: array[indices] for key, array in arrays.items()}
            self.records.append(record)
            # Match the same well-labelled examples across epochs without selecting on predictions.
            coverage = sum((record[key] >= 0).sum(1) for key in labels)
            row = coverage.argmax()
            if len(self.examples) < 3 or coverage[row] > self.examples[-1][0]:
                example = {key: array[row] for key, array in record.items()}
                if self.book is not None:
                    example["codes"] = codes[indices[row]].cpu().numpy()
                    example["probabilities"] = probs[indices[row]].cpu().numpy()
                self.examples.append((coverage[row], example))
                self.examples.sort(key=lambda item: -item[0])
                self.examples = self.examples[:3]

    def _ar_metrics(self, y, metrics, curves):
        paths = np.concatenate([r["paths"] for r in self.records])
        paths = np.where(y[:, None, :] >= 0, paths, -1)
        for name, x in (("annotated", y), ("teacher", paths[:, 0]), ("greedy", paths[:, 1]), ("sampled", paths[:, 2:])):
            stats = _dynamics(x, len(self.names))
            curves["dynamics", name] = stats
            metrics[f"val_ar_{name}_stage_switch_rate"] = stats["switch_rate"]
        # Count disagreements between distinct, decoded samples for the same window and lead.
        samples = paths[:, 2:]
        n = (samples >= 0).sum(1)
        pairs = (n * (n - 1)).sum(0)
        same = np.zeros_like(pairs)
        for stage in range(len(self.names)):
            k = (samples == stage).sum(1)
            same += (k * (k - 1)).sum(0)
        with np.errstate(invalid="ignore"):
            curves["sample_disagreement"] = 1 - same / pairs
            metrics["val_ar_sample_stage_disagreement"] = 1 - same.sum() / pairs.sum()

    def _probe_metrics(self, metrics, curves):
        leads = self.cfg.probe.predictor.lead_tokens
        y = np.concatenate([r[self.stage] for r in self.records])
        if self.ar:
            self._ar_metrics(y, metrics, curves)
        metrics[f"val_probe_{self.stage}_scored_tokens"] = int((y >= 0).sum())
        for method in self.methods:
            prefix = f"val_probe_{self.stage}_{method}"
            pred = np.concatenate([r[self.stage, method].argmax(-1) for r in self.records])
            valid = y >= 0
            overall = _stage_metrics(y[valid], pred[valid], self.names)
            metrics.update({f"{prefix}_{name}": score for name, score in overall.items()})
            series = {"macro_f1": [], "accuracy": []}
            for j in range(y.shape[1]):
                mask = valid[:, j]
                score = _stage_metrics(y[mask, j], pred[mask, j], self.names)
                for key in series:
                    series[key].append(score[key])
                if j + 1 in leads:
                    for key in ("macro_f1", "accuracy", "kappa"):
                        metrics[f"{prefix}_lead{j + 1}_{key}"] = score[key]
            for key, line in series.items():
                curves[self.stage, method, key] = line
        for task in self.events:
            for onset in (False, True):
                result, eligible = _event_scores(self.records, task, self.methods, onset=onset)
                suffix = "_onset" if onset else ""
                for k in (0, *leads):
                    lead = f"_lead{k}" if k else ""
                    metrics[f"val_probe_{task}{lead}{suffix}_eligible_nights"] = int(eligible[k])
                    for method, series in zip(self.methods, result, strict=True):
                        prefix = f"val_probe_{task}_{method}{lead}{suffix}"
                        metrics[prefix + "_night_auroc"], metrics[prefix + "_night_auprc"] = series[k]
                for method, series in zip(self.methods, result, strict=True):
                    curves[task, method, onset] = series[1:]

    def _code_metrics(self, metrics, curves):
        stats = {k: np.concatenate([r[k] for r in self.code_stats]) for k in self.code_stats[0]}
        for key, value in stats.items():
            metrics[f"val_codebook_{key}"] = value.mean()
            curves[key] = value.mean(0)
            for k in self.cfg.probe.predictor.lead_tokens:
                metrics[f"val_codebook_lead{k}_{key}"] = curves[key][k - 1]
        confidence = stats["confidence"].ravel()
        correct = stats["top1_accuracy"].ravel()
        bins = np.searchsorted(np.linspace(0, 1, 11)[1:-1], confidence, side="right")
        counts = np.bincount(bins, minlength=10)
        predicted = np.bincount(bins, weights=confidence, minlength=10)
        observed = np.bincount(bins, weights=correct, minlength=10)
        metrics["val_codebook_top1_ece"] = np.abs(predicted - observed).sum() / len(confidence)
        active = counts > 0
        curves["calibration"] = predicted[active] / counts[active], observed[active] / counts[active]

    def compute(self, epoch):
        from sleep2world.visualization.predictor import render_predictor

        if not self.records:
            raise ValueError("No complete validation windows for predictor probes.")
        metrics, curves = {}, {}
        self._probe_metrics(metrics, curves)
        if self.book is not None:
            self._code_metrics(metrics, curves)
        images = render_predictor(epoch, self, curves)
        return {name: float(value) for name, value in metrics.items()}, images
