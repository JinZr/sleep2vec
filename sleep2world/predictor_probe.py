import numpy as np
import torch
import torch.nn.functional as F

from sleep2world.common import get_probe_stage_names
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


class PredictorProbe:
    """Shared-across-leads readouts fitted after each epoch, with no predictor gradients."""

    def __init__(self, cfg, book):
        self.cfg = cfg
        self.book = book
        self.stage = cfg.probe.label_name
        self.names = get_probe_stage_names(self.stage)
        self.events = cfg.probe.events
        self.methods = ["offline", "copy", "forecast"]
        if book is not None:
            self.methods.append("expected_center")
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
        self.stats.clear()

    def _record_codes(self, logits, probs, target):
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
        for k in (1, 5, 20):
            if k <= len(prior):
                stats[f"top{k}_accuracy"] = (best[..., :k] == target[..., None]).any(-1)
                stats[f"prior_top{k}_accuracy"] = (static[:k] == target[..., None]).any(-1)
        self.code_stats.append({name: value.cpu().numpy() for name, value in stats.items()})

    @torch.inference_mode()
    def update(self, batch, night, future, last, offline, prediction, *, train):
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
                if not train:
                    codes = self.book.assign(offline)
                    self._record_codes(prediction, probs, codes)
        if train:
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

    def _probe_metrics(self, metrics, curves):
        leads = self.cfg.probe.forecast.lead_tokens
        y = np.concatenate([r[self.stage] for r in self.records])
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
            for k in self.cfg.probe.forecast.lead_tokens:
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
