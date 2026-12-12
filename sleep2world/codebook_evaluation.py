from dataclasses import dataclass

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score
import torch
import torch.nn.functional as F

from sleep2world.codebook import normalized_features
from sleep2world.common import get_probe_stage_names
from sleep2world.forecast_probe import TEACHER_LAGS, _event_metrics, _stage_metrics
from sleep2world.probe import fit_ridge

EVENTS = ("ah_event", "arousal_coarse")
STAGES = get_probe_stage_names("stage5")


@dataclass
class TeacherFeatures:
    x: torch.Tensor
    labels: dict[str, torch.Tensor]
    lengths: list[int]


def code_profiles(codes, labels, num_codes):
    counts = {}
    for task, y in labels.items():
        classes = len(STAGES) if task == "stage5" else 2
        valid = y >= 0
        pairs = codes[valid] * classes + y[valid]
        counts[task] = torch.bincount(pairs, minlength=num_codes * classes).reshape(num_codes, classes)
    return counts


def transition_counts(codes, lengths, num_codes):
    # Both endpoints are offline teacher codes. Keep night boundaries intact.
    nights = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
    counts = {}
    for lag in TEACHER_LAGS:
        valid = nights[:-lag] == nights[lag:]
        pairs = codes[:-lag][valid] * num_codes + codes[lag:][valid]
        counts[f"lag{lag}"] = torch.bincount(pairs, minlength=num_codes**2).reshape(num_codes, num_codes).numpy()
    return counts


def continuous_scores(train, val):
    scores = {}
    for task, labels in train.labels.items():
        dim = train.x.shape[1] + 1
        gram = torch.zeros(dim, dim, dtype=torch.float64)
        sums = gram.new_zeros(len(STAGES) if task == "stage5" else 1, dim)
        for features, y in zip(train.x.split(4096), labels.split(4096), strict=True):
            valid = y >= 0
            x = F.pad(features[valid].double(), (0, 1), value=1)
            target = F.one_hot(y[valid], len(STAGES)) if task == "stage5" else y[valid, None]
            gram.addmm_(x.T, x)
            sums.addmm_(target.double().T, x)
        w = fit_ridge(gram, sums, task)
        scores[task] = torch.cat([x.double() @ w[:-1] + w[-1] for x in val.x.split(4096)])
    return scores


def quantized_scores(counts, vectors, val_codes):
    # A code's tokens share one design row. Summing their labels gives the exact ridge fit without expanding N x K.
    x = F.pad(vectors.double(), (0, 1), value=1)
    scores = {}
    for task, bins in counts.items():
        targets = bins if task == "stage5" else bins[:, 1:]
        gram = x.T @ (x * bins.sum(1, keepdim=True))
        sums = targets.double().T @ x
        w = fit_ridge(gram, sums, task)
        scores[task] = (x @ w)[val_codes]
    return scores


def retention_metrics(val, scores):
    nights = np.repeat(np.arange(len(val.lengths)), val.lengths)
    metrics = {}
    for task, labels in val.labels.items():
        valid = labels.numpy() >= 0
        truth = labels.numpy()[valid]
        metrics[task + "_tokens"] = len(truth)
        if task == "stage5":
            pred = scores[task].argmax(-1).numpy()[valid]
            metrics.update({"stage5_" + key: v for key, v in _stage_metrics(truth, pred, STAGES).items()})
        else:
            x = scores[task][:, 0].numpy()[valid]
            metrics.update(_event_metrics(truth, {task: x}, nights[valid], "", task + "_"))
    return {k: float(v) for k, v in metrics.items()}


def quantization_metrics(book, val, codes, sources, subjects):
    counts = torch.bincount(codes, minlength=len(book.centers))
    errors = 0.0
    energy = 0.0
    for features, ids in zip(val.x.split(4096), codes.split(4096), strict=True):
        x = normalized_features(features, book.normalization)
        energy += x.square().sum(dtype=torch.float64).item()
        errors += (x - book.centers[ids]).square().sum(dtype=torch.float64).item()
    metrics = {
        "val_relative_squared_error": errors / energy if energy else np.nan,
        "val_mse": errors / val.x.numel(),
    }
    for split, freq in (("train", book.cluster_counts), ("val", counts)):
        p = freq[freq > 0].double() / freq.sum()
        metrics[f"{split}_used_fraction"] = len(p) / len(freq)
        metrics[f"{split}_effective_codes"] = (-(p * p.log()).sum()).exp().item()
    for name, ids in (("source", sources), ("subject", subjects)):
        if ids is not None:
            groups = np.repeat(ids, val.lengths)
            metrics[f"val_{name}_ami"] = (
                adjusted_mutual_info_score(groups, codes.numpy()) if len(set(ids)) > 1 else np.nan
            )
    return metrics
