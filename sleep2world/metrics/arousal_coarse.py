import numpy as np
from sklearn.metrics import average_precision_score

from sleep2world.metrics.core import binary_sequence_to_segments, filter_segments_by_duration, vectorized_event_stats


def _unique_nights(records):
    # NightDataset yields one interval per path. DistributedSampler padding can repeat the night.
    nights = {}
    for record in records:
        nights.setdefault(record["path"], record)
    return list(nights.values())


def _prediction_segments(score, threshold):
    return filter_segments_by_duration(binary_sequence_to_segments(score > threshold), min_duration=3)


def _prediction_mask(segments, length):
    mask = np.zeros(length, dtype=bool)
    for start, end in segments:
        mask[start : end + 1] = 1
    return mask


def _night_indices(record, prediction_count):
    hours = record["tst_hours"]
    return record["true_event_count_full_night"] / hours, prediction_count / hours


def _precision_recall_f1(tp, fp, fn):
    return (
        tp / (tp + fp) if tp + fp else 0.0,
        tp / (tp + fn) if tp + fn else 0.0,
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


def compute_arousal_coarse_metrics(records, *, threshold=None):
    nights = _unique_nights(records)
    gt_segments = [binary_sequence_to_segments(night["truth"]) for night in nights]
    support = sum(len(segments) for segments in gt_segments)
    if threshold is None and not support:
        raise ValueError("No ground-truth arousal_coarse events in validation to fit a threshold.")

    # Scan in increasing order so the larger threshold wins an event-F1 tie.
    candidates = (i / 100 for i in range(1, 100)) if threshold is None else (threshold,)
    best_f1 = -1
    for candidate in candidates:
        predicted = [_prediction_segments(night["score"], candidate) for night in nights]
        tp = fp = fn = 0
        for gt, pred in zip(gt_segments, predicted):
            event_tp, event_fp, event_fn = vectorized_event_stats(gt, pred, threshold=0.0)
            tp += event_tp
            fp += event_fp
            fn += event_fn
        precision, recall, f1 = _precision_recall_f1(tp, fp, fn)
        if f1 >= best_f1:
            threshold = candidate
            best_precision, best_recall, best_f1 = precision, recall, f1
            best_segments = predicted

    truth = np.concatenate([night["truth"] for night in nights]).astype(bool)
    score = np.concatenate([night["score"] for night in nights])
    positive = np.concatenate([_prediction_mask(seg, len(night["score"])) for seg, night in zip(best_segments, nights)])
    precision, recall, f1 = _precision_recall_f1(
        np.count_nonzero(positive & truth), np.count_nonzero(positive & ~truth), np.count_nonzero(~positive & truth)
    )

    true_indices, pred_indices = [], []
    for night, segments in zip(nights, best_segments):
        if night["tst_hours"] >= 2:
            true_index, pred_index = _night_indices(night, len(segments))
            true_indices.append(true_index)
            pred_indices.append(pred_index)
    errors = np.asarray(pred_indices) - np.asarray(true_indices)
    pearson = np.nan
    if len(errors) >= 2 and np.std(true_indices) > 0 and np.std(pred_indices) > 0:
        pearson = float(np.corrcoef(true_indices, pred_indices)[0, 1])
    return {
        "arousal_coarse_event_precision": best_precision,
        "arousal_coarse_event_recall": best_recall,
        "arousal_coarse_event_f1": best_f1,
        "arousal_coarse_event_support": support,
        "arousal_coarse_pointwise_precision": precision,
        "arousal_coarse_pointwise_recall": recall,
        "arousal_coarse_pointwise_f1": f1,
        "arousal_coarse_pointwise_auprc": float(average_precision_score(truth, score)) if truth.any() else np.nan,
        "arousal_coarse_index_per_hour_pearson": pearson,
        "arousal_coarse_index_per_hour_mae": float(np.mean(np.abs(errors))) if len(errors) else np.nan,
        "arousal_coarse_index_per_hour_bias": float(np.mean(errors)) if len(errors) else np.nan,
        "arousal_coarse_opt_threshold": threshold,
    }, threshold


def build_arousal_coarse_prediction_rows(records, threshold):
    rows = []
    for night in _unique_nights(records):
        score = night["score"]
        segments = _prediction_segments(score, threshold)
        true_index, pred_index = _night_indices(night, len(segments))
        rows.append(
            {
                "path": night["path"],
                "token_start": night["token_start"],
                "n_predicted_seconds": len(score),
                "groundtruth": night["truth"].tolist(),
                "prediction": _prediction_mask(segments, len(score)).astype(np.uint8).tolist(),
                "prob": score.tolist(),
                "arousal_coarse_threshold": threshold,
                "true_event_count_full_night": night["true_event_count_full_night"],
                "pred_event_count": len(segments),
                "true_arousal_coarse_index_per_hour": true_index,
                "pred_arousal_coarse_index_per_hour": pred_index,
                "tst_hours": night["tst_hours"],
            }
        )
    return rows
