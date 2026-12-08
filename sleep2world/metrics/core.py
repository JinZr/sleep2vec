import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)


def binary_positive_scores_from_two_logits(
    gts, preds, *, from_logits: bool | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary labels and positive-class scores from (N, 2) logits or probabilities."""
    y_true = np.asarray(gts)
    y_pred = np.asarray(preds)

    if y_true.ndim == 2 and y_true.shape[1] == 2:
        y_true = y_true.argmax(axis=1)
    y_true = y_true.astype(int).reshape(-1)

    if y_pred.ndim != 2 or y_pred.shape[1] != 2:
        raise ValueError(f"preds must be (N, 2), got {y_pred.shape}")

    # Keep heuristic detection for existing ranking-only callers; calibration callers choose explicitly.
    if from_logits is None:
        row_sum = y_pred.sum(axis=1, keepdims=True)
        looks_like_prob = y_pred.min() >= 0.0 and y_pred.max() <= 1.0 and np.allclose(row_sum, 1.0, atol=1e-4)
    else:
        looks_like_prob = not from_logits
    if looks_like_prob:
        y_score = y_pred[:, 1].astype(np.float32)
    else:
        z = y_pred - y_pred.max(axis=1, keepdims=True)
        e = np.exp(z, dtype=np.float64)
        proba = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
        y_score = proba[:, 1]

    return y_true, y_score


def roc_auc_from_two_logits(gts, preds) -> float:
    """
    计算二分类场景下基于两列 logits/probabilities 的 ROC-AUC。
    """
    y_true, y_score = binary_positive_scores_from_two_logits(gts, preds)

    if np.unique(y_true).size < 2:
        return np.nan

    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return np.nan


def compute_binary_probability_metrics(gts, preds, *, from_logits: bool) -> dict[str, float]:
    y_true, y_score = binary_positive_scores_from_two_logits(gts, preds, from_logits=from_logits)

    auprc = float(average_precision_score(y_true, y_score)) if np.unique(y_true).size >= 2 else float("nan")
    brier = float(brier_score_loss(y_true, y_score, pos_label=1))

    bin_edges = np.linspace(0.0, 1.0, 11, dtype=y_score.dtype)
    # Search only internal edges so p=1 remains in the final [0.9, 1] bin.
    bin_indices = np.searchsorted(bin_edges[1:-1], y_score, side="right")
    score_sums = np.bincount(bin_indices, weights=y_score.astype(np.float64), minlength=10)
    label_sums = np.bincount(bin_indices, weights=y_true.astype(np.float64), minlength=10)
    ece = float(np.abs(score_sums - label_sums).sum() / y_true.size)

    return {"auprc": auprc, "brier": brier, "ece": ece}


def macro_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """逐类计算 specificity 并宏平均。"""
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    labels = np.unique(np.concatenate([y_true, y_pred], axis=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    specs = []
    for i in range(len(labels)):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        denom = tn + fp
        specs.append((tn / denom) if denom > 0 else 0.0)
    return float(np.mean(specs)) if specs else 0.0


def binary_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(int).reshape(-1)
    y_pred = y_pred.astype(int).reshape(-1)
    tn = np.logical_and(y_true == 0, y_pred == 0).sum()
    fp = np.logical_and(y_true == 0, y_pred == 1).sum()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def compute_downstream_metrics(
    gts,
    preds,
    *,
    is_classification: bool,
    output_dim: int | None = None,
    stage_names=None,
    include_binary_probability_metrics: bool = False,
):
    """统一的下游任务指标计算。"""
    if is_classification:
        probs = preds.astype(np.float32)
        y_true = gts.astype(np.int64)
        if y_true.ndim == 2:
            y_true = y_true.argmax(axis=1)
        y_true = y_true.reshape(-1)
        y_pred = probs.argmax(axis=1)
        result = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }

        if output_dim == 2:
            result["roc_auc"] = roc_auc_from_two_logits(gts, preds)
            if include_binary_probability_metrics:
                # Legacy callers may pass logits, so this explicit opt-in requires probabilities.
                result.update(compute_binary_probability_metrics(gts, preds, from_logits=False))
            result["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
            result["specificity"] = binary_specificity(y_true, y_pred)
        else:
            result["recall"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
            result["specificity"] = float(macro_specificity(y_true, y_pred))
        if stage_names is None and output_dim == 5:
            stage_names = ["W", "N1", "N2", "N3", "REM"]
        if stage_names is not None:
            if output_dim is None:
                output_dim = len(stage_names)

            labels = np.arange(output_dim)
            f1_per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

            assert len(stage_names) == output_dim

            for i, f1 in enumerate(f1_per_class):
                result[f"f1_{stage_names[i]}"] = float(f1)

            # Stage aliases are macro metrics even for two-class stage collapses;
            # binary recall/specificity above keep their class-1-vs-class-0 meaning.
            result["spec"] = float(macro_specificity(y_true, y_pred))
            result["sens"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        return result

    preds = preds.astype(np.float32).reshape(-1)
    gts = gts.astype(np.float32).reshape(-1)
    result = {
        "mse": np.mean((preds - gts) ** 2),
        "mae": np.mean(np.abs(preds - gts)),
    }
    result["pearsonr"] = pearsonr(preds, gts)[0] if len(gts) > 1 else np.nan
    return result
