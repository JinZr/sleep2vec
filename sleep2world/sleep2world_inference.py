import numpy as np
import torch

from sleep2world.metrics.ahi import _evaluate_single_ahi_record, _merge_ahi_window_records


def prediction_export_enabled(args) -> bool:
    return getattr(args, "inference_prediction_csv_path", None) not in (None, "")


def extract_prediction_records(args, batch, logits, targets, predicted_mask=None) -> list[dict[str, object]]:
    logits = logits.detach().to(device="cpu", dtype=torch.float32)
    labels = targets.detach().cpu()
    probs = torch.softmax(logits, dim=-1) if args.is_classification else None
    records = []
    for i, path in enumerate(batch["path"]):
        row = {"path": str(path), "n_windows": 1, "token_starts": [0]}
        if args.is_seq:
            length = int(batch["length"][i])
            truth = labels[i, :length]
            valid = truth != -1
            predicted = probs[i, :length].argmax(dim=-1)
            if args.label_name == "stage5":
                if predicted_mask is not None:
                    predicted = predicted.masked_fill(~predicted_mask[i, :length].cpu(), -1)
                row["prediction_full"] = predicted.tolist()
                row["token_lengths"] = [length]
            elif not valid.any():
                continue
            row["groundtruth"] = truth[valid].long().tolist()
            row["prediction"] = predicted[valid].tolist()
            row["n_predictions"] = int(valid.sum())
            for c in range(logits.size(-1)):
                row[f"prob_{c}"] = probs[i, :length, c][valid].tolist()
                row[f"logit_{c}"] = logits[i, :length, c][valid].tolist()
        else:
            target = labels[i].item()
            if target == -1:
                continue
            row["n_predictions"] = 1
            if args.is_classification:
                row["groundtruth"] = int(target)
                row["prediction"] = int(probs[i].argmax())
                for c in range(logits.size(-1)):
                    row[f"prob_{c}"] = probs[i, c].item()
                    row[f"logit_{c}"] = logits[i, c].item()
                row["logit"] = (logits[i, 1] - logits[i, 0]).item()
            else:
                row["groundtruth"] = float(target)
                row["prediction"] = logits[i].item()
        records.append(row)
    return records


def build_prediction_rows(records: list[dict[str, object]]) -> list[dict[str, object]]:
    # NightDataset enforces one sample per path; only distributed sampler padding can repeat a path.
    nights = {}
    for record in records:
        path = record["path"]
        if path in nights:
            if record["groundtruth"] != nights[path]["groundtruth"]:
                raise ValueError(f"Ground truth differs for duplicate night {path!r}.")
        else:
            nights[path] = record
    return list(nights.values())


def build_ahi_prediction_rows(records: list[dict[str, np.ndarray]], threshold: float) -> list[dict[str, object]]:
    token_starts_by_path: dict[str, list[int]] = {}
    for record in records:
        token_starts_by_path.setdefault(str(record["path"]), []).append(int(record.get("token_start", 0)))

    rows: list[dict[str, object]] = []
    for record in _merge_ahi_window_records(records):
        path = str(record["path"])
        truth = np.asarray(record["truth"], dtype=np.int64).reshape(-1)
        score = np.asarray(record["score"], dtype=np.float32).reshape(-1)
        prediction = (score > float(threshold)).astype(np.int64)
        _, pred_ahi, _ = _evaluate_single_ahi_record(record, threshold=float(threshold))
        token_starts = sorted(set(token_starts_by_path.get(path, [])))
        rows.append(
            {
                "path": path,
                "groundtruth": truth.tolist(),
                "prediction": prediction.tolist(),
                "prob": score.tolist(),
                "n_predictions": int(truth.size),
                "n_windows": len(token_starts),
                "token_starts": token_starts,
                "ahi_threshold": float(threshold),
                "true_ahi": float(record["true_ahi"]),
                "pred_ahi": float(pred_ahi) if pred_ahi is not None else None,
                "tst_hours": float(record["tst_hours"]),
            }
        )
    return rows
