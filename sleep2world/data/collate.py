import zlib

import torch
from torch.nn.utils.rnn import pad_sequence

from sleep2world.config import DenseCLSViewsConfig, TenSecondViewsConfig


def split_short_tokens(batch, token_seconds):
    # The packed rows are whole 30-second epochs, even for channels missing from some nights.
    stride = 30 // token_seconds
    return {
        **batch,
        "length": batch["length"] * stride,
        "tokens": {name: signal.reshape(len(signal) * stride, -1) for name, signal in batch["tokens"].items()},
    }


def _training_window(sample, length):
    if sample["length"] <= length:
        return sample
    start = torch.randint(sample["length"] - length + 1, ()).item()
    window = slice(start, start + length)
    result = {
        "id": sample["id"],
        "length": length,
        "tokens": {name: signal[window] for name, signal in sample["tokens"].items()},
    }
    if "probe_labels" in sample:
        result["probe_labels"] = sample["probe_labels"][window]
    if "probe_events" in sample:
        result["probe_events"] = {name: events[window] for name, events in sample["probe_events"].items()}
    return result


def collate_nights(
    samples,
    channel_names,
    view_generator=None,
    *,
    deterministic: bool = False,
    train_window_tokens=None,
    token_seconds=None,
) -> dict:
    if token_seconds is None:
        short = view_generator is not None and isinstance(
            view_generator.cfg, (TenSecondViewsConfig, DenseCLSViewsConfig)
        )
        token_seconds = 10 if short else 30
    if token_seconds < 30 and not deterministic and train_window_tokens is not None:
        samples = [_training_window(s, train_window_tokens * token_seconds // 30) for s in samples]
    ids = [sample["id"] for sample in samples]
    length = torch.tensor([sample["length"] for sample in samples], dtype=torch.long)
    tokens = {}
    available = torch.zeros(len(samples), len(channel_names), dtype=torch.bool)
    for col, name in enumerate(channel_names):
        parts = []
        for row, sample in enumerate(samples):
            if name in sample["tokens"]:
                parts.append(sample["tokens"][name].to(torch.float32))
                available[row, col] = True
        if parts:
            tokens[name] = torch.cat(parts)
    batch = {
        "id": ids,
        "length": length,
        "tokens": tokens,
        "available_channel_mask": available,
    }
    if "probe_labels" in samples[0]:
        batch["probe_labels"] = pad_sequence([s["probe_labels"] for s in samples], batch_first=True, padding_value=-1)
    if "probe_events" in samples[0]:
        batch["probe_events"] = {
            name: pad_sequence([s["probe_events"][name] for s in samples], batch_first=True, padding_value=-1)
            for name in samples[0]["probe_events"]
        }
    if token_seconds < 30:
        batch = split_short_tokens(batch, token_seconds)
        if "probe_events" in batch:
            batch["probe_events"] = {
                name: events.reshape(len(samples), -1, token_seconds) for name, events in batch["probe_events"].items()
            }
    if view_generator is None and "labels" in samples[0]:
        labels = [sample["labels"] for sample in samples]
        batch["labels"] = (
            pad_sequence(labels, batch_first=True, padding_value=-1) if labels[0].ndim else torch.stack(labels)
        )
        batch["path"] = [sample["metadata"]["path"] for sample in samples]
        batch["source"] = [sample["metadata"].get("source", "nan") for sample in samples]
        if "stage5" in samples[0]:
            batch["stage5"] = pad_sequence([s["stage5"] for s in samples], batch_first=True, padding_value=-1)
            for name in ("ahi", "tst"):
                batch[name] = torch.tensor([s["metadata"][name] for s in samples], dtype=torch.float32)
        elif "tst" in samples[0]:
            batch["tst"] = torch.tensor([s["tst"] for s in samples], dtype=torch.float64)
    if view_generator is not None:
        generators = []
        for night_id in ids:
            if deterministic:
                seed = (view_generator.cfg.val_seed + zlib.crc32(str(night_id).encode())) % (2**64)
            else:
                seed = torch.empty((), dtype=torch.long).random_().item()
            generators.append(torch.Generator().manual_seed(seed))
        batch["views"] = view_generator.generate(batch["length"], available, generators)
    return batch
