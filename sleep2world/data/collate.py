import zlib

import torch
from torch.nn.utils.rnn import pad_sequence


def collate_nights(samples, channel_names, view_generator=None, *, deterministic: bool = False) -> dict:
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
    if view_generator is None:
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
    else:
        if "probe_labels" in samples[0]:
            batch["probe_labels"] = pad_sequence(
                [s["probe_labels"] for s in samples], batch_first=True, padding_value=-1
            )
        if "probe_events" in samples[0]:
            batch["probe_events"] = {
                name: pad_sequence([s["probe_events"][name] for s in samples], batch_first=True, padding_value=-1)
                for name in samples[0]["probe_events"]
            }
        generators = []
        for night_id in ids:
            if deterministic:
                seed = (view_generator.cfg.val_seed + zlib.crc32(str(night_id).encode())) % (2**64)
            else:
                seed = torch.empty((), dtype=torch.long).random_().item()
            generators.append(torch.Generator().manual_seed(seed))
        batch["views"] = view_generator.generate(length, available, generators)
    return batch
