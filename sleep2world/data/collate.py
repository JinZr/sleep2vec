import zlib

import torch
from torch.nn.utils.rnn import pad_sequence


def collate_nights(
    samples, channel_names, channel_input_dims, view_generator=None, *, deterministic: bool = False
) -> dict:
    ids = [sample["id"] for sample in samples]
    length = torch.tensor([sample["length"] for sample in samples], dtype=torch.long)
    batch_size = len(samples)
    max_length = int(length.max())
    tokens = {
        name: torch.zeros(batch_size, max_length, channel_input_dims[name], dtype=torch.float32)
        for name in channel_names
    }
    available = torch.zeros(batch_size, len(channel_names), dtype=torch.bool)
    for row, sample in enumerate(samples):
        for col, name in enumerate(channel_names):
            if name in sample["tokens"]:
                tokens[name][row, : sample["length"]] = sample["tokens"][name]
                available[row, col] = True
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
    else:
        generators = []
        for night_id in ids:
            if deterministic:
                seed = (view_generator.cfg.val_seed + zlib.crc32(str(night_id).encode())) % (2**64)
            else:
                seed = torch.empty((), dtype=torch.long).random_().item()
            generators.append(torch.Generator().manual_seed(seed))
        batch["views"] = view_generator.generate(length, available, generators)
    return batch
