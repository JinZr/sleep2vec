import zlib

import torch


def collate_nights(samples, channel_names, channel_input_dims, view_generator, *, deterministic: bool) -> dict:
    ids = [sample["id"] for sample in samples]
    length = torch.tensor([sample["length"] for sample in samples], dtype=torch.long)
    batch_size = len(samples)
    max_length = int(length.max())
    tokens = {
        name: torch.zeros(batch_size, max_length, channel_input_dims[name], dtype=torch.float32)
        for name in channel_names
    }
    available = torch.zeros(batch_size, len(channel_names), dtype=torch.bool)
    generators = []
    for row, sample in enumerate(samples):
        for col, name in enumerate(channel_names):
            if name in sample["tokens"]:
                tokens[name][row, : sample["length"]] = sample["tokens"][name]
                available[row, col] = True
        if deterministic:
            seed = (view_generator.cfg.val_seed + zlib.crc32(str(ids[row]).encode())) % (2**64)
        else:
            seed = torch.empty((), dtype=torch.long).random_().item()
        generators.append(torch.Generator().manual_seed(seed))

    return {
        "id": ids,
        "length": length,
        "tokens": tokens,
        "available_channel_mask": available,
        "views": view_generator.generate(length, available, generators),
    }
