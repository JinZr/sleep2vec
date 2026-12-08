import torch


def default_extractor(npz, name, frames_per_token, start, end, *, source_alias=None):
    """Slice a single NPZ signal at token-aligned frame offsets."""
    key = name if name in npz.files or source_alias is None else source_alias
    segment = npz[key][start * frames_per_token : end * frames_per_token]
    if segment.ndim == 2 and segment.shape[1] == 1:
        segment = segment[:, 0]
    if segment.ndim != 1:
        raise ValueError(f"Expected a single signal for {name}, got shape {segment.shape}.")
    return torch.as_tensor(segment, dtype=torch.float32)


def default_tokenizer(data, frames_per_token):
    num_tokens = data.shape[0] // frames_per_token
    return data[: num_tokens * frames_per_token].reshape(num_tokens, frames_per_token)
