import numpy as np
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


def _load_scalar_npz_value(npz, key: str) -> float:
    if key not in npz:
        raise KeyError(f"Built-in AHI contract requires NPZ key '{key}'.")
    raw = np.asarray(npz[key])
    if raw.ndim != 0:
        raise ValueError(f"Built-in AHI contract requires NPZ key '{key}' to be scalar, got shape {raw.shape}.")
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError(f"Built-in AHI contract requires NPZ key '{key}' to be finite, got {value}.")
    return value


def load_builtin_ahi_metadata(npz) -> tuple[float, float]:
    if "ah_event" not in npz:
        raise KeyError("Built-in AHI contract requires NPZ key 'ah_event'.")
    ahi_value = _load_scalar_npz_value(npz, "ahi")
    tst_value = _load_scalar_npz_value(npz, "tst")
    if ahi_value < 0:
        raise ValueError(f"Built-in AHI contract requires scalar 'ahi' >= 0, got {ahi_value}.")
    if tst_value <= 0:
        raise ValueError(f"Built-in AHI contract requires scalar 'tst' > 0, got {tst_value}.")
    return ahi_value, tst_value


def load_arousal_coarse_targets(npz, end):
    events = npz["arousal_coarse"]
    if events.ndim == 2 and events.shape[1] == 1:
        events = events[:, 0]
    if events.ndim != 1:
        raise ValueError(f"Expected arousal_coarse with shape [S] or [S, 1], got {events.shape}.")
    if len(events) // 30 > end:
        raise ValueError(f"arousal_coarse has {len(events) // 30} complete tokens but its window ends at {end}.")
    if events.dtype.kind not in "buifc" or not ((events == 0) | (events == 1)).all():
        raise ValueError("arousal_coarse must contain only numeric 0 and 1.")
    tst = npz["tst"]
    if tst.ndim != 0 or not np.isfinite(tst) or tst <= 0:
        raise ValueError("arousal_coarse requires scalar 'tst' to be finite and > 0 hours.")
    return default_tokenizer(torch.from_numpy(events.real.astype(np.float32, copy=False)), 30), float(tst)
