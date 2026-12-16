from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import math
import pickle

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from sleep2world.common import get_probe_stage_names, get_task_label_source_name, remap_stage_labels

from .utils import default_extractor, default_tokenizer, load_arousal_coarse_targets, load_builtin_ahi_metadata


@dataclass
class SampleIndex:
    id: int | str
    path: str
    start: int
    end: int
    payload: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def _probe_event_labels(npz, name, length):
    labels = np.full(length * 30, -1, dtype=np.int8)
    if name in npz.files:
        events = npz[name]
        if events.ndim == 2 and events.shape[1] == 1:
            events = events[:, 0]
        if events.ndim != 1:
            raise ValueError(f"Expected {name} with shape [S] or [S, 1], got {events.shape}.")
        allowed = (-1, 0, 1) if name == "ah_event" else (0, 1)
        if events.dtype.kind not in "buif" or not np.isin(events, allowed).all():
            raise ValueError(f"{name} probe labels must contain only numeric values in {allowed}.")
        labels[: len(events)] = events[: len(labels)]
    return torch.from_numpy(labels.reshape(length, 30))


def _metadata_target(value, label_name, is_classification):
    if is_classification:
        if isinstance(value, str):
            value = value.strip().lower()
            if value in {"male", "1", "1.0", "x"}:
                return 1
            if value in {"female", "0", "0.0"}:
                return 0
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            if value in (0, 1):
                return int(value)
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if (int(number) if label_name == "age" else number) == -1:
        return None
    return number


class NightDataset(Dataset):
    def __init__(
        self,
        *,
        channel_names,
        channel_input_dims,
        channel_aliases,
        max_tokens,
        split,
        index=None,
        load_preset_path=None,
        save_preset_path=None,
        input_channels=None,
        label_name=None,
        is_seq=False,
        is_classification=False,
        sources=(),
        new_channels=None,
        probe_label_name=None,
        probe_events=(),
    ):
        if (index is None) == (load_preset_path is None):
            raise ValueError("Provide exactly one of index and load_preset_path.")
        self.channel_names = channel_names if input_channels is None else input_channels
        self.require_all_channels = input_channels is not None
        self.channel_input_dims = channel_input_dims
        self.channel_aliases = channel_aliases
        self.label_name = label_name
        self.label_channel = get_task_label_source_name(label_name) if is_seq else None
        self.probe_label_name = probe_label_name
        self.probe_events = probe_events
        if probe_label_name is not None:
            self.probe_num_classes = len(get_probe_stage_names(probe_label_name))
            self.probe_label_channel = get_task_label_source_name(probe_label_name)
        splits = {split} if isinstance(split, str) else set(split)

        if load_preset_path is not None:
            with open(load_preset_path, "rb") as stream:
                records = [
                    SampleIndex(item.id, item.path, item.start, item.end, item.payload, item.metadata)
                    for item in pickle.load(stream)
                    if item.metadata["split"] in splits
                ]
        else:
            records = []
            table = pd.read_csv(index, converters={"path": str, "source": str}, low_memory=False)
            for row in table[table["split"].isin(splits)].to_dict("records"):
                end = min(int(float(row["duration"]) // 30), max_tokens)
                if end <= 0:
                    logging.info("[Skip] No whole tokens at %s", row["path"])
                    continue
                path = row["path"]
                row["source"] = row.get("source") or str(index)
                records.append(SampleIndex(id=path, path=path, start=0, end=end, metadata=row))

        if sources:
            records = [
                record
                for record in records
                if record.metadata.get("source") is not None
                and any(name in str(record.metadata["source"]) for name in sources)
            ]

        seen = set()
        for record in records:
            if record.path in seen:
                raise ValueError(f"Duplicate whole-night path: {record.path}")
            if record.start != 0 or not 0 < record.end - record.start <= max_tokens:
                raise ValueError(f"Invalid whole-night range [{record.start}, {record.end}) at {record.path}.")
            seen.add(record.path)

        if index is not None or self.require_all_channels or self.label_channel is not None:
            with ThreadPoolExecutor() as executor:
                records = [record for record in executor.map(self._scan_night, records) if record is not None]
        if new_channels is not None:
            listed = set(new_channels)
            legacy = set(channel_names) - listed
            before = len(records)
            records = [
                record
                for record in records
                if listed.intersection(record.payload["available_channels"])
                and legacy.intersection(record.payload["available_channels"])
            ]
            logging.info(
                "Adaptation %s dropped %d of %d nights without a channel pair.", split, before - len(records), before
            )
            if not records:
                raise ValueError(f"No {split} nights have both a listed channel and a legacy channel.")
        if self.label_channel == "ahi" and not records:
            raise ValueError(
                "No valid samples remain for the Built-in AHI contract. "
                "Expected NPZ keys 'ah_event', scalar 'ahi', and scalar 'tst' for every retained sample."
            )
        if self.label_channel == "arousal_coarse" and not records:
            raise ValueError(
                "No valid samples remain for arousal_coarse. Expected NPZ keys 'arousal_coarse' and scalar 'tst'."
            )
        self.data = records
        if label_name is not None and not is_seq:
            targets = [
                _metadata_target(record.metadata.get(label_name), label_name, is_classification) for record in records
            ]
            invalid = targets.count(None)
            if invalid:
                raise ValueError(
                    f"Loaded preset/index has invalid or missing '{label_name}' labels for "
                    f"{invalid}/{len(records)} samples after split/source filtering. Regenerate the preset from "
                    f"an index CSV with real '{label_name}' values before running --label-name {label_name}."
                )
            self.metadata_labels = torch.tensor(targets, dtype=torch.long if is_classification else torch.float32)
        if save_preset_path is not None:
            with open(save_preset_path, "wb") as stream:
                pickle.dump(self.data, stream)

    def _tokens(self, npz, name, end):
        width = self.channel_input_dims[name]
        signal = default_extractor(npz, name, width, 0, end, source_alias=self.channel_aliases.get(name))
        return default_tokenizer(signal, width)

    def _sequence_targets(self, npz, record):
        if self.label_channel is None:
            return {}
        if self.label_channel == "ahi":
            record.metadata["ahi"], record.metadata["tst"] = load_builtin_ahi_metadata(npz)
            events = default_extractor(npz, "ah_event", 30, 0, record.end)
            stage5 = default_extractor(npz, "stage5", 1, 0, record.end)
            return {"labels": default_tokenizer(events, 30), "stage5": stage5.long()}
        if self.label_channel == "arousal_coarse":
            labels, record.metadata["tst"] = load_arousal_coarse_targets(npz, record.end)
            return {"labels": labels}
        stages = default_extractor(npz, self.label_channel, 1, 0, record.end)
        return {"labels": remap_stage_labels(stages.long(), self.label_name)}

    def _scan_night(self, record):
        try:
            with np.load(record.path, allow_pickle=False) as npz:
                channels = [
                    name
                    for name in self.channel_names
                    if name in npz.files or self.channel_aliases.get(name) in npz.files
                ]
                if self.require_all_channels and len(channels) != len(self.channel_names):
                    return None
                lengths = [len(self._tokens(npz, name, record.end)) for name in channels]
                targets = self._sequence_targets(npz, record)
                lengths.extend(len(target) for target in targets.values())
                if self.label_channel == "ahi":
                    event_tokens = len(npz["ah_event"]) // 30
                    if event_tokens > record.end:
                        logging.info(
                            "[Skip] Built-in AHI sample %s has %d complete ah_event tokens but its window ends at %d.",
                            record.id,
                            event_tokens,
                            record.end,
                        )
                        return None
                    if not (targets["labels"][: min(lengths)] != -1.0).any():
                        logging.info(
                            "[Skip] Built-in AHI sample %s has no valid ah_event labels. Meta: %s",
                            record.id,
                            record.metadata,
                        )
                        return None
        except Exception as exc:
            logging.info("[Skip] Error loading %s: %s", record.path, exc)
            return None
        if not lengths or min(lengths) == 0 or max(lengths) - min(lengths) > 1:
            logging.info("[Skip] Incompatible tokenized channel lengths at %s: %s", record.path, lengths)
            return None
        record.payload["available_channels"] = channels
        return record

    def __len__(self):
        return len(self.data)

    def _probe_labels(self, npz, end, length):
        labels = torch.full((length,), -1, dtype=torch.long)
        if self.probe_label_channel in npz.files:
            raw = default_extractor(npz, self.probe_label_channel, 1, 0, end)[:length]
            stages = remap_stage_labels(raw, self.probe_label_name)
            valid = (stages >= 0) & (stages < self.probe_num_classes)
            labels[: len(stages)] = stages.masked_fill(~valid, -1)
        return labels

    def __getitem__(self, i):
        record = self.data[i]
        with np.load(record.path, allow_pickle=False) as npz:
            tokens = {name: self._tokens(npz, name, record.end) for name in record.payload["available_channels"]}
            targets = self._sequence_targets(npz, record)
            length = min((len(channel) for channel in tokens.values()), default=0)
            for target in targets.values():
                length = min(length, len(target))
            if length == 0:
                raise ValueError(f"No complete tokens shared by the available channels at {record.path}.")
            sample = {
                "id": record.id,
                "length": length,
                "tokens": {name: channel[:length] for name, channel in tokens.items()},
            }
            if self.probe_label_name is not None:
                sample["probe_labels"] = self._probe_labels(npz, record.end, length)
            if self.probe_events:
                sample["probe_events"] = {name: _probe_event_labels(npz, name, length) for name in self.probe_events}
        if self.label_name is not None:
            if self.label_channel is None:
                sample["labels"] = self.metadata_labels[i]
            else:
                sample.update({key: value[:length] for key, value in targets.items()})
                if self.label_channel == "arousal_coarse":
                    sample["tst"] = record.metadata["tst"]
            sample["metadata"] = {**record.metadata, "path": record.path}
        return sample
