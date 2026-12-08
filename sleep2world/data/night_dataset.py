from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
import logging
import pickle

import numpy as np
from torch.utils.data import Dataset

from .utils import default_extractor, default_tokenizer


@dataclass
class SampleIndex:
    id: int | str
    path: str
    start: int
    end: int
    payload: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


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
    ):
        if (index is None) == (load_preset_path is None):
            raise ValueError("Provide exactly one of index and load_preset_path.")
        self.channel_names = channel_names
        self.channel_input_dims = channel_input_dims
        self.channel_aliases = channel_aliases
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
            with open(index, newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["split"] not in splits:
                        continue
                    end = min(int(float(row["duration"]) // 30), max_tokens)
                    if end <= 0:
                        logging.info("[Skip] No whole tokens at %s", row["path"])
                        continue
                    path = row["path"]
                    metadata = {"path": path, "split": row["split"], "source": row.get("source") or str(index)}
                    records.append(SampleIndex(id=path, path=path, start=0, end=end, metadata=metadata))

        seen = set()
        for record in records:
            if record.path in seen:
                raise ValueError(f"Duplicate whole-night path: {record.path}")
            if record.start != 0 or not 0 < record.end - record.start <= max_tokens:
                raise ValueError(f"Invalid whole-night range [{record.start}, {record.end}) at {record.path}.")
            seen.add(record.path)

        if index is not None:
            with ThreadPoolExecutor() as executor:
                records = [record for record in executor.map(self._scan_night, records) if record is not None]
        self.data = records
        if save_preset_path is not None:
            with open(save_preset_path, "wb") as stream:
                pickle.dump(self.data, stream)

    def _tokens(self, npz, name, end):
        width = self.channel_input_dims[name]
        signal = default_extractor(npz, name, width, 0, end, source_alias=self.channel_aliases.get(name))
        return default_tokenizer(signal, width)

    def _scan_night(self, record):
        try:
            with np.load(record.path, allow_pickle=False) as npz:
                channels = [
                    name
                    for name in self.channel_names
                    if name in npz.files or self.channel_aliases.get(name) in npz.files
                ]
                lengths = [len(self._tokens(npz, name, record.end)) for name in channels]
        except Exception as exc:
            logging.info("[Skip] Error loading %s: %s", record.path, exc)
            return None
        if not lengths or min(lengths) == 0 or max(lengths) - min(lengths) > 1:
            logging.info(
                "[Skip] Incompatible tokenized channel lengths at %s: %s", record.path, dict(zip(channels, lengths))
            )
            return None
        record.payload["available_channels"] = channels
        return record

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        record = self.data[i]
        with np.load(record.path, allow_pickle=False) as npz:
            tokens = {name: self._tokens(npz, name, record.end) for name in record.payload["available_channels"]}
        length = min((len(channel) for channel in tokens.values()), default=0)
        if length == 0:
            raise ValueError(f"No complete tokens shared by the available channels at {record.path}.")
        return {
            "id": record.id,
            "length": length,
            "tokens": {name: channel[:length] for name, channel in tokens.items()},
        }
