from functools import partial
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from sleep2world.common import channel_input_dims_from_model_config

from .collate import collate_nights
from .night_dataset import NightDataset
from .views import ViewGenerator


def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_teacher_datasets(model, *, max_tokens, index, preset_path, events):
    kwargs = dict(
        channel_names=[ch.name for ch in model.channels],
        channel_input_dims=channel_input_dims_from_model_config(model),
        channel_aliases={ch.name: ch.alias for ch in model.channels if ch.alias},
        max_tokens=max_tokens,
        index=index,
        load_preset_path=preset_path,
        probe_label_name="stage5",
        probe_events=events,
    )
    train = NightDataset(split="train", **kwargs)
    val = NightDataset(split="val", **kwargs)
    if not train or not val:
        raise ValueError("Frozen teacher evaluation requires both train and val nights.")
    if {r.path for r in train.data}.intersection(r.path for r in val.data):
        raise ValueError("Teacher train and val splits contain overlapping night paths.")
    return train, val


def build_pretrain_dataloaders(
    *,
    channel_names,
    channel_input_dims,
    channel_aliases,
    max_tokens,
    views_cfg,
    index,
    preset_path,
    batch_size,
    num_workers,
    val_num_workers,
    new_channels=None,
    probe_label_name=None,
    probe_events=(),
    train_window_tokens=None,
) -> tuple[DataLoader, DataLoader]:
    dataset_args = dict(
        channel_names=channel_names,
        channel_input_dims=channel_input_dims,
        channel_aliases=channel_aliases,
        max_tokens=max_tokens,
        index=index,
        load_preset_path=preset_path,
        new_channels=new_channels,
        probe_label_name=probe_label_name,
        probe_events=probe_events,
    )
    collate = partial(
        collate_nights,
        channel_names=channel_names,
        view_generator=ViewGenerator(views_cfg, channel_names, new_channels=new_channels),
    )
    train_loader = DataLoader(
        NightDataset(split="train", **dataset_args),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        prefetch_factor=1 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        collate_fn=partial(collate, deterministic=False, train_window_tokens=train_window_tokens),
    )
    val_loader = DataLoader(
        NightDataset(split="val", **dataset_args),
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_num_workers,
        persistent_workers=val_num_workers > 0,
        worker_init_fn=_seed_worker,
        collate_fn=partial(collate, deterministic=True),
    )
    return train_loader, val_loader


def build_finetune_loader(
    *,
    channel_names,
    channel_input_dims,
    channel_aliases,
    input_channels,
    label_name,
    is_seq,
    is_classification,
    max_tokens,
    index,
    preset_path,
    split,
    sources,
    for_training,
    batch_size,
    num_workers,
) -> DataLoader:
    dataset = NightDataset(
        channel_names=channel_names,
        channel_input_dims=channel_input_dims,
        channel_aliases=channel_aliases,
        input_channels=input_channels,
        label_name=label_name,
        is_seq=is_seq,
        is_classification=is_classification,
        max_tokens=max_tokens,
        split=split,
        index=index,
        load_preset_path=preset_path,
        sources=sources,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=for_training,
        drop_last=for_training,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        collate_fn=partial(collate_nights, channel_names=channel_names),
    )


def build_finetune_dataloaders(
    *,
    channel_names,
    channel_input_dims,
    channel_aliases,
    input_channels,
    label_name,
    is_seq,
    is_classification,
    max_tokens,
    index,
    preset_path,
    train_dataset_names,
    test_dataset_names,
    batch_size,
    num_workers,
    load_test: bool,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    loader = partial(
        build_finetune_loader,
        channel_names=channel_names,
        channel_input_dims=channel_input_dims,
        channel_aliases=channel_aliases,
        input_channels=input_channels,
        label_name=label_name,
        is_seq=is_seq,
        is_classification=is_classification,
        max_tokens=max_tokens,
        index=index,
        preset_path=preset_path,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return (
        loader(split="train", sources=train_dataset_names, for_training=True),
        loader(split="val", sources=train_dataset_names, for_training=False),
        loader(split="test", sources=test_dataset_names, for_training=False) if load_test else None,
    )
