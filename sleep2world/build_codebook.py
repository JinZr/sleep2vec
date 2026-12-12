import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import zlib

from PIL import Image
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import wandb

from sleep2world.checkpoints import checkpoint_model_config
from sleep2world.codebook import file_sha256, fit_codebook, load_frozen_encoder
from sleep2world.codebook_evaluation import (
    EVENTS,
    STAGES,
    TeacherFeatures,
    code_profiles,
    continuous_scores,
    quantization_metrics,
    quantized_scores,
    retention_metrics,
    transition_counts,
)
from sleep2world.common import channel_input_dims_from_model_config
from sleep2world.config import load_codebook_config
from sleep2world.data.collate import collate_nights
from sleep2world.data.loaders import _seed_worker
from sleep2world.data.night_dataset import NightDataset
from sleep2world.visualization.codebook import (
    render_codebook_profiles,
    render_codebook_retention,
    render_codebook_timeline,
)


@torch.no_grad()
def extract_features(encoder, loader, device, run, *, split, tokens_per_night, seed):
    features, lengths = [], []
    labels = {name: [] for name in ("stage5", *EVENTS)}
    for i, batch in enumerate(loader):
        batch["tokens"] = {name: x.to(device) for name, x in batch["tokens"].items()}
        for key in ("length", "available_channel_mask"):
            batch[key] = batch[key].to(device)
        hidden = encoder.encode_night(batch)
        positions = []
        for night_id, n in zip(batch["id"], batch["length"].tolist(), strict=True):
            if split == "train":
                generator = torch.Generator().manual_seed((seed + zlib.crc32(str(night_id).encode())) % (2**64))
                pos = torch.randperm(n, generator=generator)[:tokens_per_night]
            else:
                pos = torch.arange(n)
            positions.append(pos)
            lengths.append(len(pos))
        night = torch.arange(len(positions)).repeat_interleave(torch.tensor([len(p) for p in positions]))
        time = torch.cat(positions)
        features.append(hidden[night.to(device), time.to(device)].cpu())
        labels["stage5"].append(batch["probe_labels"][night, time])
        for task in EVENTS:
            seconds = batch["probe_events"][task][night, time]
            labels[task].append(seconds.amax(-1).masked_fill((seconds < 0).any(-1), -1))
        if (i + 1) % 100 == 0 or i + 1 == len(loader):
            run.log({f"extraction/{split}_nights": len(lengths)})
    return TeacherFeatures(torch.cat(features), {name: torch.cat(parts) for name, parts in labels.items()}, lengths)


def _datasets(args, config, model):
    kwargs = dict(
        channel_names=[ch.name for ch in model.channels],
        channel_input_dims=channel_input_dims_from_model_config(model),
        channel_aliases={ch.name: ch.alias for ch in model.channels if ch.alias},
        max_tokens=config.data.max_tokens,
        index=args.pretrain_data_index,
        load_preset_path=args.pretrain_preset_path,
        probe_label_name="stage5",
        probe_events=EVENTS,
    )
    train = NightDataset(split="train", **kwargs)
    val = NightDataset(split="val", **kwargs)
    if not train or not val:
        raise ValueError("Codebook fitting and evaluation require both train and val nights.")
    if {r.path for r in train.data}.intersection(r.path for r in val.data):
        raise ValueError("Codebook train and val splits contain overlapping night paths.")
    sources = [str(r.metadata.get("source", "")) for r in val.data]
    subjects = None
    column = config.data.subject_column
    if column is not None:
        values = [r.metadata.get(column) for r in val.data]
        if any(pd.isna(v) or not str(v).strip() for v in values):
            raise ValueError(f"Missing data.subject_column '{column}' in validation metadata.")
        subjects = [f"{source}/{value}" for source, value in zip(sources, values, strict=True)]
    loader = partial(
        DataLoader,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        worker_init_fn=_seed_worker,
        collate_fn=partial(collate_nights, channel_names=kwargs["channel_names"]),
    )
    return loader(train), loader(val), sources, subjects


def _save_profiles(directory, name, val, codes, k):
    counts = code_profiles(codes, val.labels, k)
    stages = counts["stage5"].numpy()
    events = {task: counts[task].numpy() for task in EVENTS}
    table = pd.DataFrame(stages, columns=STAGES)
    table["tokens"] = torch.bincount(codes, minlength=k).numpy()
    for task, bins in events.items():
        table[task + "_scored"] = bins.sum(axis=1)
        table[task + "_positive"] = bins[:, 1]
    table.to_csv(directory / "profiles.csv", index_label="code")

    # Use the same first validation night for every candidate, preserving real token spacing.
    n = val.lengths[0]
    traces = {task: val.labels[task][:n].numpy() for task in EVENTS}
    profiles = render_codebook_profiles(name, stages, events)
    timeline = render_codebook_timeline(name, val.labels["stage5"][:n].numpy(), codes[:n].numpy(), traces)
    Image.fromarray(profiles).save(directory / "profiles.png")
    Image.fromarray(timeline).save(directory / "timeline.png")
    return {
        "validation/profiles": wandb.Image(profiles, caption=name),
        "validation/timeline": wandb.Image(timeline, caption=name),
    }


def _compare(config, train, val, sources, subjects, output, run, *, model_config, checkpoint_hash, seed):
    baseline = retention_metrics(val, continuous_scores(train, val))
    scores = [dict(representation="continuous", num_codes=0, normalization="none", **baseline)]
    run.log({f"continuous/{key}": value for key, value in baseline.items()})
    summary = []
    for norm in config.normalization:
        for k in config.num_codes:
            name = f"{norm}-k{k}"
            directory = output / name
            directory.mkdir()
            book, train_codes = fit_codebook(
                train.x, k, norm, encoder_checkpoint_sha256=checkpoint_hash, model_config=model_config, seed=seed
            )
            book.save(directory / "codebook.pt")
            val_codes = book.assign(val.x)
            quality = quantization_metrics(book, val, val_codes, sources, subjects)
            transitions = transition_counts(val_codes, val.lengths, k)
            np.savez_compressed(directory / "transitions.npz", **transitions)
            for lag, matrix in transitions.items():
                pairs = int(matrix.sum())
                quality[f"val_{lag}_pairs"] = pairs
                quality[f"val_{lag}_same_code_fraction"] = float(matrix.trace()) / pairs if pairs else np.nan
            summary.append(dict(normalization=norm, num_codes=k, **quality))
            log = {f"codebook/{key}": value for key, value in quality.items()}
            counts = code_profiles(train_codes, train.labels, k)
            for mode, vectors in (("center", book.centers), ("one_hot", torch.eye(k))):
                readouts = quantized_scores(counts, vectors, val_codes)
                metrics = retention_metrics(val, readouts)
                scores.append(dict(representation=mode, num_codes=k, normalization=norm, **metrics))
                log.update({f"{mode}/{key}": value for key, value in metrics.items()})
            log.update(_save_profiles(directory, name, val, val_codes, k))
            run.log({"codebook/num_codes": k, "codebook/normalization": norm, **log})

    pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "quantization.csv", index=False)
    retention = render_codebook_retention(scores)
    Image.fromarray(retention).save(output / "retention.png")
    run.log({"validation/retention": wandb.Image(retention)})


def build_codebooks(args):
    config = load_codebook_config(args.config)
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Codebook output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    encoder, model = load_frozen_encoder(args.pretrained_backbone_path)
    train_loader, val_loader, sources, subjects = _datasets(args, config, model)
    checkpoint_hash = file_sha256(args.pretrained_backbone_path)
    settings = {
        **asdict(config),
        "encoder_checkpoint_sha256": checkpoint_hash,
        "data_sha256": file_sha256(args.pretrain_preset_path or args.pretrain_data_index),
        "seed": args.seed,
        "train_nights": len(train_loader.dataset),
        "val_nights": len(val_loader.dataset),
    }
    wandb.login()
    with wandb.init(project="sleep2world-codebook", name=output.name, dir=str(output), config=settings) as run:
        encoder.to(args.device)
        extract = partial(
            extract_features,
            encoder,
            device=args.device,
            run=run,
            tokens_per_night=config.codebook.tokens_per_night,
            seed=args.seed,
        )
        train = extract(train_loader, split="train")
        val = extract(val_loader, split="val")
        _compare(
            config.codebook,
            train,
            val,
            sources,
            subjects,
            output,
            run,
            model_config=checkpoint_model_config(model),
            checkpoint_hash=checkpoint_hash,
            seed=args.seed,
        )
    manifest = {**settings, "train_tokens": len(train.x), "val_tokens": len(val.x)}
    (output / "success.json").write_text(json.dumps(manifest, indent=2) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Fit and compare codebooks from a frozen sleep2world EMA encoder.")
    parser.add_argument("--config", type=Path, required=True, help="Codebook YAML file.")
    parser.add_argument(
        "--pretrained-backbone-path", type=Path, required=True, help="Pretraining checkpoint with EMA weights."
    )
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--pretrain-preset-path", type=Path, help="Whole-night training and validation preset.")
    data.add_argument("--pretrain-data-index", type=Path, help="Whole-night index CSV with train and val splits.")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Fresh output directory for all candidate codebooks."
    )
    parser.add_argument("--seed", type=int, required=True, help="Seed for training token sampling and clustering.")
    parser.add_argument("--batch-size", type=int, default=4, help="Nights per encoder batch.")
    parser.add_argument("--num-workers", type=int, default=0, help="Data loading workers.")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device for the frozen encoder."
    )
    return parser.parse_args()


if __name__ == "__main__":
    build_codebooks(parse_args())
