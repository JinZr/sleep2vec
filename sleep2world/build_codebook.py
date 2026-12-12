import argparse
from dataclasses import asdict
from functools import partial
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import zlib

from PIL import Image
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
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

_BATCHES_PER_PART = 32


@torch.no_grad()
def extract_features(encoder, loader, device, *, split, tokens_per_night, seed):
    features, lengths = [], []
    labels = {name: [] for name in ("stage5", *EVENTS)}
    for batch in loader:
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
    return train, val, sources, subjects


def _shard_ranges(dataset, batch_size, devices):
    # Preserve the original batches and order, balancing contiguous ranges by estimated tokens.
    tokens = np.cumsum([r.end for r in dataset.data])
    stops = [*range(batch_size, len(dataset), batch_size), len(dataset)]
    costs = tokens[np.array(stops) - 1]
    count = min(devices, len(stops))
    start = 0
    for i in range(1, count):
        cut = int(np.searchsorted(costs, costs[-1] * i / count)) + 1
        cut = min(max(cut, start + 1), len(stops) - (count - i))
        yield range(stops[start - 1] if start else 0, stops[cut - 1])
        start = cut
    yield range(stops[start - 1] if start else 0, len(dataset))


def _extract_shard(rank, args, encoder, datasets, work, tokens_per_night, publish=None):
    device = torch.device(args.device)
    if args.devices > 1 and device.type == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    encoder.to(device)
    for split, parts in work[rank].items():
        if not parts:
            continue
        dataset = datasets[split]
        indices = [i for _, rows in parts for i in rows]
        batches = iter(
            DataLoader(
                Subset(dataset, indices),
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                worker_init_fn=_seed_worker,
                collate_fn=partial(collate_nights, channel_names=dataset.channel_names),
            )
        )
        for name, rows in parts:
            features = extract_features(
                encoder,
                islice(batches, _BATCHES_PER_PART),
                device,
                split=split,
                tokens_per_night=tokens_per_night,
                seed=args.seed,
            )
            if len(features.lengths) != len(rows):
                raise RuntimeError(f"Unexpected night count for {name}.")
            path = args.output_dir / "features" / name
            temporary = path.with_suffix(".tmp")
            torch.save(vars(features), temporary)
            temporary.replace(path)
            del features
            if publish is not None:
                publish()
        del batches


def _extraction_digest(manifest, datasets, args):
    # An index scan can filter different nights even when the CSV bytes are identical.
    settings = (manifest, args.devices, args.batch_size, _BATCHES_PER_PART)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for dataset in datasets.values():
        for row in dataset.data:
            key = (str(row.id), str(row.path), int(row.end), row.payload["available_channels"])
            digest.update(json.dumps(key).encode())
    return digest.hexdigest()


def _write_features(args, config, encoder, datasets, manifest, run):
    directory = args.output_dir / "features"
    directory.mkdir()
    identity = _extraction_digest(manifest, datasets, args)
    previous = args.reuse_parts_from
    completed = {}
    if previous is not None:
        saved = json.loads((previous / "progress.json").read_text())
        if saved["extraction_sha256"] != identity:
            raise ValueError("Feature part extraction settings or night order differ.")
        completed = saved["completed"]

    work = [{split: [] for split in datasets} for _ in range(args.devices)]
    sizes = {split: {} for split in datasets}
    span = args.batch_size * _BATCHES_PER_PART
    for split, dataset in datasets.items():
        for rank, indices in enumerate(_shard_ranges(dataset, args.batch_size, args.devices)):
            for start in range(0, len(indices), span):
                rows = indices[start : start + span]
                name = f"{split}-{len(sizes[split])}.pt"
                sizes[split][name] = len(rows)
                if name in completed:
                    shutil.copyfile(previous / name, directory / name)
                    if file_sha256(directory / name) != completed[name]:
                        raise ValueError(f"Feature shard SHA-256 mismatch: {name}")
                else:
                    work[rank][split].append((name, rows))

    def publish():
        # Workers rename finished parts atomically. Only the parent commits the progress index.
        new = [p for p in directory.glob("*.pt") if p.name not in completed]
        if not new and (directory / "progress.json").exists():
            return
        for path in new:
            completed[path.name] = file_sha256(path)
        progress = {"extraction_sha256": identity, "completed": completed}
        temporary = directory / "progress.tmp"
        temporary.write_text(json.dumps(progress, indent=2) + "\n")
        temporary.replace(directory / "progress.json")
        totals = {
            f"extraction/{s}_nights": sum(n for name, n in parts.items() if name in completed)
            for s, parts in sizes.items()
        }
        run.log(totals)
        print("Extracted", totals, flush=True)

    publish()
    inputs = (args, encoder, datasets, work, config.codebook.tokens_per_night)
    if args.devices == 1:
        _extract_shard(0, *inputs, publish=publish)
    else:
        workers = torch.multiprocessing.spawn(_extract_shard, inputs, nprocs=args.devices, join=False)
        while not workers.join(timeout=2):
            publish()
        publish()
    manifest["shards"] = {
        split: [{"nights": n, "sha256": completed[name]} for name, n in parts.items()] for split, parts in sizes.items()
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _read_features(directory, manifest, split):
    parts = []
    for rank, shard in enumerate(manifest["shards"][split]):
        path = directory / f"{split}-{rank}.pt"
        if file_sha256(path) != shard["sha256"]:
            raise ValueError(f"Feature shard SHA-256 mismatch: {path.name}")
        part = TeacherFeatures(**torch.load(path, map_location="cpu", weights_only=True, mmap=True))
        if len(part.lengths) != shard["nights"] or sum(part.lengths) != len(part.x):
            raise ValueError(f"Feature shard length mismatch: {path.name}")
        parts.append(part)
    lengths = [n for part in parts for n in part.lengths]
    if len(lengths) != manifest[f"{split}_nights"]:
        raise ValueError(f"Incomplete feature shards for {split}.")
    return TeacherFeatures(
        torch.cat([part.x for part in parts]),
        {name: torch.cat([part.labels[name] for part in parts]) for name in ("stage5", *EVENTS)},
        lengths,
    )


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
    checkpoint_hash = file_sha256(args.pretrained_backbone_path)
    identity = {
        "encoder_checkpoint_sha256": checkpoint_hash,
        "seed": args.seed,
        "data": asdict(config.data),
        "tokens_per_night": config.codebook.tokens_per_night,
    }
    if args.features_dir is not None:
        if args.reuse_parts_from is not None:
            raise ValueError("--reuse-parts-from requires an original preset or index, not --features-dir.")
        if args.devices != 1:
            raise ValueError("--features-dir skips extraction and cannot use multiple devices.")
        directory = args.features_dir
        manifest = json.loads((directory / "manifest.json").read_text())
        for key, value in identity.items():
            if manifest[key] != value:
                raise ValueError(f"Feature cache mismatch: {key}")
    else:
        if args.devices < 1:
            raise ValueError("--devices must be positive.")
        if args.devices > 1 and args.device != "cpu":
            if args.device != "cuda" or torch.cuda.device_count() < args.devices:
                raise ValueError("Multi-GPU extraction requires --device cuda and enough visible GPUs.")
        directory = output / "features"
        encoder, model = load_frozen_encoder(args.pretrained_backbone_path)
        train, val, sources, subjects = _datasets(args, config, model)
        manifest = {
            **identity,
            "model_config": checkpoint_model_config(model),
            "data_sha256": file_sha256(args.pretrain_preset_path or args.pretrain_data_index),
            "train_nights": len(train),
            "val_nights": len(val),
            "source_groups": np.unique(sources, return_inverse=True)[1].tolist(),
            "subject_groups": np.unique(subjects, return_inverse=True)[1].tolist() if subjects is not None else None,
        }
    settings = {
        **asdict(config),
        **{k: manifest[k] for k in ("encoder_checkpoint_sha256", "data_sha256", "seed", "train_nights", "val_nights")},
        "devices": args.devices,
        "reused_features": args.features_dir is not None,
    }
    wandb.login()
    with wandb.init(project="sleep2world-codebook", name=output.name, dir=str(output), config=settings) as run:
        if args.features_dir is None:
            _write_features(args, config, encoder, {"train": train, "val": val}, manifest, run)
            del encoder
        train = _read_features(directory, manifest, "train")
        val = _read_features(directory, manifest, "val")
        _compare(
            config.codebook,
            train,
            val,
            manifest["source_groups"],
            manifest["subject_groups"],
            output,
            run,
            model_config=manifest["model_config"],
            checkpoint_hash=checkpoint_hash,
            seed=args.seed,
        )
    result = {
        **settings,
        "features_sha256": file_sha256(directory / "manifest.json"),
        "train_tokens": len(train.x),
        "val_tokens": len(val.x),
    }
    (output / "success.json").write_text(json.dumps(result, indent=2) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Fit and compare codebooks from a frozen sleep2world EMA encoder.")
    parser.add_argument("--config", type=Path, required=True, help="Codebook YAML file.")
    parser.add_argument(
        "--pretrained-backbone-path", type=Path, required=True, help="Pretraining checkpoint with EMA weights."
    )
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--pretrain-preset-path", type=Path, help="Whole-night training and validation preset.")
    data.add_argument("--pretrain-data-index", type=Path, help="Whole-night index CSV with train and val splits.")
    data.add_argument("--features-dir", type=Path, help="Reuse a completed features directory without encoding nights.")
    parser.add_argument(
        "--reuse-parts-from",
        type=Path,
        help="Copy verified parts from a previous features directory while extracting the same preset or index.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Fresh output directory for all candidate codebooks."
    )
    parser.add_argument("--seed", type=int, required=True, help="Seed for training token sampling and clustering.")
    parser.add_argument("--batch-size", type=int, default=4, help="Nights per encoder batch on each device.")
    parser.add_argument("--num-workers", type=int, default=0, help="Data loading workers per extraction process.")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device for the frozen encoder."
    )
    parser.add_argument("--devices", type=int, default=1, help="Number of local devices for independent night shards.")
    return parser.parse_args()


if __name__ == "__main__":
    build_codebooks(parse_args())
