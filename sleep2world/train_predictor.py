import argparse
import csv
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import zlib

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import wandb

from sleep2world.codebook import Codebook, file_sha256, load_frozen_encoder
from sleep2world.common import persist_run_config_and_args
from sleep2world.config import load_predictor_config, split_probe_tasks
from sleep2world.data.collate import collate_nights
from sleep2world.data.loaders import _seed_worker, build_teacher_datasets
from sleep2world.losses import latent_prediction_loss, teacher_sigma
from sleep2world.modules.predictor import AutoregressivePredictor, LatentPredictor
from sleep2world.predictor_probe import PredictorProbe
from sleep2world.schedulers import build_warmup_cosine_scheduler


def load_book(path, loss_cfg, checkpoint_hash):
    if loss_cfg.name == "smooth_l1":
        if path is not None:
            raise ValueError("--codebook-path is incompatible with smooth_l1.")
        return None
    if path is None:
        raise ValueError("Codebook training requires --codebook-path.")
    book = Codebook.load(path, encoder_checkpoint_sha256=checkpoint_hash)
    expected = (loss_cfg.num_codes, book.model_config["backbone"]["hidden_size"])
    if book.centers.shape != expected or book.normalization != loss_cfg.normalization:
        raise ValueError("Codebook num_codes, encoder width or normalization does not match.")
    return book


def sample_windows(batch, cfg, *, seed, epoch):
    # Positive epochs train the predictor. Zero and None denote the fixed probe fit and validation sets.
    data = cfg.data
    probe = cfg.probe.predictor
    night, start, width = [], [], []
    for row, (night_id, length) in enumerate(zip(batch["id"], batch["length"].tolist(), strict=True)):
        latest = length - data.future_tokens
        salt = zlib.crc32(f"predictor/{epoch}/{night_id}".encode())
        gen = torch.Generator().manual_seed(((seed if epoch is not None else data.val_seed) + salt) % 2**64)
        if epoch:
            lo, hi = data.context_tokens
            if latest < lo:
                continue
            sizes = torch.randint(lo, min(hi, latest) + 1, (data.windows_per_night,), generator=gen).tolist()
            starts = [torch.randint(h, latest + 1, (), generator=gen).item() for h in sizes]
        else:
            limit = probe.train_targets_per_night if epoch == 0 else probe.val_targets_per_night
            h = probe.context_tokens
            starts = (torch.randperm(max(0, latest - h + 1), generator=gen)[:limit].sort().values + h).tolist()
            sizes = [h] * len(starts)
        night.extend([row] * len(starts))
        start.extend(starts)
        width.extend(sizes)
    return tuple(batch["length"].new_tensor(v) for v in (night, start, width))


@torch.no_grad()
def encode_windows(encoder, batch, night, start, width, future_tokens):
    # Only token-local features are shared. Full-night states never enter the predictor.
    inputs, positions, valid = encoder.night_inputs(batch)
    full = encoder.encode_inputs(inputs, positions, valid)
    slots = torch.arange(int(width.max()), device=start.device)
    mask = slots < width[:, None]
    history = (start[:, None] - width[:, None] + slots).masked_fill(~mask, 0)
    hidden = encoder.encode_inputs(inputs[night[:, None], history], history, mask)
    future = start[:, None] + torch.arange(future_tokens, device=start.device)
    return full, hidden, history, future


def rollout_uniforms(ids, night, start, steps, samples, seed):
    # Fixed across epochs and independent of loader order, padding and batch boundaries.
    draws = []
    for row, cutoff in zip(night.tolist(), start.tolist(), strict=True):
        salt = zlib.crc32(f"ar/{ids[row]}/{cutoff}".encode())
        gen = torch.Generator().manual_seed((seed + salt) % 2**64)
        draws.append(torch.rand(steps, samples, generator=gen))
    return torch.stack(draws)


def predict_windows(predictor, hidden, history, width, future, *, mode, codes=None, uniforms=None):
    if mode == "nar":
        prediction = predictor(hidden, history, width, future, torch.full_like(width, future.size(1)))
        return prediction.float(), {}
    if predictor.training:
        return predictor(hidden, history, width, future, codes[:, :-1]).float(), {}

    # Both probe fitting and scoring use free-running prefixes. True codes only diagnose the NLL gap.
    marginal, greedy, sampled = predictor.generate(hidden, history, width, future, uniforms)
    extra = dict(greedy=greedy, sampled_codes=sampled)
    return marginal, extra


def predictor_loss(prediction, full, length, night, future, loss_cfg, book, *, codes=None):
    if book is not None:
        if codes is None:
            codes = book.assign(full[night[:, None], future])
        return F.cross_entropy(prediction.flatten(0, 1), codes.flatten())
    target = full[night[:, None], future]
    sigma = teacher_sigma(full, length).clamp_min(loss_cfg.sigma_floor)
    return latent_prediction_loss(
        prediction, target, sigma[night, None], torch.ones_like(future, dtype=torch.bool), loss_cfg.beta
    )


def _loaders(args, cfg, model):
    _, events = split_probe_tasks(cfg.probe.predictor.tasks)
    train, val = build_teacher_datasets(
        model,
        max_tokens=cfg.data.max_tokens,
        index=args.pretrain_data_index,
        preset_path=args.pretrain_preset_path,
        events=events,
    )
    gen = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(train), generator=gen).tolist()
    fit = Subset(train, order[: cfg.probe.train_nights])
    kwargs = dict(
        collate_fn=partial(collate_nights, channel_names=train.channel_names),
        num_workers=args.num_workers,
        worker_init_fn=_seed_worker,
        prefetch_factor=1 if args.num_workers else None,
    )
    return (
        DataLoader(train, batch_size=args.encoder_batch_size, shuffle=True, generator=gen, **kwargs),
        DataLoader(fit, batch_size=args.batch_size, **kwargs),
        DataLoader(val, batch_size=args.batch_size, **kwargs),
    )


def _encoded_batches(loader, epoch, args, cfg, encoder, device):
    for batch in loader:
        night, start, width = sample_windows(batch, cfg, seed=args.seed, epoch=epoch)
        if not len(night):
            continue
        uniforms = None
        if not epoch and cfg.model.generation.mode == "ar":
            seed = args.seed if epoch == 0 else cfg.data.val_seed
            uniforms = rollout_uniforms(
                batch["id"], night, start, cfg.data.future_tokens, cfg.model.generation.num_samples, seed
            ).to(device)
        # Preserve the same optimizer boundaries even when a short night supplies no windows.
        edges = torch.arange(0, len(batch["id"]), args.batch_size)
        offsets = torch.searchsorted(night, edges).tolist() + [len(night)]
        max_widths = [(i, j, int(width[i:j].max())) for i, j in zip(offsets, offsets[1:]) if i < j]
        night, start, width = night.to(device), start.to(device), width.to(device)
        batch["tokens"] = {k: v.to(device) for k, v in batch["tokens"].items()}
        for key in ("length", "available_channel_mask"):
            batch[key] = batch[key].to(device)
        full, hidden, history, future = encode_windows(encoder, batch, night, start, width, cfg.data.future_tokens)
        del batch["tokens"]
        for i, j, size in max_widths:
            yield batch, full, night[i:j], hidden[i:j, :size], history[i:j, :size], width[i:j], future[i:j], uniforms


def _epoch_pass(
    loader, epoch, args, cfg, encoder, predictor, book, *, probe=None, optimizer=None, scheduler=None, run=None
):
    device = next(predictor.parameters()).device
    mode = cfg.model.generation.mode
    training = optimizer is not None
    predictor.train(training)
    total, windows = 0.0, 0
    batches = _encoded_batches(loader, epoch, args, cfg, encoder, device)
    for batch, full, night, hidden, history, width, future, uniforms in batches:
        codes = None
        if mode == "ar" and epoch != 0:
            codes = book.assign(full[night[:, None], future])
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16-mixed"):
                prediction, extra = predict_windows(
                    predictor,
                    hidden,
                    history,
                    width,
                    future,
                    mode=mode,
                    codes=codes if training else None,
                    uniforms=uniforms,
                )
                if codes is not None and epoch is None:
                    extra["teacher_forced"] = predictor(hidden, history, width, future, codes[:, :-1]).float()
            loss = predictor_loss(prediction, full, batch["length"], night, future, cfg.loss, book, codes=codes)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite predictor loss in epoch {epoch}.")
        windows += len(night)
        total += value * len(night)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0, error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            step = scheduler.last_epoch
            if step == 1 or step % 25 == 0:
                run.log(dict(epoch=epoch, global_step=step, train_loss=value, lr=lr))
                print(f"Epoch {epoch} step {step} loss {value:.6g} lr {lr:.6g}", flush=True)
        else:
            batch["probe_labels"] = batch["probe_labels"].to(device)
            batch["probe_events"] = {k: v.to(device) for k, v in batch["probe_events"].items()}
            last = hidden[torch.arange(len(night), device=device), width - 1]
            probe.update(
                batch, night, future, last, full[night[:, None], future], prediction, train=epoch == 0, **extra
            )
    if not windows:
        raise ValueError("No complete history and future windows for this split.")
    return total / windows, windows


def train_predictor(args, device="cuda"):
    cfg = load_predictor_config(args.config)
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Predictor output directory is not empty: {output}")
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("--epochs and --lr must be positive.")
    if args.encoder_batch_size is None:
        args.encoder_batch_size = args.batch_size
    if args.batch_size <= 0 or args.encoder_batch_size <= 0 or args.encoder_batch_size % args.batch_size:
        raise ValueError("--encoder-batch-size must be a positive multiple of --batch-size.")
    torch.manual_seed(args.seed)
    checkpoint_hash = file_sha256(args.pretrained_backbone_path)
    book = load_book(args.codebook_path, cfg.loss, checkpoint_hash)
    encoder, model = load_frozen_encoder(args.pretrained_backbone_path)
    backbone = model.backbone
    if cfg.data.max_tokens > encoder.encoder.config.max_position_embeddings:
        raise ValueError("data.max_tokens exceeds the frozen encoder's position table.")
    dimensions = (
        backbone.hidden_size,
        cfg.model.predictor,
        backbone.attention_backend,
        encoder.encoder.config.max_position_embeddings,
    )
    # Initialize the same transformer and mask token for every output vocabulary.
    if cfg.model.generation.mode == "ar":
        predictor = AutoregressivePredictor(*dimensions, num_codes=len(book.centers))
    else:
        predictor = LatentPredictor(*dimensions)
        if book is not None:
            predictor.out_proj = torch.nn.Linear(cfg.model.predictor.hidden_size, len(book.centers))
    predictor.to(device)
    encoder.to(device)
    train, fit, val = _loaders(args, cfg, model)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=args.epochs * math.ceil(len(train.dataset) / args.batch_size),
        warmup_steps=args.warmup_steps,
    )
    metadata = dict(
        config=asdict(cfg),
        encoder_checkpoint_sha256=checkpoint_hash,
        codebook_sha256=file_sha256(args.codebook_path) if book is not None else None,
        data_sha256=file_sha256(args.pretrain_preset_path or args.pretrain_data_index),
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        encoder_batch_size=args.encoder_batch_size,
        weight_decay=args.weight_decay,
        precision=args.precision,
        train_nights=len(train.dataset),
        probe_train_nights=len(fit.dataset),
        val_nights=len(val.dataset),
    )
    persist_run_config_and_args(args, output)
    (output / "checkpoints").mkdir()
    if args.wandb_mode == "online":
        wandb.login()
    with (
        wandb.init(
            project=args.wandb_project, name=output.name, dir=str(output), mode=args.wandb_mode, config=metadata
        ) as run,
        (output / "metrics.csv").open("x", newline="") as metrics,
    ):
        run.define_metric("global_step")
        run.define_metric("*", step_metric="global_step")
        for epoch in range(1, args.epochs + 1):
            passes = partial(_epoch_pass, args=args, cfg=cfg, encoder=encoder, predictor=predictor, book=book)
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            loss, count = passes(train, epoch, optimizer=optimizer, scheduler=scheduler, run=run)
            if torch.device(device).type == "cuda":
                print(f"Epoch {epoch} training peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                torch.cuda.reset_peak_memory_stats()
            step = scheduler.last_epoch
            print(f"Epoch {epoch} training complete, fitting frozen probes", flush=True)
            probe = PredictorProbe(cfg, book)
            _, fit_count = passes(fit, 0, probe=probe)
            probe.fit()
            val_loss, val_count = passes(val, None, probe=probe)
            scores, images = probe.compute(epoch)
            if torch.device(device).type == "cuda":
                print(f"Epoch {epoch} probe peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            record = dict(
                epoch=epoch,
                global_step=step,
                train_epoch_loss=loss,
                val_loss=val_loss,
                train_windows=count,
                probe_fit_windows=fit_count,
                val_windows=val_count,
                **scores,
            )
            path = output / "checkpoints" / f"epoch={epoch:02d}-step={step}.ckpt"
            temp = path.with_suffix(".tmp")
            torch.save(dict(epoch=epoch, global_step=step, predictor=predictor.state_dict(), **metadata), temp)
            temp.replace(path)
            if epoch == 1:
                writer = csv.DictWriter(metrics, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            metrics.flush()
            media = {}
            for name, array in images.items():
                path = output / f"epoch-{epoch:02d}-{name}.png"
                Image.fromarray(array).save(path)
                media[name] = wandb.Image(str(path))
            run.log({**record, **media})
            print(f"Epoch {epoch} saved at step {step} train {loss:.6g} val {val_loss:.6g}", flush=True)
    (output / "success.json").write_text(json.dumps(dict(global_step=step, **metadata), indent=2) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train only a new future predictor against a fixed whole-night EMA encoder."
    )
    parser.add_argument("--config", required=True, type=Path, help="Predictor, forecast sampling, loss and probe YAML.")
    parser.add_argument(
        "--pretrained-backbone-path", required=True, type=Path, help="Pretraining checkpoint with EMA weights."
    )
    parser.add_argument("--codebook-path", type=Path, help="Matching frozen codebook, required for codebook loss only.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pretrain-preset-path", type=Path, help="Whole-night train/val preset pickle.")
    source.add_argument("--pretrain-data-index", type=Path, help="Whole-night train/val index CSV.")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Fresh run directory for metrics, plots and checkpoints."
    )
    parser.add_argument("--seed", type=int, required=True, help="Predictor initialization, shuffle and window seed.")
    parser.add_argument("--epochs", type=int, required=True, help="Fixed number of epochs, saving every epoch.")
    parser.add_argument("--lr", type=float, required=True, help="Peak AdamW learning rate.")
    parser.add_argument("--warmup-steps", type=int, help="Linear warmup steps (default 3%% of training steps).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--batch-size", type=int, required=True, help="Nights per optimizer update and probe batch.")
    parser.add_argument(
        "--encoder-batch-size",
        type=int,
        help="Training nights per frozen encoder pass. Defaults to --batch-size and must be a positive multiple of it.",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="Data loader worker count.")
    parser.add_argument(
        "--precision",
        choices=["32-true", "bf16-mixed"],
        default="bf16-mixed",
        help="Predictor precision. Frozen teacher stays float32.",
    )
    parser.add_argument("--wandb-project", default="sleep2world-predictor", help="W&B project.")
    parser.add_argument(
        "--wandb-mode", choices=["online", "offline", "disabled"], default="online", help="W&B logging mode."
    )
    return parser


if __name__ == "__main__":
    train_predictor(build_parser().parse_args())
