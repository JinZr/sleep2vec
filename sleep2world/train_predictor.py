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
from sleep2world.config import load_predictor_config
from sleep2world.data.collate import collate_nights
from sleep2world.data.loaders import _seed_worker, build_teacher_datasets
from sleep2world.losses import latent_prediction_loss, teacher_sigma
from sleep2world.modules.predictor import LatentPredictor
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
    probe = cfg.probe.forecast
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


def predict_windows(encoder, predictor, batch, night, start, width, future_tokens, *, mixed=False):
    with torch.no_grad():
        # Only token-local features are shared. Full-night states never enter the predictor.
        inputs, positions, valid = encoder.night_inputs(batch)
        full = encoder.encode_inputs(inputs, positions, valid)
        slots = torch.arange(int(width.max()), device=start.device)
        mask = slots < width[:, None]
        history = (start[:, None] - width[:, None] + slots).masked_fill(~mask, 0)
        hidden = encoder.encode_inputs(inputs[night[:, None], history], history, mask)
        last = hidden[torch.arange(len(night), device=start.device), width - 1]
        future = start[:, None] + torch.arange(future_tokens, device=start.device)
    with torch.autocast(start.device.type, dtype=torch.bfloat16, enabled=mixed):
        prediction = predictor(hidden, history, width, future, torch.full_like(start, future_tokens))
    return full, future, last, prediction.float()


def predictor_loss(prediction, full, length, night, future, loss_cfg, book):
    target = full[night[:, None], future]
    if book is not None:
        return F.cross_entropy(prediction.flatten(0, 1), book.assign(target).flatten())
    sigma = teacher_sigma(full, length).clamp_min(loss_cfg.sigma_floor)
    return latent_prediction_loss(
        prediction, target, sigma[night, None], torch.ones_like(future, dtype=torch.bool), loss_cfg.beta
    )


def _loaders(args, cfg, model):
    train, val = build_teacher_datasets(
        model,
        max_tokens=cfg.data.max_tokens,
        index=args.pretrain_data_index,
        preset_path=args.pretrain_preset_path,
        events=cfg.probe.events,
    )
    gen = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(train), generator=gen).tolist()
    fit = Subset(train, order[: cfg.probe.train_nights])
    kwargs = dict(
        batch_size=args.batch_size,
        collate_fn=partial(collate_nights, channel_names=train.channel_names),
        num_workers=args.num_workers,
        worker_init_fn=_seed_worker,
        prefetch_factor=1 if args.num_workers else None,
    )
    return (
        DataLoader(train, shuffle=True, generator=gen, **kwargs),
        DataLoader(fit, **kwargs),
        DataLoader(val, **kwargs),
    )


def _epoch_pass(
    loader, epoch, args, cfg, encoder, predictor, book, *, probe=None, optimizer=None, scheduler=None, run=None
):
    device = next(predictor.parameters()).device
    training = optimizer is not None
    predictor.train(training)
    total, windows = 0.0, 0
    for batch in loader:
        night, start, width = sample_windows(batch, cfg, seed=args.seed, epoch=epoch)
        if not len(night):
            continue
        night, start, width = night.to(device), start.to(device), width.to(device)
        batch["tokens"] = {k: v.to(device) for k, v in batch["tokens"].items()}
        for key in ("length", "available_channel_mask"):
            batch[key] = batch[key].to(device)
        with torch.set_grad_enabled(training):
            full, future, last, prediction = predict_windows(
                encoder,
                predictor,
                batch,
                night,
                start,
                width,
                cfg.data.future_tokens,
                mixed=args.precision == "bf16-mixed",
            )
            loss = predictor_loss(prediction, full, batch["length"], night, future, cfg.loss, book)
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
            probe.update(batch, night, future, last, full[night[:, None], future], prediction, train=epoch == 0)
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
    torch.manual_seed(args.seed)
    checkpoint_hash = file_sha256(args.pretrained_backbone_path)
    book = load_book(args.codebook_path, cfg.loss, checkpoint_hash)
    encoder, model = load_frozen_encoder(args.pretrained_backbone_path)
    backbone = model.backbone
    if cfg.data.max_tokens > encoder.encoder.config.max_position_embeddings:
        raise ValueError("data.max_tokens exceeds the frozen encoder's position table.")
    predictor = LatentPredictor(
        backbone.hidden_size,
        cfg.model.predictor,
        backbone.attention_backend,
        encoder.encoder.config.max_position_embeddings,
    )
    # Initialize the same transformer and mask token for every output vocabulary.
    if book is not None:
        predictor.out_proj = torch.nn.Linear(cfg.model.predictor.hidden_size, len(book.centers))
    predictor.to(device)
    encoder.to(device)
    train, fit, val = _loaders(args, cfg, model)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=args.epochs * len(train), warmup_steps=args.warmup_steps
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
            loss, count = passes(train, epoch, optimizer=optimizer, scheduler=scheduler, run=run)
            step = scheduler.last_epoch
            print(f"Epoch {epoch} training complete, fitting frozen probes", flush=True)
            probe = PredictorProbe(cfg, book)
            _, fit_count = passes(fit, 0, probe=probe)
            probe.fit()
            val_loss, val_count = passes(val, None, probe=probe)
            scores, images = probe.compute(epoch)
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
    parser.add_argument("--batch-size", type=int, required=True, help="Nights per batch on the single device.")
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
