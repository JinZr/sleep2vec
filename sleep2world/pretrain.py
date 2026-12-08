import argparse
import logging
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy, DeepSpeedStrategy
import torch
import wandb

from sleep2world.checkpoints import load_pretrain_init_weights
from sleep2world.common import apply_model_config_args, persist_run_config_and_args
from sleep2world.config import load_pretrain_config
from sleep2world.data.loaders import build_pretrain_dataloaders
from sleep2world.distributed import is_rank_zero_process
from sleep2world.sleep2world_modelling import Sleep2worldPretraining


def sleep2world_pretrain(args):
    config = load_pretrain_config(args.config)
    apply_model_config_args(args, config.model, set_backbone_arch=True)

    if args.ckpt_path is not None:
        if not args.ckpt_path.is_file():
            raise FileNotFoundError(args.ckpt_path)
        save_path = args.ckpt_path.parent
        run_name = save_path.parent.name
    else:
        tag = args.exp_info.strip().replace(" ", "_")
        run_name = "-".join(filter(None, [args.version_name, args.backbone_arch, tag, "unsupervised"]))
        save_path = Path("log-pretrain") / run_name / "checkpoints"
        # Run directories are single-use: refuse to write into a previous run before any expensive work.
        # Only rank zero checks, because spawned DDP ranks re-enter after rank zero has populated it; files
        # (not directories) are checked because concurrently launched ranks may already have run makedirs.
        run_dir = save_path.parent
        if is_rank_zero_process() and any(path.is_file() for path in run_dir.rglob("*")):
            raise FileExistsError(
                f"Pretraining run directory {run_dir} already contains files. Resume it with --ckpt-path, "
                "or choose a new run name (--version-name / --exp-info)."
            )
    exp_dir = save_path.parent
    persist_run_config_and_args(args, exp_dir)

    pl.seed_everything(12345)
    torch.set_float32_matmul_precision("high")
    train_loader, val_loader = build_pretrain_dataloaders(
        channel_names=args.channel_names,
        channel_input_dims=args.channel_input_dims,
        channel_aliases=args.channel_aliases,
        max_tokens=config.data.max_tokens,
        views_cfg=config.data.views,
        index=args.pretrain_data_index,
        preset_path=args.pretrain_preset_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_num_workers=args.val_num_workers,
    )
    model = Sleep2worldPretraining(args, config)
    if args.pretrained_backbone_path and args.ckpt_path is None:
        result = load_pretrain_init_weights(model.model, args.pretrained_backbone_path, device="cpu", strict=False)
        logging.info("Initialized student from %s (%s)", args.pretrained_backbone_path, result.used_prefix)
        if result.missing_keys:
            logging.warning("Missing init keys: %s", result.missing_keys)
        if result.unexpected_keys:
            logging.warning("Unexpected init keys: %s", result.unexpected_keys)
        model.model_averager.sync_from_student()

    logger = WandbLogger(
        project="sleep2world-pretrain",
        name=f"sleep2world-pretrain-{run_name}",
        save_dir=str(exp_dir),
        id=run_name if args.ckpt_path else None,
        resume="allow" if args.ckpt_path else None,
    )
    monitor = "val_pred_skill"
    checkpoint = ModelCheckpoint(
        dirpath=save_path,
        monitor=monitor,
        mode="max",
        filename="epoch={epoch}-step={step}",
        save_on_train_epoch_end=False,
        every_n_epochs=1,
        save_top_k=50,
    )
    early_stop = EarlyStopping(monitor=monitor, mode="max", patience=args.patience, verbose=True)
    if args.strategy == "ddp":
        strategy = DDPStrategy(find_unused_parameters=True)
    elif args.strategy == "deepspeed":
        if args.deepspeed_config is None:
            raise ValueError("deepspeed_config must be provided when using DeepSpeed strategy.")
        strategy = DeepSpeedStrategy(config=args.deepspeed_config)
    else:
        strategy = "auto"
    trainer = pl.Trainer(
        devices=args.devices,
        accelerator="gpu",
        strategy=strategy,
        logger=[logger, CSVLogger(save_dir=str(exp_dir), name="metrics")],
        callbacks=[checkpoint, early_stop, LearningRateMonitor(logging_interval="step")],
        max_epochs=args.epochs,
        log_every_n_steps=5,
        num_sanity_val_steps=0,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=args.ckpt_path)


if __name__ == "__main__":
    wandb.login()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML file containing model and loss configuration.",
    )
    parser.add_argument("--epochs", type=int, default=120, help="number of epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Override warmup steps for LR schedule (default: 3%% of total steps).",
    )
    parser.add_argument(
        "--lr-decay-floor",
        type=float,
        default=0.1,
        help="Final LR ratio for the post-warmup decay schedule.",
    )
    parser.add_argument(
        "--lr-decay-shape",
        choices=["cosine", "linear"],
        default="cosine",
        help="Post-warmup LR decay shape.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="weight decay for AdamW")
    parser.add_argument("--batch-size", type=int, default=320, help="batch size")
    parser.add_argument("--num-workers", type=int, default=16, help="Training dataloader workers.")
    parser.add_argument(
        "--val-num-workers",
        type=int,
        default=4,
        help="Validation dataloader workers.",
    )
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1], help="GPU device ids")
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=None,
        help="Lightning checkpoint to resume (.ckpt)",
    )
    parser.add_argument(
        "--pretrained-backbone-path",
        type=Path,
        default=None,
        help="Optional pretrain-model init checkpoint. Loads ema_model. first and falls back to model.",
    )

    parser.add_argument(
        "--version-name",
        type=str,
        required=True,
        help="version name used for logging and checkpoint directory",
    )
    parser.add_argument("--patience", type=int, default=20, help="early stopping patience in epochs")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--pretrain-data-index",
        type=Path,
        metavar="PATH",
        help="Whole-night CSV index.",
    )
    source.add_argument(
        "--pretrain-preset-path",
        type=Path,
        metavar="PATH",
        help="Whole-night preset pickle.",
    )
    parser.add_argument(
        "--exp-info",
        type=str,
        default="",
        help=(
            "Extra tag inserted into log-pretrain/<run_name>; useful for noting "
            "backbone variants or ablation identifiers."
        ),
    )

    parser.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=[
            "transformer-engine",
            "transformer-engine-float16",
            "16-true",
            "16-mixed",
            "bf16-true",
            "bf16-mixed",
            "32-true",
            "64-true",
            "64",
            "32",
            "16",
            "bf16",
        ],
        help="mixed precision setting passed to Lightning Trainer",
    )
    parser.add_argument("--gradient-clip-val", type=float, default=1.0, help="gradient clipping value")
    parser.add_argument(
        "--accumulate-grad-batches",
        type=int,
        default=1,
        help="Number of batches to accumulate before each optimizer step.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="ddp",
        choices=["ddp", "deepspeed", "none"],
        help="distributed training strategy",
    )
    parser.add_argument(
        "--deepspeed-config",
        type=str,
        default=None,
        help="DeepSpeed config JSON path when strategy is 'deepspeed'",
    )

    sleep2world_pretrain(parser.parse_args())
