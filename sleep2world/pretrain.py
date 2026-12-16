import argparse
import logging
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy, DeepSpeedStrategy
from pytorch_lightning.utilities.rank_zero import rank_zero_only
import torch
import wandb

from sleep2world.callbacks.pair_acc_logger import PairAccLoggerCallback
from sleep2world.checkpoints import load_adapt_init_weights, load_pretrain_init_weights
from sleep2world.common import apply_model_config_args, persist_run_config_and_args
from sleep2world.config import load_pretrain_config
from sleep2world.data.loaders import build_pretrain_dataloaders
from sleep2world.distributed import is_rank_zero_process
from sleep2world.sleep2world_adaptation import Sleep2worldAdaptation
from sleep2world.sleep2world_modelling import Sleep2worldPretraining


class PretrainWandbLogger(WandbLogger):
    """Keep detailed scalars in run history without creating a panel for each one."""

    _overview = {
        "train_loss",
        "val_loss",
        "val_pred_loss",
        "val_self_pred_loss",
        "val_cross_pred_loss",
        "val_masked_loss",
        "val_future_loss",
        "val_waveform_loss",
        "val_contrastive_acc",
        "val_teacher_sigma_mean",
        "val_teacher_sigma_floor_frac",
        "val_pred_skill",
        "val_pred_skill_vs_night_mean",
    }

    _objectives = {
        "alignment": "Alignment",
        "cls": "Alignment",
        "sigreg": "SIGReg",
        "contrastive": "InfoNCE",
        "waveform": "Waveform",
        "masked": "Infill",
        "future": "Future",
        "rfp": "RFP",
        "temporal": "Temporal",
        "student": "Temporal",
    }

    def __init__(self, *, cls_objectives=False, **kwargs):
        super().__init__(**kwargs)
        self._cls_objectives = cls_objectives
        self._hidden = set()

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        grouped = {}
        for raw, value in metrics.items():
            name = raw.split("/", 1)[-1] if not raw.startswith(("train_", "val_")) else raw
            # Keep one W&B section per role, without changing Lightning or CSV metric keys.
            key = raw
            if self._cls_objectives and raw.startswith(("train_", "val_")):
                section = self._objectives.get(raw.split("_", 2)[1])
                if section:
                    key = f"{section}/{raw}"
            if name.startswith(("val_forecast_", "val_pred_skill")) or (
                name.startswith("val_probe_") and any(part in name for part in ("_forecast", "_lead", "_matched"))
            ):
                key = "Predictor/" + raw.replace("/", "_")
            elif name.startswith(("val_probe_", "train_teacher_", "val_teacher_")):
                key = "Teacher/" + raw.replace("/", "_")
            elif name.startswith("train_grad_norm_"):
                key = "Gradients/" + raw
            grouped[key] = value
            if (
                key.startswith("Gradients/")
                or (self._cls_objectives and key != raw and name.endswith("_loss"))
                or (self._cls_objectives and raw.endswith("_sigma_mean"))
                or (key.startswith("Temporal/") and name.endswith("_effective_rank"))
                or key.startswith("InfoNCE/")
                or key in self._hidden
                or raw in self._overview
                or not isinstance(value, (float, int, torch.Tensor))
            ):
                continue
            if not name.startswith(("train_", "val_")):
                continue
            if key.startswith("Teacher/") and name.endswith(("_macro_f1", "_auprc")):
                continue
            self.experiment.define_metric(key, step_metric="trainer/global_step", step_sync=True, hidden=True)
            self._hidden.add(key)
        super().log_metrics(grouped, step=step)


def sleep2world_pretrain(args, *, adapt_config=None):
    config = adapt_config if adapt_config is not None else load_pretrain_config(args.config)
    task = "adapt" if adapt_config is not None else "pretrain"
    apply_model_config_args(args, config.model, set_backbone_arch=True)

    if args.ckpt_path is not None:
        if not args.ckpt_path.is_file():
            raise FileNotFoundError(args.ckpt_path)
        save_path = args.ckpt_path.parent
        run_name = save_path.parent.name
    else:
        tag = args.exp_info.strip().replace(" ", "_")
        suffix = "adapt" if adapt_config is not None else "unsupervised"
        run_name = "-".join(filter(None, [args.version_name, args.backbone_arch, tag, suffix]))
        save_path = Path(f"log-{task}") / run_name / "checkpoints"
        # Run directories are single-use: refuse to write into a previous run before any expensive work.
        # Only rank zero checks, because spawned DDP ranks re-enter after rank zero has populated it; files
        # (not directories) are checked because concurrently launched ranks may already have run makedirs.
        run_dir = save_path.parent
        if is_rank_zero_process() and any(path.is_file() for path in run_dir.rglob("*")):
            run_type = "Adaptation" if adapt_config is not None else "Pretraining"
            raise FileExistsError(
                f"{run_type} run directory {run_dir} already contains files. Resume it with --ckpt-path, "
                "or choose a new run name (--version-name / --exp-info)."
            )
    exp_dir = save_path.parent
    if adapt_config is None:
        persist_run_config_and_args(args, exp_dir)

    pl.seed_everything(12345)
    torch.set_float32_matmul_precision("high")
    if adapt_config is not None:
        model = Sleep2worldAdaptation(args, config)
        if args.ckpt_path is None:
            load_adapt_init_weights(model.model, args.pretrained_backbone_path, config.model, config.adapt.new_channels)
            model.model_averager.sync_from_student()
            persist_run_config_and_args(args, exp_dir)
    stage, events = config.probe.label_sources() if config.probe is not None else (None, ())
    train_loader, val_loader = build_pretrain_dataloaders(
        channel_names=args.channel_names,
        channel_input_dims=args.channel_input_dims,
        channel_aliases=args.channel_aliases,
        max_tokens=config.data.max_tokens,
        train_window_tokens=config.data.train_window_tokens,
        train_windows_per_night=config.data.train_windows_per_night,
        token_seconds=config.model.backbone.token_seconds,
        numeric_channels=tuple(ch.name for ch in config.model.channels if ch.normalization is not None),
        views_cfg=config.data.views,
        index=args.pretrain_data_index,
        preset_path=args.pretrain_preset_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_num_workers=args.val_num_workers,
        new_channels=config.adapt.new_channels if adapt_config is not None else None,
        probe_label_name=stage,
        probe_events=events,
    )
    if adapt_config is None:
        model = Sleep2worldPretraining(args, config)
        if args.pretrained_backbone_path and args.ckpt_path is None:
            result = load_pretrain_init_weights(model.model, args.pretrained_backbone_path, device="cpu", strict=False)
            logging.info("Initialized student from %s (%s)", args.pretrained_backbone_path, result.used_prefix)
            if result.missing_keys:
                logging.warning("Missing init keys: %s", result.missing_keys)
            if result.unexpected_keys:
                logging.warning("Unexpected init keys: %s", result.unexpected_keys)
            model.model_averager.sync_from_student()

    logger_cls = PretrainWandbLogger if adapt_config is None else WandbLogger
    logger = logger_cls(
        project=f"sleep2world-{task}",
        name=f"sleep2world-{task}-{run_name}",
        save_dir=str(exp_dir),
        id=run_name if args.ckpt_path else None,
        resume="allow" if args.ckpt_path else None,
        **({"cls_objectives": config.model.projection.name in ("cls", "dense_cls")} if adapt_config is None else {}),
    )
    # No logged validation metric reliably ranks representation quality: val_pred_skill fell as downstream probes rose.
    # Keep every epoch and train for the full --epochs.
    checkpoint = ModelCheckpoint(
        dirpath=save_path,
        filename="epoch={epoch}-step={step}",
        save_on_train_epoch_end=False,
        every_n_epochs=1,
        save_top_k=-1,
    )
    if args.strategy == "ddp":
        strategy = DDPStrategy(find_unused_parameters=True)
    elif args.strategy == "deepspeed":
        if args.deepspeed_config is None:
            raise ValueError("deepspeed_config must be provided when using DeepSpeed strategy.")
        strategy = DeepSpeedStrategy(config=args.deepspeed_config)
    else:
        strategy = "auto"
    callbacks = [checkpoint, LearningRateMonitor(logging_interval="step")]
    if config.eval_visualizations.contrastive_heatmap.enabled:
        callbacks.append(PairAccLoggerCallback(args.channel_names))
    trainer = pl.Trainer(
        devices=args.devices,
        accelerator="gpu",
        strategy=strategy,
        logger=[logger, CSVLogger(save_dir=str(exp_dir), name="metrics")],
        callbacks=callbacks,
        max_epochs=args.epochs,
        log_every_n_steps=5,
        num_sanity_val_steps=0,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=args.ckpt_path)


def build_parser(*, adapt=False):
    parser = argparse.ArgumentParser(
        description="Adapt listed channel tokenizers and ID rows to a frozen legacy-channel teacher." if adapt else None
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help=(
            "Pretraining YAML with required adapt.new_channels."
            if adapt
            else "YAML file containing model and loss configuration."
        ),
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
        help=(
            "Required EMA checkpoint for fresh adaptation. Use --ckpt-path to resume."
            if adapt
            else "Optional pretrain-model init checkpoint. Loads ema_model. first and falls back to model."
        ),
    )

    parser.add_argument(
        "--version-name",
        type=str,
        required=True,
        help="version name used for logging and checkpoint directory",
    )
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
            f"Extra tag inserted into log-{'adapt' if adapt else 'pretrain'}/<run_name>; useful for noting "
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
        help=(
            "Adaptation accepts 32, 32-true, bf16, bf16-mixed, and 16-mixed."
            if adapt
            else "mixed precision setting passed to Lightning Trainer"
        ),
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
        help="Adaptation supports ddp and none (auto)." if adapt else "distributed training strategy",
    )
    parser.add_argument(
        "--deepspeed-config",
        type=str,
        default=None,
        help="DeepSpeed config JSON path when strategy is 'deepspeed'",
    )

    return parser


if __name__ == "__main__":
    wandb.login()
    sleep2world_pretrain(build_parser().parse_args())
