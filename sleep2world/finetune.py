import argparse
import copy
import logging
import os
from pathlib import Path
import shutil
import stat
import sys
import time

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks.progress import RichProgressBar, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.utilities.imports import _RICH_AVAILABLE
import torch
import wandb

# Make sure the repository root is importable when running this file directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sleep2world.common import apply_finetune_config, persist_run_config_and_args
from sleep2world.data.loaders import build_finetune_dataloaders
from sleep2world.distributed import has_rank_environment, is_rank_zero_process
from sleep2world.results import save_lead_metrics_csv, save_prediction_csv, save_result_csv, save_training_run_manifest
from sleep2world.schedulers import validate_finetune_scheduler_args
from sleep2world.sleep2world_finetuning import Sleep2worldFinetuning


class GradScaleLoggerCallback(pl.Callback):
    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        if not trainer.is_global_zero:
            return

        scaler = getattr(trainer.precision_plugin, "scaler", None)
        get_scale = getattr(scaler, "get_scale", None)
        if get_scale is None:
            return

        pl_module.log(
            "train/grad_scale",
            float(get_scale()),
            prog_bar=False,
            logger=True,
            sync_dist=False,
            on_step=True,
            on_epoch=False,
            rank_zero_only=True,
        )


class _DistributedEventProgressBar(RichProgressBar if _RICH_AVAILABLE else TQDMProgressBar):
    def on_train_epoch_end(self, trainer, pl_module) -> None:
        # Event metrics synchronize across ranks here. Skip rank-zero-only epoch-end UI work.
        return None


def _requested_world_size(args) -> int:
    devices = getattr(args, "devices", None)
    return len(devices) if isinstance(devices, (list, tuple)) else int(devices or 0)


def _preflight_finetune_run_directory(args, exp_root: Path) -> None:
    rank_zero = is_rank_zero_process()
    distributed_launch = (
        not rank_zero
        or _requested_world_size(args) > 1
        or any(os.environ.get(name) not in (None, "", "1") for name in ("WORLD_SIZE", "SLURM_NTASKS"))
    )
    if exp_root.is_symlink():
        raise FileExistsError(f"Finetune run directory must not be a symlink: {exp_root}.")
    existing_entries = list(exp_root.iterdir()) if exp_root.exists() else []
    if rank_zero:
        if existing_entries:
            raise FileExistsError(
                f"Finetune run directory already exists and is not empty: {exp_root}. "
                "Use a new --version-name or manually clear the existing directory."
            )
        if not distributed_launch:
            return

    launch_id = os.environ.get("_SLEEP2VEC_FINETUNE_LAUNCH_ID")
    if not launch_id:
        launch_parts = []
        slurm_job_id = os.environ.get("SLURM_JOB_ID")
        if slurm_job_id:
            launch_parts.append(
                "slurm:"
                + ":".join(
                    (
                        slurm_job_id,
                        os.environ.get("SLURM_STEP_ID", ""),
                        os.environ.get("SLURM_RESTART_COUNT", "0"),
                        os.environ.get("SLURM_JOB_RESTART_COUNT", "0"),
                    )
                )
            )
        torchelastic_run_id = os.environ.get("TORCHELASTIC_RUN_ID")
        if torchelastic_run_id:
            launch_parts.append(
                f"torchelastic:{torchelastic_run_id}:{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
            )
        launch_id = "|".join(launch_parts)
        if not launch_id:
            if has_rank_environment():
                # Rank variables identify a process, not a unique launch shared by every rank.
                raise ValueError(
                    "External distributed finetune launch requires an explicit "
                    "_SLEEP2VEC_FINETUNE_LAUNCH_ID shared by every rank."
                )
            launch_id = f"parent:{os.getpid()}"
            os.environ["_SLEEP2VEC_FINETUNE_LAUNCH_ID"] = launch_id

    marker_path = exp_root / ".distributed-preflight"
    if rank_zero:
        exp_root.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive creation claims the directory; the trailing newline commits the complete launch token.
            with marker_path.open("x") as marker_file:
                marker_file.write(f"{launch_id}\n")
        except FileExistsError:
            raise FileExistsError(f"Another launch already claimed finetune run directory: {exp_root}.") from None
        return

    allowed_files = {"config.yaml", "cli_args.yaml"}
    deadline = time.monotonic() + 30.0
    while True:
        matching_marker = False
        try:
            marker_mode = marker_path.lstat().st_mode
        except FileNotFoundError:
            marker_mode = None
        if marker_mode is not None:
            if not stat.S_ISREG(marker_mode):
                raise FileExistsError(f"Finetune run directory belongs to a different launch: {exp_root}.")
            try:
                marker_text = marker_path.read_text()
            except FileNotFoundError:
                marker_text = ""
            if marker_text.endswith("\n"):
                if marker_text.rstrip("\n") != launch_id:
                    raise FileExistsError(f"Finetune run directory belongs to a different launch: {exp_root}.")
                matching_marker = True
        if exp_root.exists():
            for entry in exp_root.iterdir():
                if entry == marker_path:
                    continue
                valid_file = entry.name in allowed_files and entry.is_file() and not entry.is_symlink()
                valid_checkpoint_dir = (
                    entry.name == "checkpoints"
                    and entry.is_dir()
                    and not entry.is_symlink()
                    and not any(entry.iterdir())
                )
                if not (valid_file or valid_checkpoint_dir):
                    raise FileExistsError(f"Finetune run directory contains stale artifact: {entry}.")
        if matching_marker:
            break
        if time.monotonic() >= deadline:
            if marker_mode is None and exp_root.exists() and any(exp_root.iterdir()):
                raise FileExistsError(f"Finetune run directory has no current distributed preflight: {exp_root}.")
            raise RuntimeError(f"Timed out waiting for rank-zero finetune preflight: {exp_root}.")
        # Shared filesystems may expose sibling startup files before the marker claim becomes visible.
        time.sleep(0.05)


def _finish_wandb_run(preexisting_run) -> None:
    """Finish the W&B run this call created; while a primary error propagates, log a teardown failure instead."""
    active_run = wandb.run
    if active_run is None or active_run is preexisting_run:
        return
    primary_exc_active = sys.exc_info()[0] is not None
    try:
        wandb.finish()
    except BaseException as exc:
        if not primary_exc_active:
            raise
        logging.warning("wandb.finish() failed during finetune cleanup: %s", exc)


def _validate_data_source(data):
    if bool(data.finetune_data_index) == bool(data.finetune_preset_path):
        raise ValueError("Specify exactly one of data.finetune_data_index and data.finetune_preset_path.")


def supervised(args, config_bundle):
    _validate_data_source(config_bundle.data)
    if not hasattr(args, "accumulate_grad_batches"):
        args.accumulate_grad_batches = 1
    if not hasattr(args, "test_after_fit"):
        args.test_after_fit = True
    validate_finetune_scheduler_args(args)
    exp_root = Path("log-finetune") / args.version
    _preflight_finetune_run_directory(args, exp_root)
    persist_run_config_and_args(args, exp_root)

    preexisting_wandb_run = wandb.run
    wandb_finish_attempted = False
    manifest_path = exp_root / "run_manifest.json"
    best_checkpoint = None
    periodic_checkpoint = None
    try:
        pl.seed_everything(4523)
        torch.set_float32_matmul_precision("high")
        train_loader, val_loader, test_loader = build_finetune_dataloaders(
            channel_names=args.channel_names,
            channel_input_dims=args.channel_input_dims,
            channel_aliases=args.channel_aliases,
            input_channels=args.input_channels,
            label_name=args.label_name,
            is_seq=args.is_seq,
            is_classification=args.is_classification,
            max_tokens=args.max_tokens,
            index=config_bundle.data.finetune_data_index,
            preset_path=config_bundle.data.finetune_preset_path,
            train_dataset_names=args.train_dataset_names,
            test_dataset_names=args.test_dataset_names,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            load_test=args.test_after_fit,
        )
        model = Sleep2worldFinetuning(args, config_bundle)
        logger = WandbLogger(
            project=getattr(args, "wandb_project", None) or "sleep2world-finetune",
            name=args.version,
            group=getattr(args, "wandb_group", None),
            mode=getattr(args, "wandb_mode", None),
            save_dir="./wandb_logs",
            log_model=False,
        )
        checkpoint_dir = exp_root / "checkpoints"
        periodic_checkpoint = ModelCheckpoint(
            dirpath=checkpoint_dir,
            save_top_k=-1,
            save_last=True,
            every_n_epochs=args.ckpt_every_n_epochs,
            filename="{epoch:02d}",
        )
        best_checkpoint = ModelCheckpoint(
            dirpath=checkpoint_dir,
            monitor=args.monitor,
            mode=args.monitor_mod,
            save_top_k=1,
            save_last=False,
            filename="best-{epoch:02d}",
            save_on_train_epoch_end=False,
        )
        early_stop = EarlyStopping(
            monitor=args.monitor,
            patience=args.patience,
            verbose=False,
            mode=args.monitor_mod,
            check_on_train_epoch_end=False,
        )
        callbacks = [
            early_stop,
            periodic_checkpoint,
            best_checkpoint,
            LearningRateMonitor(logging_interval="step"),
            GradScaleLoggerCallback(),
        ]
        if args.is_multilabel and _requested_world_size(args) > 1:
            callbacks.append(_DistributedEventProgressBar())
        trainer = pl.Trainer(
            devices=args.devices,
            accelerator="gpu",
            strategy=DDPStrategy(find_unused_parameters=True),
            benchmark=True,
            callbacks=callbacks,
            logger=[logger, CSVLogger(save_dir=str(exp_root), name="metrics")],
            max_epochs=args.epochs,
            gradient_clip_val=args.gradient_clip_val,
            accumulate_grad_batches=args.accumulate_grad_batches,
            precision=args.precision,
            check_val_every_n_epoch=args.check_val_every_n_epoch,
        )
        ckpt_path = args.ckpt_path or None
        if args.epochs > 0:
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=ckpt_path)
            if trainer.is_global_zero and best_checkpoint.best_model_path:
                best_alias = checkpoint_dir / "best.ckpt"
                try:
                    shutil.copy2(best_checkpoint.best_model_path, best_alias)
                except OSError as exc:
                    logging.warning("Failed to copy best checkpoint to %s: %s", best_alias, exc)
            ckpt_path = best_checkpoint.best_model_path or "last"

        result = {}
        prediction_csv_path = None
        lead_metrics_csv_path = None
        if args.test_after_fit:
            if getattr(args, "export_predictions", False):
                args.inference_prediction_csv_path = exp_root / "predictions.csv"
            prediction_csv_path = getattr(args, "inference_prediction_csv_path", None)
            result = trainer.test(model=model, ckpt_path=ckpt_path, dataloaders=test_loader)[0]
            result_args = copy.copy(args)
            result_args.ckpt_path = trainer.ckpt_path if ckpt_path in {"last", "best"} else ckpt_path
            if prediction_csv_path is not None:
                save_prediction_csv(model.prediction_rows, str(prediction_csv_path), result_args)
            if config_bundle.model.forecast is not None and config_bundle.model.forecast.readout == "all":
                lead_metrics_csv_path = exp_root / "lead_metrics.csv"
                save_lead_metrics_csv(model.lead_metric_rows, lead_metrics_csv_path)
            save_result_csv(result, args.results_csv_path, result_args)
        wandb_finish_attempted = True
        _finish_wandb_run(preexisting_wandb_run)
        save_training_run_manifest(
            args,
            manifest_path=manifest_path,
            status="completed" if args.test_after_fit else "skipped_test",
            monitor=args.monitor,
            monitor_mode=args.monitor_mod,
            best_model_path=best_checkpoint.best_model_path,
            best_model_score=best_checkpoint.best_model_score,
            last_checkpoint_path=periodic_checkpoint.last_model_path,
            results_csv_path=args.results_csv_path if args.test_after_fit else None,
            prediction_csv_path=prediction_csv_path,
            lead_metrics_csv_path=lead_metrics_csv_path,
            metrics=result,
        )
    except BaseException:
        try:
            save_training_run_manifest(
                args,
                manifest_path=manifest_path,
                status="failed",
                monitor=args.monitor,
                monitor_mode=args.monitor_mod,
                best_model_path=getattr(best_checkpoint, "best_model_path", None),
                best_model_score=getattr(best_checkpoint, "best_model_score", None),
                last_checkpoint_path=getattr(periodic_checkpoint, "last_model_path", None),
                results_csv_path=args.results_csv_path,
                metrics={},
            )
        except Exception as exc:
            logging.warning("Failed to write failed-run manifest: %s", exc)
        raise
    finally:
        if not wandb_finish_attempted:
            _finish_wandb_run(preexisting_wandb_run)


def build_version_name(args) -> str:
    if args.version_name:
        return args.version_name
    channels = "full" if len(args.input_channels) == len(args.channel_names) else "-".join(args.input_channels)
    pretrain_suffix = "with_pretrain" if args.pretrained_backbone_path else "from_scratch"
    pieces = [args.version_prefix, args.label_name, channels, "fullset", pretrain_suffix]
    if args.version_tag:
        pieces.append(args.version_tag)
    return "-".join(pieces)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune sleep2world downstream models on PSG data.")

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML file containing model and loss configuration.",
    )
    # ---------------- Optimization & training hyper-parameters ----------------
    parser.add_argument("--epochs", type=int, default=30, help="number of fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=1e-6, help="learning rate for AdamW")
    parser.add_argument(
        "--lr-scheduler",
        choices=["decay", "wsd", "plateau"],
        default="decay",
        help="LR schedule: warmup/decay (default), warmup/stable/decay, or validation-driven plateau.",
    )
    parser.add_argument(
        "--lr-decay-ratio",
        type=float,
        default=None,
        help="WSD only: required fraction of total optimizer steps spent in the final decay phase.",
    )
    parser.add_argument(
        "--lr-plateau-factor",
        type=float,
        default=None,
        help="Plateau only: LR multiplier after a plateau (default: 0.1).",
    )
    parser.add_argument(
        "--lr-plateau-patience",
        type=int,
        default=None,
        help="Plateau only: tolerated validation checks without improvement before reducing LR (default: 10).",
    )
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
        help="Final LR ratio for decay/WSD, or minimum ratio per parameter group for plateau.",
    )
    parser.add_argument(
        "--lr-decay-shape",
        choices=["cosine", "linear"],
        default="cosine",
        help="Post-warmup LR decay shape.",
    )
    parser.add_argument(
        "--weight-decay",
        dest="weight_decay",
        type=float,
        default=1e-5,
        help="weight decay for AdamW",
    )
    parser.add_argument("--batch-size", type=int, default=12, help="batch size for dataloader")
    parser.add_argument(
        "--forecast-train-targets",
        type=int,
        default=16,
        help="Maximum number of forecast windows sampled per training night.",
    )
    parser.add_argument(
        "--forecast-window-batch-size", type=int, default=256, help="Maximum forecast windows per model forward pass."
    )
    parser.add_argument("--num-workers", type=int, default=8, help="number of dataloader workers")
    parser.add_argument(
        "--patience",
        type=int,
        default=100,
        help="early stopping patience in validation checks without improvement",
    )
    parser.add_argument("--gradient-clip-val", type=float, default=1.0, help="gradient clipping value")
    parser.add_argument(
        "--accumulate-grad-batches",
        type=int,
        default=1,
        help="Number of batches to accumulate before each optimizer step.",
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

    # ---------------- Hardware / device configuration ----------------
    parser.add_argument(
        "--devices",
        type=int,
        nargs="+",
        default=[0, 1],
        help="GPU device ids for PyTorch Lightning Trainer",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="torch device string passed to model and dataloaders",
    )
    # ---------------- Task & data configuration ----------------
    parser.add_argument(
        "--label-name",
        type=str,
        required=True,
        help=(
            "downstream label to predict (built-ins: age, sex, stage3, stage4, stage5, ahi, arousal_coarse; "
            "custom labels require finetune.task in the YAML config)"
        ),
    )
    # ---------------- Data/configuration now YAML-driven; keep CLI for ckpt paths only ----------------
    parser.add_argument(
        "--pretrained-backbone-path",
        type=str,
        default=None,
        help="Optional sleep2world pretraining checkpoint (.ckpt). Initializes the fused encoder from ema_model.",
    )
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=None,
        help="optional checkpoint (.ckpt) to resume fine-tuning / testing",
    )

    # ---------------- Logging / versioning ----------------
    parser.add_argument(
        "--version-name",
        type=str,
        default=None,
        help=("explicit run name for logging and checkpoint directory; " "if not set, a name will be generated"),
    )
    parser.add_argument(
        "--version-prefix",
        type=str,
        default="psg-finetune",
        help="prefix used when auto-generating version name",
    )
    parser.add_argument(
        "--version-tag",
        type=str,
        default="",
        help="optional suffix appended to auto-generated version name",
    )
    parser.add_argument(
        "--results-csv-path",
        type=Path,
        required=True,
        help="path to the CSV file storing aggregated evaluation metrics",
    )
    parser.add_argument("--wandb-project", type=str, default="sleep2world-finetune", help="W&B project name.")
    parser.add_argument("--wandb-group", type=str, default=None, help="W&B run group.")
    parser.add_argument("--wandb-mode", type=str, default=None, help="W&B run mode.")
    parser.add_argument(
        "--test-after-fit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run test evaluation after fit by default. Use --no-test-after-fit during validation-based model "
            "selection; evaluate test separately from the selected checkpoint."
        ),
    )
    parser.add_argument(
        "--check-val-every-n-epoch",
        dest="check_val_every_n_epoch",
        type=int,
        default=1,
        help="run validation every N epochs",
    )
    parser.add_argument(
        "--ckpt-every-n-epochs",
        dest="ckpt_every_n_epochs",
        type=int,
        default=1,
        help="save checkpoints every N epochs",
    )
    parser.add_argument(
        "--export-predictions",
        action="store_true",
        help="Save test predictions for every evaluated checkpoint to the run's predictions.csv (default: disabled).",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    config_bundle, _ = apply_finetune_config(args)
    args.version = build_version_name(args)
    logging.info(args)
    wandb_mode = args.wandb_mode or os.environ.get("WANDB_MODE")
    if wandb_mode not in {"offline", "disabled"}:
        _validate_data_source(config_bundle.data)
        wandb.login()
    supervised(args, config_bundle)
