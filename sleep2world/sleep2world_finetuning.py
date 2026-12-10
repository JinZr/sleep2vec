from dataclasses import asdict

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from torch.nn import functional as F
import yaml

from sleep2world.averagings import build_model_averager
from sleep2world.checkpoints import (
    checkpoint_model_config,
    get_state_dict_from_checkpoint,
    load_checkpoint,
    validate_downstream_checkpoint,
)
from sleep2world.data.views import draw_hidden_mask
from sleep2world.distributed import get_rank_world_size, is_torch_distributed_ready
from sleep2world.downstream_model import Sleep2worldDownstreamModel
from sleep2world.metrics.ahi import AHI_FINE_THRESHOLD_GRID, compute_ahi_event_metrics
from sleep2world.metrics.arousal_coarse import build_arousal_coarse_prediction_rows, compute_arousal_coarse_metrics
from sleep2world.metrics.core import binary_sequence_to_segments, compute_downstream_metrics
from sleep2world.schedulers import build_warmup_cosine_scheduler, validate_finetune_scheduler_args
from sleep2world.sleep2world_inference import (
    build_ahi_prediction_rows,
    build_prediction_rows,
    extract_prediction_records,
    prediction_export_enabled,
)


def _gather_eval_records(records):
    if not is_torch_distributed_ready():
        return records
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, records)
    return [record for rank in gathered for record in rank]


def _arousal_coarse_record(batch, i, length, valid_seconds, probs):
    # The scored forecast interval is a suffix of whole tokens. Keep the full raster for the index.
    token_start = length - int(valid_seconds.sum()) // 30
    start = token_start * 30
    if valid_seconds[:start].any() or not valid_seconds[start:].all():
        raise ValueError("arousal_coarse evaluation requires a contiguous suffix of complete tokens.")
    full_truth = batch["labels"][i, :length].reshape(-1).long().cpu().numpy()
    return {
        "path": str(batch["path"][i]),
        "token_start": token_start,
        "truth": full_truth[start:],
        "score": probs[i, token_start:length].reshape(-1).cpu().numpy(),
        "tst_hours": float(batch["tst"][i]),
        "true_event_count_full_night": len(binary_sequence_to_segments(full_truth)),
    }


class Sleep2worldFinetuning(pl.LightningModule):
    def __init__(self, args, finetune_bundle):
        super().__init__()
        self.args = args
        self.model_config = finetune_bundle.model
        self.finetune_config = finetune_bundle.finetune
        self.tuning_config = self.finetune_config.tuning
        self.model = Sleep2worldDownstreamModel(self.model_config, output_dim=args.output_dim, is_seq=args.is_seq).to(
            args.device
        )
        if args.pretrained_backbone_path and not args.ckpt_path:
            self.model.load_pretrained_backbone(args.pretrained_backbone_path)
        self._apply_finetune_tuning_policy()

        weights = self.finetune_config.loss.class_weights
        self.register_buffer(
            "_class_weights",
            None if weights is None else torch.tensor(weights, dtype=torch.float32, device=args.device),
            persistent=False,
        )
        self._stage_outputs = {"train": [], "val": [], "test": []}
        forecast = self.model_config.forecast
        self._lead_test_outputs = (
            [[] for _ in range(forecast.lead_tokens - 1)] if forecast and forecast.readout == "all" else []
        )
        self.lead_metric_rows = []
        self._prediction_records = []
        self.prediction_rows = []
        self.is_event_task = args.label_name in ("ahi", "arousal_coarse")
        if self.is_event_task:
            self._event_eval_threshold = None
            self._event_train_counts = [0, 0, 0, 0]
            self.register_buffer(
                "_event_pos_weight",
                (
                    None
                    if args.pos_weight is None
                    else torch.tensor(args.pos_weight, dtype=torch.float32, device=args.device)
                ),
                persistent=False,
            )
        self.model_averager = build_model_averager(finetune_bundle.averaging, self.model)
        if self.model_averager is not None:
            self.model_averager.attach_to_module(self)
        self.train()

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["model_config"] = checkpoint_model_config(self.model_config)
        for key in ("forecast", "infill", "predictor"):
            if checkpoint["model_config"][key] is None:
                del checkpoint["model_config"][key]
        checkpoint["model_config_yaml"] = yaml.safe_dump(checkpoint["model_config"], sort_keys=True)
        checkpoint["finetune_config"] = asdict(self.finetune_config)
        checkpoint["finetune_config_yaml"] = yaml.safe_dump(checkpoint["finetune_config"], sort_keys=True)
        if self.is_event_task and self._event_eval_threshold is not None:
            checkpoint[f"{self.args.label_name}_eval_threshold"] = self._event_eval_threshold

    def on_fit_start(self):
        super().on_fit_start()
        if self.model_averager is not None:
            self.model_averager.on_fit_start(self.trainer)

    def on_load_checkpoint(self, checkpoint):
        validate_downstream_checkpoint(checkpoint, self.model_config)
        super().on_load_checkpoint(checkpoint)
        if self.model_averager is not None:
            self.model_averager.on_load_checkpoint(checkpoint)
        self._restore_event_threshold(checkpoint)

    def _restore_event_threshold(self, checkpoint):
        if self.is_event_task:
            threshold = checkpoint.get(f"{self.args.label_name}_eval_threshold")
            self._event_eval_threshold = None if threshold is None else float(threshold)

    def load_offline_head_checkpoint(self, path):
        checkpoint = load_checkpoint(path, "cpu")
        validate_downstream_checkpoint(checkpoint, self.model_config, offline_head=True)
        state = get_state_dict_from_checkpoint(checkpoint)
        initialized = self.state_dict()
        predictor_prefixes = ("model.predictor.",)
        if self.model_averager is not None:
            predictor_prefixes += (f"{self.model_averager.state_prefix}.predictor.",)
        predictor = {key: value for key, value in initialized.items() if key.startswith(predictor_prefixes)}
        expected = initialized.keys() - predictor.keys()
        missing, unexpected = sorted(expected - state.keys()), sorted(state.keys() - expected)
        if missing or unexpected:
            raise ValueError(
                f"Offline checkpoint state_dict has missing keys {missing} and unexpected keys {unexpected}."
            )
        if self.model_config.predictor is not None:
            for key, value in initialized.items():
                if key.startswith("model.backbone.") and not torch.equal(value.cpu(), state[key]):
                    raise ValueError(
                        f"Offline encoder differs at {key}. The offline checkpoint must come from this "
                        "pretraining checkpoint with only the output head trained."
                    )
        self.load_state_dict({**state, **predictor}, strict=True)
        self._restore_event_threshold(checkpoint)

    def on_test_start(self):
        super().on_test_start()
        if self.is_event_task and self._event_eval_threshold is None:
            raise ValueError(
                f"Test/inference requires a validation-fitted {self.args.label_name}_eval_threshold in the checkpoint."
            )

    def on_train_start(self):
        super().on_train_start()
        if self.model_averager is not None:
            self.model_averager.on_train_start(self.trainer)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        super().on_train_batch_end(outputs, batch, batch_idx)
        if self.model_averager is not None:
            self.model_averager.on_train_batch_end(trainer=self.trainer, global_step=self.global_step)

    def _get_eval_model(self):
        return self.model_averager.eval_model() if self.model_averager is not None else self.model

    def _event_step(self, batch, logits, labels, stage, outputs):
        valid = labels != -1
        count = int(valid.sum())
        if count == 0:
            if stage == "train":
                raise ValueError("No valid labels found in the current training batch.")
            return None
        losses = F.binary_cross_entropy_with_logits(
            logits, labels.float(), pos_weight=self._event_pos_weight, reduction="none"
        )
        loss = losses[valid].mean()
        probs = logits.detach().sigmoid().float()
        if stage == "train":
            positive = labels[valid] == 1
            predicted = probs[valid] >= 0.5
            tp, fp, tn, fn = self._event_train_counts
            self._event_train_counts = [
                tp + int((predicted & positive).sum()),
                fp + int((predicted & ~positive).sum()),
                tn + int((~predicted & ~positive).sum()),
                fn + int((~predicted & positive).sum()),
            ]
            self.log("train_loss", loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True, batch_size=count)
            return loss

        records = []
        for i, length in enumerate(batch["length"].tolist()):
            valid_seconds = valid[i, :length].reshape(-1)
            if not valid_seconds.any():
                continue
            if self.args.label_name == "arousal_coarse":
                records.append(_arousal_coarse_record(batch, i, length, valid_seconds, probs))
            else:
                records.append(
                    {
                        "path": str(batch["path"][i]),
                        "token_start": 0,
                        "truth": labels[i, :length].reshape(-1)[valid_seconds].long().cpu().numpy(),
                        "score": probs[i, :length].reshape(-1)[valid_seconds].cpu().numpy(),
                        "true_ahi": float(batch["ahi"][i]),
                        "tst_hours": float(batch["tst"][i]),
                        "stage5": batch["stage5"][i, :length].long().cpu().numpy(),
                        "second_valid_mask": valid_seconds.cpu().numpy(),
                    }
                )
        outputs.append((records, loss.detach().item() * count, count))

    def _event_train_metrics(self):
        counts = torch.tensor(self._event_train_counts, dtype=torch.long, device=self.device)
        self._event_train_counts = [0, 0, 0, 0]
        if is_torch_distributed_ready():
            dist.all_reduce(counts)
        tp, fp, tn, fn = counts.tolist()
        total = tp + fp + tn + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {
            f"{self.args.label_name}_pointwise_accuracy": (tp + tn) / total if total else 0.0,
            f"{self.args.label_name}_pointwise_precision": precision,
            f"{self.args.label_name}_pointwise_recall": recall,
            f"{self.args.label_name}_pointwise_f1": (
                2 * precision * recall / (precision + recall) if precision + recall else 0.0
            ),
        }

    def _event_eval_metrics(self, stage, outputs, export_predictions):
        if not outputs:
            if self.args.label_name == "arousal_coarse" and stage == "val":
                raise ValueError("Cannot fit arousal_coarse threshold without scored validation events.")
            return {}
        records_by_batch, loss_sums, counts = zip(*outputs)
        records = [record for batch in records_by_batch for record in batch]
        threshold = None if stage == "val" else self._event_eval_threshold
        if stage == "test" and threshold is None:
            raise ValueError(f"Test/inference requires a validation-fitted {self.args.label_name}_eval_threshold.")
        if self.args.label_name == "arousal_coarse":
            metrics, _ = compute_arousal_coarse_metrics(records, threshold=threshold)
            if export_predictions:
                self.prediction_rows = build_arousal_coarse_prediction_rows(records, threshold)
        elif stage == "val":
            thresholds = getattr(self.args, "ahi_val_search_thresholds", AHI_FINE_THRESHOLD_GRID)
            metrics, _ = compute_ahi_event_metrics(records, search_thresholds=thresholds)
        else:
            metrics, _ = compute_ahi_event_metrics(records, threshold=threshold)
            if export_predictions:
                self.prediction_rows = build_ahi_prediction_rows(records, threshold)
        metrics["loss"] = sum(loss_sums) / sum(counts)
        return metrics

    def _event_epoch_metrics(self, stage, outputs, export_predictions):
        rank, world_size = get_rank_world_size()
        if stage == "train":
            metrics = self._event_train_metrics()
        elif world_size == 1:
            metrics = self._event_eval_metrics(stage, outputs, export_predictions)
        else:
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(outputs, gathered, dst=0)
            # Fit the threshold only on rank zero. Send failures to the waiting ranks as well.
            payload = [None, None, None]
            if rank == 0:
                try:
                    payload[0] = self._event_eval_metrics(
                        stage, [batch for part in gathered for batch in part], export_predictions
                    )
                except Exception as exc:
                    payload[1:] = [type(exc).__name__, str(exc)]
            dist.broadcast_object_list(payload, src=0)
            metrics, error_type, error_message = payload
            if error_type is not None:
                if error_type == "ValueError":
                    raise ValueError(error_message)
                raise RuntimeError(error_message)
        if metrics and stage == "val":
            self._event_eval_threshold = metrics[f"{self.args.label_name}_opt_threshold"]
        return metrics

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.model.backbone.children():
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
            if self.model_config.predictor is not None and not self.tuning_config.trains("predictor"):
                self.model.predictor.eval()
        return self

    def _forecast_windows(self, batch, stage, model, *, all_leads):
        cfg = self.model_config.forecast
        labels = batch["labels"]
        positions = torch.arange(labels.size(1), device=labels.device)
        min_context = cfg.train_context_tokens[0] if stage == "train" else self.args.forecast_context_tokens
        selected = (positions >= min_context + cfg.lead_tokens - 1) & (positions < batch["length"][:, None])
        if stage == "train":
            scored = labels != -1
            selected &= scored.any(dim=-1) if self.is_event_task else scored
            for row in selected:
                candidates = torch.where(row)[0]
                if len(candidates) > self.args.forecast_train_targets:
                    order = torch.randperm(len(candidates), device=labels.device)
                    row[candidates[order[self.args.forecast_train_targets :]]] = False
        if all_leads and stage == "test":
            # The nominal kth target may extend beyond the night for the final k-1 windows.
            night, end = torch.where((positions >= min_context - 1) & (positions < batch["length"][:, None] - 1))
            target = end + cfg.lead_tokens
        else:
            night, target = torch.where(selected)
        if stage == "train":
            upper = (target - cfg.lead_tokens + 1).clamp(max=cfg.train_context_tokens[1])
            contexts = target.new_tensor([torch.randint(min_context, bound + 1, ()).item() for bound in upper.tolist()])
        else:
            contexts = torch.full_like(target, min_context)

        window_batch_size = self.args.forecast_window_batch_size
        chunks = []
        for start in range(0, len(target), window_batch_size):
            window = slice(start, start + window_batch_size)
            args = (batch, night[window], target[window], contexts[window])
            chunks.append(model(*args, all_leads=True) if all_leads else model(*args))
        shape = (0, cfg.lead_tokens, self.args.output_dim) if all_leads else (0, self.args.output_dim)
        scores = torch.cat(chunks) if chunks else labels.new_empty(shape, dtype=torch.float32)
        return scores, night, target, selected

    def _forecast_logits(self, batch, stage, model):
        scores, night, target, selected = self._forecast_windows(batch, stage, model, all_leads=False)
        logits = scores.new_zeros((*selected.shape, self.args.output_dim))
        logits[night, target] = scores
        return logits, selected

    def _infill_logits(self, batch, stage, model):
        cfg = self.model_config.infill
        lengths = batch["length"].tolist()
        for i, length in enumerate(lengths):
            if length == 1:
                raise ValueError(f"Infill requires at least two tokens for {batch['path'][i]}.")
        if stage == "train":
            masks = [
                draw_hidden_mask(n, cfg.train_hidden_ratio, cfg.train_hidden_block_tokens, None, min_hidden=1)
                for n in lengths
            ]
            total, count = model(batch, hidden_masks=masks)
        else:
            masks = [(torch.arange(n) // min(cfg.eval_block_tokens, n // 2) % 2).bool() for n in lengths]
            total, count = model(batch, hidden_masks=masks)
            other_total, other_count = model(batch, hidden_masks=[~mask for mask in masks])
            total, count = total + other_total, count + other_count
        return model.head(total / count[:, None])

    def _shared_step(self, batch, stage: str, model=None):
        model = self.model if model is None else model
        labels = batch["labels"]
        outputs = self._stage_outputs[stage]
        predicted_mask = None
        cfg = self.model_config.forecast
        if self.model_config.infill is not None:
            logits = self._infill_logits(batch, stage, model)
        elif cfg is None:
            logits = model(batch)
        elif cfg.readout == "all" and stage != "val":
            scores, night, target, predicted_mask = self._forecast_windows(batch, stage, model, all_leads=True)
            if stage == "train":
                positions = target[:, None] + torch.arange(1 - cfg.lead_tokens, 1, device=target.device)
                labels = labels[night[:, None], positions]
                return self._score_logits(batch, stage, scores, labels, outputs)
            for lead, lead_outputs in enumerate([*self._lead_test_outputs, outputs], start=1):
                pos = target - cfg.lead_tokens + lead
                valid = (pos >= self.args.forecast_context_tokens + cfg.lead_tokens - 1) & (
                    pos < batch["length"][night]
                )
                logits = scores.new_zeros((*predicted_mask.shape, self.args.output_dim))
                logits[night[valid], pos[valid]] = scores[valid, lead - 1]
                self._score_logits(
                    batch, stage, logits, labels, lead_outputs, predicted_mask, export=lead == cfg.lead_tokens
                )
            return
        else:
            logits, predicted_mask = self._forecast_logits(batch, stage, model)
        return self._score_logits(batch, stage, logits, labels, outputs, predicted_mask, export=stage == "test")

    def _score_logits(self, batch, stage, logits, labels, outputs, predicted_mask=None, *, export=False):
        if predicted_mask is not None:
            mask = predicted_mask.unsqueeze(-1) if self.is_event_task else predicted_mask
            labels = labels.masked_fill(~mask, -1)
        if self.is_event_task:
            return self._event_step(batch, logits, labels, stage, outputs)
        if export and prediction_export_enabled(self.args):
            self._prediction_records.extend(
                extract_prediction_records(self.args, batch, logits, labels, predicted_mask)
            )
        targets = labels.reshape(-1)
        valid = targets != -1
        count = int(valid.sum().item())
        if not count:
            if stage == "train":
                raise ValueError("No valid labels found in the current training batch.")
            return None
        targets = targets[valid]
        loss_weight = float(count)
        if self.args.is_classification:
            targets = targets.long()
            logits = logits.reshape(-1, logits.size(-1))[valid]
            loss = F.cross_entropy(logits, targets, weight=self._class_weights)
            if self._class_weights is not None:
                # Weighted cross-entropy averages over the target-class weights, not over the valid targets.
                loss_weight = self._class_weights[targets].sum().item()
            preds = logits.detach().softmax(dim=-1).float()
        else:
            preds = logits.reshape(-1)[valid]
            loss = F.mse_loss(preds, targets.float())
            preds = preds.detach().float()

        paths = None
        if stage != "train" and self.args.is_classification and not self.args.is_seq:
            paths = np.asarray(batch["path"])[valid.cpu().numpy()]
        outputs.append(
            (preds.cpu().numpy(), targets.cpu().numpy(), paths, loss.detach().item() * loss_weight, loss_weight)
        )
        if stage == "train":
            self.log("train_loss", loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True, batch_size=count)
            return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, stage="val", model=self._get_eval_model())

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, stage="test", model=self._get_eval_model())

    def _epoch_metrics(self, stage, outputs, *, export=False):
        if self.is_event_task:
            return self._event_epoch_metrics(stage, outputs, export and prediction_export_enabled(self.args))
        if stage != "train":
            outputs = _gather_eval_records(outputs)
        if not outputs:
            return {}
        preds, gts, paths, loss_sums, loss_weights = zip(*outputs)
        preds = np.concatenate(preds)
        gts = np.concatenate(gts)
        options = dict(
            is_classification=self.args.is_classification,
            output_dim=self.args.output_dim,
            stage_names=self.args.stage_names,
        )
        metrics = compute_downstream_metrics(gts, preds, **options)
        if stage != "train":
            metrics["loss"] = sum(loss_sums) / sum(loss_weights)
        if paths[0] is not None:
            # Each path denotes one whole night. A distributed sampler can repeat a night to pad its final batch.
            _, first = np.unique(np.concatenate(paths), return_index=True)
            episode = compute_downstream_metrics(
                gts[first], preds[first], include_binary_probability_metrics=True, **options
            )
            metrics.update({f"episode_{name}": value for name, value in episode.items()})
        return metrics

    def _finalize_epoch(self, stage):
        outputs = self._stage_outputs[stage]
        self._stage_outputs[stage] = []
        metrics = self._epoch_metrics(stage, outputs, export=stage == "test")
        forecast = self.model_config.forecast
        all_leads = stage == "test" and forecast is not None and forecast.readout == "all"
        if all_leads:
            rank, _ = get_rank_world_size()
            self.lead_metric_rows = []
            for lead, outputs in enumerate(self._lead_test_outputs, start=1):
                row = self._epoch_metrics(stage, outputs)
                outputs.clear()
                if rank == 0:
                    self.lead_metric_rows.append({"lead_tokens": lead, **row})
            if rank == 0:
                self.lead_metric_rows.append({"lead_tokens": forecast.lead_tokens, **metrics})
        for name, value in metrics.items():
            self.log(
                f"{stage}_{name}",
                torch.tensor(float(value), dtype=torch.float64, device=self.device) if all_leads else float(value),
                prog_bar=stage != "train",
                sync_dist=stage == "train" and not self.is_event_task,
                on_epoch=True,
                batch_size=1 if all_leads else None,
            )

    def on_train_epoch_end(self):
        self._finalize_epoch("train")

    def on_validation_epoch_end(self):
        if self.args.label_name == "arousal_coarse" and getattr(self._trainer, "sanity_checking", False):
            self._stage_outputs["val"].clear()
            return
        self._finalize_epoch("val")
        if (
            getattr(self.args, "lr_scheduler", "decay") == "plateau"
            and self.trainer.state.fn == "fit"
            and not self.trainer.sanity_checking
        ):
            # Consume the validation result before ModelCheckpoint saves the scheduler state.
            self.lr_schedulers().step(self.trainer.callback_metrics[self.args.monitor])

    def lr_scheduler_step(self, scheduler, metric):
        if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            super().lr_scheduler_step(scheduler, metric)

    def on_test_epoch_end(self):
        self.prediction_rows = []
        self._finalize_epoch("test")
        if not self.is_event_task and prediction_export_enabled(self.args):
            self.prediction_rows = build_prediction_rows(_gather_eval_records(self._prediction_records))
        self._prediction_records.clear()

    @staticmethod
    def _semantic_group_for_param(name: str) -> str:
        if name.startswith("predictor."):
            return "predictor"
        if name.startswith(("head.", "temporal_agg.")):
            return "head"
        if name.startswith(("backbone.encoder.", "backbone.embedding_projection.")):
            return "encoder"
        if name.startswith("backbone.fusion."):
            return "fusion"
        if name.startswith("backbone.tokenizer_mapping."):
            return "tokenizers"
        raise ValueError(f"No finetune tuning group for parameter '{name}'.")

    def _apply_finetune_tuning_policy(self):
        for name, param in self.model.named_parameters():
            param.requires_grad = self.tuning_config.trains(self._semantic_group_for_param(name))

    def configure_optimizers(self):
        grouped_params = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            group = self._semantic_group_for_param(name)
            decay_type = (
                "decay" if param.ndim >= 2 and "norm" not in name.lower() and "bias" not in name.lower() else "no_decay"
            )
            grouped_params.setdefault((group, decay_type), []).append(param)
        optimizer_groups = [
            {
                "params": params,
                "weight_decay": self.args.weight_decay if decay_type == "decay" else 0.0,
                "lr": self.args.lr * self.tuning_config.lr_scale(group),
                "name": f"{group}/{decay_type}",
            }
            for group in self.tuning_config.groups
            for decay_type in ("decay", "no_decay")
            if (params := grouped_params.get((group, decay_type)))
        ]

        optimizer = torch.optim.AdamW(
            optimizer_groups,
            lr=self.args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        validate_finetune_scheduler_args(self.args)
        scheduler_name = getattr(self.args, "lr_scheduler", "decay")
        decay_ratio = getattr(self.args, "lr_decay_ratio", None)
        if scheduler_name == "plateau":
            floor = float(getattr(self.args, "lr_decay_floor", 0.1))
            plateau_factor = getattr(self.args, "lr_plateau_factor", None)
            plateau_patience = getattr(self.args, "lr_plateau_patience", None)
            factor = 0.1 if plateau_factor is None else plateau_factor
            patience = 10 if plateau_patience is None else plateau_patience
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=self.args.monitor_mod,
                factor=factor,
                patience=patience,
                min_lr=[group["lr"] * floor for group in optimizer.param_groups],
                eps=0.0,
            )
            return [optimizer], [
                {
                    "scheduler": scheduler,
                    "monitor": self.args.monitor,
                    "interval": "epoch",
                    "frequency": self.args.check_val_every_n_epoch,
                    "strict": True,
                }
            ]

        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=self.trainer.estimated_stepping_batches,
            warmup_steps=getattr(self.args, "warmup_steps", None),
            decay_floor=getattr(self.args, "lr_decay_floor", 0.1),
            decay_shape=getattr(self.args, "lr_decay_shape", "cosine"),
            decay_ratio=decay_ratio,
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
