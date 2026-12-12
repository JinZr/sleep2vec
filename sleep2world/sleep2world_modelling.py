import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import torch
from torch.utils.data import DistributedSampler
import yaml

from sleep2world.averagings import build_model_averager
from sleep2world.checkpoints import checkpoint_model_config, validate_pretrain_resume_checkpoint
from sleep2world.distributed import get_rank_world_size, is_torch_distributed_ready
from sleep2world.forecast_probe import ForecastProbe
from sleep2world.losses import latent_prediction_loss, sample_contrastive_pairs, teacher_sigma, token_info_nce
from sleep2world.pretrain_model import Sleep2worldPretrainModel
from sleep2world.probe import EventProbe, StageProbe
from sleep2world.schedulers import build_warmup_cosine_scheduler


def _prediction_skill(prediction_loss, baseline_loss):
    # A perfect baseline gives zero skill for a tie and negative skill for any prediction error.
    denominator = torch.where(baseline_loss == 0, torch.finfo(torch.float32).eps, baseline_loss)
    return (baseline_loss - prediction_loss) / denominator


class Sleep2worldPretraining(pl.LightningModule):
    def __init__(self, args, config_bundle):
        super().__init__()
        self.args = args
        self.model_config = config_bundle.model
        self.loss_config = config_bundle.loss
        self.contrastive_heatmap = config_bundle.eval_visualizations.contrastive_heatmap.enabled
        self.event_timeline = False
        self.val_seed = config_bundle.data.views.val_seed
        self.horizons = tuple(dict.fromkeys(config_bundle.data.views.future_tokens))
        self.probe = None
        self.chunk_probe = None
        self.forecast_probe = None
        self.probe_groups = []
        if config_bundle.probe is not None:
            if config_bundle.probe.forecast is not None:
                self.forecast_probe = ForecastProbe(
                    config_bundle.probe, self.val_seed, plot=config_bundle.eval_visualizations.probe_forecast.enabled
                )
            self.event_timeline = (
                bool(config_bundle.probe.events) and config_bundle.eval_visualizations.probe_event_timeline.enabled
            )
            self.probe = StageProbe(
                config_bundle.probe.label_name,
                feature_planes=config_bundle.eval_visualizations.probe_feature_planes.enabled,
            )
            if config_bundle.probe.chunk_tokens is not None:
                self.chunk_probe = StageProbe(
                    config_bundle.probe.label_name, feature_planes=False, chunk_tokens=config_bundle.probe.chunk_tokens
                )
            for stage in (self.probe, self.chunk_probe):
                if stage is not None:
                    events = [
                        EventProbe(
                            name,
                            chunk_tokens=stage.chunk_tokens,
                            feature_planes=stage.feature_planes,
                            curves=config_bundle.eval_visualizations.probe_event_curves.enabled,
                        )
                        for name in config_bundle.probe.events
                    ]
                    self.probe_groups.append((stage, events))
        self.model = Sleep2worldPretrainModel(self.model_config)
        self.model_averager = self._build_model_averager(config_bundle)
        if self.model_averager is None or not self.model_averager.enabled:
            raise ValueError("sleep2world pretraining requires an enabled EMA teacher.")
        self.model_averager.attach_to_module(self)

    def _build_model_averager(self, config_bundle):
        return build_model_averager(config_bundle.averaging, self.model)

    def _teacher_batch(self, batch):
        return batch

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["model_config"] = checkpoint_model_config(self.model_config)
        checkpoint["model_config_yaml"] = yaml.safe_dump(checkpoint["model_config"], sort_keys=True)

    def on_fit_start(self):
        super().on_fit_start()
        self.model_averager.on_fit_start(self.trainer)

    def on_load_checkpoint(self, checkpoint):
        validate_pretrain_resume_checkpoint(checkpoint, self.model_config)
        super().on_load_checkpoint(checkpoint)
        self.model_averager.on_load_checkpoint(checkpoint)

    def on_train_start(self):
        super().on_train_start()
        if self.model_averager is not None:
            self.model_averager.on_train_start(self.trainer)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        super().on_train_batch_end(outputs, batch, batch_idx)
        self.model_averager.on_train_batch_end(trainer=self.trainer, global_step=self.global_step)

    def on_train_epoch_start(self):
        if self.forecast_probe is not None:
            self.forecast_probe.reset(self.device, self.model_config.backbone.hidden_size)
        for stage, events in self.probe_groups:
            for probe in (stage, *events):
                probe.reset(self.device, self.model_config.backbone.hidden_size)

    def _select_timelines(self, batch, count):
        sampler = self._val_sampler
        rank, stride = (sampler.rank, sampler.num_replicas) if sampler is not None else (0, 1)
        available = torch.stack([(y[:count] >= 0).all(-1).any(-1) for y in batch["probe_events"].values()])
        # Prefer nights with all tasks, then use the unshuffled dataset order across ranks.
        for i, tasks in enumerate(available.sum(0).tolist()):
            index = rank + stride * (self._val_nights_seen + i)
            key = (-tasks, index)
            if not tasks or (len(self._timelines) == 3 and key >= max(self._timelines)):
                continue
            if len(self._timelines) == 3:
                self._timelines.pop(max(self._timelines))
            stages = batch["probe_labels"][i, : batch["length"][i]].cpu().numpy()
            self._timelines[key] = (stages, {})
        start = rank + stride * self._val_nights_seen
        return {(index - start) // stride: entry for (_, index), entry in self._timelines.items() if index >= start}

    def shared_step(self, batch, batch_idx, prefix, *, pair_results=None):
        views = batch["views"]
        night = views["night"]
        prediction_cfg = self.loss_config.prediction
        contrastive_cfg = self.loss_config.contrastive
        beta = prediction_cfg.smooth_l1_beta
        with torch.no_grad():
            teacher = self.model_averager.averaged_model
            teacher.eval()
            teacher_batch = self._teacher_batch(batch)
            inputs = teacher.night_inputs(teacher_batch) if self.forecast_probe is not None else None
            full_target = teacher.encode_night(teacher_batch) if inputs is None else teacher.encode_inputs(*inputs)
            count = len(full_target)
            timelines = None
            if prefix == "val" and (self.probe is not None or pair_results is not None):
                sampler = self._val_sampler
                if sampler is not None:
                    real_nights = len(range(sampler.rank, len(sampler.dataset), sampler.num_replicas))
                    count = min(count, max(0, real_nights - self._val_nights_seen))
                if self.event_timeline:
                    timelines = self._select_timelines(batch, count)
                self._val_nights_seen += len(full_target)
            for stage, events in self.probe_groups:
                if stage.chunk_tokens is None:
                    features = full_target
                elif inputs is None:
                    features = teacher.encode_night(teacher_batch, chunk_tokens=stage.chunk_tokens)
                else:
                    features = teacher.encode_inputs(*inputs, chunk_tokens=stage.chunk_tokens)
                for probe in (stage, *events):
                    labels = batch["probe_labels"] if probe is stage else batch["probe_events"][probe.label_name]
                    if prefix == "train":
                        probe.accumulate(features, labels)
                    elif probe is stage:
                        probe.score(features[:count], labels[:count])
                    else:
                        probe.score(features[:count], labels[:count], timelines=timelines)
                del features  # Release the extra whole-night features before the student forward.
            raw_sigma = teacher_sigma(full_target, batch["length"])
            sigma = raw_sigma.clamp_min(prediction_cfg.sigma_floor)
            if self.forecast_probe is not None:
                self.forecast_probe.update(
                    teacher,
                    inputs[0],
                    full_target,
                    teacher_batch,
                    count,
                    sigma,
                    train_epoch=self.current_epoch if prefix == "train" else None,
                )
                del inputs
            sigma = sigma[night, None]
            target = full_target[night[:, None], views["target_pos"]]
            target_mask = torch.arange(target.shape[1], device=target.device) < views["target_len"][:, None]
            night_mean = torch.stack(
                [row[:n].mean(dim=0, dtype=torch.float32) for row, n in zip(full_target, batch["length"].tolist())]
            )
            mean_prediction = night_mean[night, None].expand_as(target)
            night_mean_loss = latent_prediction_loss(mean_prediction, target, sigma, target_mask, beta)

        chunk_attention = self.model_config.backbone.chunk_attention
        if chunk_attention is not None:
            generator = None
            if prefix == "val":
                generator = torch.Generator(device=night.device).manual_seed((self.val_seed + batch_idx) % (2**64))
            full = (
                torch.rand(night.shape, device=night.device, generator=generator) < chunk_attention.full_attention_ratio
            )
            low, high = chunk_attention.chunk_tokens
            sizes = torch.randint(low, high + 1, night.shape, device=night.device, generator=generator)
            views = {**views, "chunk_tokens": torch.where(full, batch["length"].max(), sizes)}
            batch = {**batch, "views": views}
        hidden = self.model.encode_views(batch)
        prediction = self.model.predict_views(hidden, views)
        pred_loss = latent_prediction_loss(prediction, target, sigma, target_mask, beta)

        visible_mask = torch.arange(hidden.shape[1], device=hidden.device) < views["visible_len"][:, None]
        # The projection head uses BatchNorm. Only real tokens contribute to its statistics.
        projected = self.model.proj_head(hidden[visible_mask])
        z = projected.new_zeros((*visible_mask.shape, projected.shape[-1]))
        z[visible_mask] = projected
        generator = None
        if prefix == "val":
            generator = torch.Generator().manual_seed((self.val_seed + batch_idx) % (2**64))
        sample = sample_contrastive_pairs(
            views["visible_pos"],
            views["visible_len"],
            night,
            views["is_crop"],
            anchors_per_night=contrastive_cfg.anchors_per_night,
            within_night_negatives=contrastive_cfg.within_night_negatives,
            cross_night_negatives=contrastive_cfg.cross_night_negatives,
            guard_band_tokens=contrastive_cfg.guard_band_tokens,
            generator=generator,
        )
        if pair_results is None:
            contrastive_loss, contrastive_acc = token_info_nce(z, sample, contrastive_cfg.temperature)
        else:
            contrastive_loss, contrastive_acc, correct = token_info_nce(
                z, sample, contrastive_cfg.temperature, return_correct=True
            )
            pair_results.update(
                anchor_view=sample.anchor_view, positive_view=sample.positive_view, correct=correct, valid_nights=count
            )
        total_loss = prediction_cfg.weight * pred_loss + contrastive_cfg.weight * contrastive_loss
        metrics = {
            "loss": total_loss.detach(),
            "pred_loss": pred_loss.detach(),
            "night_mean_loss": night_mean_loss,
            "contrastive_loss": contrastive_loss.detach(),
            "contrastive_acc": contrastive_acc.detach(),
            "teacher_sigma_mean": raw_sigma.mean(),
            "teacher_sigma_floor_frac": (raw_sigma < prediction_cfg.sigma_floor).float().mean(),
        }
        with torch.no_grad():
            persistence = full_target[night, views["crop_end"] - 1][:, None].expand_as(target)
            for k in self.horizons:
                mask = target_mask & (views["target_horizon"] == k)
                pred = latent_prediction_loss(prediction, target, sigma, mask, beta)
                persist = latent_prediction_loss(persistence, target, sigma, mask, beta)
                mean_loss = latent_prediction_loss(mean_prediction, target, sigma, mask, beta)
                has_target = mask.any()
                metrics[f"pred_loss_h{k}"] = pred.masked_fill(~has_target, float("nan"))
                metrics[f"persist_loss_h{k}"] = persist.masked_fill(~has_target, float("nan"))
                metrics[f"night_mean_loss_h{k}"] = mean_loss.masked_fill(~has_target, float("nan"))
                if prefix == "train":
                    metrics[f"pred_skill_h{k}"] = _prediction_skill(pred, persist).masked_fill(
                        ~has_target, float("nan")
                    )
        return total_loss, {f"{prefix}_{key}": value for key, value in metrics.items()}

    def training_step(self, batch, batch_idx):
        loss, metrics = self.shared_step(batch, batch_idx, "train")
        self.log_dict(metrics, on_step=True, on_epoch=False, batch_size=len(batch["length"]))
        return loss

    def on_validation_epoch_start(self):
        if self.forecast_probe is not None:
            self.forecast_probe.fit()
        self._timelines = {}
        self._val_horizon_totals = torch.zeros(len(self.horizons), 4, device=self.device, dtype=torch.float64)
        if self.probe is not None or self.contrastive_heatmap:
            loader = self.trainer.val_dataloaders if self._trainer is not None else None
            sampler = getattr(loader, "sampler", None)
            self._val_sampler = sampler if isinstance(sampler, DistributedSampler) else None
            self._val_nights_seen = 0
            if self._val_sampler is not None and sampler.shuffle:
                raise ValueError("Validation monitoring requires a DistributedSampler with shuffle=False.")
        for stage, events in self.probe_groups:
            for probe in (stage, *events):
                probe.fit()

    def validation_step(self, batch, batch_idx):
        pair_results = {} if self.contrastive_heatmap else None
        loss, metrics = self.shared_step(batch, batch_idx, "val", pair_results=pair_results)
        with torch.no_grad():
            for i, k in enumerate(self.horizons):
                count = (batch["views"]["target_horizon"] == k).sum()
                pred = metrics.pop(f"val_pred_loss_h{k}").double()
                persist = metrics.pop(f"val_persist_loss_h{k}").double()
                mean_loss = metrics.pop(f"val_night_mean_loss_h{k}").double()
                if count > 0:
                    self._val_horizon_totals[i] += torch.stack(
                        (pred * count, persist * count, mean_loss * count, count)
                    )
        self.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=True, batch_size=len(batch["length"]))
        return pair_results if pair_results is not None else loss

    @torch.no_grad()
    def on_validation_epoch_end(self):
        totals = self._val_horizon_totals
        if is_torch_distributed_ready():
            torch.distributed.all_reduce(totals)
        pred_sum, persist_sum, mean_sum, count = totals.unbind(dim=1)
        pred = pred_sum / count
        persist = persist_sum / count
        skill = _prediction_skill(pred, persist)
        mean_loss = mean_sum / count
        skill_vs_mean = _prediction_skill(pred, mean_loss)
        metrics = {
            "val_pred_skill": skill[count > 0].mean(),
            "val_pred_skill_vs_night_mean": skill_vs_mean[count > 0].mean(),
        }
        for i, k in enumerate(self.horizons):
            metrics[f"val_pred_loss_h{k}"] = pred[i]
            metrics[f"val_persist_loss_h{k}"] = persist[i]
            metrics[f"val_pred_skill_h{k}"] = skill[i]
            metrics[f"val_night_mean_loss_h{k}"] = mean_loss[i]
            metrics[f"val_pred_skill_vs_night_mean_h{k}"] = skill_vs_mean[i]
        for stage, events in self.probe_groups:
            for probe in (stage, *events):
                metrics.update(probe.metrics())
        if self.forecast_probe is not None:
            metrics.update(self.forecast_probe.metrics())
        if self.event_timeline:
            rank, size = get_rank_world_size()
            if size > 1:
                gathered = [None] * size if rank == 0 else None
                torch.distributed.gather_object(self._timelines, gathered, dst=0)
                if rank == 0:
                    self._timelines = {k: v for group in gathered for k, v in group.items()}
        if self.probe is not None and self.global_rank == 0:
            for logger in self.loggers:
                if isinstance(logger, WandbLogger):
                    self._log_probe_images(logger, metrics)
        self.log_dict(metrics)

    def _log_probe_images(self, logger, metrics):
        from sleep2world.visualization.events import render_event_curves, render_event_timeline

        epoch = self.current_epoch
        stage, events = self.probe_groups[0]
        if self.forecast_probe is not None and self.forecast_probe.plot:
            from sleep2world.visualization.forecast import render_forecast

            logger.log_image(
                key="val_probe_forecast",
                images=[render_forecast(epoch, self.forecast_probe, metrics)],
                step=self.global_step,
            )
        for probe in (stage, *events):
            if probe.feature_planes:
                logger.log_image(
                    key=f"val_probe_{probe.label_name}_feature_planes",
                    images=[probe.image(epoch, metrics)],
                    step=self.global_step,
                )
        for group in zip(*(events for _, events in self.probe_groups)):
            if group[0].curve is not None:
                logger.log_image(
                    key=f"val_probe_{group[0].label_name}_curves",
                    images=[render_event_curves(epoch, group, metrics)],
                    step=self.global_step,
                )
        if self._timelines:
            images = [
                render_event_timeline(epoch, key[1], stage.stage_names, *self._timelines[key])
                for key in sorted(self._timelines)[:3]
            ]
            logger.log_image(key="val_probe_event_timeline", images=images, step=self.global_step)

    def configure_optimizers(self):
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if param.ndim >= 2 and "norm" not in name.lower() and "bias" not in name.lower():
                    decay.append(param)
                else:
                    no_decay.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.args.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=self.trainer.estimated_stepping_batches,
            warmup_steps=getattr(self.args, "warmup_steps", None),
            decay_floor=getattr(self.args, "lr_decay_floor", 0.1),
            decay_shape=getattr(self.args, "lr_decay_shape", "cosine"),
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
