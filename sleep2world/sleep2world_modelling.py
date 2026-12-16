import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import torch
from torch.distributed.nn.functional import all_gather
import torch.nn.functional as F
from torch.utils.data import DistributedSampler
import yaml

from sleep2world.averagings import build_model_averager
from sleep2world.checkpoints import checkpoint_model_config, validate_pretrain_resume_checkpoint
from sleep2world.common import remap_stage_labels
from sleep2world.config import split_probe_tasks
from sleep2world.distributed import get_rank_world_size, is_torch_distributed_ready
from sleep2world.forecast_probe import ClinicalForecastProbe, ForecastProbe
from sleep2world.hierarchy_diagnostics import (
    SlotDiagnostics,
    TemporalDiagnostics,
    WaveformDiagnostics,
    gradient_metrics,
    single_channel_alignment,
)
from sleep2world.losses import (
    ContrastiveSample,
    cls_losses,
    dense_info_nce,
    hierarchical_prediction_losses,
    latent_prediction_loss,
    masked_and_future_losses,
    random_feature_loss,
    sample_contrastive_pairs,
    teacher_sigma,
    temporal_variance,
    token_info_nce,
    waveform_loss,
    waveform_target,
)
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
        self.hierarchy = self.model_config.backbone.hierarchy
        self.token_seconds = self.model_config.backbone.token_seconds
        self.short_tokens = self.token_seconds < 30
        self.dense_cls = self.model_config.projection.name == "dense_cls"
        self.cls_window = (
            config_bundle.data.views.cls_window_tokens if self.model_config.projection.name == "cls" else None
        )
        self.plots = config_bundle.eval_visualizations
        self.mixed_alignment = self.hierarchy is not None and config_bundle.data.views.mixed_alignment_pairs
        if self.short_tokens:
            self.prediction_cfg = self.loss_config.future
        else:
            self.prediction_cfg = self.loss_config.state if self.hierarchy else self.loss_config.prediction
        self.plot_hierarchy = config_bundle.eval_visualizations.hierarchy.enabled
        self.plot_single_channels = config_bundle.eval_visualizations.single_channel_heatmap.enabled
        self.plot_waveforms = config_bundle.eval_visualizations.waveform_reconstruction.enabled
        self._gradient_batch = None
        self._last_diagnostic_step = 0
        self.contrastive_heatmap = config_bundle.eval_visualizations.contrastive_heatmap.enabled
        self.teacher_stage = None
        self.teacher_events = []
        self.val_seed = config_bundle.data.views.val_seed
        self.horizons = tuple(dict.fromkeys(config_bundle.data.views.future_tokens))
        self.forecast_probe = None
        self.channel_probes = {}
        cfg = config_bundle.probe
        self.probe_channels = cfg.input_channels if cfg else None
        if cfg is not None:
            plots = config_bundle.eval_visualizations
            if cfg.predictor is not None:
                if self.short_tokens or self.model_config.cross_modal:
                    self.forecast_probe = ClinicalForecastProbe(
                        cfg,
                        self.val_seed,
                        plot=plots.probe_forecast.enabled,
                        fused=bool(self.cls_window),
                        same_channel=self.dense_cls,
                    )
                else:
                    self.forecast_probe = ForecastProbe(cfg, self.val_seed, plot=plots.probe_forecast.enabled)
            channels = self.probe_channels if self.model_config.cross_modal or self.short_tokens else [""]
            self.channel_probes = {channel: {} for channel in channels}
            if cfg.teacher is not None:
                self.teacher_stage, self.teacher_events = split_probe_tasks(cfg.teacher.tasks)
                chunks = [None] if cfg.teacher.chunk_tokens is None else [None, cfg.teacher.chunk_tokens]
                for groups in self.channel_probes.values():
                    for chunk in chunks:
                        planes = chunk is None and plots.probe_feature_planes.enabled
                        group = {}
                        if self.teacher_stage:
                            group[self.teacher_stage] = StageProbe(
                                self.teacher_stage, feature_planes=planes, chunk_tokens=chunk
                            )
                        for event in self.teacher_events:
                            group[event] = EventProbe(
                                event,
                                token_seconds=self.token_seconds,
                                chunk_tokens=chunk,
                                feature_planes=planes,
                                curves=plots.probe_event_curves.enabled,
                            )
                        groups[chunk] = group
        self.event_timeline = (
            bool(self.teacher_events) and config_bundle.eval_visualizations.probe_event_timeline.enabled
        )
        self.model = Sleep2worldPretrainModel(self.model_config)
        self.model_averager = self._build_model_averager(config_bundle)
        if self.model_averager is None or not self.model_averager.enabled:
            raise ValueError("sleep2world pretraining requires an enabled EMA teacher.")
        self.model_averager.attach_to_module(self)

    def _build_model_averager(self, config_bundle):
        return build_model_averager(config_bundle.averaging, self.model)

    def _teacher_batch(self, batch):
        return batch

    def _probes(self):
        for channel, groups in self.channel_probes.items():
            for group in groups.values():
                for probe in group.values():
                    yield channel, probe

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
        self._last_diagnostic_step = self.global_step

    def on_train_batch_end(self, outputs, batch, batch_idx):
        super().on_train_batch_end(outputs, batch, batch_idx)
        self.model_averager.on_train_batch_end(trainer=self.trainer, global_step=self.global_step)

        if (
            self._gradient_batch is not None
            and self.global_step > self._last_diagnostic_step
            and (
                self.global_step % 250 == 0
                or (self.short_tokens and self.global_step == 1)
                or ((self.cls_window or self.dense_cls) and self.global_step <= 60 and self.global_step % 10 == 0)
            )
        ):
            self._last_diagnostic_step = self.global_step
            self._log_gradient_diagnostics()

    def _save_gradient_batch(self, batch):
        # Retain just two nights, including the original masks. Never retain a loader batch or its storage.
        lengths = batch["length"][:2].cpu().clone()
        available = batch["available_channel_mask"][:2].cpu().clone()
        counts = (lengths[:, None] * available).sum(0).tolist()
        view_count = int((batch["views"]["night"] < len(lengths)).sum())
        per_night = (
            "local_mask",
            "alignment_channel_mask",
            "pair_channels",
            "dense_channels",
            "dense_mask",
            "waveform_mask",
            "cls_channels",
            "cls_start",
            "cls_valid",
        )
        self._gradient_batch = {
            "length": lengths,
            "available_channel_mask": available,
            "tokens": {
                channel.name: batch["tokens"][channel.name][:count].to("cpu", copy=True)
                for channel, count in zip(self.model_config.channels, counts, strict=True)
                if count
            },
            "views": {
                key: value[: len(lengths) if key in per_night else view_count].to("cpu", copy=True)
                for key, value in batch["views"].items()
            },
        }

    def _log_gradient_diagnostics(self):
        batch = self.transfer_batch_to_device(self._gradient_batch, self.device, 0)
        training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                _, metrics = self.shared_step(batch, 0, "diagnostic")
        finally:
            self.model.train(training)
        # These are sparse measurements. Avoid repeating the previous values on ordinary training steps.
        values = {key: float(value) for key, value in metrics.items()}
        for logger in self.loggers:
            logger.log_metrics({**values, "epoch": self.current_epoch}, step=self.global_step)
            if self.plot_hierarchy and isinstance(logger, WandbLogger):
                from sleep2world.visualization.hierarchy import render_gradients

                logger.log_image(
                    key="train_hierarchy_gradients",
                    images=[render_gradients(self.current_epoch, values)],
                    step=self.global_step,
                )

    def on_train_epoch_start(self):
        if self.forecast_probe is not None:
            self.forecast_probe.reset(self.device, self.model_config.backbone.hidden_size)
        for _, probe in self._probes():
            probe.reset(self.device, self.model_config.backbone.hidden_size)

    def _select_timelines(self, batch, count):
        sampler = self._val_sampler
        rank, stride = (sampler.rank, sampler.num_replicas) if sampler is not None else (0, 1)
        available = torch.stack(
            [(batch["probe_events"][name][:count] >= 0).all(-1).any(-1) for name in self.teacher_events]
        )
        # Prefer nights with all tasks, then use the unshuffled dataset order across ranks.
        for i, tasks in enumerate(available.sum(0).tolist()):
            index = rank + stride * (self._val_nights_seen + i)
            key = (-tasks, index)
            if not tasks or (len(self._timelines) == 3 and key >= max(self._timelines)):
                continue
            if len(self._timelines) == 3:
                self._timelines.pop(max(self._timelines))
            stages = None
            if self.teacher_stage:
                labels = batch["probe_labels"][i, : batch["length"][i] // (30 // self.token_seconds)]
                stages = remap_stage_labels(labels, self.teacher_stage).cpu().numpy()
            self._timelines[key] = (stages, {})
        start = rank + stride * self._val_nights_seen
        return {(index - start) // stride: entry for (_, index), entry in self._timelines.items() if index >= start}

    def _update_probes(self, teacher, batch, inputs, full_target, sigma, count, prefix, timelines, channel, groups):
        channel_mask = batch["available_channel_mask"]
        channels = [channel] if channel else self.probe_channels
        if channels is not None:
            available = batch["available_channel_mask"]
            columns = available.new_tensor([ch.name in channels for ch in self.model_config.channels])
            if not available[:, columns].all():
                raise ValueError(f"Every probe night must contain all probe.input_channels: {channels}.")
            if channel:
                selected = torch.where(columns)[0].expand(len(available), 1)
                inputs = teacher.night_inputs(batch, single_channels=selected)
            else:
                # The packed offsets of retained channels are unchanged.
                batch = {**batch, "available_channel_mask": available & columns}
                inputs = teacher.night_inputs(batch)
            channel_mask = available & columns
            if groups or not channel:
                full_target = teacher.encode_inputs(*inputs, channel_mask=channel_mask)
            if self.forecast_probe is not None and not channel:
                sigma = teacher_sigma(full_target, batch["length"]).clamp_min(self.prediction_cfg.sigma_floor)

        if timelines is not None:
            timelines = {
                i: (int(batch["length"][i]), traces.setdefault(channel, {}) if channel else traces)
                for i, (_, traces) in timelines.items()
            }
        for chunk, group in groups.items():
            if chunk is None:
                features = full_target
            elif inputs is None:
                features = teacher.encode_night(batch, chunk_tokens=chunk)
            else:
                features = teacher.encode_inputs(*inputs, chunk_tokens=chunk, channel_mask=channel_mask)
            for task, probe in group.items():
                readout = features
                if task == self.teacher_stage:
                    labels = remap_stage_labels(batch["probe_labels"], task)
                    if self.short_tokens:
                        readout = features.unflatten(1, (-1, 30 // self.token_seconds)).mean(2)
                else:
                    labels = batch["probe_events"][task]
                if prefix == "train":
                    probe.accumulate(readout, labels)
                elif task == self.teacher_stage:
                    probe.score(readout[:count], labels[:count])
                else:
                    probe.score(readout[:count], labels[:count], timelines=timelines)
                del readout
            del features
        if self.forecast_probe is not None:
            train_epoch = self.current_epoch if prefix == "train" else None
            if channel:
                self.forecast_probe.update(teacher, inputs[0], batch, count, channel, train_epoch=train_epoch)
            else:
                self.forecast_probe.update(
                    teacher, inputs[0], full_target, batch, count, sigma, train_epoch=train_epoch
                )

    def _rfp_loss(self, batch, student, count, prefix, batch_idx):
        generator = None
        if prefix != "train":
            generator = torch.Generator(device=student.device).manual_seed((self.val_seed + batch_idx) % (2**64))
        views = batch["views"]
        lengths = batch["length"][:count]
        real = torch.arange(student.size(1), device=student.device) < lengths[:, None]
        losses = []
        # The two streams use the same channel pair across the local batch.
        for side, index in enumerate(views["dense_channels"][0].tolist()):
            channel = self.model_config.channels[index]
            if channel.normalization is not None:
                continue
            valid = real & ~views["dense_mask"][:count, side, : student.size(1)]
            losses.append(
                random_feature_loss(
                    student[side::2],
                    batch["tokens"][channel.name],
                    lengths,
                    valid,
                    generator=generator,
                    ridge=self.loss_config.rfp.ridge,
                )
            )
        return torch.stack(losses).mean() if losses else student.new_zeros((), dtype=torch.float32)

    def _cls_objectives(self, pooled, *, training):
        if len(pooled) < 2:
            zero = pooled.sum() * 0
            return dict(alignment=zero, sigreg=zero), None, None
        # Flattening side and feature separates the two global sets of BN statistics.
        normalized = F.batch_norm(pooled.float().flatten(1), None, None, training=True).view_as(pooled)
        projected = self.model.proj_head(normalized)
        generator = None if training else torch.Generator(device=pooled.device).manual_seed(self.val_seed)
        directions = torch.randn(
            projected.size(-1), self.loss_config.sigreg.num_projections, device=pooled.device, generator=generator
        )
        if training and is_torch_distributed_ready():
            torch.distributed.broadcast(directions, src=0)
        alignment, sigreg, projections = cls_losses(projected, directions)
        return dict(alignment=alignment, sigreg=sigreg), projected.detach(), projections

    def _local_terms(self, pooled, views, count, prefix):
        valid = views["cls_valid"] & (torch.arange(len(pooled), device=pooled.device) < count)
        channels = views["cls_channels"].masked_fill(~valid[:, None], -1)
        # Gather before filtering so distributed batches have equal shapes. The sparse
        # gradient diagnostic runs on rank zero alone and must not enter collectives.
        if prefix != "diagnostic" and is_torch_distributed_ready():
            pooled = torch.cat(all_gather(pooled))
            channels = torch.cat(all_gather(channels))
        keep = channels[:, 0] >= 0
        pooled = pooled[keep]
        if prefix == "val":
            self._val_cls.append((pooled.detach(), channels[keep]))
        terms, _, _ = self._cls_objectives(pooled, training=prefix == "train")
        return terms

    @torch.no_grad()
    def _select_prediction_examples(self, prediction, target, mask, views):
        for future, plot in ((False, self.plots.masked_prediction), (True, self.plots.future_prediction)):
            if not plot.enabled or future in self._prediction_examples:
                continue
            selected = mask & ((views["target_horizon"] > 0) == future)
            if selected.any():
                row = selected.sum(1).argmax()
                self._prediction_examples[future] = tuple(
                    x[row, selected[row]].cpu() for x in (prediction, target, views["target_pos"])
                )

    def _contrastive(self, batch, hidden, lengths, count, prefix, batch_idx, contrastive_cfg, pair_results):
        views = batch["views"]
        night = views["night"]
        if self.cls_window:
            # Constrain the time states themselves, independently of the pooled CLS head.
            z = hidden
        else:
            visible_mask = torch.arange(hidden.shape[1], device=hidden.device) < lengths[:, None]
            # The projection head uses BatchNorm. Only real tokens contribute to its statistics.
            features = self.model.encode_alignment_history(batch) if self.mixed_alignment else hidden[visible_mask]
            projected = self.model.proj_head(features)
            z = projected.new_zeros((*visible_mask.shape, projected.shape[-1]))
            z[visible_mask] = projected
        generator = None
        if prefix != "train":
            generator = torch.Generator().manual_seed((self.val_seed + batch_idx) % (2**64))
        if (self.hierarchy or self.short_tokens) and prefix == "val":
            # Remove sampler padding from the negative pool as well as the anchors.
            lengths = lengths.masked_fill(night >= count, 0)
        sample = sample_contrastive_pairs(
            views["visible_pos"],
            lengths,
            night,
            views["is_crop"],
            anchors_per_night=contrastive_cfg.anchors_per_night,
            within_night_negatives=contrastive_cfg.within_night_negatives,
            cross_night_negatives=contrastive_cfg.cross_night_negatives,
            guard_band_tokens=contrastive_cfg.guard_band_tokens,
            generator=generator,
            channel_ids=views.get("stream"),
            disjoint_channel_mask=views["channel_mask"] if self.cls_window else None,
        )
        if (self.hierarchy or self.short_tokens) and prefix == "val":
            eligible = sample.negative_valid.any(1)
            sample = ContrastiveSample(**{key: value[eligible] for key, value in vars(sample).items()})
        if pair_results is None and not (self.mixed_alignment and prefix == "val"):
            contrastive_loss, contrastive_acc = token_info_nce(z, sample, contrastive_cfg.temperature)
        else:
            contrastive_loss, contrastive_acc, correct = token_info_nce(
                z, sample, contrastive_cfg.temperature, return_correct=True
            )
        if self.mixed_alignment and prefix == "val":
            # The number of multi-channel sides identifies single/single, single/multi and multi/multi.
            kind = (views["alignment_channel_mask"].sum(-1) > 1).sum(-1)
            pair_kinds = kind[night[sample.anchor_view]]
            self._alignment_counts[0] += pair_kinds[correct].bincount(minlength=3)
            self._alignment_counts[1] += pair_kinds.bincount(minlength=3)
            if pair_results is not None:
                # The original heatmap remains a V2 vs V3 reference on exactly the same time pairs.
                z[visible_mask] = self.model.proj_head(hidden[visible_mask])
                _, _, correct = token_info_nce(z, sample, contrastive_cfg.temperature, return_correct=True)
        if pair_results is not None:
            pair_results.update(
                anchor_view=sample.anchor_view, positive_view=sample.positive_view, correct=correct, valid_nights=count
            )
        return contrastive_loss, contrastive_acc, sample.anchor_view.numel()

    def shared_step(self, batch, batch_idx, prefix, *, pair_results=None):
        views = batch["views"]
        night = views["night"]
        stream = views.get("stream", night)
        paired = self.model_config.cross_modal
        two_streams = paired or self.dense_cls
        teacher_lengths = batch["length"].repeat_interleave(2) if two_streams else batch["length"]
        prediction_cfg = self.prediction_cfg
        contrastive_cfg = self.loss_config.alignment if self.hierarchy else self.loss_config.contrastive
        beta = prediction_cfg.smooth_l1_beta
        with torch.no_grad():
            teacher = self.model_averager.averaged_model
            teacher.eval()
            teacher_batch = self._teacher_batch(batch)
            share_inputs = self.forecast_probe is not None and self.probe_channels is None
            if two_streams:
                channels = views["dense_channels" if self.dense_cls else "pair_channels"]
                inputs = teacher.night_inputs(teacher_batch, single_channels=channels)
            else:
                inputs = teacher.night_inputs(teacher_batch) if share_inputs else None
            if two_streams and self.model_config.backbone.channel_film:
                mask = F.one_hot(channels.flatten(), len(self.model_config.channels)).bool()
                full_target = teacher.encode_inputs(*inputs, channel_mask=mask)
            else:
                full_target = teacher.encode_night(teacher_batch) if inputs is None else teacher.encode_inputs(*inputs)
            count = len(batch["length"])
            timelines = None
            if prefix == "val" and (
                self.hierarchy or self.short_tokens or self.channel_probes or pair_results is not None
            ):
                sampler = self._val_sampler
                if sampler is not None:
                    real_nights = len(range(sampler.rank, len(sampler.dataset), sampler.num_replicas))
                    count = min(count, max(0, real_nights - self._val_nights_seen))
                if self.event_timeline:
                    timelines = self._select_timelines(batch, count)
                if self.hierarchy:
                    self._slots.update(full_target[:count], batch["length"][:count])
                    if self.plot_single_channels:
                        self._channel_pairs += single_channel_alignment(
                            self.model, batch, count, contrastive_cfg, (self.val_seed + batch_idx) % (2**64)
                        )
                self._val_nights_seen += len(batch["length"])
            raw_sigma = teacher_sigma(full_target, teacher_lengths)
            sigma = raw_sigma.clamp_min(prediction_cfg.sigma_floor)
            if self.channel_probes and prefix != "diagnostic":
                for channel, groups in self.channel_probes.items():
                    self._update_probes(
                        teacher, teacher_batch, inputs, full_target, sigma, count, prefix, timelines, channel, groups
                    )
            del inputs
            # The CLS recipe tracks teacher variation without scaling gradients by its inverse.
            sigma = None if self.cls_window or self.dense_cls else sigma[stream, None]
            target = full_target[stream[:, None], views["target_pos"]]
            target_mask = torch.arange(target.shape[1], device=target.device) < views["target_len"][:, None]
            if self.short_tokens and prefix == "val":
                # The distributed sampler may repeat the first nights to fill the last batch.
                self._val_batch_size = count
                target_mask &= night[:, None] < count
                raw_sigma = raw_sigma[: 2 * count if two_streams else count]
            night_mean = torch.stack(
                [row[:n].mean(dim=0, dtype=torch.float32) for row, n in zip(full_target, teacher_lengths.tolist())]
            )
            mean_prediction = night_mean[stream, None].expand_as(target)
            night_mean_loss = latent_prediction_loss(mean_prediction, target, sigma, target_mask, beta)

        chunk_attention = self.model_config.backbone.chunk_attention
        if chunk_attention is not None:
            generator = None
            if prefix != "train":
                generator = torch.Generator(device=night.device).manual_seed((self.val_seed + batch_idx) % (2**64))
            full = (
                torch.rand(night.shape, device=night.device, generator=generator) < chunk_attention.full_attention_ratio
            )
            if self.hierarchy:
                full |= views["view_type"] == 0  # Bidirectional whole-night completion.
            low, high = chunk_attention.chunk_tokens
            sizes = torch.randint(low, high + 1, night.shape, device=night.device, generator=generator)
            chunks = torch.where(full, batch["length"].max(), sizes)
            if paired:
                chunks = chunks[::2].repeat_interleave(2)
            views = {**views, "chunk_tokens": chunks}
            batch = {**batch, "views": views}
        lengths = views["visible_len"]
        if self.dense_cls:
            hidden, student, projected = self.model.encode_dense_views(batch, count)
        elif self.hierarchy:
            hidden, local, observation, waveforms = self.model.encode_hierarchical_views(batch, teacher)
            # Alignment always uses the clean history timelines, even when it draws its own channels.
            lengths = lengths.masked_fill(views["view_type"] < 2, 0)
        else:
            hidden = self.model.encode_views(batch)
        prediction = self.model.predict_views(hidden, views)
        if paired:
            # Swap only the source. Both predictions keep the same target channel, positions and scale.
            swapped = hidden.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
            cross_prediction = self.model.predict_views(swapped, views)
        components = {}
        if self.dense_cls:
            contrastive_loss, correct = dense_info_nce(
                *projected.unbind(1), batch["length"][:count], contrastive_cfg.temperature
            )
            terms = {"contrastive": contrastive_loss}
            if self.token_seconds == 2:
                terms["rfp"] = self._rfp_loss(batch, student, count, prefix, batch_idx)
            student = student.detach()
            components["contrastive_acc"] = correct.sum() / max(1, correct.numel())
            components["contrastive_pairs"] = correct.new_tensor(correct.numel(), dtype=torch.long)
            if pair_results is not None:
                pair_results["dense_correct"] = correct
            visible = teacher_lengths[: 2 * count]
            components["student_sigma_mean"] = teacher_sigma(student, visible).mean() if count else raw_sigma.sum()
            if prefix == "val":
                positions = torch.arange(student.size(1), device=student.device).expand(len(student), -1)
                self._temporal.update(student, positions, visible.tolist(), full_target, visible.tolist(), None)
                if self.global_rank == 0:
                    self._select_prediction_examples(prediction, target, target_mask, views)
        if self.cls_window:
            pooled, signals = self.model.encode_local_views(batch, self.cls_window)
            terms = self._local_terms(pooled, views, count, prefix)
            temporal = self.loss_config.temporal_variance
            # Each night starts with its long view. Take a strided view without copying the hidden states.
            views_per_night = len(lengths) // len(teacher_lengths)
            student = hidden[::views_per_night]
            visible = lengths[::views_per_night].tolist()
            student_sigma, penalty = temporal_variance(student, visible, temporal.gamma if temporal else None)
            components["student_sigma_mean"] = student_sigma[:count].sum() / max(count, 1)
            if penalty is not None:
                terms["temporal_variance"] = penalty[:count].sum() / max(count, 1)
            if prefix == "val":
                self._temporal.update(
                    student,
                    views["visible_pos"][::views_per_night],
                    visible[:count],
                    full_target,
                    teacher_lengths[:count].tolist(),
                    penalty[:count] if penalty is not None else None,
                )
                if self.global_rank == 0:
                    self._select_prediction_examples(prediction, target, target_mask, views)
        if contrastive_cfg is not None and not self.dense_cls:
            contrastive_loss, contrastive_acc, pairs = self._contrastive(
                batch, hidden, lengths, count, prefix, batch_idx, contrastive_cfg, pair_results
            )
            components.update(contrastive_loss=contrastive_loss.detach(), contrastive_acc=contrastive_acc.detach())
            if self.cls_window:
                terms["contrastive"] = contrastive_loss
                components["contrastive_pairs"] = hidden.new_tensor(pairs, dtype=torch.long)
        if self.short_tokens:
            args = (target, sigma, target_mask, views["target_horizon"], self.horizons, beta)
            masked, future, by_horizon = masked_and_future_losses(
                prediction, *args, smooth_masked=bool(self.cls_window)
            )
            if paired:
                cross_masked, cross_future, cross_by_horizon = masked_and_future_losses(cross_prediction, *args)
                components.update(
                    {
                        "self_masked_loss": masked.detach(),
                        "cross_masked_loss": cross_masked.detach(),
                        "self_future_loss": future.detach(),
                        "cross_future_loss": cross_future.detach(),
                    }
                )
                terms = dict(
                    masked=(masked + cross_masked) / 2, future=(future + cross_future) / 2, contrastive=contrastive_loss
                )
            elif self.dense_cls:
                terms["future"] = future
            else:
                terms.update(masked=masked, future=future)
        elif self.hierarchy:
            state, future = hierarchical_prediction_losses(
                prediction, target, sigma, target_mask, beta, views["target_horizon"], self.horizons
            )
            terms = dict(local=local, observation=observation, alignment=contrastive_loss, state=state, future=future)
        if self.hierarchy or self.short_tokens:
            if not self.dense_cls and self.loss_config.waveform is not None:
                channel_losses = []
                if paired:
                    signals = self.model.local_waveforms(batch)
                elif self.hierarchy:
                    signals = (
                        (name, decoded, waveform_target(raw, mask), mask, nights)
                        for name, (decoded, raw, mask, nights) in waveforms.items()
                    )
                for name, decoded, signal, mask, nights in signals:
                    channel_losses.append(
                        waveform_loss(
                            decoded,
                            signal,
                            mask,
                            self.loss_config.waveform.difference_weight,
                            smooth_difference=self.short_tokens,
                        )
                    )
                    if prefix == "val":
                        real = nights < count
                        self._waveforms.update(name, decoded[real], signal[real], mask[real])
                terms["waveform"] = torch.stack(channel_losses).mean()
            weighted = {name: getattr(self.loss_config, name).weight * value for name, value in terms.items()}
            total_loss = sum(weighted.values())
            if prefix == "diagnostic":
                # A pair of numeric streams has no waveform target or RFP gradient direction.
                if "rfp" in weighted and not weighted["rfp"].requires_grad:
                    del weighted["rfp"]
                backbone = self.model.encoder.parameters() if self.cls_window or self.dense_cls else ()
                return total_loss.detach(), gradient_metrics(
                    weighted, self.model.tokenizer_mapping.parameters(), backbone=backbone
                )
            components.update(
                {
                    f"{key}_loss": value.detach()
                    for key, value in terms.items()
                    if self.cls_window or self.dense_cls or key not in ("alignment", "contrastive")
                }
            )
        else:
            pred_loss = latent_prediction_loss(prediction, target, sigma, target_mask, beta)
            if paired:
                cross_loss = latent_prediction_loss(cross_prediction, target, sigma, target_mask, beta)
                components.update(self_pred_loss=pred_loss.detach(), cross_pred_loss=cross_loss.detach())
                pred_loss = (pred_loss + cross_loss) / 2
            total_loss = prediction_cfg.weight * pred_loss + contrastive_cfg.weight * contrastive_loss
            components["pred_loss"] = pred_loss.detach()
        metrics = {
            "loss": total_loss.detach(),
            **components,
            "night_mean_loss": night_mean_loss,
            "teacher_sigma_mean": raw_sigma.mean() if raw_sigma.numel() else raw_sigma.sum(),
            "teacher_sigma_floor_frac": (raw_sigma < prediction_cfg.sigma_floor).sum() / max(raw_sigma.numel(), 1),
        }
        with torch.no_grad():
            persistence = full_target[stream, views["crop_end"] - 1][:, None].expand_as(target)
            for k in self.horizons:
                mask = target_mask & (views["target_horizon"] == k)
                if self.short_tokens:
                    pred = by_horizon.get(k, future.new_zeros(()))
                    if paired and k in by_horizon:
                        pred = (pred + cross_by_horizon[k]) / 2
                else:
                    pred = latent_prediction_loss(prediction, target, sigma, mask, beta)
                    if paired:
                        pred = (pred + latent_prediction_loss(cross_prediction, target, sigma, mask, beta)) / 2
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
        if (self.hierarchy or self.short_tokens) and self.global_rank == 0 and self._gradient_batch is None:
            self._save_gradient_batch(batch)
        loss, metrics = self.shared_step(batch, batch_idx, "train")
        self.log_dict(metrics, on_step=True, on_epoch=False, batch_size=len(batch["length"]))
        return loss

    def on_validation_epoch_start(self):
        if self.hierarchy:
            slots = self.hierarchy.num_slots
            self._slots = SlotDiagnostics(slots, self.model_config.backbone.hidden_size // slots, self.device)
            if self.mixed_alignment:
                self._alignment_counts = torch.zeros(2, 3, dtype=torch.long, device=self.device)
            if self.plot_single_channels:
                channels = len(self.model_config.channels)
                self._channel_pairs = torch.zeros(2, channels, channels, dtype=torch.long, device=self.device)
            self._component_names = (
                "val_local_loss",
                "val_observation_loss",
                "val_contrastive_loss",
                "val_state_loss",
                "val_future_loss",
            )
        if self.cls_window or self.dense_cls:
            self._val_cls = []
            self._temporal = TemporalDiagnostics(self.device, self.token_seconds)
            self._prediction_examples = {}
            self._component_names = () if self.dense_cls else ("val_masked_loss",)
            if self.token_seconds == 2:
                self._component_names = ("val_rfp_loss",)
            if self.loss_config.contrastive is not None:
                self._token_totals = torch.zeros(3, device=self.device, dtype=torch.float64)
        elif self.short_tokens:
            self._component_names = ("val_masked_loss", "val_contrastive_loss")
        if self.hierarchy or self.short_tokens:
            if not self.dense_cls and self.loss_config.waveform is not None:
                self._waveforms = WaveformDiagnostics(
                    self.model.tokenizer_mapping,
                    self.device,
                    plot=self.plot_waveforms,
                    smooth_difference=self.short_tokens,
                )
            self._component_totals = torch.zeros(
                len(self._component_names) + 1, device=self.device, dtype=torch.float64
            )
        if self.forecast_probe is not None:
            self.forecast_probe.fit()
        self._timelines = {}
        self._val_horizon_totals = torch.zeros(len(self.horizons), 4, device=self.device, dtype=torch.float64)
        if self.hierarchy or self.short_tokens or self.channel_probes or self.contrastive_heatmap:
            loader = self.trainer.val_dataloaders if self._trainer is not None else None
            sampler = getattr(loader, "sampler", None)
            self._val_sampler = sampler if isinstance(sampler, DistributedSampler) else None
            self._val_nights_seen = 0
            if self._val_sampler is not None and sampler.shuffle:
                raise ValueError("Validation monitoring requires a DistributedSampler with shuffle=False.")
        for _, probe in self._probes():
            probe.fit()

    def validation_step(self, batch, batch_idx):
        pair_results = {} if self.contrastive_heatmap else None
        loss, metrics = self.shared_step(batch, batch_idx, "val", pair_results=pair_results)
        with torch.no_grad():
            size = self._val_batch_size if self.short_tokens else len(batch["length"])
            horizons = batch["views"]["target_horizon"]
            if size < len(batch["length"]):
                horizons = horizons[batch["views"]["night"] < size]
            if self.hierarchy or self.short_tokens:
                if self.short_tokens:
                    metrics.pop("val_future_loss")
                if self.cls_window:
                    # Both distribution-dependent losses are recomputed over all validation pairs.
                    metrics.pop("val_alignment_loss")
                    metrics.pop("val_sigreg_loss")
                    # Temporal statistics are averaged per real night, unlike token-weighted infill.
                    metrics.pop("val_temporal_variance_loss", None)
                if self.cls_window or self.dense_cls:
                    metrics.pop("val_student_sigma_mean")
                    metrics.pop("val_teacher_sigma_mean")
                    if self.loss_config.contrastive is not None:
                        # Disjoint views can yield different numbers of usable pairs per night.
                        pairs = metrics.pop("val_contrastive_pairs")
                        self._token_totals[0] += metrics.pop("val_contrastive_loss").double() * pairs
                        self._token_totals[1] += metrics.pop("val_contrastive_acc").double() * pairs
                        self._token_totals[2] += pairs
                if self.mixed_alignment:
                    metrics.pop("val_contrastive_acc")
                if self.dense_cls:
                    metrics.pop("val_loss")
                elif self.loss_config.waveform is not None:
                    # Pool masked samples per channel across all ranks before averaging channels.
                    metrics.pop("val_waveform_loss")
                    metrics.pop("val_loss")
                weight = size
                if self.cls_window:
                    # Horizon zero also pads the target matrix. Only count real infill positions.
                    views = batch["views"]
                    weight = views["target_len"][(views["night"] < size) & ~views["is_crop"]].sum()
                if self._component_names:
                    self._component_totals[:-1] += weight * torch.stack(
                        [metrics.pop(k).double() for k in self._component_names]
                    )
                    self._component_totals[-1] += weight
            for i, k in enumerate(self.horizons):
                count = (horizons == k).sum()
                pred = metrics.pop(f"val_pred_loss_h{k}").double()
                persist = metrics.pop(f"val_persist_loss_h{k}").double()
                mean_loss = metrics.pop(f"val_night_mean_loss_h{k}").double()
                if count > 0:
                    self._val_horizon_totals[i] += torch.stack(
                        (pred * count, persist * count, mean_loss * count, count)
                    )
        self.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=True, batch_size=size)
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
        for channel, probe in self._probes():
            for name, value in probe.metrics().items():
                metrics[f"{channel}/{name}" if channel else name] = value
        if self.hierarchy or self.short_tokens:
            if is_torch_distributed_ready():
                torch.distributed.all_reduce(self._component_totals)
            values = self._component_totals[:-1] / self._component_totals[-1].clamp_min(1)
            metrics.update(zip(self._component_names, values, strict=True))
            if self.cls_window or self.dense_cls:
                metrics.update(self._temporal.metrics())
                if self.loss_config.contrastive is not None:
                    if is_torch_distributed_ready():
                        torch.distributed.all_reduce(self._token_totals)
                    loss_sum, wins, pairs = self._token_totals
                    metrics["val_contrastive_loss"] = loss_sum / pairs.clamp_min(1)
                    metrics["val_contrastive_pairs"] = pairs
                    if pairs:
                        metrics["val_contrastive_acc"] = wins / pairs
            if self.cls_window:
                pooled, channels = (torch.cat(xs) for xs in zip(*self._val_cls))
                self._val_cls.clear()
                terms, projected, projections = self._cls_objectives(pooled, training=False)
                metrics.update({f"val_{key}_loss": value for key, value in terms.items()})
                metrics["val_cls_pairs"] = len(pooled)
                self._cls_example = (projected, channels, projections)
            if self.short_tokens:
                metrics["val_future_loss"] = pred[count > 0].mean() if count.any() else pred_sum.sum()
            else:
                metrics.update(self._slots.metrics())
            if self.mixed_alignment:
                if is_torch_distributed_ready():
                    torch.distributed.all_reduce(self._alignment_counts)
                wins, counts = self._alignment_counts
                metrics["val_contrastive_acc"] = wins.sum() / counts.sum()
                for i, name in enumerate(("single_single", "single_multi", "multi_multi")):
                    metrics[f"val_alignment_count/{name}"] = counts[i].float()
                    if counts[i]:
                        metrics[f"val_alignment_acc/{name}"] = wins[i] / counts[i]
            if self.plot_single_channels:
                if is_torch_distributed_ready():
                    torch.distributed.all_reduce(self._channel_pairs)
                wins, counts = self._channel_pairs
                names = list(self.model.tokenizer_mapping)
                for a, b in counts.nonzero().tolist():
                    metrics[f"val_single_channel_acc/{names[a]}__{names[b]}"] = wins[a, b] / counts[a, b]
            if self.dense_cls or self.loss_config.waveform is not None:
                if not self.dense_cls:
                    metrics.update(self._waveforms.metrics(self.loss_config.waveform.difference_weight))
                metrics["val_loss"] = sum(
                    cfg.weight
                    * metrics["val_contrastive_loss" if self.hierarchy and name == "alignment" else f"val_{name}_loss"]
                    for name, cfg in vars(self.loss_config).items()
                    if cfg is not None
                )
        if self.forecast_probe is not None:
            metrics.update(self.forecast_probe.metrics())
        if self.event_timeline:
            rank, size = get_rank_world_size()
            if size > 1:
                gathered = [None] * size if rank == 0 else None
                torch.distributed.gather_object(self._timelines, gathered, dst=0)
                if rank == 0:
                    self._timelines = {k: v for group in gathered for k, v in group.items()}
        if self.global_rank == 0 and (
            self.channel_probes
            or self.plot_hierarchy
            or self.plot_waveforms
            or self.plot_single_channels
            or self.cls_window
            or self.dense_cls
        ):
            for logger in self.loggers:
                if isinstance(logger, WandbLogger):
                    self._log_probe_images(logger, metrics)
        self.log_dict(metrics)

    def _log_probe_images(self, logger, metrics):
        epoch = self.current_epoch
        if self.cls_window or self.dense_cls:
            from sleep2world.visualization.cls import (
                cls_alignment_image,
                prediction_image,
                sigreg_image,
                temporal_image,
            )

            projected, channels, projections = self._cls_example if self.cls_window else (None, None, None)
            if self.plots.cls_alignment.enabled and projected is not None:
                image = cls_alignment_image(projected.cpu(), channels.cpu(), list(self.model.tokenizer_mapping))
                logger.log_image(key="val_cls_alignment", images=[image], step=self.global_step)
            if self.plots.sigreg.enabled and projections is not None:
                logger.log_image(key="val_sigreg", images=[sigreg_image(projections.cpu())], step=self.global_step)
            if self.plots.temporal_diagnostics.enabled:
                temporal = self.loss_config.temporal_variance if self.cls_window else None
                image = temporal_image(metrics, temporal.gamma if temporal else None)
                logger.log_image(key="val_temporal_diagnostics", images=[image], step=self.global_step)
            for future, example in self._prediction_examples.items():
                key = "val_future_prediction" if future else "val_masked_prediction"
                image = prediction_image(*example, future=future, token_seconds=self.token_seconds)
                logger.log_image(key=key, images=[image], step=self.global_step)
        if self.plot_single_channels and self._channel_pairs[1].any():
            from sleep2world.visualization.pair_acc import render_single_channel_heatmap

            logger.log_image(
                key="val_single_channel_acc_matrix",
                images=[render_single_channel_heatmap(self._channel_pairs, list(self.model.tokenizer_mapping))],
                step=self.global_step,
            )
        if self.plot_hierarchy:
            from sleep2world.visualization.hierarchy import render_hierarchy

            logger.log_image(key="val_hierarchy", images=[render_hierarchy(epoch, metrics)], step=self.global_step)
        if self.plot_waveforms:
            from sleep2world.visualization.hierarchy import render_waveform_metrics, render_waveforms

            examples = self._waveforms.examples
            examples = {name: examples[name] for name in self.model.tokenizer_mapping if name in examples}
            for key, zoom in (("val_waveform_reconstruction", False), ("val_waveform_zoom", True)):
                logger.log_image(
                    key=key,
                    images=[render_waveforms(epoch, examples, zoom=zoom, token_seconds=self.token_seconds)],
                    step=self.global_step,
                )
            logger.log_image(
                key="val_waveform_metrics",
                images=[render_waveform_metrics(epoch, metrics, list(examples))],
                step=self.global_step,
            )
        if isinstance(self.forecast_probe, ClinicalForecastProbe) and self.forecast_probe.plot:
            from sleep2world.visualization.forecast import render_clinical_forecast

            for task in self.forecast_probe.tasks:
                logger.log_image(
                    key=f"val_forecast_{task}",
                    images=[render_clinical_forecast(epoch, self.forecast_probe, metrics, task)],
                    step=self.global_step,
                )
        for channel, groups in self.channel_probes.items():
            values = metrics
            if channel:
                values = {k.split("/", 1)[1]: v for k, v in metrics.items() if k.startswith(channel + "/")}
            self._log_probe_set(logger, values, channel, groups)

    def _log_probe_set(self, logger, metrics, channel, groups):
        from sleep2world.visualization.events import render_event_curves, render_event_timeline

        epoch = self.current_epoch

        def log_probe(key, images):
            if channel:
                key = f"{channel}/{key}"
            channels = [channel] if channel else self.probe_channels
            captions = {"caption": [" + ".join(channels)] * len(images)} if channels else {}
            logger.log_image(key=key, images=images, step=self.global_step, **captions)

        if not channel and self.forecast_probe is not None and self.forecast_probe.plot:
            from sleep2world.visualization.forecast import render_forecast

            log_probe(
                key="val_probe_forecast",
                images=[render_forecast(epoch, self.forecast_probe, metrics)],
            )
        if not groups:
            return
        for task, probe in groups[None].items():
            if probe.feature_planes:
                log_probe(
                    key=f"val_probe_{probe.label_name}_feature_planes",
                    images=[probe.image(epoch, metrics)],
                )
            if task in self.teacher_events and probe.curve is not None:
                log_probe(
                    key=f"val_probe_{task}_curves",
                    images=[render_event_curves(epoch, [g[task] for g in groups.values()], metrics)],
                )
        if self._timelines:
            stage_names = groups[None][self.teacher_stage].stage_names if self.teacher_stage else None
            images = [
                render_event_timeline(epoch, key[1], stage_names, stages, traces[channel] if channel else traces)
                for key, (stages, traces) in sorted(self._timelines.items())[:3]
            ]
            log_probe(key="val_probe_event_timeline", images=images)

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
