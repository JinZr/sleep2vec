from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sleep2world.builders import build_encoder_factory, build_projection, build_tokenizers_and_dim
from sleep2world.config import BackboneConfig, ChannelConfig, ModelConfig
from sleep2world.losses import waveform_target
from sleep2world.modules.channel_fusion import ChannelSetFusion
from sleep2world.modules.hierarchy import FactorizedEncoder, MultiscaleTokenizer, SlotFusion
from sleep2world.modules.predictor import LatentPredictor


def _checkpoint_rows(module, *args, **kwargs):
    # Bound activation memory for the two full timelines and the three independent forecast histories.
    outputs = []
    for start in range(0, len(args[0]), 32):
        part = slice(start, start + 32)
        block = (arg[part] for arg in args)
        options = {name: value[part] for name, value in kwargs.items()}
        outputs.append(checkpoint(module, *block, use_reentrant=False, **options))
    return torch.cat(outputs)


def _view_groups(views):
    masks = (~views["is_crop"], views["is_crop"])
    if "view_type" in views:
        kind = views["view_type"]
        masks = (kind == 0, kind == 1, kind >= 2)
    for mask in masks:
        rows = torch.where(mask)[0]
        if rows.numel():
            lengths = views["visible_len"][rows]
            yield rows, views["visible_pos"][rows, : int(lengths.max())], lengths


class Sleep2worldEncoder(nn.Module):
    def __init__(self, channels: list[ChannelConfig], backbone_config: BackboneConfig):
        super().__init__()
        self.hierarchy = backbone_config.hierarchy
        self.channel_film = backbone_config.channel_film
        if self.hierarchy is not None:
            self.tokenizer_mapping = nn.ModuleDict(
                {ch.name: MultiscaleTokenizer(ch, self.hierarchy) for ch in channels}
            )
            self.fusion = SlotFusion(channels, backbone_config)
            if self.hierarchy.num_slots == 1:
                self.encoder, _ = build_encoder_factory(backbone_config).build()
            else:
                self.encoder = FactorizedEncoder(backbone_config)
            width = backbone_config.hidden_size // self.hierarchy.num_slots
            self.embedding_projection = nn.Linear(width, width)
            return
        self.normalization = {ch.name: ch.normalization for ch in channels if ch.normalization is not None}
        if backbone_config.token_seconds < 30:
            # Channel dimensions describe the original 30 s records.
            stride = 30 // backbone_config.token_seconds
            channels = [replace(channel, input_dim=channel.input_dim // stride) for channel in channels]
        tokenizers, feature_dim = build_tokenizers_and_dim(channels, device="cpu")
        self.tokenizer_mapping = nn.ModuleDict(tokenizers)
        film_shape = None
        if self.channel_film:
            film_shape = (backbone_config.num_hidden_layers, 2, backbone_config.hidden_size)
        self.fusion = ChannelSetFusion(feature_dim, len(tokenizers), film_shape=film_shape)
        self.encoder, hidden_size = build_encoder_factory(backbone_config).build()
        self.embedding_projection = nn.Linear(feature_dim, hidden_size)

    @staticmethod
    def _channel_starts(batch):
        counts = batch["length"][:, None] * batch["available_channel_mask"]
        return counts.cumsum(dim=0) - counts

    def _channel_tokens(self, batch, time_mask, channel_mask):
        starts = self._channel_starts(batch)
        for i, (name, tokenizer) in enumerate(self.tokenizer_mapping.items()):
            nights, times = (channel_mask[:, i, None] & time_mask).nonzero(as_tuple=True)
            if nights.numel() == 0:
                continue
            # Each channel concatenates only the nights that have it, in batch order.
            raw = batch["tokens"][name][starts[nights, i] + times]
            if name in self.normalization:
                spec = self.normalization[name]
                if spec.unit == "rr_seconds":
                    raw = 60.0 / raw
                raw = ((raw - spec.center) / spec.scale).clamp(-10, 10)
            if self.channel_film and self.training and torch.is_grad_enabled():
                encoded = checkpoint(tokenizer, raw.unsqueeze(0), use_reentrant=False)
            else:
                encoded = tokenizer(raw.unsqueeze(0))
            yield i, name, nights, times, encoded.squeeze(0)

    def _tokenize(self, batch, time_mask):
        by_channel = {}
        for _, name, nights, times, encoded in self._channel_tokens(batch, time_mask, batch["available_channel_mask"]):
            dense = encoded.new_zeros((*time_mask.shape, encoded.size(-1)))
            dense[nights, times] = encoded
            by_channel[name] = dense
        if not by_channel:
            raise ValueError("Tokenization requires at least one available channel at a visible time step.")
        present = next(iter(by_channel.values()))
        missing = present.new_zeros(()).expand_as(present)
        return torch.stack([by_channel.get(name, missing) for name in self.tokenizer_mapping], dim=2)

    def _single_channel_inputs(self, batch, time_mask, channels):
        # The packed offsets still depend on every available channel, including unselected ones.
        rows = channels.new_full(batch["available_channel_mask"].shape, -1)
        rows.scatter_(1, channels, torch.arange(channels.numel(), device=channels.device).view_as(channels))
        inputs = None
        for i, _, nights, times, encoded in self._channel_tokens(batch, time_mask, rows >= 0):
            projected = self.embedding_projection(self.fusion.single_channel(encoded))
            if inputs is None:
                inputs = projected.new_zeros(channels.numel(), time_mask.size(1), projected.size(-1))
            inputs[rows[nights, i], times] = projected
        return inputs

    def _fuse_block(self, tokens, offsets, channels, frame_masks, teacher):
        observations = None
        waveforms = {}
        local_error = observation_error = 0
        for i, (name, tokenizer) in enumerate(self.tokenizer_mapping.items()):
            cells = torch.where(channels[:, i])[0]
            if not cells.numel():
                continue
            indices = offsets[cells, i]
            if frame_masks is None:
                # Multiple unmasked views can share the same channel at the same time.
                unique, inverse = indices.unique(return_inverse=True)
                _, pooled = tokenizer(tokens[name][unique])
                pooled = pooled[inverse]
            else:
                mask = frame_masks[cells]
                raw = tokens[name][indices]
                frames = raw.unflatten(-1, (self.hierarchy.frames_per_token, -1))
                local, pooled = tokenizer(frames.masked_fill(mask[..., None], 0).flatten(1))
                if teacher is not None:
                    with torch.no_grad():
                        target = teacher.tokenizer_mapping[name].local_features(raw)
                    local_error = local_error + F.smooth_l1_loss(
                        self.local_head(local[mask]), target[mask], reduction="sum"
                    )
                    decoded = self.observation_head(pooled).reshape_as(target)
                    observation_error = observation_error + F.smooth_l1_loss(decoded, target, reduction="sum")
                    if self.hierarchy.num_slots == 1:
                        prediction = self.waveform_heads[name](pooled).flatten(1).float()
                        sample_mask = mask.repeat_interleave(frames.size(-1), dim=1)
                        waveforms[name] = (cells, prediction, raw, sample_mask)
            if observations is None:
                observations = pooled.new_zeros(len(channels), channels.size(1), *pooled.shape[1:])
            observations[cells, i] = pooled
        fused = self.fusion(observations, channels)
        return self.embedding_projection(fused).flatten(1), local_error, observation_error, waveforms

    def _hierarchical_inputs(self, batch, night, positions, valid, channels, *, local_mask=None, teacher=None):
        rows, slots = valid.nonzero(as_tuple=True)
        # Keep overlapping views together and bound live frame activations independently of night length.
        order = (night[rows] * batch["length"].max() + positions[rows, slots]).argsort()
        rows, slots = rows[order], slots[order]
        offsets = self._channel_starts(batch)[night[rows]] + positions[rows, slots, None]
        present = channels[rows]
        masks = None if local_mask is None else local_mask[rows, slots]
        inputs = []
        waveform_parts = {}
        local_error = observation_error = 0
        for start in range(0, len(rows), 512):
            part = slice(start, start + 512)
            args = (batch["tokens"], offsets[part], present[part], None if masks is None else masks[part], teacher)
            if torch.is_grad_enabled():
                fused, local, observation, waveforms = checkpoint(self._fuse_block, *args, use_reentrant=False)
            else:
                fused, local, observation, waveforms = self._fuse_block(*args)
            for name, (cells, prediction, raw, mask) in waveforms.items():
                waveform_parts.setdefault(name, []).append((prediction, raw, mask, night[rows[part][cells]]))
            inputs.append(fused)
            local_error = local_error + local
            observation_error = observation_error + observation
        dense = inputs[0].new_zeros(*positions.shape, inputs[0].size(-1))
        dense[rows, slots] = torch.cat(inputs)
        if teacher is not None:
            per_cell = present.sum(1) * self.hierarchy.local_dim
            local_error = local_error / (per_cell * masks.sum(1)).sum()
            observation_error = observation_error / (per_cell.sum() * self.hierarchy.frames_per_token)
        waveforms = {
            name: tuple(torch.cat(values) for values in zip(*parts, strict=True))
            for name, parts in waveform_parts.items()
        }
        return dense, local_error, observation_error, waveforms

    def encode_inputs(self, inputs, position_ids, attention_mask, chunk_tokens=None, *, channel_mask=None):
        # A whole two-second validation night can exceed 23k tokens. Bound the quadratic
        # attention mask without splitting any night or shrinking the contrastive pool.
        if inputs.size(1) > 4608 and len(inputs) > 1:
            chunks = None if chunk_tokens is None else torch.as_tensor(chunk_tokens).expand(len(inputs))
            return torch.cat(
                [
                    self.encode_inputs(
                        inputs[i : i + 1],
                        position_ids[i : i + 1],
                        attention_mask[i : i + 1],
                        None if chunks is None else chunks[i],
                        channel_mask=None if channel_mask is None else channel_mask[i : i + 1],
                    )
                    for i in range(len(inputs))
                ]
            )
        if chunk_tokens is not None:
            block = position_ids // torch.as_tensor(chunk_tokens, device=position_ids.device).reshape(-1, 1)
            attention_mask = attention_mask[:, None, :] & (block[:, None, :] <= block[:, :, None])
        kwargs = {}
        if self.channel_film:
            kwargs["channel_film"] = self.fusion.modulation(channel_mask)
        return self.encoder(
            inputs_embeds=inputs,
            position_ids=position_ids,
            attention_mask=attention_mask,
            **kwargs,
        ).last_hidden_state

    def night_inputs(self, batch, *, single_channels=None):
        length = batch["length"]
        positions = torch.arange(int(length.max()), device=length.device).expand(len(length), -1)
        attention_mask = positions < length[:, None]
        if single_channels is not None:
            inputs = self._single_channel_inputs(batch, attention_mask, single_channels)
            count = single_channels.size(1)
            return inputs, positions.repeat_interleave(count, 0), attention_mask.repeat_interleave(count, 0)
        if self.hierarchy is not None:
            night = torch.arange(len(length), device=length.device)
            inputs, _, _, _ = self._hierarchical_inputs(
                batch, night, positions, attention_mask, batch["available_channel_mask"]
            )
            return inputs, positions, attention_mask
        channel_tokens = self._tokenize(batch, attention_mask)
        fused = self.fusion(channel_tokens, batch["available_channel_mask"])
        return self.embedding_projection(fused), positions, attention_mask

    def encode_night(self, batch, chunk_tokens=None):
        return self.encode_inputs(
            *self.night_inputs(batch), chunk_tokens=chunk_tokens, channel_mask=batch["available_channel_mask"]
        )

    def _fused_view(self, tokens, nights, pos, channels):
        return self.embedding_projection(self.fusion(tokens[nights[:, None], pos], channels))

    def encode_views(self, batch):
        if self.hierarchy is not None:
            return self.encode_hierarchical_views(batch, teacher=None)[0]
        views = batch["views"]
        positions = views["visible_pos"]
        attention_mask = torch.arange(positions.size(1), device=positions.device) < views["visible_len"][:, None]
        rows, slots = attention_mask.nonzero(as_tuple=True)
        night = views["night"]
        length = batch["length"]
        time_mask = attention_mask.new_zeros((len(length), int(length.max())))
        time_mask[night[rows], positions[rows, slots]] = True
        if "pair_channels" in views:
            inputs = self._single_channel_inputs(batch, time_mask, views["pair_channels"])
        else:
            channel_tokens = self._tokenize(batch, time_mask)
        hidden = None
        chunk_tokens = views.get("chunk_tokens")
        for rows, pos, _ in _view_groups(views):
            width = pos.size(1)
            if "pair_channels" in views:
                view_inputs = inputs[views["stream"][rows, None], pos]
            elif self.channel_film:
                # Bound the live gathered channel matrices on long views.
                parts = []
                for r, p in zip(rows.split(16), pos.split(16), strict=True):
                    args = (channel_tokens, night[r], p, views["channel_mask"][r])
                    if self.training and torch.is_grad_enabled():
                        parts.append(checkpoint(self._fused_view, *args, use_reentrant=False))
                    else:
                        parts.append(self._fused_view(*args))
                view_inputs = torch.cat(parts)
            else:
                view_inputs = self._fused_view(channel_tokens, night[rows], pos, views["channel_mask"][rows])
            encoded = self.encode_inputs(
                view_inputs,
                pos,
                attention_mask[rows, :width],
                None if chunk_tokens is None else chunk_tokens[rows],
                channel_mask=views["channel_mask"][rows],
            )
            if hidden is None:
                hidden = encoded.new_zeros((*positions.shape, encoded.size(-1)))
            hidden[rows, :width] = encoded
        return hidden

    def encode_hierarchical_views(self, batch, teacher):
        views = batch["views"]
        positions = views["visible_pos"]
        chunks = views.get("chunk_tokens")
        local_rows = views["view_type"] == 1 if "view_type" in views else torch.zeros_like(views["is_crop"])
        fused = None
        local_loss = observation_loss = None
        waveforms = {}
        for masked, mask in ((False, ~local_rows), (True, local_rows)):
            rows = torch.where(mask)[0]
            if not rows.numel():
                continue
            lengths = views["visible_len"][rows]
            width = int(lengths.max())
            valid = torch.arange(width, device=positions.device) < lengths[:, None]
            inputs, local, observation, decoded = self._hierarchical_inputs(
                batch,
                views["night"][rows],
                positions[rows, :width],
                valid,
                views["channel_mask"][rows],
                local_mask=views["local_mask"] if masked else None,
                teacher=teacher if masked else None,
            )
            if masked:
                local_loss, observation_loss, waveforms = local, observation, decoded
            if fused is None:
                fused = inputs.new_zeros(*positions.shape, inputs.size(-1))
            fused[rows, :width] = inputs
        hidden = None
        for rows, pos, lengths in _view_groups(views):
            width = pos.size(1)
            valid = torch.arange(width, device=positions.device) < lengths[:, None]
            encoded = self.encode_inputs(fused[rows, :width], pos, valid, None if chunks is None else chunks[rows])
            if hidden is None:
                hidden = encoded.new_zeros(*positions.shape, encoded.size(-1))
            hidden[rows, :width] = encoded
        return hidden, local_loss, observation_loss, waveforms


class Sleep2worldPretrainModel(Sleep2worldEncoder):
    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config.channels, model_config.backbone)
        hidden_size = self.encoder.config.hidden_size
        self.proj_head = build_projection(model_config.projection, in_dim=hidden_size)
        self.predictor = LatentPredictor(
            hidden_size,
            model_config.predictor,
            model_config.backbone.attention_backend,
            self.encoder.config.max_position_embeddings,
            num_target_channels=len(model_config.channels) if model_config.cross_modal else None,
        )
        if model_config.projection.name == "dense_cls":
            self.proj_head.cls_token = nn.Parameter(torch.randn(hidden_size))
            self.proj_head.mask_tokens = nn.Parameter(torch.randn(len(model_config.channels), hidden_size))
        elif model_config.backbone.token_seconds == 10:
            width = hidden_size if model_config.projection.name == "cls" else model_config.channels[0].tokenizer.out_dim
            self.waveform_heads = nn.ModuleDict(
                {ch.name: nn.Linear(width, ch.input_dim // 3) for ch in model_config.channels}
            )
        if self.hierarchy is not None:
            dim = self.hierarchy.local_dim
            group = self.hierarchy.frames_per_token // self.hierarchy.observation_tokens
            self.local_head = nn.Linear(dim, dim)
            self.observation_head = nn.Linear(hidden_size // self.hierarchy.num_slots, group * dim)
            if self.hierarchy.num_slots == 1:
                self.waveform_heads = nn.ModuleDict(
                    {
                        ch.name: nn.Linear(hidden_size, ch.input_dim // self.hierarchy.observation_tokens)
                        for ch in model_config.channels
                    }
                )

    def encode_dense_views(self, batch, count):
        views = batch["views"]
        channels = views["dense_channels"]
        inputs, positions, valid = self.night_inputs(batch, single_channels=channels)
        mask = views["dense_mask"].flatten(0, 1)[:, : inputs.size(1)]
        replacement = self.proj_head.mask_tokens[channels.flatten()].to(inputs.dtype)
        masked = torch.where(mask[..., None], replacement[:, None], inputs)
        cls = self.proj_head.cls_token.to(inputs.dtype).expand(len(inputs), 1, -1)
        args = (torch.cat((cls, masked), 1), F.pad(positions + 1, (1, 0)), F.pad(valid, (1, 0), value=True))
        recompute = self.training and torch.is_grad_enabled()
        options = {}
        if self.channel_film:
            options["channel_mask"] = F.one_hot(channels.flatten(), len(self.tokenizer_mapping)).bool()
        states = (
            _checkpoint_rows(self.encode_inputs, *args, **options)
            if recompute
            else self.encode_inputs(*args, **options)
        )
        states = states[: 2 * count]
        real = args[2][: 2 * count : 2]
        sides = []
        for side in states.unflatten(0, (count, 2)).unbind(1):
            projected = self.proj_head(side[real])
            padded = projected.new_zeros((*real.shape, projected.size(-1)))
            padded[real] = projected
            sides.append(padded)

        # Reuse only the per-token inputs. The bidirectional contrastive states have seen the future.
        pos = views["visible_pos"]
        visible = torch.arange(pos.size(1), device=pos.device) < views["visible_len"][:, None]
        history = (inputs[views["stream"][:, None], pos], pos, visible)
        if "chunk_tokens" in views:
            history += (views["chunk_tokens"],)
        if self.channel_film:
            options["channel_mask"] = views["channel_mask"]
        hidden = (
            _checkpoint_rows(self.encode_inputs, *history, **options)
            if recompute
            else self.encode_inputs(*history, **options)
        )
        return hidden, states[:, 1:], torch.stack(sides, dim=1)

    def encode_local_views(self, batch, window_tokens):
        views = batch["views"]
        # A single available channel still supports reconstruction once, but has no CLS pair.
        valid_pair = views["cls_valid"]
        night, side = torch.stack((torch.ones_like(valid_pair), valid_pair), dim=1).nonzero(as_tuple=True)
        channels = views["cls_channels"][night, side]
        slots = torch.arange(window_tokens, device=night.device)
        positions = views["cls_start"][night, None] + slots
        valid = positions < batch["length"][night, None]
        starts = self._channel_starts(batch)
        inputs = None
        targets = {}
        for i, (name, tokenizer) in enumerate(self.tokenizer_mapping.items()):
            rows, times = ((channels[:, None] == i) & valid).nonzero(as_tuple=True)
            if not rows.numel():
                continue
            nights = night[rows]
            raw = batch["tokens"][name][starts[nights, i] + positions[rows, times]]
            mask = views["waveform_mask"][nights, side[rows], times].repeat_interleave(raw.size(1) // 10, dim=1)
            target = waveform_target(raw, mask)
            targets[name] = rows, times, target, mask, nights
            encoded = tokenizer(target.masked_fill(mask, 0).unsqueeze(0)).squeeze(0)
            projected = self.embedding_projection(self.fusion.single_channel(encoded))
            if inputs is None:
                inputs = projected.new_zeros(*valid.shape, projected.size(-1))
            inputs[rows, times] = projected

        channel_mask = F.one_hot(channels, len(self.tokenizer_mapping)).bool()
        states = self.encode_inputs(inputs, positions.masked_fill(~valid, 0), valid, channel_mask=channel_mask)
        pooled = self.proj_head.pool(states, valid)
        summary = pooled.new_zeros(len(valid_pair), 2, pooled.size(-1))
        summary[night, side] = pooled
        waveforms = [
            (name, self.waveform_heads[name](states[rows, times]).float(), target, mask, nights)
            for name, (rows, times, target, mask, nights) in targets.items()
        ]
        return summary, waveforms

    def local_waveforms(self, batch):
        # Use a separate, corrupted CNN pass so forecast histories always see the clean signal.
        views = batch["views"]
        whole = ~views["is_crop"]
        positions = views["visible_pos"][whole]
        channels = views["pair_channels"].flatten()
        starts = self._channel_starts(batch)
        valid = torch.arange(positions.size(1), device=positions.device) < views["visible_len"][whole, None]
        for i, (name, decoder) in enumerate(self.waveform_heads.items()):
            rows, slots = (valid & (channels[:, None] == i)).nonzero(as_tuple=True)
            if not rows.numel():
                continue
            nights = views["night"][whole][rows]
            times = positions[rows, slots]
            raw = batch["tokens"][name][starts[nights, i] + times]
            mask = views["waveform_mask"][nights, times].repeat_interleave(raw.size(1) // 10, dim=1)
            target = waveform_target(raw, mask)
            encoded = self.tokenizer_mapping[name](target.masked_fill(mask, 0).unsqueeze(0))
            yield name, decoder(encoded.squeeze(0)).float(), target, mask, nights

    def encode_alignment_history(self, batch):
        views = batch["views"]
        history = views["view_type"] >= 2
        lengths = views["visible_len"][history]
        positions = views["visible_pos"][history, : int(lengths.max())]
        valid = torch.arange(positions.size(1), device=positions.device) < lengths[:, None]
        channels = views["alignment_channel_mask"].flatten(0, 1)
        inputs, _, _, _ = self._hierarchical_inputs(batch, views["night"][history], positions, valid, channels)
        chunks = views["chunk_tokens"][history] if "chunk_tokens" in views else None
        if not torch.is_grad_enabled():
            return self.encode_inputs(inputs, positions, valid, chunks)[valid]
        # Backward recomputes a whole checkpoint while the prediction graph is still live.
        # Split only independent histories. Projection BatchNorm and negative sampling still see one batch.
        parts = []
        for start in range(0, len(inputs), 8):
            part = slice(start, start + 8)
            sizes = None if chunks is None else chunks[part]
            hidden = checkpoint(
                self.encode_inputs, inputs[part], positions[part], valid[part], sizes, use_reentrant=False
            )
            parts.append(hidden[valid[part]])
        return torch.cat(parts)

    def predict_views(self, hidden, views):
        prediction = None
        for rows, pos, visible_len in _view_groups(views):
            target_len = views["target_len"][rows]
            width = int(target_len.max())
            if self.hierarchy is not None and not width:
                continue
            targets = views["target_pos"][rows, :width]
            kwargs = {}
            if "pair_channels" in views:
                kwargs["target_channel"] = views["pair_channels"].flatten()[views["stream"][rows]]
            args = (hidden[rows, : pos.size(1)], pos, visible_len, targets, target_len)
            if "dense_channels" in views and self.training and torch.is_grad_enabled():
                predicted = _checkpoint_rows(self.predictor, *args)
            elif self.channel_film and self.training and torch.is_grad_enabled():
                predicted = checkpoint(self.predictor, *args, use_reentrant=False)
            else:
                predicted = self.predictor(*args, **kwargs)
            if prediction is None:
                prediction = predicted.new_zeros((*views["target_pos"].shape, predicted.size(-1)))
            prediction[rows, :width] = predicted
        if prediction is None:
            return hidden.new_zeros((*views["target_pos"].shape, hidden.size(-1)))
        return prediction
