import math

import torch
from torch.nn.utils.rnn import pad_sequence

from sleep2world.config import (
    CLSViewsConfig,
    DenseCLSViewsConfig,
    HierarchicalViewsConfig,
    MaskedViewsConfig,
    TenSecondViewsConfig,
    ViewsConfig,
)


def _randint(low, high, generator):
    return torch.randint(low, high + 1, (), generator=generator).item()


def _alignment_pair(present, num_channels, generator):
    # Equal chances for one-to-one, one-to-many and many-to-many.
    kind = _randint(0, 2, generator)
    order = present[torch.randperm(len(present), generator=generator)]
    if kind == 0:
        order = order[:2]
    split = _randint(2, len(order) - 2, generator) if kind == 2 else 1
    masks = torch.zeros(2, num_channels, dtype=torch.bool)
    masks[0, order[:split]] = True
    masks[1, order[split:]] = True
    return masks


def draw_hidden_mask(length, ratio_bounds, block_tokens, generator, *, min_hidden):
    low, high = ratio_bounds
    ratio = low + (high - low) * torch.rand((), generator=generator).item()
    target_count = min(max(min_hidden, round(ratio * length)), length - 1)
    hidden = torch.zeros(length, dtype=torch.bool)
    count = 0
    while count < target_count:
        # Cap the block so that even a disjoint draw leaves one visible token.
        width = min(_randint(*block_tokens, generator), length - count - 1)
        start = _randint(0, length - width, generator)
        hidden[start : start + width] = True
        count = hidden.sum().item()
    return hidden


def _short_hidden_mask(length, cfg, generator):
    lo, hi = cfg.whole_night_hidden_ratio
    upper = min(length - 1, max(1, math.floor(hi * length)))
    lower = min(upper, max(1, math.ceil(lo * length)))
    remaining = _randint(lower, upper, generator)
    visible = length - remaining
    blocks = []
    shortest, longest = cfg.hidden_block_tokens
    while remaining:
        # Leave enough insertion points for all remaining blocks, even at high mask ratios.
        minimum = max(shortest, remaining - (visible - len(blocks)) * longest)
        width = min(remaining, _randint(minimum, longest, generator))
        blocks.append(width)
        remaining -= width

    # Insert at distinct boundaries in the visible sequence so adjacent gaps cannot merge.
    boundaries = torch.randperm(visible + 1, generator=generator)[: len(blocks)]
    hidden = torch.zeros(length, dtype=torch.bool)
    offset = 0
    for boundary, width in zip(boundaries.sort().values.tolist(), blocks, strict=True):
        start = boundary + offset
        hidden[start : start + width] = True
        offset += width
    return hidden


class ViewGenerator:
    def __init__(
        self,
        views_cfg: MaskedViewsConfig | HierarchicalViewsConfig | DenseCLSViewsConfig,
        channel_names,
        *,
        new_channels=None,
        numeric_channels=(),
    ):
        self.cfg = views_cfg
        self.channel_groups = None
        if isinstance(views_cfg, (ViewsConfig, HierarchicalViewsConfig)):
            self.channel_groups = torch.tensor(
                [[name in group for name in channel_names] for group in views_cfg.channel_groups.values()]
            )
        self.new_channel_mask = (
            None if new_channels is None else torch.tensor([name in new_channels for name in channel_names])
        )
        if isinstance(views_cfg, HierarchicalViewsConfig):
            self.fixed_mask = torch.tensor([name in views_cfg.fixed_channels for name in channel_names])
        if isinstance(views_cfg, DenseCLSViewsConfig):
            self.numeric_mask = torch.tensor([name in numeric_channels for name in channel_names])

    def _hierarchical_history(self, n, generator):
        cfg = self.cfg
        # Reserve the full future block whenever possible, keeping at least one history token.
        horizon = cfg.future_tokens[-1]
        latest = max(1, n - horizon)
        lo, hi = cfg.context_tokens
        width = _randint(min(lo, latest), min(hi, latest), generator)
        cutoff = _randint(width, latest, generator)
        history = torch.arange(cutoff - width, cutoff)
        future = torch.arange(cutoff, min(n, cutoff + horizon))
        edges = torch.tensor(cfg.future_tokens)
        bands = edges[torch.bucketize(future - cutoff + 1, edges)]

        local_mask = torch.zeros(cfg.local_tokens, cfg.frames_per_token, dtype=torch.bool)
        for row in local_mask[:width]:
            size = _randint(*cfg.local_mask_frames, generator)
            start = _randint(0, cfg.frames_per_token - size, generator)
            row[start : start + size] = True
        return history, future, bands, local_mask

    def generate(self, length, available_channel_mask, generators):
        cfg = self.cfg
        visible_positions = []
        target_positions = []
        target_horizons = []
        channel_masks = []
        crop_starts = []
        crop_ends = []
        hierarchical = isinstance(cfg, HierarchicalViewsConfig)
        dense = isinstance(cfg, DenseCLSViewsConfig)
        waveform = isinstance(cfg, TenSecondViewsConfig)
        short_tokens = waveform or dense
        cls = isinstance(cfg, CLSViewsConfig)
        waveform_masks = []
        cls_pairs = []
        cls_starts = []
        paired = self.channel_groups is None and not dense
        if dense:
            common = torch.where(available_channel_mask.all(dim=0))[0]
            if len(common) < 2:
                raise ValueError("dense_cls requires at least two common channels in each batch.")
            pair = common[torch.randperm(len(common), generator=generators[0])[:2]]
            dense_masks = []
            dense_sides = []
        if paired and (available_channel_mask.sum(1) < 2).any():
            raise ValueError("model.cross_modal requires at least two available channels per night.")
        if hierarchical:
            if cfg.mixed_alignment_pairs and (available_channel_mask.sum(1) < 4).any():
                raise ValueError(
                    "data.views.mixed_alignment_pairs requires at least four available channels per night."
                )
            if not available_channel_mask[:, self.fixed_mask].all():
                raise ValueError(
                    f"Every hierarchical night must contain all data.views.fixed_channels: {cfg.fixed_channels}."
                )
            if cfg.disjoint_history_channels and not available_channel_mask[:, ~self.fixed_mask].any(1).all():
                raise ValueError(
                    "data.views.disjoint_history_channels requires at least one available channel outside "
                    f"data.views.fixed_channels in every night: {cfg.fixed_channels}."
                )
            local_masks = []
            alignment_masks = []
        # Dense contrastive masks are independent of the clean forecasting crops. No whole-night infill view.
        view_types = range(4) if hierarchical else range(1 if dense else 0, 1 + cfg.num_crops)

        for n, available, generator in zip(length.tolist(), available_channel_mask, generators, strict=True):
            eligible = available if self.new_channel_mask is None else available & self.new_channel_mask
            present = torch.where(eligible)[0]
            if dense:
                dense_masks.append(torch.rand(n, 2, generator=generator) < cfg.mask_rate)
                first_side = _randint(0, 1, generator)
            elif paired:
                pair = present[torch.randperm(len(present), generator=generator)[:2]]
                channel_masks.append(pair)
            else:
                groups = self.channel_groups & available
                groups = groups[(self.channel_groups & eligible).any(dim=1)]
            if hierarchical:
                hidden = draw_hidden_mask(
                    n, cfg.whole_night_hidden_ratio, cfg.hidden_block_tokens, generator, min_hidden=1
                )
                hidden_pos = torch.where(hidden)[0]
                history, future, bands, local_mask = self._hierarchical_history(n, generator)
                local = history[-cfg.local_tokens :]
                if len(groups) == 0:
                    groups = available[None]
                whole_group = groups[_randint(0, len(groups) - 1, generator)]
                subsets = groups[(groups != available).any(dim=1)]
                local_group = subsets[_randint(0, len(subsets) - 1, generator)] if len(subsets) else available

                # Whole-night state, masked local frames and two clean histories share absolute positions.
                history_group = available & ~self.fixed_mask if cfg.disjoint_history_channels else available
                channel_masks.extend((whole_group, local_group, history_group, self.fixed_mask))
                visible_positions.extend((torch.where(~hidden)[0], local, history, history))
                target_positions.extend((hidden_pos, future[:0], future, future))
                target_horizons.extend((torch.zeros_like(hidden_pos), bands[:0], bands, bands))
                crop_starts.extend((0, local[0], history[0], history[0]))
                cutoff = history[-1] + 1
                crop_ends.extend((n, cutoff, cutoff, cutoff))
                local_masks.append(local_mask)
                if cfg.mixed_alignment_pairs:
                    # Draw last so switching on alignment leaves all prediction views unchanged.
                    alignment_masks.append(_alignment_pair(present, len(available), generator))
                continue
            if short_tokens:
                # Reserve the complete future first. A very short night may not have a valid future.
                horizons = [k for k in cfg.future_tokens if k < n]
            for view in view_types:
                start, end = 0, n
                horizon = 0
                if view > 0:
                    if short_tokens and horizons:
                        horizon = horizons[_randint(0, len(horizons) - 1, generator)]
                    width = min(_randint(*cfg.crop_tokens, generator), n - horizon)
                    if torch.rand((), generator=generator).item() >= cfg.crop_start_at_zero_ratio:
                        start = _randint(0, n - horizon - width, generator)
                    end = start + width
                    if not short_tokens:
                        horizon = cfg.future_tokens[_randint(0, len(cfg.future_tokens) - 1, generator)]

                if self.channel_groups is not None:
                    if torch.rand((), generator=generator).item() < cfg.single_channel_view_ratio or len(groups) == 0:
                        channels = torch.zeros_like(available)
                        channels[present[_randint(0, len(present) - 1, generator)]] = True
                    else:
                        channels = groups[_randint(0, len(groups) - 1, generator)]
                    channel_masks.append(channels)
                if dense:
                    dense_sides.append((first_side + view - 1) % 2)
                    hidden = torch.zeros(end - start, dtype=torch.bool)
                elif short_tokens and view == 0:
                    hidden = _short_hidden_mask(n, cfg, generator)
                else:
                    ratio_bounds = cfg.crop_hidden_ratio if view > 0 else cfg.whole_night_hidden_ratio
                    hidden = draw_hidden_mask(
                        end - start, ratio_bounds, cfg.hidden_block_tokens, generator, min_hidden=0
                    )
                hidden_pos = torch.where(hidden)[0] + start
                future_pos = torch.arange(end, min(end + horizon, n))
                visible_positions.append(torch.where(~hidden)[0] + start)
                target_positions.append(torch.cat((hidden_pos, future_pos)))
                target_horizons.append(torch.cat((torch.zeros_like(hidden_pos), torch.full_like(future_pos, horizon))))
                crop_starts.append(start)
                crop_ends.append(end)
            if waveform:
                # Sample last so local waveform gaps do not change any temporal view.
                mask_shape = (n, 1)
                if cls:
                    pair = present[torch.randperm(len(present), generator=generator)[:2]]
                    # Keep single-channel nights for reconstruction and flag their repeated pair below.
                    cls_pairs.append(pair.expand(2))
                    cls_starts.append(_randint(0, max(0, n - cfg.cls_window_tokens), generator))
                    # The two channels share a time window but cannot align via identical gaps.
                    mask_shape = (2, cfg.cls_window_tokens, 1)
                lo, hi = cfg.waveform_mask_seconds
                sizes = torch.randint(lo, hi + 1, mask_shape, generator=generator)
                starts = (torch.rand(mask_shape, generator=generator) * (10 - sizes + 1)).long()
                seconds = torch.arange(10)
                gaps = (seconds >= starts) & (seconds < starts + sizes)
                if cls:
                    gaps[:, n:] = False
                waveform_masks.append(gaps)

        view_type = torch.tensor(view_types).repeat(len(length))
        views = {
            "night": torch.arange(len(length)).repeat_interleave(len(view_types)),
            "is_crop": view_type > 0,
            "visible_pos": pad_sequence(visible_positions, batch_first=True),
            "visible_len": torch.tensor([len(row) for row in visible_positions]),
            "target_pos": pad_sequence(target_positions, batch_first=True),
            "target_len": torch.tensor([len(row) for row in target_positions]),
            "target_horizon": pad_sequence(target_horizons, batch_first=True),
            "crop_start": torch.tensor(crop_starts),
            "crop_end": torch.tensor(crop_ends),
        }
        if dense:
            side = torch.tensor(dense_sides)
            views["dense_channels"] = pair.expand(len(length), 2)
            views["dense_mask"] = pad_sequence(dense_masks, batch_first=True).transpose(1, 2).contiguous()
            views["dense_mask"][:, self.numeric_mask[pair]] = False
            views["stream"] = 2 * views["night"] + side
            views["channel_mask"] = pair[side, None] == torch.arange(available_channel_mask.size(1))
        elif paired:
            # Adjacent rows share all time indices. Keep physical night IDs for negative sampling.
            views = {name: values.repeat_interleave(2, dim=0) for name, values in views.items()}
            pair = torch.stack(channel_masks)
            stream = 2 * views["night"] + torch.arange(2).repeat(len(view_type))
            views["pair_channels"] = pair
            views["stream"] = stream
            views["channel_mask"] = pair.flatten()[stream, None] == torch.arange(available_channel_mask.size(1))
        else:
            views["channel_mask"] = torch.stack(channel_masks)
        if waveform:
            views["waveform_mask"] = pad_sequence(waveform_masks, batch_first=True)
        if cls:
            channels = torch.stack(cls_pairs)
            views["cls_channels"] = channels
            views["cls_valid"] = channels[:, 0] != channels[:, 1]
            views["cls_start"] = torch.tensor(cls_starts)
        if hierarchical:
            views["local_mask"] = torch.stack(local_masks)
            views["view_type"] = view_type
            if cfg.mixed_alignment_pairs:
                views["alignment_channel_mask"] = torch.stack(alignment_masks)
        return views
