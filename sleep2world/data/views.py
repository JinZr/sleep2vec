import torch
from torch.nn.utils.rnn import pad_sequence

from sleep2world.config import HierarchicalViewsConfig, ViewsConfig


def _randint(low, high, generator):
    return torch.randint(low, high + 1, (), generator=generator).item()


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


class ViewGenerator:
    def __init__(self, views_cfg: ViewsConfig | HierarchicalViewsConfig, channel_names, *, new_channels=None):
        self.cfg = views_cfg
        self.channel_groups = torch.tensor(
            [[name in group for name in channel_names] for group in views_cfg.channel_groups.values()]
        )
        self.new_channel_mask = (
            None if new_channels is None else torch.tensor([name in new_channels for name in channel_names])
        )
        if isinstance(views_cfg, HierarchicalViewsConfig):
            self.fixed_mask = torch.tensor([name in views_cfg.fixed_channels for name in channel_names])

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
        if hierarchical:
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
        views_per_night = 4 if hierarchical else 1 + cfg.num_crops

        for n, available, generator in zip(length.tolist(), available_channel_mask, generators, strict=True):
            eligible = available if self.new_channel_mask is None else available & self.new_channel_mask
            present = torch.where(eligible)[0]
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
                continue
            for view in range(views_per_night):
                start, end = 0, n
                horizon = 0
                ratio_bounds = cfg.whole_night_hidden_ratio
                if view > 0:
                    width = min(_randint(*cfg.crop_tokens, generator), n)
                    if torch.rand((), generator=generator).item() >= cfg.crop_start_at_zero_ratio:
                        start = _randint(0, n - width, generator)
                    end = start + width
                    horizon = cfg.future_tokens[_randint(0, len(cfg.future_tokens) - 1, generator)]
                    ratio_bounds = cfg.crop_hidden_ratio

                if torch.rand((), generator=generator).item() < cfg.single_channel_view_ratio or len(groups) == 0:
                    channels = torch.zeros_like(available)
                    channels[present[_randint(0, len(present) - 1, generator)]] = True
                else:
                    channels = groups[_randint(0, len(groups) - 1, generator)]
                hidden = draw_hidden_mask(end - start, ratio_bounds, cfg.hidden_block_tokens, generator, min_hidden=0)
                hidden_pos = torch.where(hidden)[0] + start
                future_pos = torch.arange(end, min(end + horizon, n))
                visible_positions.append(torch.where(~hidden)[0] + start)
                target_positions.append(torch.cat((hidden_pos, future_pos)))
                target_horizons.append(torch.cat((torch.zeros_like(hidden_pos), torch.full_like(future_pos, horizon))))
                channel_masks.append(channels)
                crop_starts.append(start)
                crop_ends.append(end)

        view_type = torch.arange(views_per_night).repeat(len(length))
        views = {
            "night": torch.arange(len(length)).repeat_interleave(views_per_night),
            "is_crop": view_type > 0,
            "channel_mask": torch.stack(channel_masks),
            "visible_pos": pad_sequence(visible_positions, batch_first=True),
            "visible_len": torch.tensor([len(row) for row in visible_positions]),
            "target_pos": pad_sequence(target_positions, batch_first=True),
            "target_len": torch.tensor([len(row) for row in target_positions]),
            "target_horizon": pad_sequence(target_horizons, batch_first=True),
            "crop_start": torch.tensor(crop_starts),
            "crop_end": torch.tensor(crop_ends),
        }
        if hierarchical:
            views["local_mask"] = torch.stack(local_masks)
            views["view_type"] = view_type
        return views
