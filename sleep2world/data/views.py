import torch
from torch.nn.utils.rnn import pad_sequence

from sleep2world.config import ViewsConfig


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
    def __init__(self, views_cfg: ViewsConfig, channel_names, *, new_channels=None):
        self.cfg = views_cfg
        self.channel_groups = torch.tensor(
            [[name in group for name in channel_names] for group in views_cfg.channel_groups.values()]
        )
        self.new_channel_mask = (
            None if new_channels is None else torch.tensor([name in new_channels for name in channel_names])
        )

    def generate(self, length, available_channel_mask, generators):
        cfg = self.cfg
        visible_positions = []
        target_positions = []
        target_horizons = []
        channel_masks = []
        crop_starts = []
        crop_ends = []
        views_per_night = 1 + cfg.num_crops

        for n, available, generator in zip(length.tolist(), available_channel_mask, generators, strict=True):
            eligible = available if self.new_channel_mask is None else available & self.new_channel_mask
            present = torch.where(eligible)[0]
            groups = self.channel_groups & available
            groups = groups[(self.channel_groups & eligible).any(dim=1)]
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

        return {
            "night": torch.arange(len(length)).repeat_interleave(views_per_night),
            "is_crop": (torch.arange(views_per_night) > 0).repeat(len(length)),
            "channel_mask": torch.stack(channel_masks),
            "visible_pos": pad_sequence(visible_positions, batch_first=True),
            "visible_len": torch.tensor([len(row) for row in visible_positions]),
            "target_pos": pad_sequence(target_positions, batch_first=True),
            "target_len": torch.tensor([len(row) for row in target_positions]),
            "target_horizon": pad_sequence(target_horizons, batch_first=True),
            "crop_start": torch.tensor(crop_starts),
            "crop_end": torch.tensor(crop_ends),
        }
