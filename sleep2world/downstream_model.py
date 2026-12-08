import torch
from torch import nn

from sleep2world.checkpoints import load_pretrained_encoder_state_dict
from sleep2world.config import FinetuneModelConfig
from sleep2world.pretrain_model import Sleep2worldEncoder


class MeanAggregator(nn.Module):
    def forward(self, hidden, length):
        valid = torch.arange(hidden.size(1), device=hidden.device) < length[:, None]
        return hidden.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1) / length[:, None]


class Sleep2worldDownstreamModel(nn.Module):
    def __init__(self, model_config: FinetuneModelConfig, *, output_dim: int, is_seq: bool):
        super().__init__()
        self.model_config = model_config
        self.is_seq = is_seq
        self.backbone = Sleep2worldEncoder(model_config.channels, model_config.backbone)
        self.temporal_agg = MeanAggregator()
        width = model_config.backbone.hidden_size
        hidden_dim = width if model_config.head.hidden_dim is None else model_config.head.hidden_dim
        self.head = nn.Sequential(
            nn.ELU(),
            nn.Linear(width, hidden_dim),
            nn.Dropout(model_config.head.dropout),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, batch):
        hidden = self.backbone.encode_night(batch, input_channels_only=True)
        if not self.is_seq:
            hidden = self.temporal_agg(hidden, batch["length"])
        return self.head(hidden)

    def load_pretrained_backbone(self, ckpt_path):
        state = load_pretrained_encoder_state_dict(ckpt_path, self.model_config)
        self.backbone.load_state_dict(state, strict=True)
