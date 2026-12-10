import torch
from torch import nn

from sleep2world.checkpoints import load_pretrained_encoder_state_dict
from sleep2world.config import FinetuneModelConfig
from sleep2world.modules.predictor import LatentPredictor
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
        if model_config.forecast is not None:
            self.predictor = LatentPredictor(
                width,
                model_config.predictor,
                model_config.backbone.attention_backend,
                self.backbone.encoder.config.max_position_embeddings,
            )
        hidden_dim = width if model_config.head.hidden_dim is None else model_config.head.hidden_dim
        self.head = nn.Sequential(
            nn.ELU(),
            nn.Linear(width, hidden_dim),
            nn.Dropout(model_config.head.dropout),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def predict_future(self, batch, night, target_pos, context_tokens, *, all_leads=False):
        lead = self.model_config.forecast.lead_tokens
        end = target_pos - lead
        slots = torch.arange(int(context_tokens.max()), device=night.device)
        visible_pos = end[:, None] - context_tokens[:, None] + 1 + slots
        visible_pos = visible_pos.masked_fill(slots >= context_tokens[:, None], 0)
        views = {
            "night": night,
            "visible_len": context_tokens,
            "visible_pos": visible_pos,
            "is_crop": torch.ones_like(night, dtype=torch.bool),
            "channel_mask": batch["available_channel_mask"][night],
        }
        if self.model_config.backbone.chunk_tokens is not None:
            views["chunk_tokens"] = torch.full_like(night, self.model_config.backbone.chunk_tokens)
        hidden = self.backbone.encode_views({**batch, "views": views})
        future_pos = end[:, None] + torch.arange(1, lead + 1, device=night.device)
        target_len = torch.full_like(night, lead)
        if all_leads:
            target_len = target_len.minimum(batch["length"][night] - end - 1)
            future_pos = future_pos.masked_fill(future_pos >= batch["length"][night, None], 0)
        future = self.predictor(hidden, visible_pos, context_tokens, future_pos, target_len)
        return future if all_leads else future[:, -1]

    def forward(self, batch, night=None, target_pos=None, context_tokens=None, *, all_leads=False):
        if self.model_config.forecast is not None:
            if night is None or target_pos is None or context_tokens is None:
                raise ValueError("Forecast logits require night, target_pos and context_tokens.")
            return self.head(self.predict_future(batch, night, target_pos, context_tokens, all_leads=all_leads))
        hidden = self.backbone.encode_night(batch, chunk_tokens=self.model_config.backbone.chunk_tokens)
        if not self.is_seq:
            hidden = self.temporal_agg(hidden, batch["length"])
        return self.head(hidden)

    def load_pretrained_backbone(self, ckpt_path):
        state = load_pretrained_encoder_state_dict(ckpt_path, self.model_config)
        if self.model_config.forecast is not None:
            predictor = {
                key.removeprefix("predictor."): value for key, value in state.items() if key.startswith("predictor.")
            }
            self.predictor.load_state_dict(predictor, strict=True)
            state = {key: value for key, value in state.items() if not key.startswith("predictor.")}
        self.backbone.load_state_dict(state, strict=True)
