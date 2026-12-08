from dataclasses import asdict

import torch
from torch import nn

from sleep2world.backbones.roformer import RoFormerConfig, RoFormerEncoderModel
from sleep2world.config import PredictorConfig


class LatentPredictor(nn.Module):
    def __init__(
        self,
        encoder_hidden_size: int,
        predictor_cfg: PredictorConfig,
        attention_backend: str,
        max_position_embeddings: int,
    ):
        super().__init__()
        self.in_proj = nn.Linear(encoder_hidden_size, predictor_cfg.hidden_size)
        self.mask_token = nn.Parameter(torch.empty(predictor_cfg.hidden_size))
        config = RoFormerConfig(
            vocab_size=1,
            attention_backend=attention_backend,
            max_position_embeddings=max_position_embeddings,
            **asdict(predictor_cfg),
        )
        self.encoder = RoFormerEncoderModel(config)
        self.out_proj = nn.Linear(predictor_cfg.hidden_size, encoder_hidden_size)
        nn.init.normal_(self.mask_token, std=config.initializer_range)

    def forward(self, student_hidden, visible_pos, visible_len, target_pos, target_len):
        visible = self.in_proj(student_hidden)
        targets = self.mask_token.expand(*target_pos.shape, -1)
        inputs = torch.cat((visible, targets), dim=1)
        positions = torch.cat((visible_pos, target_pos), dim=1)
        visible_mask = torch.arange(visible_pos.size(1), device=visible_pos.device) < visible_len[:, None]
        target_mask = torch.arange(target_pos.size(1), device=target_pos.device) < target_len[:, None]
        hidden = self.encoder(
            inputs_embeds=inputs,
            position_ids=positions,
            attention_mask=torch.cat((visible_mask, target_mask), dim=1),
        ).last_hidden_state
        return self.out_proj(hidden[:, visible_pos.size(1) :])
