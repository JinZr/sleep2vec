from dataclasses import asdict
import math

import torch
from torch import nn

from sleep2world.backbones.roformer import RoFormerConfig, RoFormerEncoderModel
from sleep2world.backbones.roformer.modeling_roformer import LayerKVCache
from sleep2world.config import PredictorConfig


class LatentPredictor(nn.Module):
    def __init__(
        self,
        encoder_hidden_size: int,
        predictor_cfg: PredictorConfig,
        attention_backend: str,
        max_position_embeddings: int,
        *,
        num_target_channels: int | None = None,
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
        self.target_channel_embedding = None
        if num_target_channels is not None:
            self.target_channel_embedding = nn.Embedding(num_target_channels, predictor_cfg.hidden_size)
            nn.init.normal_(self.target_channel_embedding.weight, std=config.initializer_range)

    def forward(self, student_hidden, visible_pos, visible_len, target_pos, target_len, *, target_channel=None):
        visible = self.in_proj(student_hidden)
        targets = self.mask_token.expand(*target_pos.shape, -1)
        if self.target_channel_embedding is not None:
            if target_channel is None:
                raise ValueError("Cross-modal prediction requires a target channel per view.")
            targets = targets + self.target_channel_embedding(target_channel)[:, None]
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


class AutoregressivePredictor(LatentPredictor):
    def __init__(self, encoder_hidden_size, predictor_cfg, attention_backend, max_position_embeddings, num_codes):
        super().__init__(encoder_hidden_size, predictor_cfg, attention_backend, max_position_embeddings)
        self.out_proj = nn.Linear(predictor_cfg.hidden_size, num_codes)
        self.code_embedding = nn.Embedding(num_codes, predictor_cfg.hidden_size)

    def forward(self, history, positions, lengths, future, previous_codes, *, kv_cache=None):
        # Use the original learned mask token as BOS. Slot t contains code t-1.
        bos = self.mask_token.expand(len(history), 1, -1)
        inputs = torch.cat((self.in_proj(history), bos, self.code_embedding(previous_codes)), dim=1)
        prefix = positions.size(1)
        slots = torch.arange(inputs.size(1), device=inputs.device)
        visible = (slots < lengths[:, None]) | (slots >= prefix)
        # History cannot see future codes, even indirectly through another history state.
        allowed = (slots < prefix) | (slots <= slots[:, None])
        hidden = self.encoder(
            inputs_embeds=inputs,
            position_ids=torch.cat((positions, future), dim=1),
            attention_mask=allowed & visible[:, None, :],
            kv_cache=kv_cache,
        ).last_hidden_state
        return self.out_proj(hidden[:, prefix:])

    @torch.no_grad()
    def generate(self, history, positions, lengths, future, uniforms):
        """One greedy path plus sampled paths. No target codes enter this call."""
        batch, steps, samples = uniforms.shape
        paths = samples + 1
        prefix = positions.size(1)
        cache = [LayerKVCache(prefix + steps, paths) for _ in range(self.encoder.config.num_hidden_layers)]
        first = self(history, positions, lengths, future[:, :1], future[:, :0], kv_cache=cache)
        logits = first.expand(-1, paths, -1)
        slots = torch.arange(prefix + steps, device=positions.device)
        valid = ((slots < lengths[:, None]) | (slots >= prefix)).repeat_interleave(paths, dim=0)
        future_pos = future.repeat_interleave(paths, dim=0)
        marginal, greedy, sampled = [], [], []
        for t in range(steps):
            if t:
                previous = torch.cat((greedy[-1].argmax(-1, keepdim=True), sampled[-1]), dim=1)
                hidden = self.encoder(
                    inputs_embeds=self.code_embedding(previous.reshape(-1, 1)),
                    position_ids=future_pos[:, t : t + 1],
                    attention_mask=valid[:, : prefix + t + 1],
                    kv_cache=cache,
                ).last_hidden_state
                logits = self.out_proj(hidden[:, 0]).view(batch, paths, -1)
            log_probs = logits.float().log_softmax(-1)
            greedy.append(log_probs[:, 0])
            draws = log_probs[:, 1:]
            # Average conditional distributions over sampled prefixes, excluding the greedy path.
            marginal.append(torch.logsumexp(draws, dim=1) - math.log(samples))
            cdf = draws.exp().cumsum(-1)
            codes = torch.searchsorted(cdf, uniforms[:, t, :, None].contiguous(), right=True)
            sampled.append(codes.squeeze(-1).clamp_max(cdf.size(-1) - 1))
        return torch.stack(marginal, 1), torch.stack(greedy, 1), torch.stack(sampled, 2)
