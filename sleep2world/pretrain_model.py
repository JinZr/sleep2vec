import torch
from torch import nn

from sleep2world.builders import build_encoder_factory, build_projection, build_tokenizers_and_dim
from sleep2world.config import BackboneConfig, ChannelConfig, ModelConfig
from sleep2world.modules.channel_fusion import ChannelSetFusion
from sleep2world.modules.predictor import LatentPredictor


class Sleep2worldEncoder(nn.Module):
    def __init__(self, channels: list[ChannelConfig], backbone_config: BackboneConfig):
        super().__init__()
        tokenizers, feature_dim = build_tokenizers_and_dim(channels, device="cpu")
        self.tokenizer_mapping = nn.ModuleDict(tokenizers)
        self.fusion = ChannelSetFusion(feature_dim, len(tokenizers))
        self.encoder, hidden_size = build_encoder_factory(backbone_config).build()
        self.embedding_projection = nn.Linear(feature_dim, hidden_size)

    def encode(self, tokens, channel_mask, position_ids, attention_mask):
        channel_tokens = []
        for i, (name, tokenizer) in enumerate(self.tokenizer_mapping.items()):
            raw = tokens[name].masked_fill(~channel_mask[:, i, None, None], 0)
            channel_tokens.append(tokenizer(raw))
        fused = self.fusion(torch.stack(channel_tokens, dim=2), channel_mask)
        return self.encoder(
            inputs_embeds=self.embedding_projection(fused),
            position_ids=position_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

    def encode_night(self, batch):
        length = batch["length"]
        width = next(iter(batch["tokens"].values())).size(1)
        positions = torch.arange(width, device=length.device).expand(len(length), -1)
        return self.encode(batch["tokens"], batch["available_channel_mask"], positions, positions < length[:, None])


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
        )

    def encode_views(self, batch):
        views = batch["views"]
        positions = views["visible_pos"]
        attention_mask = torch.arange(positions.size(1), device=positions.device) < views["visible_len"][:, None]
        # A padded position is stored as zero even when the first token is hidden.
        rows, slots = attention_mask.nonzero(as_tuple=True)
        nights = views["night"][rows]
        times = positions[rows, slots]
        tokens = {}
        for name, raw in batch["tokens"].items():
            gathered = raw.new_zeros((*positions.shape, raw.size(-1)))
            gathered[rows, slots] = raw[nights, times]
            tokens[name] = gathered
        return self.encode(tokens, views["channel_mask"], positions, attention_mask)
