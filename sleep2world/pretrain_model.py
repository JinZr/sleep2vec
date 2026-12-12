import torch
from torch import nn

from sleep2world.builders import build_encoder_factory, build_projection, build_tokenizers_and_dim
from sleep2world.config import BackboneConfig, ChannelConfig, ModelConfig
from sleep2world.modules.channel_fusion import ChannelSetFusion
from sleep2world.modules.predictor import LatentPredictor


def _view_groups(views):
    for mask in (~views["is_crop"], views["is_crop"]):
        rows = torch.where(mask)[0]
        if rows.numel():
            lengths = views["visible_len"][rows]
            yield rows, views["visible_pos"][rows, : int(lengths.max())], lengths


class Sleep2worldEncoder(nn.Module):
    def __init__(self, channels: list[ChannelConfig], backbone_config: BackboneConfig):
        super().__init__()
        tokenizers, feature_dim = build_tokenizers_and_dim(channels, device="cpu")
        self.tokenizer_mapping = nn.ModuleDict(tokenizers)
        self.fusion = ChannelSetFusion(feature_dim, len(tokenizers))
        self.encoder, hidden_size = build_encoder_factory(backbone_config).build()
        self.embedding_projection = nn.Linear(feature_dim, hidden_size)

    def _tokenize(self, batch, time_mask):
        channel_mask = batch["available_channel_mask"]
        counts = batch["length"][:, None] * channel_mask
        starts = counts.cumsum(dim=0) - counts
        by_channel = {}
        for i, (name, tokenizer) in enumerate(self.tokenizer_mapping.items()):
            nights, times = (channel_mask[:, i, None] & time_mask).nonzero(as_tuple=True)
            if nights.numel() == 0:
                continue
            # Each channel concatenates only the nights that have it, in batch order.
            raw = batch["tokens"][name][starts[nights, i] + times]
            encoded = tokenizer(raw.unsqueeze(0)).squeeze(0)
            dense = encoded.new_zeros((*time_mask.shape, encoded.size(-1)))
            dense[nights, times] = encoded
            by_channel[name] = dense
        if not by_channel:
            raise ValueError("Tokenization requires at least one available channel at a visible time step.")
        present = next(iter(by_channel.values()))
        missing = present.new_zeros(()).expand_as(present)
        return torch.stack([by_channel.get(name, missing) for name in self.tokenizer_mapping], dim=2)

    def encode_inputs(self, inputs, position_ids, attention_mask, chunk_tokens=None):
        if chunk_tokens is not None:
            block = position_ids // torch.as_tensor(chunk_tokens, device=position_ids.device).reshape(-1, 1)
            attention_mask = attention_mask[:, None, :] & (block[:, None, :] <= block[:, :, None])
        return self.encoder(
            inputs_embeds=inputs,
            position_ids=position_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

    def night_inputs(self, batch):
        length = batch["length"]
        positions = torch.arange(int(length.max()), device=length.device).expand(len(length), -1)
        attention_mask = positions < length[:, None]
        channel_tokens = self._tokenize(batch, attention_mask)
        fused = self.fusion(channel_tokens, batch["available_channel_mask"])
        return self.embedding_projection(fused), positions, attention_mask

    def encode_night(self, batch, chunk_tokens=None):
        return self.encode_inputs(*self.night_inputs(batch), chunk_tokens=chunk_tokens)

    def encode_views(self, batch):
        views = batch["views"]
        positions = views["visible_pos"]
        attention_mask = torch.arange(positions.size(1), device=positions.device) < views["visible_len"][:, None]
        rows, slots = attention_mask.nonzero(as_tuple=True)
        night = views["night"]
        length = batch["length"]
        time_mask = attention_mask.new_zeros((len(length), int(length.max())))
        time_mask[night[rows], positions[rows, slots]] = True
        channel_tokens = self._tokenize(batch, time_mask)
        hidden = None
        chunk_tokens = views.get("chunk_tokens")
        for rows, pos, _ in _view_groups(views):
            width = pos.size(1)
            fused = self.fusion(channel_tokens[night[rows, None], pos], views["channel_mask"][rows])
            encoded = self.encode_inputs(
                self.embedding_projection(fused),
                pos,
                attention_mask[rows, :width],
                None if chunk_tokens is None else chunk_tokens[rows],
            )
            if hidden is None:
                hidden = encoded.new_zeros((*positions.shape, encoded.size(-1)))
            hidden[rows, :width] = encoded
        return hidden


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

    def predict_views(self, hidden, views):
        prediction = None
        for rows, pos, visible_len in _view_groups(views):
            target_len = views["target_len"][rows]
            width = int(target_len.max())
            targets = views["target_pos"][rows, :width]
            predicted = self.predictor(hidden[rows, : pos.size(1)], pos, visible_len, targets, target_len)
            if prediction is None:
                prediction = predicted.new_zeros((*views["target_pos"].shape, predicted.size(-1)))
            prediction[rows, :width] = predicted
        return prediction
