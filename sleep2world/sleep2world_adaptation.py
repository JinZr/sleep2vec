import torch

from sleep2world.averagings import EmaModelAverager, ema_update
from sleep2world.sleep2world_modelling import Sleep2worldPretraining


class _AdaptationEMA(EmaModelAverager):
    def __init__(self, cfg, student, new_channels):
        super().__init__(cfg, student)
        self.new_channels = list(new_channels)
        self.new_rows = [i for i, name in enumerate(student.tokenizer_mapping) if name in new_channels]
        self.legacy_rows = [i for i, name in enumerate(student.tokenizer_mapping) if name not in new_channels]

    @torch.no_grad()
    def _update(self, *, trainer, global_step):
        momentum = self._momentum_for_step(global_step, trainer)
        student_ids = self.student.fusion.channel_embedding.weight
        teacher_ids = self.averaged_model.fusion.channel_embedding.weight
        # AdamW applies decay to the whole student parameter, even rows whose gradient was zero.
        student_ids[self.legacy_rows] = teacher_ids[self.legacy_rows]
        for row in self.new_rows:
            teacher_ids[row].mul_(momentum).add_(student_ids[row], alpha=1.0 - momentum)
        for name in self.new_channels:
            ema_update(self.student.tokenizer_mapping[name], self.averaged_model.tokenizer_mapping[name], momentum)


class Sleep2worldAdaptation(Sleep2worldPretraining):
    def __init__(self, args, config_bundle):
        super().__init__(args, config_bundle)
        self.model.requires_grad_(False)
        for name in self.model_averager.new_channels:
            self.model.tokenizer_mapping[name].requires_grad_(True)
        self.model.fusion.channel_embedding.weight.requires_grad_(True)
        self.train()

    def _build_model_averager(self, config_bundle):
        return _AdaptationEMA(config_bundle.averaging, self.model, config_bundle.adapt.new_channels)

    def on_before_optimizer_step(self, optimizer):
        grad = self.model.fusion.channel_embedding.weight.grad
        grad[self.model_averager.legacy_rows] = 0

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.model.eval()
            self.model_averager.averaged_model.eval()
            for name in self.model_averager.new_channels:
                self.model.tokenizer_mapping[name].train()
        return self

    def _teacher_batch(self, batch):
        available = batch["available_channel_mask"].clone()
        available[:, self.model_averager.new_rows] = False
        return {**batch, "available_channel_mask": available}

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["adapt"] = {"new_channels": self.model_averager.new_channels}

    def on_load_checkpoint(self, checkpoint):
        stored = checkpoint.get("adapt", {}).get("new_channels")
        current = self.model_averager.new_channels
        if stored is None or set(stored) != set(current):
            raise ValueError(
                f"Adaptation resume requires matching adapt.new_channels: checkpoint={stored}, current={current}."
            )
        super().on_load_checkpoint(checkpoint)
