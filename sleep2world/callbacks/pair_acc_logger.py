from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import wandb

from sleep2world.distributed import is_torch_distributed_ready
from sleep2world.visualization.pair_acc import render_pair_acc_heatmap


class PairAccLoggerCallback(pl.Callback):
    def __init__(self, modality_names):
        super().__init__()
        self._modality_names = modality_names
        self._pair_counts = Counter()

    def on_validation_epoch_start(self, trainer, pl_module):
        self._pair_counts.clear()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        views = batch["views"]
        if "dense_correct" in outputs:
            pair = [(self._modality_names[i],) for i in views["dense_channels"][0].tolist()]
            correct = outputs["dense_correct"]
            for side, wins in enumerate(correct.sum(1).tolist()):
                key = (pair[side], pair[1 - side])
                self._pair_counts[(*key, True)] += wins
                self._pair_counts[(*key, False)] += correct.size(1) - wins
            return
        combinations = [
            tuple(name for name, present in zip(self._modality_names, mask) if present)
            for mask in views["channel_mask"].tolist()
        ]
        a = outputs["anchor_view"]
        real = views["night"][a] < outputs["valid_nights"]
        self._pair_counts.update(
            (combinations[anchor], combinations[positive], win)
            for anchor, positive, win in zip(
                a[real].tolist(), outputs["positive_view"][real].tolist(), outputs["correct"][real].tolist()
            )
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        totals = self._pair_counts
        if is_torch_distributed_ready():
            # Each rank can see a different set of channel combinations.
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, totals)
            totals = sum(gathered, Counter())
        if not trainer.is_global_zero or not totals:
            return

        combinations = sorted({combo for anchor, positive, _ in totals for combo in (anchor, positive)})
        labels = ["+".join(combo) for combo in combinations]
        indices = {combo: i for i, combo in enumerate(combinations)}
        counts = np.zeros((len(labels), len(labels)), dtype=np.int64)
        wins = np.zeros_like(counts)
        for (anchor, positive, correct), n in totals.items():
            i, j = indices[anchor], indices[positive]
            counts[i, j] += n
            if correct:
                wins[i, j] += n
        accuracy = np.divide(wins, counts, where=counts > 0, out=np.full(counts.shape, np.nan))
        for i, j in zip(*counts.nonzero()):
            pl_module.log(
                f"val_pair_acc/{labels[i]}__{labels[j]}",
                float(accuracy[i, j]),
                prog_bar=False,
                logger=True,
                rank_zero_only=True,
                sync_dist=False,
                on_step=False,
                on_epoch=True,
            )
        if wandb.run is not None:
            fig = render_pair_acc_heatmap(accuracy, counts, labels)
            try:
                wandb.log({"val_pair_acc_matrix": wandb.Image(fig)}, commit=False)
            finally:
                plt.close(fig)
